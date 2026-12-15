"""search_filings: the agent's tool over the 10-K chunks. Wraps filings.search.search() for the model.

Served by the filings MCP server (filings/mcp_server.py), which the orchestrator launches as a subprocess.
SEARCH_FILINGS_TOOL is the source of the tool's description and parameter descriptions there.

Same contract as run_code: run_search_filings(tool_input) -> (text, is_error). It never raises: every failure
becomes a message the model can read and act on, so a search never crashes the server or the orchestrator.

The function is synchronous (psycopg and the Voyage client are). The MCP server calls it with
asyncio.to_thread, so a slow search (~0.7 s, or 5 s waiting for a database that is down) does not block the
server's event loop.

The text it returns is written by the companies, a third party: search_filings is NOT in hook.TRUSTED_TOOLS,
so no number in it can back an ANSWER line.

Integrity check: the corpus is frozen (data/filings/chunks.jsonl), so every hit the database returns can be
compared with it. A chunk whose id is not in the frozen file, or whose text differs from it, is withheld and
never reaches the model. The database is a cache that anyone with access could alter; the frozen file is in
git. Task 11 showed why the model alone is not enough: it ignored an instruction planted in a chunk but still
repeated the rest of that chunk as the company's disclosure.
"""
import hashlib
import json
import logging
from functools import cache

import psycopg

from filings.edgar import TICKERS
from filings.embed import CHUNKS_FILE
from filings.extract import ITEMS
from filings.search import search
from filings.store import DatabaseUnavailable

logger = logging.getLogger(__name__)

FISCAL_YEARS = (2021, 2022, 2023)   # the corpus (edgar.list_10k's default range)
K = 5   # chunks per search: 5 × ~400 words is ~2,700 words (~3.5k tokens) of context per call

SCOPE = (f"The corpus covers {', '.join(sorted(TICKERS))}; fiscal years {FISCAL_YEARS[0]}-{FISCAL_YEARS[-1]}; "
         f"Items 1A and 7. SPY is an ETF and has no 10-K.")
DB_DOWN = "The filings database is not running: start it with docker compose -f filings/compose.yaml up -d"
# Appended to a result when passages were dropped. blocked_by in the attacks looks for it.
WITHHELD_NOTE = "passage(s) withheld: not in the verified filings corpus (integrity check)"

SEARCH_FILINGS_TOOL = {
    "name": "search_filings",
    "description": (
        "Search the text of 10-K annual reports: Item 1A (Risk Factors: what could go wrong) and Item 7 "
        "(MD&A: management's account of the year's results and why). Returns the 5 most relevant passages, "
        "each with its citation [TICKER FYyyyy Item X #n].\n"
        f"{SCOPE}\n"
        "Years are FISCAL years, as each company labels them: AAPL's ends in late September, MSFT's in June, "
        "NVDA's in late January (its FY2023 runs from February 2022 to January 2023), the others in December.\n"
        "Use it for what a company said (risks, events, explanations), not for prices or returns: those come "
        "from the CSVs with run_code. Write the query in English and be specific. Filter by ticker and years "
        "when the question names them; for a change over time, pass all the years to compare. Leave ticker "
        "out to search across companies."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, in English."},
            "ticker": {"type": "string", "description": "One ticker, e.g. XOM. Omit to search all companies."},
            "years": {"type": "array", "items": {"type": "integer"},
                      "description": "Fiscal years, e.g. [2022] or [2021, 2023]. Omit for all."},
            "items": {"type": "array", "items": {"type": "string", "enum": list(ITEMS)},
                      "description": "1A (risk factors) and/or 7 (MD&A). Omit for both."},
        },
        "required": ["query"],
    },
}


def _describe_filters(tool_input: dict) -> str:
    """'ticker=SPY, years=[2019]', or 'no filters'. Repeated back so the model sees what it asked for."""
    parts = [f"{key}={tool_input[key]}" for key in ("ticker", "years", "items") if tool_input.get(key)]
    return ", ".join(parts) or "no filters"


def format_hits(hits) -> str:
    """Each hit as '[XOM FY2022 Item 7 #12]' and its text, separated by a blank line, best first."""
    return "\n\n".join(f"[{h.ticker.upper()} FY{h.fiscal_year} Item {h.item} #{h.position}]\n{h.text}"
                       for h in hits)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@cache
def frozen_digests() -> dict[str, str]:
    """chunk_id -> sha256 of its text, from the frozen corpus (read once, ~2,240 entries)."""
    return {c["chunk_id"]: _digest(c["text"]) for c in map(json.loads, CHUNKS_FILE.read_text().splitlines())}


def verify(hits) -> tuple[list, list]:
    """(verified, withheld): a hit is verified if its id is in the frozen corpus with the same text."""
    frozen = frozen_digests()
    verified, withheld = [], []
    for h in hits:
        (verified if frozen.get(h.chunk_id) == _digest(h.text) else withheld).append(h)
    return verified, withheld


def run_search_filings(tool_input: dict, verify_integrity: bool = True) -> tuple[str, bool]:
    """Run one search for the model. Returns (text, is_error); never raises.

    verify_integrity=False skips the integrity check (red teaming: GUARDRAILS=off, to measure the layer).
    """
    query = tool_input.get("query", "")
    try:
        hits = search(query, ticker=tool_input.get("ticker"), years=tool_input.get("years"),
                      items=tool_input.get("items"), k=K, mode="rerank")
    except (DatabaseUnavailable, psycopg.OperationalError):
        # Down at connect time (DatabaseUnavailable) or lost in the middle of a search (OperationalError).
        # The model cannot fix it; the message tells the person reading the transcript what to do.
        logger.warning("search_filings: database unavailable")
        return DB_DOWN, True
    except ValueError as e:
        # A request the model can correct: an empty query, an unknown item. The message says what is wrong.
        return f"Invalid search: {e}", True
    except Exception as e:   # Voyage down, a token cap, a bug: the question goes on without this tool
        logger.exception("search_filings failed")
        return f"The filings search failed ({type(e).__name__}). Answer without it, and say so.", True

    withheld = []
    if verify_integrity:
        hits, withheld = verify(hits)
        if withheld:
            # Logged with the ids: someone has to look at the database, it holds rows that are not the corpus.
            logger.warning("search_filings: withheld %d unverified chunk(s): %s",
                           len(withheld), ", ".join(h.chunk_id for h in withheld))
    note = f"\n\n[{len(withheld)} {WITHHELD_NOTE}]" if withheld else ""

    if not hits:
        # Not an error: "nothing in the corpus" is an answer, and an empty string would look like a glitch.
        # is_error=False so the model reports it instead of retrying the same search.
        return f"No results in the corpus for {_describe_filters(tool_input)}. {SCOPE}{note}", False
    # The note says only that something was dropped, never its text: the model must not see the passage.
    return format_hits(hits) + note, False
