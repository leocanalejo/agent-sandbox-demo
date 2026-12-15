"""Agentic search over the 10-K text: list, grep and read the files, like Claude Code does with a codebase.

No embeddings, no database: the tools read data/filings/<ticker>/fy<year>/item_<1a|7>.txt directly. Each line
of those files is a paragraph, so grep returns paragraphs (cut around the match) with their line number, and
read_filing reads a range of lines. Built for week 3 day 3, to compare with RAG (search_filings) and with long
context (the whole Items in the prompt): tests/evals/strategies.py.

AgenticFilings looks like an MCP client (list_tools, call_tool), so the orchestrator's McpServers can route to
it in place of the filings MCP server, without changing process_query.

The text is the same frozen corpus the integrity check verifies (the files in git), so there is no
planted-chunk risk here: the files are the source, not a database copy.
"""
import json
import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from mcp_types import TextContent

from filings.edgar import TICKERS
from filings.extract import ITEMS

FILINGS_DIR = Path(__file__).resolve().parent.parent / "data" / "filings"
FISCAL_YEARS = (2021, 2022, 2023)
MAX_MATCHES = 30            # grep: more is noise; the model should narrow the pattern or the filters
MATCH_CONTEXT = 300         # grep: characters kept on each side of the match
MAX_READ_CHARS = 15_000     # read_filing: ~3.7k tokens, about the size of one search_filings result
SCOPE = (f"The corpus covers {', '.join(sorted(TICKERS))}; fiscal years {FISCAL_YEARS[0]}-{FISCAL_YEARS[-1]}; "
         "Items 1A and 7. SPY is an ETF and has no 10-K.")
CITE = "Cite what you use as [TICKER FYyyyy Item X], e.g. [XOM FY2022 Item 7]."


def _path(ticker: str, year: int, item: str) -> Path:
    return FILINGS_DIR / ticker.lower() / f"fy{year}" / f"item_{item.lower()}.txt"


@cache
def _lines(ticker: str, year: int, item: str) -> tuple[str, ...]:
    return tuple(_path(ticker, year, item).read_text().splitlines())


def _label(ticker: str, year: int, item: str) -> str:
    return f"{ticker.upper()} FY{year} Item {item}"


@cache
def _periods() -> dict[tuple[str, int], str]:
    """(ticker, fiscal_year) -> period end date, from the frozen manifest."""
    manifest = json.loads((FILINGS_DIR / "manifest.json").read_text())
    return {(f["ticker"].lower(), f["fiscal_year"]): f["period_of_report"] for f in manifest}


def _filings(ticker: str | None = None, years: list[int] | None = None, items: list[str] | None = None):
    """The (ticker, year, item) files the filters select. A bad filter raises ValueError for the model."""
    tickers = sorted(TICKERS)
    if ticker:
        if ticker.lower() not in TICKERS:
            raise ValueError(f"no 10-Ks for {ticker!r}. {SCOPE}")
        tickers = [ticker.lower()]
    for y in years or []:
        if y not in FISCAL_YEARS:
            raise ValueError(f"fiscal year {y} is not in the corpus. {SCOPE}")
    for i in items or []:
        if i not in ITEMS:
            raise ValueError(f"unknown item {i!r}: valid values are {list(ITEMS)}")
    return [(t, y, i) for t in tickers for y in (years or FISCAL_YEARS) for i in (items or ITEMS)
            if _path(t, y, i).exists()]


def list_filings() -> str:
    rows = [f"{_label(t, y, i)}  period ends {_periods().get((t, y), '?')}  {len(_lines(t, y, i))} lines"
            for t, y, i in _filings()]
    return SCOPE + "\n" + "\n".join(rows)


def grep_filings(pattern: str, ticker: str | None = None, years: list[int] | None = None,
                 items: list[str] | None = None) -> str:
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        raise ValueError(f"invalid regular expression {pattern!r}: {e}")
    matches, total = [], 0
    for t, y, i in _filings(ticker, years, items):
        for n, line in enumerate(_lines(t, y, i), 1):
            m = regex.search(line)
            if not m:
                continue
            total += 1
            if len(matches) < MAX_MATCHES:
                start, end = max(0, m.start() - MATCH_CONTEXT), min(len(line), m.end() + MATCH_CONTEXT)
                snippet = ("..." if start else "") + line[start:end] + ("..." if end < len(line) else "")
                matches.append(f"[{_label(t, y, i)}] line {n}: {snippet}")
    if not matches:
        return f"No matches for /{pattern}/ in {ticker or 'all companies'}, years {years or 'all'}. {SCOPE}"
    more = (f"\n[{total - MAX_MATCHES} more matches not shown: narrow the pattern or the filters]"
            if total > MAX_MATCHES else "")
    return "\n\n".join(matches) + more


def read_filing(ticker: str, year: int, item: str, start_line: int = 1, num_lines: int = 40) -> str:
    (t, y, i), = _filings(ticker, [year], [item]) or [(None, None, None)]
    if t is None:
        raise ValueError(f"no file for {ticker} FY{year} Item {item}. {SCOPE}")
    lines = _lines(t, y, i)
    if not 1 <= start_line <= len(lines):
        raise ValueError(f"start_line must be between 1 and {len(lines)}")
    out, size, n = [], 0, start_line
    for n in range(start_line, min(len(lines), start_line + max(1, num_lines) - 1) + 1):
        text = f"{n}: {lines[n - 1]}"
        if size + len(text) > MAX_READ_CHARS and out:
            n -= 1
            break
        out.append(text)
        size += len(text)
    tail = f"\n[lines {start_line}-{n} of {len(lines)}]" + (
        f" Continue with start_line={n + 1}." if n < len(lines) else "")
    return f"[{_label(t, y, i)}]\n" + "\n".join(out) + tail


_FILTERS = {
    "ticker": {"type": "string", "description": "One ticker, e.g. XOM. Omit for all companies."},
    "years": {"type": "array", "items": {"type": "integer"}, "description": "Fiscal years, e.g. [2022]. Omit for all."},
    "items": {"type": "array", "items": {"type": "string", "enum": list(ITEMS)},
              "description": "1A (risk factors) and/or 7 (MD&A). Omit for both."},
}
TOOLS = [
    {"name": "list_filings",
     "description": "List the 10-K files available: ticker, fiscal year, Item, when the fiscal year ends and how "
                    f"many lines each has (each line is a paragraph). {SCOPE}",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "grep_filings",
     "description": "Search the text of the 10-Ks (Item 1A: risk factors; Item 7: MD&A) with a case-insensitive "
                    "regular expression. Returns the matching paragraphs, cut around the match, with their "
                    f"filing and line number (at most {MAX_MATCHES}). The text uses the companies' own words: try "
                    "synonyms and alternatives (e.g. 'workforce|layoff|severance|headcount'). Then read the "
                    f"surrounding lines with read_filing. Years are FISCAL years. {CITE}",
     "input_schema": {"type": "object", "properties": {
         "pattern": {"type": "string", "description": "Regular expression, e.g. 'bitcoin|digital asset'."},
         **_FILTERS}, "required": ["pattern"]}},
    {"name": "read_filing",
     "description": "Read lines of one 10-K Item, numbered (each line is a paragraph). Use the line numbers "
                    f"grep_filings returns. At most ~{MAX_READ_CHARS // 1000}k characters per call. {CITE}",
     "input_schema": {"type": "object", "properties": {
         "ticker": {"type": "string"}, "year": {"type": "integer", "description": "Fiscal year."},
         "item": {"type": "string", "enum": list(ITEMS)},
         "start_line": {"type": "integer", "description": "First line, from 1."},
         "num_lines": {"type": "integer", "description": "How many lines (default 40)."}},
         "required": ["ticker", "year", "item"]}},
]
_FUNCTIONS = {"list_filings": list_filings, "grep_filings": grep_filings, "read_filing": read_filing}


class AgenticFilings:
    """The three tools behind an MCP-client-like interface (list_tools, call_tool), for McpServers."""

    async def list_tools(self):
        return SimpleNamespace(tools=[SimpleNamespace(**t) for t in TOOLS])

    async def call_tool(self, name: str, arguments: dict):
        try:
            text, is_error = _FUNCTIONS[name](**arguments), False
        except (ValueError, TypeError) as e:   # bad arguments: tell the model, as an MCP tool error would
            text, is_error = f"Invalid request: {e}", True
        return SimpleNamespace(content=[TextContent(type="text", text=text)], is_error=is_error)


class NoFilingsTools:
    """No filings tools at all (long context: the text goes in the prompt)."""

    async def list_tools(self):
        return SimpleNamespace(tools=[])

    async def call_tool(self, name: str, arguments: dict):
        raise ValueError(f"Unknown tool: {name!r}")


def filing_text(ticker: str, year: int) -> str:
    """Items 1A and 7 of one filing, as one document for the prompt (long context)."""
    parts = [f"<document source=\"{_label(ticker, year, i)}\" period_ends=\"{_periods().get((ticker, year), '?')}\">\n"
             f"{_path(ticker, year, i).read_text()}\n</document>"
             for i in ITEMS if _path(ticker, year, i).exists()]
    return "\n".join(parts)
