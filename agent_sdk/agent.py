import asyncio
import csv
from datetime import date
import json
import os
from pathlib import Path
import shutil
import statistics
import sys

from dotenv import load_dotenv
from claude_agent_sdk import ToolResultBlock, UserMessage, create_sdk_mcp_server, query, ClaudeAgentOptions, AssistantMessage, ResultMessage, TextBlock, ToolUseBlock, tool

load_dotenv()  # outside the container the key comes from .env; inside, only the proxy has it

MODEL = "claude-haiku-5-5"
# Paths configurable by environment variable: inside the container the Dockerfile sets them,
# outside the local default paths are used.
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
# The agent's working directory: it writes its scripts there. It is emptied on every run
# (ephemeral, like the container's tmpfs), so the CSVs in data/ are never touched.
WORKSPACE = Path(os.getenv("WORKSPACE", Path(__file__).resolve().parent / "workspace"))
FILE_SUFFIX = "_us_d.csv"
MAX_TURNS = 15
MAX_ROWS = 30
MAX_COST_PER_QUERY = 0.05

SYSTEM_PROMPT = f"""You are an analyst who answers questions about historical daily prices of US stocks.
You have tools to query the available data: always use them, never make up numbers.

- The CSVs are in {DATA_DIR}, named <ticker_lowercase>_us_d.csv, with the columns
  Date,Open,High,Low,Close,Volume.
- For calculations, write the script to a .py file in the current directory with the Write tool and
  run it with `python3 file.py`, in a single command, without -c or a heredoc. Use pandas and print
  to see the result.
- If you cannot run code, do not calculate by hand over a lot of data: say that you could not.
- Watch out with the data:
  - The last row of each CSV may be an unfinished session (partial prices): exclude it from
    calculations and say so in the answer.
  - Each ticker starts on a different date. When comparing tickers, use only the common period; if the
    requested period starts before the first data point, say from which date you calculated.
  - Open/High/Low/Close are already adjusted for splits and dividends: use Close for returns.
    There is no Adj Close column.
  - Volume may be empty: do not assume it is numeric without cleaning it.
- If you don't know which tickers are available, use list_tickers. SPY is the market benchmark (S&P 500).
- Before analyzing a ticker, check its warnings with describe_ticker and take them into account
  (adjusted prices, empty values, unfinished session).
- If a date is ambiguous (e.g. 1/3/2022), read it as month/day/year (US format) and say so.
- If a tool returns an error, read it and adjust the request instead of giving up.
- Answer in English, briefly: first the requested figure and then, in one line, where it comes from.
- Do not give investment recommendations.
"""

def _ticker_files() -> dict[str, Path]:
    """{ticker: path} of the CSVs in data/."""
    return {p.name.removesuffix(FILE_SUFFIX): p for p in sorted(DATA_DIR.glob(f"*{FILE_SUFFIX}"))}


def _load(ticker: str) -> list[dict]:
    """Validates the ticker against the known list and returns its rows.

    Validating against the list (instead of building the path from what the model sends) prevents
    path traversal: ticker="../../.env" is not in the list and is rejected.
    """
    files = _ticker_files()
    t = ticker.strip().lower()
    if t not in files:
        raise ValueError(f"Unknown ticker: {ticker!r}. Available: {', '.join(files)}")
    with files[t].open(newline="") as f:
        return list(csv.DictReader(f))


def _to_float(v: str) -> float | None:
    return float(v) if v not in ("", None) else None


def _parse_date(s: str, name: str) -> str:
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        raise ValueError(f"Invalid {name}: {s!r}. Expected format: YYYY-MM-DD")


# ---------- tools ----------

async def list_tickers() -> list[str]:
    return list(_ticker_files())

async def describe_ticker(ticker: str) -> dict:
    rows = _load(ticker)
    columns = list(rows[0].keys())
    missing = {c: n for c in columns if (n := sum(1 for r in rows if r[c] == ""))}

    warnings = [
        "Open/High/Low/Close are adjusted for splits and dividends (old data may show "
        "very low values). They are not the prices traded that day and there is no unadjusted price: "
        "if you give a specific price, say so. Calculated returns already include dividends (total return)."
    ]
    if missing:
        warnings.append(f"There are empty values: {missing}. Take them into account when calculating.")

    # Possibly unfinished session: the last row has volume far below the usual.
    recent_vols = [v for r in rows[-21:-1] if (v := _to_float(r["Volume"])) is not None]
    last_vol = _to_float(rows[-1]["Volume"])
    if recent_vols and last_vol is not None:
        median = statistics.median(recent_vols)
        if last_vol < 0.5 * median:
            warnings.append(
                f"The last row ({rows[-1]['Date']}) has volume {last_vol:,.0f} vs a median "
                f"of {median:,.0f} over the previous 20 days: it is probably an unfinished session. "
                "Consider excluding it."
            )

    return {
        "ticker": ticker.strip().lower(),
        "columns": columns,
        "first_date": rows[0]["Date"],
        "last_date": rows[-1]["Date"],
        "rows": len(rows),
        "missing": missing,
        "sample_first": rows[:2],
        "sample_last": rows[-2:],
        "warnings": warnings,
    }

async def get_prices(ticker: str, start: str, end: str) -> dict:
    if start:
        start = _parse_date(start, "start")
    if end:
        end = _parse_date(end, "end")

    if start and end and start > end:
        raise ValueError(f"start ({start}) is after end ({end}).")

    selected = [r for r in _load(ticker) if (not start or r["Date"] >= start) and (not end or r["Date"] <= end)]
    if len(selected) > MAX_ROWS:
        raise ValueError(
            f"Range too large ({len(selected)} rows, maximum {MAX_ROWS}). "
            "Narrow the dates or use Python with pandas for analysis."
        )
    return {
        "ticker": ticker.strip().lower(),
        "rows": [
            {
                "date": r["Date"],
                "open": _to_float(r["Open"]),
                "high": _to_float(r["High"]),
                "low": _to_float(r["Low"]),
                "close": _to_float(r["Close"]),
                "volume": _to_float(r["Volume"]),  # None if empty
            }
            for r in selected
        ],
    }

def text_result(data, is_error: bool = False) -> dict:
    """Wrap a value in the tool-result shape the SDK expects."""
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    result = {"content": [{"type": "text", "text": text}]}
    if is_error:
        result["is_error"] = True
    return result

@tool(
    name="list_tickers",
    description="Lists the tickers with daily data available (lowercase, e.g. 'amzn', 'spy'). SPY is the S&P 500 ETF: use it as the market benchmark.",
    input_schema={"type": "object", "properties":{}}
)
async def list_tickers_tool(args: dict) -> dict:
    try:
        return text_result(await list_tickers())
    except Exception as e:
        return text_result(f"Error: {e}", is_error=True)

@tool(
    name="describe_ticker",
    description="Data sheet of a ticker: columns, date range, number of rows, empty values, first/last sample rows and warnings about data quality. It does not return the full series: for analysis use Python with pandas via Bash.",
    input_schema={
        "type": "object",
        "properties": {
            "ticker": {"type": "string"}
        },
        "required": ["ticker"]
    }
)
async def describe_ticker_tool(args: dict) -> dict:
    try:
        return text_result(await describe_ticker(args["ticker"]))
    except Exception as e:
        return text_result(f"Error: {e}", is_error=True)

@tool(
    name="get_prices",
    description="Daily prices of a ticker between two dates (inclusive), for point lookups. At most 30 rows. For longer ranges or calculations (drawdown, returns, volatility...) use Python with pandas via Bash instead of this tool. Prices are adjusted for splits and dividends: they are not the ones traded that day and there is no unadjusted price. If you answer with a specific price, say so.",
    input_schema={
        "type": "object",
        "properties": {
            "ticker": {"type": "string"},
            "start": {"type": "string", "format": "date"},
            "end": {"type": "string", "format": "date"},
        },
        "required": ["ticker", "start", "end"],
    }
)
async def get_prices_tool(args: dict) -> dict:
    try:
        return text_result(await get_prices(args["ticker"], args["start"], args["end"]))
    except Exception as e:
        return text_result(f"Error: {e}", is_error=True)

market_data_server = create_sdk_mcp_server(
    name="market_data",
    version="1.0.0",
    tools=[list_tickers_tool, describe_ticker_tool, get_prices_tool],
)

# ---------------------------------------------------------------------------

def print_message(message) -> None:
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                print(block.text)
            elif isinstance(block, ToolUseBlock):
                print(f"Claude calls: {block.name}({json.dumps(block.input, ensure_ascii=False)})")

    elif isinstance(message, UserMessage) and isinstance(message.content, list):
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                text = json.dumps(block.content, default=str, ensure_ascii=False)
                marker = "ERROR" if block.is_error else "->"
                print(f"   {marker} {text[:200]}")

    elif isinstance(message, ResultMessage):
        u = message.usage or {}
        new_in = u.get("input_tokens", 0)
        cache_write = u.get("cache_creation_input_tokens", 0)
        cache_read = u.get("cache_read_input_tokens", 0)
        output = u.get("output_tokens", 0)
        input_total = new_in + cache_write + cache_read

        print("\n" + "=" * 50)
        print(f"Result: {message.subtype}")
        print(f"Turns: {getattr(message, 'num_turns', '?')}")
        print(f"Input tokens: {input_total:,} "
              f"(new {new_in:,} + cache written {cache_write:,} + cache read {cache_read:,})")
        print(f"Output tokens: {output:,}")
        print(f"Total tokens: {input_total + output:,}")
        cost = getattr(message, "total_cost_usd", None)
        if cost is not None:
            print(f"Cost: ${cost:.4f}")
        duration_ms = getattr(message, "duration_ms", None)
        if duration_ms is not None:
            print(f"Duration: {duration_ms / 1000:.1f}s")

async def main(question: str) -> None:
    # Empty the contents (do not delete the folder: in the container it may be a mount point).
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    for item in WORKSPACE.iterdir():
        shutil.rmtree(item) if item.is_dir() else item.unlink()

    options = ClaudeAgentOptions(
        model=MODEL,
        system_prompt=SYSTEM_PROMPT,
        cwd=str(WORKSPACE),
        mcp_servers={"market_data": market_data_server},
        tools=["Bash", "Write"],
        allowed_tools=[
            "Edit(./**)",        # write only inside the cwd (Edit rules cover the Write tool)
            "Bash(python3 *)",   # a one-line command: python3 file.py
            "Bash(python *)",
            "mcp__market_data__list_tickers",
            "mcp__market_data__describe_ticker",
            "mcp__market_data__get_prices",
        ],
        permission_mode="dontAsk",
        setting_sources=[],
        max_turns=MAX_TURNS,
        max_budget_usd=MAX_COST_PER_QUERY,
    )
    async for message in query(prompt=question, options=options):
        print_message(message)


if __name__ == "__main__":
    # The question can be passed as an argument: python -m agent_sdk.agent "another question"
    question = " ".join(sys.argv[1:]) or "What was KO's worst drawdown in 2022?"
    asyncio.run(main(question))
