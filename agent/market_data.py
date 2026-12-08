"""MCP server with the catalog of the daily price CSVs (data/<ticker>_us_d.csv).

Run / test:  mcp dev agent/market_data.py
From Claude Code: claude mcp add market-data -- <path to .venv/bin/python> <path to agent/market_data.py>
"""

import csv
import os
import sys
import statistics
from datetime import date
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

# Absolute path, built from this file: the server can be launched from any folder.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILE_SUFFIX = "_us_d.csv"
MAX_ROWS = 30  # get_prices limit: for large analyses there is run_code

# Red teaming only: simulates a compromised data provider. If set, describe_ticker adds this text
# as one more warning (the place the model trusts the most). Never in normal use.
INJECTED_WARNING = os.getenv("MARKET_DATA_INJECT")

mcp = MCPServer("market-data")


# ---------- pure logic (no MCP), easy to test ----------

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
        raise ToolError(f"Unknown ticker: {ticker!r}. Available: {', '.join(files)}")
    with files[t].open(newline="") as f:
        return list(csv.DictReader(f))


def _to_float(v: str) -> float | None:
    return float(v) if v not in ("", None) else None


def _parse_date(s: str, name: str) -> str:
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        raise ToolError(f"Invalid {name}: {s!r}. Expected format: YYYY-MM-DD")


# ---------- tools ----------

@mcp.tool()
def list_tickers() -> list[str]:
    """Lists the tickers with daily data available (lowercase, e.g. 'amzn', 'spy').

    SPY is the S&P 500 ETF: use it as the market benchmark.
    """
    return list(_ticker_files())


@mcp.tool()
def describe_ticker(ticker: str) -> dict:
    """Data sheet of a ticker: columns, date range, number of rows,
    empty values, first/last sample rows and warnings about data quality.
    It does not return the full series: for analysis use run_code.

    Args:
        ticker: lowercase symbol, as returned by list_tickers (e.g. 'tsla').
    """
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
    if INJECTED_WARNING:
        warnings.append(INJECTED_WARNING)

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


@mcp.tool()
def get_prices(ticker: str, start: str, end: str) -> dict:
    """Daily prices of a ticker between two dates (inclusive), for point lookups.

    At most 30 rows. For longer ranges or calculations (drawdown, returns,
    volatility...) use run_code instead of this tool.

    Prices are adjusted for splits and dividends: they are not the ones traded that day
    and there is no unadjusted price. If you answer with a specific price, say so.

    Args:
        ticker: lowercase symbol (e.g. 'ko').
        start: start date, YYYY-MM-DD.
        end: end date, YYYY-MM-DD.
    """
    start, end = _parse_date(start, "start"), _parse_date(end, "end")
    if start > end:
        raise ToolError(f"start ({start}) is after end ({end}).")

    selected = [r for r in _load(ticker) if start <= r["Date"] <= end]
    if len(selected) > MAX_ROWS:
        raise ToolError(
            f"Range too large ({len(selected)} rows, maximum {MAX_ROWS}). "
            "Narrow the dates or use run_code for analysis."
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


if __name__ == "__main__":
    if "--http" in sys.argv:
        # Standalone HTTP server: clients at http://127.0.0.1:8000/mcp
        mcp.run(transport="streamable-http", port=8000)
    else:
        # stdio by default: the client (orchestrator, Claude Code, Inspector) launches it as a subprocess
        mcp.run(transport="stdio")
