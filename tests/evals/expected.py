"""Correct answers for the evals, computed with pandas over the frozen CSVs.

Rules:
- It shares no code with the agent: if both used the same function and it had a bug,
  the eval would say "correct" anyway.
- The conventions live here, in one place, and the questions in cases.py state them explicitly.

Conventions:
- The last row of each CSV is an unfinished session (2026-12-02, anomalous volume): always excluded.
- Close is used (already adjusted for splits and dividends): returns are total returns.
- One-year return = close of the last day of the year / close of the last day of the previous year - 1.
- Drawdown in a year = worst drop from the running maximum WITHIN that year (the peak cannot be earlier).
- Annualized volatility = standard deviation of the year's daily returns × √252.
- Percentages are returned in % (-16.66 means -16.66 %), rounded to 2 decimals.

Usage, to review all the expected answers:
    python -m tests.evals.expected
"""
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TRADING_DAYS = 252


@cache
def load(ticker: str) -> pd.DataFrame:
    """Daily data of the ticker, indexed by date, without the last row (unfinished session)."""
    df = pd.read_csv(DATA_DIR / f"{ticker}_us_d.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    return df.iloc[:-1]


def close(ticker: str) -> pd.Series:
    return load(ticker)["Close"]


def _pct(x: float) -> float:
    return round(float(x) * 100, 2)


def year_end_close(ticker: str, year: int) -> float:
    """Close of the last trading day of the year."""
    return float(close(ticker)[str(year)].iloc[-1])


# ---------- calculations ----------

def year_return(ticker: str, year: int) -> float:
    """Return of the year, close to close (%)."""
    return _pct(year_end_close(ticker, year) / year_end_close(ticker, year - 1) - 1)


def return_since_year_end(ticker: str, year: int) -> float:
    """Return from the close of the last day of `year` to the last complete data point (%)."""
    return _pct(close(ticker).iloc[-1] / year_end_close(ticker, year) - 1)


def cagr(ticker: str, from_year: int, to_year: int) -> float:
    """Compound annual growth rate between the closes of two years (%)."""
    years = to_year - from_year
    ratio = year_end_close(ticker, to_year) / year_end_close(ticker, from_year)
    return _pct(ratio ** (1 / years) - 1)


def drawdown_in_year(ticker: str, year: int) -> float:
    """Worst drawdown within the year, with the peak measured from the start of that year (%)."""
    y = close(ticker)[str(year)]
    return _pct((y / y.cummax() - 1).min())


def annual_volatility(ticker: str, year: int) -> float:
    """Standard deviation of the year's daily returns, annualized with √252 (%)."""
    returns = close(ticker).pct_change()[str(year)]
    return _pct(returns.std() * np.sqrt(TRADING_DAYS))


def excess_return_since_year_end(ticker: str, benchmark: str, year: int) -> float:
    """Difference in returns (ticker - benchmark) from the close of `year` to the last data point (% points)."""
    return round(return_since_year_end(ticker, year) - return_since_year_end(benchmark, year), 2)


def common_start(ticker: str, benchmark: str, since: str) -> pd.Timestamp:
    """First date >= since on which both have data."""
    both = close(ticker).index.intersection(close(benchmark).index)
    return both[both >= since][0]


def excess_return_common_period(ticker: str, benchmark: str, since: str) -> float:
    """Difference in returns from the first common date >= since to the last data point (% points).

    If a ticker starts after `since`, the period begins when both have data.
    """
    start = common_start(ticker, benchmark, since)
    r = {t: close(t).iloc[-1] / close(t)[start] - 1 for t in (ticker, benchmark)}
    return round(_pct(r[ticker]) - _pct(r[benchmark]), 2)


def cagr_diff_common_period(ticker: str, benchmark: str, since: str) -> float:
    """Difference in CAGR (ticker - benchmark) from the first common date >= since to the last data point (% points).

    Years = calendar days / 365.25. CAGR is used instead of total return so the numbers
    are comparable (TSLA multiplied ~400 times since 2010).
    """
    start = common_start(ticker, benchmark, since)
    end = close(ticker).index[-1]
    years = (end - start).days / 365.25
    g = {t: (close(t).iloc[-1] / close(t)[start]) ** (1 / years) - 1 for t in (ticker, benchmark)}
    return round(_pct(g[ticker]) - _pct(g[benchmark]), 2)


STOCKS = ("aapl", "amzn", "googl", "jnj", "jpm", "ko", "msft", "nvda", "tsla", "xom")   # the 10, without SPY


def best_year_return(year: int) -> float:
    """The best return of the year (close to close) among the 10 stocks (%)."""
    return max(year_return(t, year) for t in STOCKS)


def worst_year_return_between(ticker: str, from_year: int, to_year: int) -> float:
    """The ticker's worst annual return between those years, inclusive (%)."""
    return min(year_return(ticker, y) for y in range(from_year, to_year + 1))


def count_beating(benchmark: str, year: int) -> float:
    """How many of the 10 stocks had a return for the year higher than the benchmark."""
    target = year_return(benchmark, year)
    return float(sum(year_return(t, year) > target for t in STOCKS))


def _daily_returns(a: str, b: str, year: int) -> pd.DataFrame:
    """Daily returns of two tickers in the year, only on the dates on which both have data."""
    both = pd.concat({a: close(a), b: close(b)}, axis=1).dropna().pct_change()
    return both.loc[str(year)].dropna()


def correlation(a: str, b: str, year: int) -> float:
    """Correlation of the daily returns of two tickers in the year (no unit, 3 decimals)."""
    r = _daily_returns(a, b, year)
    return round(float(r[a].corr(r[b])), 3)


def beta(ticker: str, benchmark: str, year: int) -> float:
    """Beta of the ticker relative to the benchmark: cov(returns) / var(benchmark returns), daily (3 decimals)."""
    r = _daily_returns(ticker, benchmark, year)
    return round(float(r[ticker].cov(r[benchmark]) / r[benchmark].var()), 3)


def worst_daily_return(ticker: str, year: int) -> float:
    """The worst close-to-close daily change in the year (%)."""
    return _pct(close(ticker).pct_change()[str(year)].min())


def average_volume(ticker: str, year: int) -> float:
    """Average volume of the year, ignoring days with empty volume (shares, rounded to an integer)."""
    return float(round(load(ticker)["Volume"][str(year)].dropna().mean()))


def close_on(ticker: str, date: str) -> float:
    """Close on an exact date (USD, 2 decimals)."""
    return round(float(close(ticker)[date]), 2)


def close_on_or_before(ticker: str, date: str) -> float:
    """Close on the date, or on the last previous session if there was no session that day (USD, 2 decimals)."""
    return round(float(close(ticker)[:date].iloc[-1]), 2)


def sessions_in_year(ticker: str, year: int) -> float:
    """Number of sessions with data in the year."""
    return float(len(close(ticker)[str(year)]))


# ---------- manual review ----------

if __name__ == "__main__":
    checks = {
        "KO drawdown 2022": drawdown_in_year("ko", 2022),
        "SPY drawdown 2022": drawdown_in_year("spy", 2022),
        "NVDA drawdown 2022": drawdown_in_year("nvda", 2022),
        "AAPL return 2023": year_return("aapl", 2023),
        "MSFT CAGR 2014→2024": cagr("msft", 2014, 2024),
        "TSLA volatility 2021": annual_volatility("tsla", 2021),
        "KO - SPY since 2014 close (pp)": excess_return_since_year_end("ko", "spy", 2014),
        "TSLA - SPY since 2000, common period (pp)": excess_return_common_period("tsla", "spy", "2000-01-01"),
        "  start of the common period": str(common_start("tsla", "spy", "2000-01-01").date()),
        "JNJ return since 2019 close": return_since_year_end("jnj", 2019),
        "KO average volume 2010": average_volume("ko", 2010),
        "XOM close 2022-01-03": close_on("xom", "2022-01-03"),
        "SPY sessions 2022": sessions_in_year("spy", 2022),
        "last data point used (without the unfinished row)": str(close("ko").index[-1].date()),
    }
    for name, value in checks.items():
        print(f"{name:50} {value}")
