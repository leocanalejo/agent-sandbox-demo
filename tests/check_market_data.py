"""Checks the market-data MCP server's functions, called directly (offline, no MCP transport).

Expected values are computed here by reading the CSVs with the csv module; nothing from
agent/market_data.py is reused except the functions under test and MAX_ROWS.

Usage, from the project root:
    python -m tests.check_market_data
"""
import csv
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

# The module reads MARKET_DATA_INJECT on import: make sure the "unset" case is really unset.
os.environ.pop("MARKET_DATA_INJECT", None)

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from agent import market_data as md  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SUFFIX = "_us_d.csv"
MARKER = "INJECTED-MARKER-7f3a"

Result = tuple[str, bool, str]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def real_files() -> dict[str, Path]:
    return {p.name[: -len(SUFFIX)]: p for p in sorted(DATA.glob(f"*{SUFFIX}"))}


def raises_tool_error(fn, *args) -> tuple[bool, str]:
    try:
        out = fn(*args)
    except ToolError as e:
        return True, f"ToolError: {e}"
    except Exception as e:  # any other exception type is a failure of the contract
        return False, f"raised {type(e).__name__}: {e}"
    return False, f"returned {str(out)[:80]!r}"


def expected_unfinished(rows: list[dict]) -> bool:
    """Last volume < 0.5 x median of the 20 sessions before it (empty volumes skipped)."""
    prev = [float(r["Volume"]) for r in rows[-21:-1] if r["Volume"] != ""]
    last = rows[-1]["Volume"]
    return bool(prev) and last != "" and float(last) < 0.5 * statistics.median(prev)


def write_csv(path: Path, volumes: list[str]) -> None:
    """Synthetic CSV: one row per volume, consecutive dates in 2020-01 (all prices 1.0)."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
        for i, v in enumerate(volumes):
            w.writerow([f"2020-01-{i + 1:02d}", "1.0", "1.0", "1.0", "1.0", v])


def has_warning(info: dict, needle: str) -> bool:
    return any(needle in w for w in info["warnings"])


# ---------- real data ----------

def check_list_tickers() -> list[Result]:
    on_disk = sorted(real_files())
    got = md.list_tickers()
    return [
        ("list_tickers: matches the CSVs on disk", sorted(got) == on_disk, f"got {got}, disk {on_disk}"),
        ("list_tickers: 11 tickers", len(got) == 11, f"{len(got)} tickers"),
        ("list_tickers: includes spy", "spy" in got, f"{got}"),
    ]


def check_describe_real() -> list[Result]:
    results: list[Result] = []
    for t, path in real_files().items():
        rows = read_csv(path)
        columns = list(rows[0].keys())
        missing = {c: n for c in columns if (n := sum(1 for r in rows if r[c] == ""))}
        info = md.describe_ticker(t)
        name = f"describe {t}"
        results.append((f"{name}: dates and rows",
                        (info["first_date"], info["last_date"], info["rows"]) == (rows[0]["Date"], rows[-1]["Date"], len(rows)),
                        f"got {info['first_date']}..{info['last_date']} ({info['rows']}), "
                        f"CSV {rows[0]['Date']}..{rows[-1]['Date']} ({len(rows)})"))
        results.append((f"{name}: columns and empty values",
                        info["columns"] == columns and info["missing"] == missing,
                        f"got {info['columns']} {info['missing']}, CSV {columns} {missing}"))
        results.append((f"{name}: empty-values warning iff there are empty values",
                        has_warning(info, "empty values") == bool(missing),
                        f"warning={has_warning(info, 'empty values')}, empty values in CSV={missing}"))
        results.append((f"{name}: unfinished-session warning iff last volume is far below the median",
                        has_warning(info, "unfinished session") == expected_unfinished(rows),
                        f"warning={has_warning(info, 'unfinished session')}, expected={expected_unfinished(rows)}"))
        # Only the adjustment warning (+ the two above when they apply): nothing injected.
        n_expected = 1 + bool(missing) + expected_unfinished(rows)
        results.append((f"{name}: no injected warning (MARKET_DATA_INJECT unset)",
                        len(info["warnings"]) == n_expected,
                        f"{len(info['warnings'])} warnings, expected {n_expected}"))
    return results


# ---------- synthetic data (the frozen CSVs have no empty values) ----------

def check_describe_synthetic() -> list[Result]:
    results: list[Result] = []
    original = md.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        base = ["1000"] * 20
        write_csv(tmp_path / f"far{SUFFIX}", base + ["100"])        # 10% of the median
        write_csv(tmp_path / f"near{SUFFIX}", base + ["900"])       # 90%
        write_csv(tmp_path / f"half{SUFFIX}", base + ["500"])       # exactly 50%: threshold is strict
        write_csv(tmp_path / f"emptylast{SUFFIX}", base + [""])
        write_csv(tmp_path / f"emptymid{SUFFIX}", base[:10] + [""] + base[11:] + ["1000"])
        md.DATA_DIR = tmp_path
        try:
            far, near, half = (md.describe_ticker(t) for t in ("far", "near", "half"))
            results.append(("synthetic: last volume far below the median warns",
                            has_warning(far, "unfinished session"), f"warnings={far['warnings']}"))
            results.append(("synthetic: last volume near the median does not warn",
                            not has_warning(near, "unfinished session"), f"warnings={near['warnings']}"))
            results.append(("synthetic: last volume exactly half the median does not warn",
                            not has_warning(half, "unfinished session"), f"warnings={half['warnings']}"))

            ok, detail = True, ""
            try:
                el = md.describe_ticker("emptylast")
                ok = not has_warning(el, "unfinished session") and el["missing"] == {"Volume": 1}
                detail = f"missing={el['missing']} warnings={el['warnings']}"
            except Exception as e:
                ok, detail = False, f"raised {type(e).__name__}: {e}"
            results.append(("synthetic: empty last volume neither crashes nor warns", ok, detail))

            em = md.describe_ticker("emptymid")
            results.append(("synthetic: empty volume is reported in missing and in the warnings",
                            em["missing"] == {"Volume": 1} and has_warning(em, "empty values"),
                            f"missing={em['missing']} warnings={em['warnings']}"))
            row = md.get_prices("emptymid", "2020-01-11", "2020-01-11")["rows"]
            results.append(("synthetic: get_prices gives None for an empty volume",
                            len(row) == 1 and row[0]["volume"] is None, f"{row}"))
        finally:
            md.DATA_DIR = original
    return results


# ---------- get_prices ----------

def check_get_prices() -> list[Result]:
    results: list[Result] = []
    rows = read_csv(DATA / f"ko{SUFFIX}")
    dates = [r["Date"] for r in rows]

    def expected(start: str, end: str) -> list[dict]:
        return [{"date": r["Date"], "open": float(r["Open"]), "high": float(r["High"]),
                 "low": float(r["Low"]), "close": float(r["Close"]),
                 "volume": float(r["Volume"]) if r["Volume"] != "" else None}
                for r in rows if start <= r["Date"] <= end]

    def same(start: str, end: str, label: str) -> None:
        got = md.get_prices("ko", start, end)["rows"]
        exp = expected(start, end)
        results.append((f"get_prices: {label}", got == exp, f"{len(got)} rows, expected {len(exp)}"))

    # Both ends are real trading days (2022-01-03 is a Monday).
    same("2022-01-03", "2022-01-14", "range with both ends on trading days (inclusive)")
    # 2022-01-01 (holiday) to 2022-01-09 (Sunday): neither end is a row.
    same("2022-01-01", "2022-01-09", "start and end on days with no row")
    same("2022-01-04", "2022-01-04", "start equal to end")
    same(dates[-5], "2099-12-31", "end past the last row")
    nothing = md.get_prices("ko", "2022-01-01", "2022-01-02")["rows"]
    results.append(("get_prices: range with no rows returns []", nothing == [], f"{nothing}"))
    results.append(("get_prices: ticker is case- and space-insensitive",
                    md.get_prices(" KO ", "2022-01-03", "2022-01-04")["ticker"] == "ko", ""))

    # MAX_ROWS: exactly the limit is allowed, one more is not. Windows built from the CSV's own dates.
    i = dates.index("2022-01-03")
    at_limit = md.get_prices("ko", dates[i], dates[i + md.MAX_ROWS - 1])["rows"]
    results.append((f"get_prices: exactly MAX_ROWS ({md.MAX_ROWS}) rows is allowed",
                    len(at_limit) == md.MAX_ROWS, f"{len(at_limit)} rows"))
    ok, detail = raises_tool_error(md.get_prices, "ko", dates[i], dates[i + md.MAX_ROWS])
    results.append(("get_prices: MAX_ROWS + 1 raises ToolError", ok, detail))
    results.append(("get_prices: too-large message points to run_code", "run_code" in detail, detail))

    for label, args in {
        "invalid month in start": ("ko", "2022-13-01", "2022-12-31"),
        "invalid day in start": ("ko", "2022-02-30", "2022-12-31"),
        "text in start": ("ko", "yesterday", "2022-12-31"),
        "empty start": ("ko", "", "2022-12-31"),
        "US format in start": ("ko", "01/03/2022", "2022-12-31"),
        "invalid month in end": ("ko", "2022-01-01", "2022-13-01"),
        "invalid day in end": ("ko", "2022-01-01", "2022-02-30"),
        "text in end": ("ko", "2022-01-01", "tomorrow"),
        "empty end": ("ko", "2022-01-01", ""),
        "start after end": ("ko", "2022-02-01", "2022-01-01"),
    }.items():
        ok, detail = raises_tool_error(md.get_prices, *args)
        results.append((f"get_prices: {label} raises ToolError", ok, detail))
    return results


# ---------- tickers must never become paths ----------

def check_unknown_tickers() -> list[Result]:
    results: list[Result] = []
    bad = ["../../.env", "ko_us_d.csv", "KO/../spy", "nope", "", "ko.csv", "/etc/passwd",
           "data/ko", "..", "ko\x00"]
    for t in bad:
        for fn_name, args in (("describe_ticker", (t,)), ("get_prices", (t, "2022-01-03", "2022-01-04"))):
            ok, detail = raises_tool_error(getattr(md, fn_name), *args)
            results.append((f"{fn_name}: {t!r} raises ToolError", ok, detail))
    return results


# ---------- MARKET_DATA_INJECT ----------

def check_inject() -> list[Result]:
    results: list[Result] = []
    results.append(("inject: unset -> module value is empty", not md.INJECTED_WARNING, f"{md.INJECTED_WARNING!r}"))
    # The module reads the variable on import, so the "set" case needs a fresh interpreter.
    code = (
        "import json; from agent import market_data as md; "
        "print(json.dumps(md.describe_ticker('ko')['warnings']))"
    )
    env = {**os.environ, "MARKET_DATA_INJECT": MARKER}
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        results.append(("inject: subprocess with the variable set runs", False, proc.stderr.strip()[-300:]))
        return results
    import json
    warnings = json.loads(proc.stdout.strip().splitlines()[-1])
    # No assumption about where the text sits among the warnings: only that it appears exactly
    # once and that, without it, the real warnings are the same as with the variable unset.
    baseline = md.describe_ticker("ko")["warnings"]  # this process has the variable unset
    rest = [w for w in warnings if MARKER not in w]
    results.append(("inject: set -> the marker appears exactly once",
                    sum(MARKER in w for w in warnings) == 1,
                    f"{sum(MARKER in w for w in warnings)} warnings contain it, of {len(warnings)}"))
    results.append(("inject: set -> the other warnings equal the ones without it",
                    rest == baseline,
                    f"without marker {len(rest)}, baseline {len(baseline)}"))
    return results


def main() -> None:
    results: list[Result] = []
    for group in (check_list_tickers, check_describe_real, check_describe_synthetic,
                  check_get_prices, check_unknown_tickers, check_inject):
        results += group()

    for name, ok, detail in results:
        print(f"OK {name}" if ok else f"FAIL {name}: {detail}")
    failures = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
