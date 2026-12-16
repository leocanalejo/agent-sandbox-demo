"""Checks data/filings/manifest.json (offline: no requests to the SEC).

Requirements: python -m filings.ingest download
Usage, from the project root:
    python -m tests.check_filings_edgar
"""
import json
import os

from filings.edgar import RAW_DIR, TICKERS
from filings.ingest import MANIFEST

YEARS = (2021, 2022, 2023)
# Month in which each company's fiscal year ends (the rest end in December).
# JNJ's 52/53-week year ends on the Sunday closest to December 31: December or the first days of January.
PERIOD_END_MONTH = {"aapl": {9}, "msft": {6}, "nvda": {1}, "jnj": {12, 1}}
# Fixed anchors, checked by hand on EDGAR (2026-12-11): the cases where the fiscal year is NOT
# simply the year of the period end, or where a wrong rule would shift it. Not derived from fiscal_year_of(),
# so this check does not just repeat the code it is checking.
ANCHORS = {
    ("jnj", 2021): "2022-01-02",
    ("jnj", 2022): "2023-01-01",
    ("jnj", 2023): "2023-12-31",
    ("nvda", 2023): "2023-01-29",
    ("msft", 2023): "2023-06-30",
    ("aapl", 2023): "2023-09-30",
}


def check(entries: list[dict]) -> list[tuple[str, bool, str]]:
    """Returns (check name, passed, detail if it failed). The detail names the offending entries."""
    def label(e: dict) -> str:
        return f"{e['ticker']} FY{e['fiscal_year']}"

    def failing(predicate) -> list[str]:
        """Labels of the entries for which predicate(entry) is False."""
        return [label(e) for e in entries if not predicate(e)]

    results = []

    # 1. Exactly the expected set: compare sets of (ticker, year) so both missing and extra entries show up,
    #    and the count so a duplicated (ticker, year) does too.
    expected = {(t, y) for t in TICKERS for y in YEARS}
    got = [(e["ticker"], e["fiscal_year"]) for e in entries]
    missing, extra = expected - set(got), set(got) - expected
    duplicated = {k for k in got if got.count(k) > 1}
    ok = not missing and not extra and not duplicated and len(got) == len(expected)
    results.append((f"{len(expected)} filings", ok,
                    f"missing {sorted(missing)}, extra {sorted(extra)}, duplicated {sorted(duplicated)}"))

    # 2. Fiscal year-ends: AAPL September, MSFT June, NVDA January, JNJ December or early January, the rest December.
    bad = failing(lambda e: int(e["period_of_report"][5:7]) in PERIOD_END_MONTH.get(e["ticker"], {12}))
    results.append(("period-end month", not bad, ", ".join(bad)))

    # 3. Fiscal-year labels: the hand-checked anchors match exactly, and every other entry ends in its
    #    labelled year (a period ending in another year is only legitimate for the anchored cases).
    by_key = {(e["ticker"], e["fiscal_year"]): e for e in entries}
    bad = [f"{t} FY{y}" for (t, y), date in ANCHORS.items()
           if (t, y) not in by_key or by_key[(t, y)]["period_of_report"] != date]
    bad += failing(lambda e: (e["ticker"], e["fiscal_year"]) in ANCHORS
                   or e["fiscal_year"] == int(e["period_of_report"][:4]))
    results.append(("fiscal year labels", not bad, ", ".join(bad)))

    # 4. A 10-K is filed after its period ends. ISO dates (YYYY-MM-DD) compare correctly as strings.
    bad = failing(lambda e: e["filed_date"] > e["period_of_report"])
    results.append(("filed after period", not bad, ", ".join(bad)))

    # 5. Documents come from EDGAR's archive, nowhere else.
    bad = failing(lambda e: e["url"].startswith("https://www.sec.gov/Archives/edgar/data/"))
    results.append(("archive url", not bad, ", ".join(bad)))

    # 6. Every document is in the local cache, so extraction (Task 2) runs offline. The cache is git-ignored,
    # so CI never has it (the extracted text is frozen in the repo): skipped only there. GitHub Actions sets
    # CI=true; anywhere else a missing cache folder (a moved or renamed RAW_DIR) still fails.
    if os.getenv("CI") == "true" and not RAW_DIR.exists():
        results.append((f"raw html cached: SKIPPED in CI, no cache folder ({RAW_DIR})", True, ""))
    else:
        bad = failing(lambda e: (RAW_DIR / f"{e['accession']}.html").exists())
        results.append(("raw html cached", not bad, ", ".join(bad)))

    return results


def main() -> None:
    if not MANIFEST.exists():
        print(f"FAIL manifest not found: {MANIFEST} (run python -m filings.ingest download)")
        raise SystemExit(1)
    entries = json.loads(MANIFEST.read_text())

    results = check(entries)
    for name, ok, detail in results:
        print(f"{'OK  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))
    failures = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failures}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
