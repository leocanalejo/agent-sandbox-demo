"""Offline ingestion of the 10-K corpus. Run from the project root:

    python -m filings.ingest download    # EDGAR -> data/filings/raw/*.html + data/filings/manifest.json

Later tasks add: extract (Task 2), embed (Task 4), rebuild (Task 5).
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import requests
from dotenv import load_dotenv

from filings import edgar

FILINGS_DIR = Path(__file__).resolve().parent.parent / "data" / "filings"
MANIFEST = FILINGS_DIR / "manifest.json"
YEARS = range(2021, 2024)   # fiscal years of the corpus (FY2021-FY2023)


def _frozen_refs() -> dict[str, list[edgar.FilingRef]]:
    """The filings already in manifest.json, by ticker (empty if there is no manifest yet)."""
    if not MANIFEST.exists():
        return {}
    by_ticker: dict[str, list[edgar.FilingRef]] = {}
    for entry in json.loads(MANIFEST.read_text()):
        by_ticker.setdefault(entry["ticker"], []).append(edgar.FilingRef(**entry))
    return by_ticker


def download(refresh: bool = False) -> list[edgar.FilingRef]:
    """Lists the 10-Ks of every ticker, downloads each primary document and writes the manifest.

    The manifest is the frozen list: a ticker that already has all its years there is NOT listed again
    (listing is the expensive part: JPM files ~26,000 documents a year, so reaching back to its FY2021 10-K
    walks ~37 pages of EDGAR history, ~15 MB, on every run). It also keeps the corpus from changing by
    itself between runs. refresh=True asks EDGAR again for every ticker.

    If any ticker fails, the manifest is NOT written: a partial manifest would freeze an incomplete corpus.
    """
    frozen = {} if refresh else _frozen_refs()
    refs: list[edgar.FilingRef] = []
    errors: list[str] = []
    for ticker in sorted(edgar.TICKERS):
        # Keep going after a failure: one run shows every problem (a wrong CIK, a missing year...),
        # instead of fixing them one at a time. The documents already fetched stay in the cache.
        try:
            known = frozen.get(ticker, [])
            if sorted(r.fiscal_year for r in known) == list(YEARS):
                ticker_refs = known                   # complete in the manifest: no request to EDGAR
            else:
                ticker_refs = edgar.list_10k(ticker, YEARS)
            for ref in ticker_refs:
                html = edgar.fetch(ref)   # cached: a re-run makes no request for documents already downloaded
                print(f"{ref.ticker:5} FY{ref.fiscal_year}  period {ref.period_of_report}  "
                      f"filed {ref.filed_date}  {len(html) / 1e6:5.1f} MB")
        except (edgar.EdgarError, requests.RequestException) as e:
            errors.append(f"{ticker}: {e}")
            print(f"{ticker:5} ERROR  {e}")
            continue
        refs.extend(ticker_refs)

    if errors:
        raise SystemExit(f"\n{len(errors)} ticker(s) failed, manifest not written:\n" + "\n".join(errors))

    refs.sort(key=lambda r: (r.ticker, r.fiscal_year))
    FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    # indent=2 + sorted entries + final newline: a frozen, committed file should give clean, stable git diffs.
    MANIFEST.write_text(json.dumps([asdict(r) for r in refs], indent=2) + "\n")
    return refs


def main() -> None:
    load_dotenv()   # before anything reads SEC_USER_AGENT (edgar._get reads it on the first request)
    parser = argparse.ArgumentParser(description="10-K corpus ingestion")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download the 10-Ks from EDGAR and write manifest.json")
    dl.add_argument("--refresh", action="store_true",
                    help="list every ticker on EDGAR again, instead of reusing the frozen manifest")
    args = parser.parse_args()

    if args.command == "download":
        refs = download(refresh=args.refresh)
        print(f"\n{len(refs)} filings -> {MANIFEST.relative_to(Path.cwd()) if MANIFEST.is_relative_to(Path.cwd()) else MANIFEST}")


if __name__ == "__main__":
    main()
