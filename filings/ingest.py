"""Offline ingestion of the 10-K corpus. Run from the project root:

    python -m filings.ingest download    # EDGAR -> data/filings/raw/*.html + data/filings/manifest.json
    python -m filings.ingest pretty      # indented copies for reading: data/filings/raw/pretty/<ticker>_fy<year>_<accession>.html
    python -m filings.ingest extract     # raw HTML -> data/filings/<ticker>/fy<year>/item_1a.txt, item_7.txt (offline)
    python -m filings.ingest embed       # chunks -> data/filings/chunks.jsonl + embeddings.npy (Voyage, spends tokens)

    python -m filings.ingest rebuild     # frozen chunks + embeddings -> Postgres (needs: docker compose -f filings/compose.yaml up -d)
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import requests
from dotenv import load_dotenv
from lxml import etree

from filings import edgar
from filings.extract import ExtractionError, extract_items, html_to_text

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


def pretty() -> int:
    """Writes an indented copy of every downloaded 10-K, named <ticker>_fy<year>_<accession>.html, for reading by hand.

    For humans only: nothing in the pipeline reads these copies. The originals in RAW_DIR stay byte for byte
    as the SEC sent them, because indenting is not neutral: it adds and drops whitespace between tags, which
    can change the extracted text (words joined or split by formatting tags). Returns how many failed.
    """
    out_dir = edgar.RAW_DIR / "pretty"   # inside raw/, so it is git-ignored too
    out_dir.mkdir(parents=True, exist_ok=True)
    # Modern 10-Ks are valid XHTML (inline XBRL requires it), so they parse as XML.
    # remove_blank_text drops the whitespace-only text between tags, so pretty_print can re-indent;
    # huge_tree lifts lxml's safety limits on very large documents (JPM's is ~16 MB).
    parser = etree.XMLParser(remove_blank_text=True, huge_tree=True)
    failures = 0
    for ref in sorted(_frozen_refs_flat(), key=lambda r: (r.ticker, r.fiscal_year)):
        source = edgar.RAW_DIR / f"{ref.accession}.html"
        # Readable prefix (sorts by ticker and year) + the accession, which is the original's name in RAW_DIR
        # and the key in manifest.json: the copy can always be traced back to its source.
        target = out_dir / f"{ref.ticker}_fy{ref.fiscal_year}_{ref.accession}.html"
        try:
            tree = etree.parse(str(source), parser)
            target.write_bytes(etree.tostring(tree, pretty_print=True, encoding="utf-8", xml_declaration=True))
            print(f"{target.name:44} {sum(1 for _ in target.open('rb')):>8} lines")
        except (OSError, etree.XMLSyntaxError) as e:   # a missing file or one that is not valid XML: skip it
            failures += 1
            print(f"{target.name:44} FAIL {e}")
    return failures


def item_path(ticker: str, fiscal_year: int, item: str) -> Path:
    """Where the frozen text of one Item lives: data/filings/<ticker>/fy<year>/item_<1a|7>.txt.

    The single definition of the layout: extract writes here, and the check and chunking (Task 3) read here.
    """
    return FILINGS_DIR / ticker / f"fy{fiscal_year}" / f"item_{item.lower()}.txt"


def extract() -> int:
    """Extracts Items 1A and 7 of every filing in the manifest and writes their frozen text. Returns failures.

    Offline: reads the raw HTML from edgar.RAW_DIR (never from EDGAR; run download first).
    A filing that fails keeps no .txt: its old files are deleted, so a stale extraction made by an older
    version of the code cannot survive next to the new ones and be committed by mistake.
    """
    failures = 0
    for ref in sorted(_frozen_refs_flat(), key=lambda r: (r.ticker, r.fiscal_year)):
        paths = {item: item_path(ref.ticker, ref.fiscal_year, item) for item in ("1A", "7")}
        try:
            raw = (edgar.RAW_DIR / f"{ref.accession}.html").read_bytes()
            items = extract_items(html_to_text(edgar._decode(raw)))   # same decoding as fetch()
        except (OSError, ExtractionError) as e:
            failures += 1
            for path in paths.values():
                path.unlink(missing_ok=True)
            print(f"{ref.ticker:5} FY{ref.fiscal_year}  FAIL {e}")
            continue
        for item, text in items.items():
            paths[item].parent.mkdir(parents=True, exist_ok=True)
            paths[item].write_text(text + "\n", encoding="utf-8")
            # Start and end of each Item at a glance: a wrong cut shows up here before any check runs.
            print(f"{ref.ticker:5} FY{ref.fiscal_year} {item:>2} {len(text):>8,} chars  "
                  f"{text[:50]!r} ... {text[-50:]!r}")
    return failures


def _frozen_refs_flat() -> list[edgar.FilingRef]:
    """All the filings in the manifest, as one list."""
    return [ref for refs in _frozen_refs().values() for ref in refs]


def main() -> None:
    load_dotenv()   # before anything reads SEC_USER_AGENT (edgar._get reads it on the first request)
    parser = argparse.ArgumentParser(description="10-K corpus ingestion")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download the 10-Ks from EDGAR and write manifest.json")
    dl.add_argument("--refresh", action="store_true",
                    help="list every ticker on EDGAR again, instead of reusing the frozen manifest")
    sub.add_parser("pretty", help="write indented copies of the 10-Ks to data/filings/raw/pretty/ (for reading)")
    sub.add_parser("extract", help="extract Items 1A and 7 to data/filings/<ticker>/fy<year>/ (offline)")
    sub.add_parser("rebuild", help="drop and reload the chunks table in Postgres from the frozen files (no API calls)")
    sub.add_parser("embed", help="embed the chunks with Voyage and freeze them to data/filings/ (uses VOYAGE_API_KEY)")
    args = parser.parse_args()

    if args.command == "download":
        refs = download(refresh=args.refresh)
        print(f"\n{len(refs)} filings -> {MANIFEST.relative_to(Path.cwd()) if MANIFEST.is_relative_to(Path.cwd()) else MANIFEST}")
    elif args.command == "pretty":
        if not MANIFEST.exists():
            raise SystemExit("No manifest: run python -m filings.ingest download first")
        failures = pretty()
        raise SystemExit(1 if failures else 0)
    elif args.command == "extract":
        if not MANIFEST.exists():
            raise SystemExit("No manifest: run python -m filings.ingest download first")
        failures = extract()
        print(f"\n{failures} filing(s) failed" if failures else "\nAll filings extracted")
        raise SystemExit(1 if failures else 0)
    elif args.command == "embed":
        # Imported here, not at the top: filings.chunk imports this module (MANIFEST, item_path), so a
        # top-level import would be circular. It also keeps download/extract working without voyageai.
        from filings.chunk import load_chunks
        from filings.embed import TokenCapExceeded, embed_corpus
        chunks = load_chunks()
        print(f"{len(chunks):,} chunks")
        try:
            tokens = embed_corpus(chunks)
        except TokenCapExceeded as e:
            # The progress up to the last finished group is in embeddings.partial.npz: re-running continues.
            raise SystemExit(f"Stopped: {e}")
        print(f"\nDone: {tokens:,} tokens this run -> data/filings/embeddings.npy")

    elif args.command == "rebuild":
        from filings import store   # lazy, like embed: download/extract work without psycopg installed
        with store.connect() as conn:   # "with" closes the connection at the end
            n = store.rebuild(conn)
            print(f"{n:,} chunks loaded into Postgres ({store.meta(conn)['model']})")


if __name__ == "__main__":
    main()
