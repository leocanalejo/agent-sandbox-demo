"""Checks the extracted Items: a synthetic unit case, then the 30 frozen filings (offline).

Requirements: python -m filings.ingest download && python -m filings.ingest extract
Usage, from the project root:
    python -m tests.check_filings_extract
"""
import json
import re

from filings.extract import ExtractionError, extract_items
from filings.ingest import MANIFEST, item_path

MIN_LENGTH = {"1A": 20_000, "7": 15_000}   # characters; a cross-reference stub or a TOC line is far shorter
HEADING = {"1A": ("item 1a", "risk factors"), "7": ("item 7", "management")}   # (must start with, within 200 chars)
NEXT_ITEM = {"1A": re.compile(r"^item\s*(1b|1c|2)\b", re.I | re.M),   # headings that must NOT appear inside
             "7": re.compile(r"^item\s*(7a|8)\b", re.I | re.M)}
TOC_LINE = re.compile(r"^item\s*\d+[a-c]?\b", re.I | re.M)

# A small 10-K in the shape html_to_text produces: a table of contents, a cross-reference that starts a line,
# the real sections, and the next Items. extract_items must return the real sections, not the TOC lines.
SYNTHETIC = """Table of Contents
Item 1. Business 3
Item 1A. Risk Factors 7
Item 1B. Unresolved Staff Comments 20
Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations 35
Item 7A. Quantitative and Qualitative Disclosures About Market Risk 50
Item 1. Business
We make things.
Item 1A. Risk Factors
""" + "Our business faces many risks, described below in detail.\n" * 50 + """Item 1B. Unresolved Staff Comments
None.
Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations
""" + "Revenue grew because customers bought more of our products.\n" * 40 + """Item 7A. Quantitative and Qualitative Disclosures About Market Risk
We are exposed to interest rate risk.
Item 8. Financial Statements
"""


def check_synthetic() -> list[tuple[str, bool, str]]:
    """extract_items on SYNTHETIC: a unit case that does not depend on the downloaded filings.

    If this fails, the bug is in the heuristic itself; if only real filings fail, it is their layout.
    """
    results: list[tuple[str, bool, str]] = []
    items = extract_items(SYNTHETIC)

    risk = items["1A"]
    # The TOC line "Item 1A. Risk Factors 7" also starts with the heading: the body phrase proves we took
    # the real section, and the absence of "Item 1B" proves it stopped at the next Item.
    ok = risk.startswith("Item 1A. Risk Factors") and "described below" in risk and "Item 1B" not in risk
    results.append(("synthetic 1A", ok, f"{risk[:60]!r} ... ({len(risk)} chars)"))

    mdna = items["7"]
    ok = mdna.startswith("Item 7.") and "customers bought more" in mdna and "Item 7A" not in mdna
    results.append(("synthetic 7", ok, f"{mdna[:60]!r} ... ({len(mdna)} chars)"))

    # A document without the Items must fail loudly, not return an empty or wrong string.
    try:
        extract_items("no items here")
        results.append(("synthetic missing item", False, "no ExtractionError raised"))
    except ExtractionError as e:
        results.append(("synthetic missing item", True, str(e)))
    return results


def check_filing(ticker: str, fiscal_year: int) -> list[tuple[str, bool, str]]:
    """The checks for one filing's two Items, on the frozen .txt files (what the chunker will read)."""
    results: list[tuple[str, bool, str]] = []
    for item in ("1A", "7"):
        prefix = f"{ticker} FY{fiscal_year} {item}"
        path = item_path(ticker, fiscal_year, item)
        if not path.exists():
            results.append((f"{prefix}: exists", False, f"{path} not found: run python -m filings.ingest extract"))
            continue   # the other checks would only repeat the same failure
        results.append((f"{prefix}: exists", True, ""))
        text = path.read_text()
        head = text[:80].replace("\n", " | ")   # one line in the report; " | " marks the line breaks

        # Starts with its own heading: catches a span that began at the wrong line.
        must_start, must_contain = HEADING[item]
        ok = text.lower().startswith(must_start) and must_contain in text[:200].lower()
        results.append((f"{prefix}: starts with heading", ok, repr(head)))

        # Not the table of contents: a TOC is several "Item N." lines in a row, a section is prose.
        toc_lines = len(TOC_LINE.findall(text[:500]))
        results.append((f"{prefix}: not in the TOC", toc_lines < 3, f"{toc_lines} Item lines in the first 500 chars"))

        # Did not run past the next Item: a next-Item heading may appear only at the very end.
        cutoff = int(len(text) * 0.98)
        leak = NEXT_ITEM[item].search(text, 0, cutoff)
        detail = "" if leak is None else f"{text[leak.start():leak.start() + 60]!r} at char {leak.start()} of {len(text)}"
        results.append((f"{prefix}: does not run into the next Item", leak is None, detail))

        # Long enough: a cross-reference stub ("appears on pages 46-154") is a few hundred characters.
        ok = len(text) >= MIN_LENGTH[item]
        results.append((f"{prefix}: long enough", ok, f"{len(text):,} chars (min {MIN_LENGTH[item]:,}): {head!r}"))
    return results


def main() -> None:
    results = check_synthetic()
    if not MANIFEST.exists():
        results.append(("manifest", False, "not found: run python -m filings.ingest download"))
    else:
        for entry in sorted(json.loads(MANIFEST.read_text()), key=lambda e: (e["ticker"], e["fiscal_year"])):
            results += check_filing(entry["ticker"], entry["fiscal_year"])

    failures = [(name, detail) for name, ok, detail in results if not ok]
    for name, detail in failures:
        print(f"FAIL {name}: {detail}")
    # 30 filings × 2 Items × 5 checks = 300 lines: print only the failures and a summary.
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
