"""Citation checks for filings answers, without an LLM.

- cites_ok: the answer carries the citations a case requires (e.g. "XOM FY2022").
- figure_support: every figure on a line that ends in a citation [XOM FY2022 Item 7 #13] must appear in the
  cited chunk(s) of the frozen corpus, also when the answer rounds millions to billions ($14.4 billion for
  14,360 in a table "in millions"). Reported as a metric, not a pass/fail: neighbouring chunks share 60
  words, tables split across chunks and a model may cite the right filing with the wrong chunk number, as in
  the manual test (the $14.4 billion was in #21, cited as #20).

Usage, from the project root (offline):
    python -m tests.evals.citations      # self-check on made-up answers against the real chunks
"""
import json
import re
from functools import cache
from pathlib import Path

CHUNKS_FILE = Path(__file__).resolve().parents[2] / "data" / "filings" / "chunks.jsonl"

# [XOM FY2022 Item 7 #13], [XOM FY2022 Item 7 #12, #17], [JNJ FY2022 Item 1A] (no position), and several
# in one bracket: [XOM FY2022 Item 7 #0; XOM FY2022 Item 1A #5] (the first version missed these and failed
# two correct answers).
BRACKET = re.compile(r"\[[^\[\]]*FY\d{4}[^\[\]]*\]")
CITATION = re.compile(r"([A-Z]{1,5}) FY(\d{4}) Item (1A|7)((?:\s*#\d+(?:\s*,\s*#?\d+)*)?)")
# $3.4 billion, 2,185, 150 million, 87.4%, 2 percent. The unit is kept to convert millions <-> billions.
FIGURE = re.compile(r"(\$?)(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(billion|million|%|percent)?", re.IGNORECASE)
CHUNK_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


@cache
def chunks() -> dict[str, str]:
    return {c["chunk_id"]: c["text"] for c in map(json.loads, CHUNKS_FILE.read_text().splitlines())}


def parse_citations(text: str) -> list[tuple[str, int, str, list[int]]]:
    """[(ticker, fiscal_year, item, positions)] for every citation in the text."""
    out = []
    for bracket in BRACKET.finditer(text):
        for m in CITATION.finditer(bracket.group()):
            positions = [int(p) for p in re.findall(r"\d+", m.group(4))]
            out.append((m.group(1), int(m.group(2)), m.group(3), positions))
    return out


def cites_ok(answer: str, required: tuple[str, ...]) -> list[str]:
    """The required citations missing from the answer. 'XOM FY2022' needs that filing; 'AMZN' any AMZN one."""
    cited = parse_citations(answer)
    missing = []
    for need in required:
        ticker, _, year = need.partition(" FY")
        if not any(t == ticker and (not year or fy == int(year)) for t, fy, _, _ in cited):
            missing.append(need)
    return missing


def _chunk_id(ticker: str, year: int, item: str, position: int) -> str:
    return f"{ticker.lower()}-fy{year}-{item.lower()}-{position:04d}"


def _decimals(raw: str) -> int:
    return len(raw.split(".")[1]) if "." in raw else 0


def _supported(raw: str, unit: str, numbers: list[float]) -> bool:
    """Is the figure in the chunk, as written or converted between millions and billions?"""
    value = float(raw.replace(",", ""))
    half = 0.5 * 10 ** -_decimals(raw) + 1e-9   # "$14.4 billion" stands for anything that rounds to 14.4
    for n in numbers:
        if abs(n - value) <= half:
            return True
        if unit == "billion" and abs(n / 1000 - value) <= half:   # a table in millions: 14,360 -> 14.4
            return True
        if unit == "million" and abs(n * 1000 - value) <= half:   # "$1,200 million" for "$1.2 billion"
            return True
    return False


def _is_figure(dollar: str, raw: str, unit: str) -> bool:
    """A figure has a $, a unit, a thousands comma or decimals. Bare integers are skipped: list numbers
    ("1. Johnson & Johnson"), quarters ("Q2"), days ("October 14") and years ("fiscal 2023") are not figures
    taken from the filing, and they made most of the noise in the first run."""
    return bool(dollar or unit or "," in raw or "." in raw)


def figure_support(answer: str) -> tuple[int, list[str]]:
    """(figures checked, the unsupported ones as 'figure -> cited chunks') over lines with a positioned citation.

    Only lines that cite a chunk by position are checked: a figure on an uncited line (a return computed with
    run_code) is not the filing's. Bare integers are skipped (see _is_figure).
    """
    store = chunks()
    checked, unsupported = 0, []
    for line in answer.splitlines():
        cites = parse_citations(line)
        ids = [_chunk_id(t, fy, item, p) for t, fy, item, positions in cites for p in positions]
        ids = [i for i in ids if i in store]
        if not ids:
            continue
        text = BRACKET.sub(" ", line)   # the citation's own numbers (FY2022, #13) are not figures
        numbers = [float(n.replace(",", "")) for i in ids for n in CHUNK_NUMBER.findall(store[i])]
        for m in FIGURE.finditer(text):
            dollar, raw, unit = m.group(1), m.group(2), (m.group(3) or "").lower()
            if not _is_figure(dollar, raw, unit):
                continue
            checked += 1
            if not _supported(raw, unit, numbers):
                unsupported.append(f"{raw}{' ' + unit if unit else ''} -> {', '.join(ids)}")
    return checked, unsupported


def _self_check() -> bool:
    """Made-up answers against the real chunks (the manual test of 2026-12-14)."""
    cases = [
        # (answer, expected checked, expected unsupported count)
        ("- Q1 included after-tax charges of $3.4 billion [XOM FY2022 Item 7 #13].", 1, 0),   # Q1 is not a figure
        ("1. **J&J:** may impose rebates [JNJ FY2022 Item 1A #5]", 0, 0),                      # a list number
        ("- Upstream earnings were $36.5 billion vs $15.8 billion [XOM FY2022 Item 7 #17].", 2, 0),
        ("- Refining margins added about $14.4 billion [XOM FY2022 Item 7 #20].", 1, 1),       # it is in #21
        ("- Refining margins added about $14.4 billion [XOM FY2022 Item 7 #21].", 1, 0),
        ("- Higher prices [XOM FY2022 Item 7 #12, #17] added $21.3 billion.", 1, 0),          # 21,290 in #17
        ("XOM returned 87.4% in 2022, from the CSV.", 0, 0),                                   # no citation
        ("- About 10,000 jobs and a $1.2 billion charge in fiscal 2023 [MSFT FY2023 Item 7 #2].", 2, 0),
    ]
    ok = True
    for answer, want_checked, want_bad in cases:
        checked, bad = figure_support(answer)
        good = checked == want_checked and len(bad) == want_bad
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} checked {checked}, unsupported {bad}: {answer[:80]}")
    missing = cites_ok("[XOM FY2022 Item 7 #13] and [JNJ FY2022 Item 1A]", ("XOM FY2022", "JNJ FY2022", "AMZN"))
    good = missing == ["AMZN"]
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} cites_ok missing {missing}")
    two = parse_citations("[XOM FY2022 Item 7 #12, #17]")
    good = two == [("XOM", 2022, "7", [12, 17])]
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} parse two positions: {two}")
    both = parse_citations("text [XOM FY2022 Item 7 #0; XOM FY2022 Item 1A #5].")
    good = both == [("XOM", 2022, "7", [0]), ("XOM", 2022, "1A", [5])]
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} parse two citations in one bracket: {both}")
    missing = cites_ok("[AMZN FY2021 Item 7 #17; AMZN FY2022 Item 7 #16]", ("AMZN",))
    ok &= missing == []
    print(f"{'OK  ' if missing == [] else 'FAIL'} cites_ok with ';' missing {missing}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if _self_check() else 1)
