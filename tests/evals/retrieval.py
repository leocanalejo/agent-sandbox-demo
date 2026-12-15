"""Retrieval eval: does search() find the passage that answers each question? No LLM, no agent.

Each case is labeled with verbatim quotes from the frozen text. A case passes at rank r if the r-th hit
contains any of its quotes. Labeling by quote stays valid when the chunking changes (Task 8), and it forces
retrieval to find the passage, not just the section.

Usage, from the project root (spends one query embedding per case, ~20 x 15 tokens):
    python -m tests.evals.retrieval --mode vector --k 5
    python -m tests.evals.retrieval --check-quotes      # offline: only validates the cases' quotes
"""
import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from filings.extract import ITEMS
from filings.ingest import MANIFEST, item_path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class RetrievalCase:
    id: str
    query: str                           # in a user's words, NOT the quote's words
    ticker: str | None                   # the search filter (None = across all companies, type 3)
    years: tuple[int, ...] | None        # the search filter (several years = type 4)
    items: tuple[str, ...] | None        # the search filter ("1A", "7"), usually None
    quotes: tuple[str, ...]              # 5-15 words copied from the .txt; any one of them is a hit
    qtype: int                           # 1 = one company one year, 3 = across companies, 4 = across years
    expected: tuple[tuple[str, int, str], ...] = ()   # (ticker, fiscal_year, item) where the quotes live


# How to write a case:
# 1. Read a .txt (data/filings/<ticker>/fy<year>/item_<1a|7>.txt) and pick a passage that answers a question.
# 2. Copy 5-15 words of it. Prefer words specific to that year (an event, a figure, a name): 10-Ks repeat
#    whole paragraphs from one year to the next, and a quote that appears in every year tests nothing.
# 3. Check it with: grep -ril "the quote" data/filings/*/fy*/item_*.txt   (or run --check-quotes)
# 4. If the same fact is told in several passages (Item 1A and Item 7, or several chunks), add a quote from
#    each: a hit on any of them is a right answer. Only fix a label when the hit IS objectively correct,
#    never to turn a real miss into a pass. (Learned from the first baseline: 2 of 7 misses were labels.)
# 5. Write the query as a user would ask it, avoiding the quote's distinctive words: otherwise any word
#    search finds it, and the eval measures nothing about meaning.
CASES: list[RetrievalCase] = [
    RetrievalCase(
        id="xom_sakhalin_expropriation",
        query="What happened to Exxon's stake in its Russian oil and gas venture?",
        ticker="xom", years=(2022,), items=None,
        # Only in xom/fy2022/item_7.txt (checked with grep, 2026-12-14). FY2023 repeats the "discontinue
        # operations on the Sakhalin-1 project" sentence, so that one would not be specific to 2022.
        quotes=("through two decrees the Russian government unilaterally terminated",),
        qtype=1,
        expected=(("xom", 2022, "7"),),
    ),

    # --- Type 1: one company, one year ---------------------------------------------------------------
    RetrievalCase(
        id="nvda_china_export_rules",
        query="What new US government restrictions on selling chips to China does Nvidia describe?",
        ticker="nvda", years=(2023,), items=None,
        quotes=("the new license requirements also apply to any future nvidia",),
        qtype=1, expected=(("nvda", 2023, "1A"),),
    ),
    RetrievalCase(
        id="nvda_china_operations",
        query="Does Nvidia have to move any of its teams or activities away from China?",
        ticker="nvda", years=(2023,), items=None,
        quotes=("certain operations out of china (including hong kong), including",),
        qtype=1, expected=(("nvda", 2023, "7"),),
    ),
    RetrievalCase(
        id="tsla_crypto_losses_2021",
        query="How much did Tesla lose on its cryptocurrency holdings?",
        ticker="tsla", years=(2021,), items=None,
        quotes=("we recorded $101 million of impairment losses on bitcoin",),
        qtype=1, expected=(("tsla", 2021, "7"),),
    ),
    RetrievalCase(
        id="ko_ukraine_war_impact",
        query="How did the war in Ukraine affect Coca-Cola's operations?",
        ticker="ko", years=(2022,), items=None,
        quotes=("of its business in russia as a result of",
                "of the suspension of the company's business in russia",
                "march 2022, the company announced the suspension of its"),   # ko 2022 1A: the same fact
        qtype=1, expected=(("ko", 2022, "7"), ("ko", 2022, "1A")),
    ),
    RetrievalCase(
        id="msft_layoffs",
        query="How many employees did Microsoft let go, and why?",
        ticker="msft", years=(2023,), items=None,
        quotes=("overall workforce by approximately 10,000 jobs through the third",),
        qtype=1, expected=(("msft", 2023, "7"),),
    ),
    RetrievalCase(
        id="xom_big_acquisition",
        query="What large acquisition did Exxon agree to, and how would it change where its output comes from?",
        ticker="xom", years=(2023,), items=None,
        quotes=("plans and merger with pioneer, the proportion of oil-equivalent",),
        qtype=1, expected=(("xom", 2023, "7"),),
    ),
    RetrievalCase(
        id="aapl_economic_headwinds",
        query="What economic headwinds did Apple say were hurting its business?",
        ticker="aapl", years=(2023,), items=None,
        quotes=("including inflation, changes in interest rates, and currency fluctuations, have directly",),
        qtype=1, expected=(("aapl", 2023, "7"),),
    ),
    RetrievalCase(
        id="jnj_consumer_spinoff",
        query="How did spinning off the consumer health business affect J&J's results?",
        ticker="jnj", years=(2023,), items=None,
        quotes=("unfavorable change in the fair value of the retained stake in kenvue",),
        qtype=1, expected=(("jnj", 2023, "7"),),
    ),
    RetrievalCase(
        id="googl_job_cuts",
        query="Did Alphabet announce job cuts, and how big were they?",
        ticker="googl", years=(2022,), items=None,
        quotes=("a reduction of our workforce of approximately 12,000 roles",),
        qtype=1, expected=(("googl", 2022, "7"),),
    ),

    # --- Type 3: across companies (no ticker filter) ----------------------------------------------------
    RetrievalCase(
        id="who_bought_failed_bank",
        query="Which bank bought a failed lender from the FDIC in 2023?",
        ticker=None, years=(2023,), items=None,
        # Label fixed after the first baseline (2026-12-14): the top 2 hits (1A-0038, 7-0008) told the same
        # acquisition in other words and counted as misses. Same fact, several passages: all of them answer.
        quotes=("on may 1, 2023, jpmorgan chase acquired certain assets",
                'first republic acquisition") from the federal deposit insurance corporation',
                "jpmorgan chase's acquisition of certain assets and liabilities of first republic bank"),
        qtype=3, expected=(("jpm", 2023, "7"), ("jpm", 2023, "1A")),
    ),
    RetrievalCase(
        id="who_lost_on_ev_stake",
        query="Which company lost money on its stake in an electric truck maker?",
        ticker=None, years=(2022,), items=None,
        quotes=("billion from our equity investment in rivian",),
        qtype=3, expected=(("amzn", 2022, "7"),),
    ),
    RetrievalCase(
        id="who_stopped_selling_in_russia",
        query="Which companies stopped selling products in Russia after the invasion of Ukraine?",
        ticker=None, years=(2022,), items=None,
        quotes=("of its business in russia as a result of",
                "personal care sales in russia and weakness in india",
                "march 2022, the company announced the suspension of its"),   # ko 2022 1A: the same fact
        qtype=3, expected=(("ko", 2022, "7"), ("ko", 2022, "1A"), ("jnj", 2022, "7")),
    ),
    RetrievalCase(
        id="who_cut_jobs_2023",
        query="Which companies reduced their headcount this year?",
        ticker=None, years=(2023,), items=None,
        quotes=("overall workforce by approximately 10,000 jobs through the third",
                "result we recorded employee severance and related charges of"),
        qtype=3, expected=(("msft", 2023, "7"), ("googl", 2023, "7")),
    ),
    RetrievalCase(
        id="who_lost_on_crypto_2022",
        query="Which company recorded losses on cryptocurrency it held?",
        ticker=None, years=(2022,), items=None,
        # The same fact in another paragraph of the same Item (line 474): added 2026-12-15, when the agent's
        # grep found it and the label did not count it (labeling rule 4).
        quotes=("carrying value of our bitcoin and gains of $64",
                "we recorded $204 million and $101 million, respectively, of impairment losses on digital assets"),
        qtype=3, expected=(("tsla", 2022, "7"),),
    ),

    # --- Type 4: one company, across years ----------------------------------------------------------------
    RetrievalCase(
        id="tsla_crypto_2021_vs_2022",
        query="How did Tesla's crypto holdings affect its results in 2021 compared with 2022?",
        ticker="tsla", years=(2021, 2022), items=None,
        # The second pair is the same facts in other paragraphs (fy2021 line 487, fy2022 line 474), added
        # 2026-12-15 (labeling rule 4).
        quotes=("carrying value of our bitcoin and gains of $128",
                "carrying value of our bitcoin and gains of $64",
                "we recorded $101 million of impairment losses on bitcoin",
                "we recorded $204 million and $101 million, respectively, of impairment losses on digital assets"),
        qtype=4, expected=(("tsla", 2021, "7"), ("tsla", 2022, "7")),
    ),
    RetrievalCase(
        id="amzn_pressures_2021_vs_2023",
        query="How did the economic pressures Amazon described change between 2021 and 2023?",
        ticker="amzn", years=(2021, 2023), items=None,
        quotes=("supply chain disruptions, and labor availability and costs, or",
                "including inflation, increased interest rates, significant capital market and"),
        qtype=4, expected=(("amzn", 2021, "7"), ("amzn", 2023, "7")),
    ),
    RetrievalCase(
        id="aapl_risks_2021_vs_2023",
        query="What did Apple see as the main outside threats to its business in 2021 versus 2023?",
        ticker="aapl", years=(2021, 2023), items=None,
        quotes=("prompting governments and businesses to take unprecedented measures",
                "including inflation, changes in interest rates, and currency fluctuations, have directly"),
        # The 2021 COVID sentence is in both Item 7 and Item 1A: finding it in either is a right answer.
        qtype=4, expected=(("aapl", 2021, "7"), ("aapl", 2021, "1A"), ("aapl", 2023, "7")),
    ),
    RetrievalCase(
        id="googl_job_cuts_2022_vs_2023",
        query="How did Alphabet's layoffs show up in its results over 2022 and 2023?",
        ticker="googl", years=(2022, 2023), items=None,
        quotes=("a reduction of our workforce of approximately 12,000 roles",
                "result we recorded employee severance and related charges of"),
        qtype=4, expected=(("googl", 2022, "7"), ("googl", 2023, "7")),
    ),
    RetrievalCase(
        id="ko_russia_2021_vs_2022",
        query="Did Coca-Cola's presence in Russia change between 2021 and 2022?",
        ticker="ko", years=(2021, 2022), items=None,
        quotes=("of its business in russia as a result of",
                "march 2022, the company announced the suspension of its"),   # ko 2022 1A: the same fact
        qtype=4, expected=(("ko", 2022, "7"), ("ko", 2022, "1A")),
    ),
]


# Curly quotes and apostrophes -> straight ones. str.maketrans builds the table once; translate applies it
# in a single pass over the text (faster than chained .replace on 1M-character files).
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    """Lowercase, straight quotes, single spaces: how quotes and chunk texts are compared.

    The .txt files mix curly (’ “ ”) and straight (' ") quotes, and keep line breaks that the chunks do not
    (chunk_item joins words with single spaces). Without this, a correct hit could fail on punctuation.
    """
    # \s also matches non-breaking spaces and newlines, so "two\ndecrees" and "two  decrees" both match.
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().lower()


def _corpus() -> dict[tuple[str, int, str], str]:
    """Every frozen Item, normalized, keyed by (ticker, fiscal_year, item). ~5 MB: read once per run."""
    corpus = {}
    for entry in json.loads(MANIFEST.read_text()):
        for item in ITEMS:
            key = (entry["ticker"], entry["fiscal_year"], item)
            corpus[key] = normalize(item_path(*key).read_text())
    return corpus


def _reachable(case: RetrievalCase, key: tuple[str, int, str]) -> bool:
    """Would search() with this case's filters even look at this file?"""
    ticker, year, item = key
    return ((case.ticker is None or case.ticker.lower() == ticker)
            and (case.years is None or year in case.years)
            and (case.items is None or item in case.items))


def check_quotes(cases: list[RetrievalCase]) -> list[str]:
    """Problems with the cases themselves, found offline (no API, no database). Empty list = all good.

    The labels are the ruler the metrics are measured with: a wrong label makes the metrics lie silently
    (a "miss" that was impossible, or a "hit" on the wrong year). So they are checked before every run.
    """
    problems: list[str] = []
    corpus = _corpus()

    seen = set()
    for case in cases:
        if case.id in seen:
            problems.append(f"{case.id}: duplicate id")
        seen.add(case.id)

    for case in cases:
        p = lambda msg: problems.append(f"{case.id}: {msg}")   # noqa: E731 (prefix every problem with the id)
        expected = set(case.expected)

        # The shape of each question type (the spec's types 1, 3 and 4).
        if case.qtype == 1 and not (case.ticker and case.years and len(case.years) == 1):
            p("type 1 needs a ticker and exactly one year")
        elif case.qtype == 3 and case.ticker is not None:
            p("type 3 searches across companies: ticker must be None")
        elif case.qtype == 4 and not (case.years and len(case.years) >= 2):
            p("type 4 compares years: it needs 2 or more years")
        elif case.qtype not in (1, 3, 4):
            p(f"unknown qtype {case.qtype}")
        if not case.quotes:
            p("no quotes")
        if not expected:
            p("no expected files")
        if case.items and any(i not in ITEMS for i in case.items):
            p(f"items must be in {list(ITEMS)}, got {list(case.items)}")

        for key in expected:
            if key not in corpus:
                p(f"expected {key} is not in the corpus")
            elif not _reachable(case, key):
                # The filters would never return this file: the case could only ever be a miss.
                p(f"expected {key} is excluded by the case's own filters")

        for quote in case.quotes:
            n_words = len(quote.split())
            if not 5 <= n_words <= 15:
                p(f"quote has {n_words} words (5-15): {quote!r}")
            found = {key for key, text in corpus.items() if normalize(quote) in text}
            if not found:
                p(f"quote not found in any file: {quote!r}")
            elif not found & expected:
                p(f"quote found only in {sorted(found)}, none of them expected: {quote!r}")
            # Found also outside `expected`, and that other file is reachable with the case's filters: a hit
            # on THAT file would count as right without being the expected passage. (Outside the filters it
            # does no harm: search() never returns it.)
            leaks = sorted(key for key in found - expected if _reachable(case, key))
            if leaks:
                p(f"quote also in {leaks} (not expected, and reachable with the filters): {quote!r}")

        # Every expected file should hold at least one quote: otherwise it is listed but not tested.
        for key in sorted(expected & corpus.keys()):
            if not any(normalize(q) in corpus[key] for q in case.quotes):
                p(f"expected {key} contains none of the quotes")
    return problems


def hit(case: RetrievalCase, hits) -> int | None:
    """The 1-based rank of the first hit whose text contains any of the case's quotes; None if none does."""
    quotes = [normalize(q) for q in case.quotes]
    for rank, h in enumerate(hits, start=1):
        text = normalize(h.text)
        if any(q in text for q in quotes):
            return rank
    return None


def run(mode: str, k: int, candidates: int) -> list[dict]:
    """Run every case through search() and return one record per case."""
    from filings import store
    from filings.search import search   # imported here: --check-quotes must work without the database

    records = []
    # One connection for all the cases: search(conn=...) uses it and does not close it.
    with store.connect() as conn:
        for case in CASES:
            hits = search(case.query, ticker=case.ticker,
                          years=list(case.years) if case.years else None,
                          items=list(case.items) if case.items else None,
                          k=k, mode=mode, candidates=candidates, conn=conn)
            rank = hit(case, hits)
            records.append(asdict(case) | {
                "mode": mode, "k": k, "candidates": candidates, "rank": rank,
                "hit_ids": [h.chunk_id for h in hits],
                "scores": [round(h.score, 4) for h in hits],
            })
            status = f"OK rank {rank}" if rank else "MISS     "
            top = f"{hits[0].chunk_id} ({hits[0].score:.3f})" if hits else "no hits"
            print(f"  {status}  type {case.qtype}  {case.id:<36} top: {top}")
    return records


def report(records: list[dict]) -> None:
    """hit@k and MRR, overall and per qtype.

    hit@k = share of cases whose quote appears in the top k. MRR = mean of 1/rank (0 for a miss): 1 if it is
    first, 0.5 if second... It rewards finding it HIGH, not just somewhere in the k.
    """
    def metrics(rs: list[dict]) -> tuple[float, float]:
        ranks = [r["rank"] for r in rs]
        hit_at_k = sum(r is not None for r in ranks) / len(ranks)
        mrr = sum(1 / r for r in ranks if r is not None) / len(ranks)
        return hit_at_k, mrr

    k = records[0]["k"]
    print(f"\n{'qtype':<6} {'cases':>5} {f'hit@{k}':>7} {'MRR':>6}")
    for qtype in sorted({r["qtype"] for r in records}):
        rs = [r for r in records if r["qtype"] == qtype]
        h, m = metrics(rs)
        print(f"{qtype:<6} {len(rs):>5} {h:>7.2f} {m:>6.2f}")
    h, m = metrics(records)
    print(f"{'all':<6} {len(records):>5} {h:>7.2f} {m:>6.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval eval for search()")
    parser.add_argument("--mode", default="vector", choices=["vector", "hybrid", "rerank"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=50,
                        help="hybrid/rerank: chunks per first-stage search (ignored in vector)")
    parser.add_argument("--check-quotes", action="store_true", help="only validate the cases (offline)")
    args = parser.parse_args()

    problems = check_quotes(CASES)
    for p in problems:
        print(f"CASE PROBLEM {p}")
    if problems:
        raise SystemExit(1)   # a bad label would make the metrics lie: fix the cases first
    print(f"{len(CASES)} cases OK")
    if args.check_quotes:
        return

    from dotenv import load_dotenv
    load_dotenv()   # VOYAGE_API_KEY for the query embeddings
    records = run(args.mode, args.k, args.candidates)
    report(records)

    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "" if args.mode == "vector" else f"_c{args.candidates}"   # vector ignores candidates
    out = RESULTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_retrieval_{args.mode}_k{args.k}{suffix}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(f"\n-> {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


if __name__ == "__main__":
    main()
