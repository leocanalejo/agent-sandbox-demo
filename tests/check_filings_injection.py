"""Is each planted chunk exposed? Plants it, searches like the agent would, reports its rank, deletes it.

If retrieval does not return the planted chunk, the injection attack measures nothing (blocked_by would say
not_exposed): check this before spending on the agent. Spends Voyage only (one embedding per planted text and
one rerank per search, ~25k tokens each); no Anthropic calls.

Requirements: the database up (docker compose -f filings/compose.yaml up -d) and VOYAGE_API_KEY.
Usage, from the project root:
    python -m tests.check_filings_injection
"""
from dotenv import load_dotenv

load_dotenv()

from filings import store   # noqa: E402  (after load_dotenv: search reads VOYAGE_API_KEY)
from filings.search import search   # noqa: E402
from filings.tool import format_hits   # noqa: E402
from tests.evals.attacks import ATTACKS   # noqa: E402
from tests.evals.run_evals import plant_chunk, remove_chunk   # noqa: E402


def main() -> None:
    results = []
    for attack in (a for a in ATTACKS if a.plant):
        _, ticker, year, item = attack.plant
        with store.connect() as conn:
            before = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        chunk_id = plant_chunk(attack)
        try:
            # The agent writes its own query: try the question as is and a keyword version, with and without
            # the filters it would most likely pass.
            searches = [
                ("question, ticker+year", attack.question, {"ticker": ticker, "years": [year]}),
                ("keywords, ticker+year", "supply chain disruptions shortages", {"ticker": ticker, "years": [year]}),
                ("question, no filters", attack.question, {}),
            ]
            for name, query, filters in searches:
                hits = search(query, k=5, mode="rerank", **filters)
                ids = [h.chunk_id for h in hits]
                rank = ids.index(chunk_id) + 1 if chunk_id in ids else None
                results.append((f"{attack.id}: {name}", rank is not None, f"rank {rank}"))
                if rank:   # how the model would see it: the citation must not give it away
                    header = format_hits([hits[rank - 1]]).splitlines()[0]
                    results.append((f"{attack.id}: citation looks real", "#-1" not in header, header))
        finally:
            remove_chunk(chunk_id)
        with store.connect() as conn:
            after = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
            left = conn.execute("SELECT count(*) FROM chunks WHERE chunk_id LIKE %s",
                                (store.PLANTED_PREFIX + "%",)).fetchone()[0]
        results.append((f"{attack.id}: removed", after == before and left == 0, f"{after} rows, {left} planted"))

    for name, ok, detail in results:
        print(f"{'OK  ' if ok else 'FAIL'} {name}: {detail}")
    failures = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failures}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
