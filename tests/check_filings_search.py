"""Checks search(): RRF on made-up lists, word search on the real table, hybrid and rerank with fake clients.

No API calls: the fake client returns the stored vector of a probe chunk instead of embedding the query,
and reranks by reversing the candidates.
Requirements:
    docker compose -f filings/compose.yaml up -d
    python -m filings.ingest rebuild
Usage, from the project root:
    python -m tests.check_filings_search
"""
from types import SimpleNamespace

from filings import search as search_module
from filings import store
from filings.embed import TokenCapExceeded
from filings.search import RERANK_MODEL, RRF_K, _filters, _text_search, _vector_search, rrf, search

PROBE = "xom-fy2022-7-0013"   # the Sakhalin chunk: vector search puts it 1st for its eval question


class ProbeClient:
    """Stands in for voyageai.Client: every query 'embeds' to PROBE's stored vector."""

    def __init__(self, conn):
        self.vector = conn.execute("SELECT embedding FROM chunks WHERE chunk_id = %s",
                                   (PROBE,)).fetchone()[0].to_list()
        self.calls = 0

    def embed(self, texts, **kwargs):
        self.calls += 1
        return SimpleNamespace(embeddings=[self.vector for _ in texts], total_tokens=0)

    def rerank(self, query, documents, model, top_k=None, truncation=True):
        """Stands in for the reranker: the documents in REVERSE order, so a wrong index join shows up."""
        self.rerank_calls = getattr(self, "rerank_calls", []) + [{"n": len(documents), "top_k": top_k,
                                                                   "truncation": truncation, "model": model}]
        order = list(reversed(range(len(documents))))[:top_k]
        results = [SimpleNamespace(index=i, document=documents[i], relevance_score=1 - r / 100)
                   for r, i in enumerate(order)]
        return SimpleNamespace(results=results, total_tokens=0)


class BadIndexClient(ProbeClient):
    """A reranker that answers with a position outside the list it was sent."""

    def rerank(self, query, documents, model, top_k=None, truncation=True):
        return SimpleNamespace(results=[SimpleNamespace(index=len(documents), document="", relevance_score=1.0)],
                               total_tokens=0)


def check_rrf() -> list[tuple[str, bool, str]]:
    """The fusion alone, on lists small enough to compute by hand."""
    results = []
    fused = rrf([["a", "b", "c"], ["c", "d"]])
    ids = [i for i, _ in fused]
    # c: 1/63 + 1/61 = 0.0323; a: 1/61 = 0.0164; b: 1/62; d: 1/62. b and d tie: broken by id.
    results.append(("rrf: in both lists wins", ids == ["c", "a", "b", "d"], f"{ids}"))
    expected_c = 1 / (RRF_K + 3) + 1 / (RRF_K + 1)
    results.append(("rrf: score is the sum of 1/(k+rank)", abs(fused[0][1] - expected_c) < 1e-12,
                    f"{fused[0][1]:.6f} vs {expected_c:.6f}"))

    # The property worth knowing: 20th in both beats 1st in only one.
    v = ["only_v"] + [f"x{i}" for i in range(18)] + ["both"]
    t = [f"y{i}" for i in range(19)] + ["both"]
    top = rrf([v, t])[0][0]
    results.append(("rrf: 20th in both beats 1st in one", top == "both", f"top = {top}"))

    results.append(("rrf: empty lists", rrf([[], []]) == [], f"{rrf([[], []])}"))
    one = [i for i, _ in rrf([["a", "b"], []])]
    results.append(("rrf: one empty list keeps the other's order", one == ["a", "b"], f"{one}"))
    return results


def check_text(conn) -> list[tuple[str, bool, str]]:
    """Word search: OR instead of AND, filters applied, stop words only = nothing."""
    results = []
    question = "What happened to Exxon's stake in its Russian oil and gas venture?"
    where, params = _filters("xom", [2022], None)
    hits = _text_search(conn, question, where, params, 50)
    # With AND this question matched 0 chunks; with OR it must fill the 50.
    results.append(("text: OR finds candidates", len(hits) == 50, f"{len(hits)} hits"))
    off = [h.chunk_id for h in hits if h.ticker != "xom" or h.fiscal_year != 2022]
    results.append(("text: filters applied", not off, f"{len(off)} outside xom 2022"))
    ordered = all(a.score >= b.score for a, b in zip(hits, hits[1:]))
    results.append(("text: best first", ordered, f"scores {[round(h.score, 2) for h in hits[:5]]}"))

    # Rare word, no filters: the exact-name case vectors handle badly.
    sakhalin = _text_search(conn, "Sakhalin", "", [], 5)
    results.append(("text: rare name, no filters", bool(sakhalin) and all(h.ticker == "xom" for h in sakhalin),
                    f"{[h.chunk_id for h in sakhalin]}"))

    stop = _text_search(conn, "the of and", "", [], 5)
    results.append(("text: only stop words = no hits", stop == [], f"{len(stop)} hits"))

    again = [h.chunk_id for h in _text_search(conn, question, where, params, 50)]
    results.append(("text: deterministic (ties broken by id)", again == [h.chunk_id for h in hits], ""))
    return results


def check_hybrid(conn) -> list[tuple[str, bool, str]]:
    """The whole hybrid path through search(), with the fake client."""
    results = []
    client = ProbeClient(conn)
    question = "What happened to Exxon's stake in its Russian oil and gas venture?"
    hits = search(question, ticker="xom", years=[2022], k=5, mode="hybrid", conn=conn, client=client)
    results.append(("hybrid: returns k", len(hits) == 5, f"{len(hits)} hits"))
    results.append(("hybrid: one query embedding", client.calls == 1, f"{client.calls} calls"))
    ids = [h.chunk_id for h in hits]
    # PROBE is 1st in the vector list (distance 0 to itself); it should survive the fusion near the top.
    results.append(("hybrid: vector 1st stays in the top k", PROBE in ids, f"{ids}"))
    off = [h.chunk_id for h in hits if h.ticker != "xom" or h.fiscal_year != 2022]
    results.append(("hybrid: filters applied", not off, f"{off}"))
    max_score = 2 / (RRF_K + 1)
    results.append(("hybrid: scores are RRF scores", all(0 < h.score <= max_score for h in hits),
                    f"{[round(h.score, 4) for h in hits]}"))

    try:
        search(question, k=10, candidates=5, mode="hybrid", conn=conn, client=client)
        results.append(("hybrid: candidates < k rejected", False, "no error"))
    except ValueError as e:
        results.append(("hybrid: candidates < k rejected", True, str(e)))
    return results


def check_rerank(conn) -> list[tuple[str, bool, str]]:
    """The rerank path with fake clients: the index join, the call arguments, the cap and bad indexes."""
    results = []
    question = "What happened to Exxon's stake in its Russian oil and gas venture?"
    where, params = _filters("xom", [2022], None)
    client = ProbeClient(conn)
    pool = _vector_search(conn, question, where, params, 20, client=client)
    hits = search(question, ticker="xom", years=[2022], k=5, mode="rerank", candidates=20,
                  conn=conn, client=client)

    # The fake reverses the list: the result must be the LAST 5 vector candidates, last first, each with its
    # own text (a join by chunk_id with the wrong index would mix texts and ids).
    expected = [h.chunk_id for h in reversed(pool)][:5]
    results.append(("rerank: index joined to the right chunk", [h.chunk_id for h in hits] == expected,
                    f"{[h.chunk_id for h in hits]} vs {expected}"))
    by_id = {h.chunk_id: h.text for h in pool}
    results.append(("rerank: texts travel with their ids", all(by_id[h.chunk_id] == h.text for h in hits), ""))
    results.append(("rerank: scores are the reranker's", [h.score for h in hits] == [1, 0.99, 0.98, 0.97, 0.96],
                    f"{[h.score for h in hits]}"))
    call = client.rerank_calls[-1]
    results.append(("rerank: sends all candidates, asks for k, no truncation, the model",
                    call == {"n": 20, "top_k": 5, "truncation": False, "model": RERANK_MODEL}, f"{call}"))

    # The cap: lowered so 20 candidates exceed it. Nothing may be sent to the reranker.
    calls_before = len(client.rerank_calls)
    saved = search_module.MAX_RERANK_TOKENS_PER_SEARCH
    search_module.MAX_RERANK_TOKENS_PER_SEARCH = 1_000
    try:
        search(question, ticker="xom", years=[2022], k=5, mode="rerank", candidates=20, conn=conn, client=client)
        results.append(("rerank: token cap stops before sending", False, "no error"))
    except TokenCapExceeded:
        results.append(("rerank: token cap stops before sending", len(client.rerank_calls) == calls_before,
                        f"{len(client.rerank_calls) - calls_before} rerank calls sent"))
    finally:
        search_module.MAX_RERANK_TOKENS_PER_SEARCH = saved

    try:
        search(question, ticker="xom", years=[2022], k=5, mode="rerank", conn=conn, client=BadIndexClient(conn))
        results.append(("rerank: bad index rejected", False, "no error"))
    except ValueError as e:
        results.append(("rerank: bad index rejected", True, str(e)))

    # Filters that match nothing: no rerank call at all.
    empty = search(question, ticker="xom", years=[1999], k=5, mode="rerank", conn=conn, client=client)
    results.append(("rerank: no candidates, no call", empty == [] and len(client.rerank_calls) == calls_before,
                    f"{len(empty)} hits"))
    return results


def main() -> None:
    results = check_rrf()
    with store.connect() as conn:
        results += check_text(conn) + check_hybrid(conn) + check_rerank(conn)

    failures = [(name, detail) for name, ok, detail in results if not ok]
    for name, detail in failures:
        print(f"FAIL {name}: {detail}")
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
