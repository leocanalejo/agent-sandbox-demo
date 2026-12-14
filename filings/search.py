"""Search the 10-K chunks. A plain function: no LLM, no knowledge of the agent.

mode="vector" (Task 6), "hybrid" (Task 7: vectors + words, fused with RRF), "rerank" (Task 8: the vector
top `candidates`, reordered by Voyage's reranker).
Needs the database (docker compose -f filings/compose.yaml up -d) and VOYAGE_API_KEY (one query embedding
per search, ~10-20 tokens; rerank adds ~25k tokens per search with 50 candidates).
"""
from dataclasses import dataclass, replace
from typing import Literal

import psycopg

from filings import store
from filings.embed import EMBED_MODEL, TokenCapExceeded, embed_query, estimate_tokens, make_client
from filings.extract import ITEMS

Mode = Literal["vector", "hybrid", "rerank"]

RRF_K = 60        # from the original RRF paper (Cormack et al., 2009); the usual default
CANDIDATES = 50   # hybrid: chunks each search hands to the fusion; rerank: vector chunks the reranker reads

# Voyage SDK 0.6.1 (checked in its source on 2026-12-14): client.rerank(query, documents, model, top_k=None,
# truncation=True) -> .results, best first, each (index, document, relevance_score), where index is the
# position in `documents`; and .total_tokens. Model name and price from Voyage's docs on 2026-12-10.
RERANK_MODEL = "rerank-3-lite"
MAX_RERANK_TOKENS_PER_SEARCH = 100_000   # 50 candidates are ~25k; 100k allows up to ~200 candidates


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk: the Chunk fields plus how close it is to the query."""
    chunk_id: str
    ticker: str
    fiscal_year: int
    item: str
    position: int
    text: str
    # Depends on the mode, so compare scores only within one search:
    #   vector: 1 - cosine distance (1 = same direction, 0 = unrelated)
    #   text (internal): ts_rank_cd, unbounded
    #   hybrid: the RRF score, at most 2 / (RRF_K + 1) = 0.033 (first in both lists)
    #   rerank: the reranker's relevance_score (higher = more relevant)
    score: float


def _filters(ticker: str | None, years: list[int] | None, items: list[str] | None) -> tuple[str, list]:
    """The WHERE clause and its parameters, only for the filters that were given.

    _filters("XOM", [2022], None) -> ("WHERE ticker = %s AND fiscal_year = ANY(%s)", ["xom", [2022]])
    """
    conditions: list[str] = []
    params: list = []
    # The values never go inside the SQL text, only as %s parameters: psycopg sends them apart from the
    # query, so a ticker like "xom' OR '1'='1" is just a ticker that matches nothing. Today the values come
    # from our code; in Task 9 they come from the model's tool call (SQL injection otherwise).
    if ticker is not None:
        conditions.append("ticker = %s")
        params.append(ticker.lower())   # the table stores "xom"; the agent may send "XOM"
    if years:   # None or [] = no year filter
        # ANY(%s): psycopg sends a Python list as a Postgres array, so one placeholder holds any number of
        # years (type 4 questions ask for several). list(...) accepts a tuple too.
        conditions.append("fiscal_year = ANY(%s)")
        params.append([int(y) for y in years])
    if items:
        # Validate instead of passing through: "1a" or "Item 7" would match no row, and an empty result
        # looks like "nothing relevant in the filings" instead of the bug it is.
        unknown = [i for i in items if i not in ITEMS]
        if unknown:
            raise ValueError(f"unknown items {unknown}: valid values are {list(ITEMS)}")
        conditions.append("item = ANY(%s)")
        params.append(list(items))
    if not conditions:
        return "", []
    return "WHERE " + " AND ".join(conditions), params


def _check_model(conn: psycopg.Connection) -> None:
    """The query must be embedded with the same model as the chunks (different models = different maps)."""
    stored = store.meta(conn)["model"]
    if stored != EMBED_MODEL:
        # Without this, the search would run and return the "closest" chunks on the wrong map: plausible
        # results, no error. The message says what is wrong and how to fix it.
        raise RuntimeError(f"the chunks table was embedded with {stored!r} but queries use {EMBED_MODEL!r}: "
                           "re-run python -m filings.ingest embed and rebuild")


def _vector_search(conn: psycopg.Connection, query: str, where: str, params: list, k: int,
                   client=None) -> list[Hit]:
    """The k chunks closest to the query."""
    vector = embed_query(query, client=client)
    sql = f"SELECT chunk_id, ticker, fiscal_year, item, position, text, embedding <=> %s AS distance FROM chunks {where} ORDER BY distance LIMIT %s"
    rows = conn.execute(sql, [vector, *params, k]).fetchall()
    return [Hit(*row[:6], score=1 - row[6]) for row in rows]

def _text_search(conn: psycopg.Connection, query: str, where: str, params: list, n: int) -> list[Hit]:
    """The n chunks that share the most query words (Postgres full-text search), best first. No API calls.

    The query goes through the same steps as the tsv column (stop words out, words to stems) and the stems
    are joined with OR: plainto_tsquery joins them with AND, and no chunk holds every word of a natural
    question (measured: 0 matches in 20/20 eval questions). ts_rank_cd then ranks by how many query words a
    chunk has, how often and how close together. A question made only of stop words matches nothing.
    """
    # replace() is safe: plainto_tsquery quotes every stem ('exxon' & 'stake'), so an & outside quotes can
    # only be the AND operator. Postgres does the quoting, not us.
    tsquery = "replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery"
    match = f"{where} AND tsv @@ q" if where else "WHERE tsv @@ q"
    # chunk_id breaks ties: ts_rank_cd often gives equal scores (two chunks at 1.400 in the XOM probe),
    # and without it the order of tied rows, and so the RRF result, could change between runs.
    sql = (f"SELECT chunk_id, ticker, fiscal_year, item, position, text, ts_rank_cd(tsv, q) AS rank "
           # The tsquery is built once, in a subquery: Postgres does not accept a bare x::type in FROM.
           f"FROM chunks, (SELECT {tsquery} AS q) AS query {match} ORDER BY rank DESC, chunk_id LIMIT %s")
    rows = conn.execute(sql, [query, *params, n]).fetchall()
    return [Hit(*row[:6], score=row[6]) for row in rows]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: merge rankings of ids into one, best first, with each id's fused score.

    Each list votes 1 / (k + rank) for every id it holds (rank from 1); a list that lacks an id gives it
    nothing. Only ranks are used, never the scores: cosine similarity and ts_rank_cd are on different scales
    and cannot be added. An id high in both lists beats one that is first in only one of them:
    20th in both = 2/80 = 0.025 > 1st in one = 1/61 = 0.016.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    # Ties (e.g. 1st in one list and 1st in the other) are broken by id, so the result is deterministic.
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _hybrid_search(conn: psycopg.Connection, query: str, where: str, params: list, k: int,
                   candidates: int, client=None) -> list[Hit]:
    """The top `candidates` of each search, fused with RRF; the k best. Same filters in both searches."""
    by_vector = _vector_search(conn, query, where, params, candidates, client=client)
    by_text = _text_search(conn, query, where, params, candidates)
    hits = {h.chunk_id: h for h in by_text} | {h.chunk_id: h for h in by_vector}   # same chunk, same fields
    fused = rrf([[h.chunk_id for h in by_vector], [h.chunk_id for h in by_text]])
    return [replace(hits[chunk_id], score=score) for chunk_id, score in fused[:k]]



def _rerank_search(conn: psycopg.Connection, query: str, where: str, params: list, k: int,
                    candidates: int, client=None) -> list[Hit]:
    """Two stages: the top `candidates` by vector (fast, coarse), then Voyage's reranker reads the query next
    to each of them and keeps the k most relevant (slow, precise). Same filters as the vector stage.

    Measured before writing this: the vector top 50 already holds the right chunk in 20/20 eval cases, just
    too low (41st, 17th, 6th...). The problem is the order, and ordering is what a reranker does.
    """
    client = client or make_client()   # one client for both calls: the query embedding and the rerank
    pool = _vector_search(conn, query, where, params, candidates, client=client)
    if not pool:   # the filters left nothing: no rerank call, nothing to pay for
        return []

    # The reranker reads the query once per document, so the cost grows with candidates (50 chunks of
    # ~400 words = ~25k tokens a search, vs ~15 for the query embedding). Checked BEFORE sending, with an
    # estimate, like the embedding cap: a bug that loops over searches stops here instead of spending.
    estimate = sum(estimate_tokens(query) + estimate_tokens(h.text) for h in pool)
    if estimate > MAX_RERANK_TOKENS_PER_SEARCH:
        raise TokenCapExceeded(f"reranking {len(pool)} candidates needs ~{estimate:,} tokens and the cap per "
                               f"search is {MAX_RERANK_TOKENS_PER_SEARCH:,}: lower candidates")

    # truncation=False: a document over the model's limit is an error, not a judgment on half a chunk.
    result = client.rerank(query, [h.text for h in pool], model=RERANK_MODEL, top_k=k, truncation=False)

    # Voyage returns positions in the list we sent (index), not chunk_ids: index i is pool[i]. Check the
    # positions before trusting them: a wrong join would return real chunks with someone else's score.
    indexes = [r.index for r in result.results]
    if len(set(indexes)) != len(indexes) or not all(0 <= i < len(pool) for i in indexes):
        raise ValueError(f"rerank returned bad indexes {indexes} for {len(pool)} documents")
    return [replace(pool[r.index], score=r.relevance_score) for r in result.results]


def search(query: str, ticker: str | None = None, years: list[int] | None = None,
           items: list[str] | None = None, k: int = 5, mode: Mode = "rerank",
           candidates: int = CANDIDATES,
           conn: psycopg.Connection | None = None, client=None) -> list[Hit]:
    """The k chunks that best answer the query, best first.

    mode defaults to "rerank", the best in the retrieval eval (hit@5 0.90, MRR 0.74 vs vector 0.75/0.62;
    hybrid was worse than vector, 0.50/0.33). See docs/rag.md, "Steps 6-8".

    candidates: hybrid, how many chunks each search contributes before fusing; rerank, how many vector
    chunks the reranker reads (ignored in vector).
    conn and client are optional so the eval can reuse one connection (and a test can pass a fake client).
    """
    # Cheap checks first, before connecting or spending a query embedding.
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if candidates < k:   # each list would be shorter than the answer: the fusion would have too little to pick
        raise ValueError(f"candidates must be >= k, got candidates={candidates}, k={k}")
    if not query.strip():   # "   " is as empty as "": embedding it would only spend tokens
        raise ValueError("empty query")
    where, params = _filters(ticker, years, items)   # a bad filter fails here, before any I/O

    # Who opens the connection closes it. If the caller passed one (the eval, 20 searches on the same
    # connection), it is theirs: closing it here would break their next search.
    own = conn is None
    if own:
        conn = store.connect()
    try:
        _check_model(conn)
        if mode == "vector":
            return _vector_search(conn, query, where, params, k, client=client)
        if mode == "hybrid":
            return _hybrid_search(conn, query, where, params, k, candidates, client=client)
        if mode == "rerank":
            return _rerank_search(conn, query, where, params, k, candidates, client=client)
        raise ValueError(f"unknown mode {mode!r}")   # Literal is only a hint: nothing enforces it at runtime
    finally:
        if own:   # finally: also when the search raises, so a failed search never leaks a connection
            conn.close()


if __name__ == "__main__":
    # Quick look (spends one query embedding): python -m filings.search "question" [ticker] [year]
    import sys

    from dotenv import load_dotenv
    load_dotenv()
    args = sys.argv[1:]
    hits = search(args[0], ticker=args[1] if len(args) > 1 else None,
                  years=[int(args[2])] if len(args) > 2 else None)
    for h in hits:
        print(f"{h.score:.3f}  {h.chunk_id}  {h.text[:150]!r}")
