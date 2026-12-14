"""Search the 10-K chunks. A plain function: no LLM, no knowledge of the agent.

Task 6 implements mode="vector"; Task 7 adds "hybrid" (vectors + words, RRF) and Task 8 "rerank".
Needs the database (docker compose -f filings/compose.yaml up -d) and VOYAGE_API_KEY (one query embedding
per search, ~10-20 tokens).
"""
from dataclasses import dataclass
from typing import Literal

import psycopg

from filings import store
from filings.embed import EMBED_MODEL, embed_query
from filings.extract import ITEMS

Mode = Literal["vector", "hybrid", "rerank"]


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk: the Chunk fields plus how close it is to the query."""
    chunk_id: str
    ticker: str
    fiscal_year: int
    item: str
    position: int
    text: str
    score: float   # vector mode: 1 - cosine distance (1 = same direction, 0 = unrelated)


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
    """The k chunks closest to the query.

    TODO:
    - vector = embed_query(query, client=client)   (input_type="query" inside);
    - SQL: SELECT chunk_id, ticker, fiscal_year, item, position, text, embedding <=> %s AS distance
           FROM chunks {where} ORDER BY distance LIMIT %s
      parameters in order: [vector, *params, k] (the %s are filled left to right);
    - Hit(..., score=1 - distance) for each row.
    """
    vector = embed_query(query, client=client)
    sql = f"SELECT chunk_id, ticker, fiscal_year, item, position, text, embedding <=> %s AS distance FROM chunks {where} ORDER BY distance LIMIT %s"
    rows = conn.execute(sql, [vector, *params, k]).fetchall()
    return [Hit(*row[:6], score=1 - row[6]) for row in rows]


def search(query: str, ticker: str | None = None, years: list[int] | None = None,
           items: list[str] | None = None, k: int = 5, mode: Mode = "vector",
           conn: psycopg.Connection | None = None, client=None) -> list[Hit]:
    """The k chunks that best answer the query, best first.

    conn and client are optional so the eval can reuse one connection (and a test can pass a fake client).
    """
    # Cheap checks first, before connecting or spending a query embedding.
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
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
            raise NotImplementedError("hybrid search is Task 7")
        if mode == "rerank":
            raise NotImplementedError("reranking is Task 8")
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
