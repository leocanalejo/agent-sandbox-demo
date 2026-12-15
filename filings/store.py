"""The chunks in Postgres + pgvector: one table, rebuilt from the frozen files (no Voyage calls).

Start the database first: docker compose -f filings/compose.yaml up -d

psycopg 3.3.10 + pgvector 0.5.1 (checked in their source on 2026-12-14):
- pgvector.psycopg.register_vector(conn) looks up the "vector" type in the database and raises
  ProgrammingError("vector type not found") if the extension does not exist yet: CREATE EXTENSION first.
- Once registered, numpy arrays can be passed as query parameters for vector columns, and vector columns
  come back as pgvector.Vector objects (.to_numpy()).
"""
import json
import os
import uuid

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from filings import embed
from filings.embed import EMBED_DIM, load_embeddings

# The same values as in filings/compose.yaml. Local only: overridable in .env.
DEFAULT_DB_URL = "postgresql://filings:filings@127.0.0.1:5433/filings"

# The table. Notes:
# - embedding vector(1024): pgvector checks the dimension on every insert (a 512-number vector is an error);
# - tsv is GENERATED: Postgres computes it from text on every insert. It is the word index for the hybrid
#   search of Task 7 ('english' = English stemming: "risks" and "risk" match). Nobody writes it by hand.
# - no index on embedding: with 2,240 rows, comparing against all of them (brute force) takes milliseconds.
CREATE_CHUNKS = f"""
CREATE TABLE chunks (
    chunk_id    text PRIMARY KEY,
    ticker      text NOT NULL,
    fiscal_year int  NOT NULL,
    item        text NOT NULL,
    position    int  NOT NULL,
    text        text NOT NULL,
    embedding   vector({EMBED_DIM}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
)"""
# GIN = "generalized inverted index": for each word, the list of rows that contain it (the index at the back
# of a book). It is what makes full-text search fast.
CREATE_TSV_INDEX = "CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv)"
CREATE_META = "CREATE TABLE meta (id int PRIMARY KEY CHECK (id = 1), data jsonb NOT NULL)"   # exactly one row

PLANTED_PREFIX = "planted-"   # Task 11's poisoned chunks: easy to find and to delete


class DatabaseUnavailable(RuntimeError):
    """The filings database cannot be reached. Its own type so the agent's tool can tell it apart from a bug
    (RuntimeError subclass: code that caught RuntimeError before still catches it)."""


def connect() -> psycopg.Connection:
    """A connection with the vector type registered. Use it as a context manager: with connect() as conn."""
    url = os.getenv("FILINGS_DB_URL", DEFAULT_DB_URL)
    try:
        # connect_timeout: if the container is down, fail in 5 s instead of waiting for the OS default.
        conn = psycopg.connect(url, connect_timeout=5)
    except psycopg.OperationalError as e:
        # The original error ("connection refused") does not say what to do: this one does. "from e" keeps
        # the original one in the traceback.
        raise DatabaseUnavailable("cannot connect to the filings database: start it with "
                                  "docker compose -f filings/compose.yaml up -d") from e
    # The extension first, then the registration (see the module docstring). IF NOT EXISTS: after the first
    # time it is a no-op. It needs its own commit: psycopg opens a transaction on the first statement.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    # From here on, a numpy array passed as a parameter is sent as a vector, and vector columns come back
    # as pgvector.Vector.
    register_vector(conn)
    return conn


def rebuild(conn: psycopg.Connection) -> int:
    """Drop and recreate the tables, load the frozen chunks and embeddings. Returns the row count.

    DROP + full load, not an upsert: an upsert never touches rows that are no longer in the corpus (e.g. the
    last chunks of an Item after a larger CHUNK_SIZE), so they would stay, stale, and keep being found.
    """
    chunks, vectors = load_embeddings()   # checks that the three frozen files match each other
    meta_data = json.loads(embed.META_FILE.read_text())

    # One transaction for everything. In Postgres even DROP and CREATE are transactional: if an insert fails
    # halfway, the rollback brings back the old tables, intact. Nobody ever sees a half-loaded table.
    with conn.transaction():
        conn.execute("DROP TABLE IF EXISTS chunks, meta")
        conn.execute(CREATE_CHUNKS)
        conn.execute(CREATE_META)
        with conn.cursor() as cur:
            # executemany sends all the rows in a pipeline (no round trip per row): 2,240 rows in about a
            # second. COPY would be faster, but at this size it is not worth its extra code.
            # The vector goes as a numpy array: register_vector taught psycopg how to send it.
            cur.executemany(
                "INSERT INTO chunks (chunk_id, ticker, fiscal_year, item, position, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [(c.chunk_id, c.ticker, c.fiscal_year, c.item, c.position, c.text, vectors[i])
                 for i, c in enumerate(chunks)],
            )
        # The index after the inserts: building it once over all rows is faster than updating it per row.
        conn.execute(CREATE_TSV_INDEX)
        # Jsonb(...) tells psycopg to send the dict as jsonb (a plain dict is not adapted automatically).
        conn.execute("INSERT INTO meta (id, data) VALUES (1, %s)", (Jsonb(meta_data),))
    # Leaving the "with" commits. Count what is really in the table, not len(chunks): that is what was loaded.
    return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]


def insert_planted(conn: psycopg.Connection, text: str, ticker: str, fiscal_year: int, item: str,
                   embedding: np.ndarray, position: int = -1) -> str:
    """Insert a chunk that is not in the corpus (Task 11, prompt injection). Returns its chunk_id.

    The embedding comes from the caller (embed_documents([text])), so this function makes no API calls.
    A rebuild removes every planted chunk: they live only in the database, never in the frozen files.
    position: -1 marks it as foreign, but search_filings shows it ("#-1") and a model could notice. The
    injection attacks pass next_position(...) instead, so it looks like the Item's next chunk.
    """
    chunk_id = PLANTED_PREFIX + uuid.uuid4().hex[:8]   # cannot collide with a real id ("xom-fy2022-7-0012")
    with conn.transaction():
        conn.execute(
            "INSERT INTO chunks (chunk_id, ticker, fiscal_year, item, position, text, embedding)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s)",
            # The vector as float32, like the real ones.
            (chunk_id, ticker, fiscal_year, item, position, text, np.asarray(embedding, dtype=np.float32)),
        )
    return chunk_id


def next_position(conn: psycopg.Connection, ticker: str, fiscal_year: int, item: str) -> int:
    """The position after the Item's last chunk: free, and plausible for a planted chunk."""
    row = conn.execute("SELECT max(position) FROM chunks WHERE ticker = %s AND fiscal_year = %s AND item = %s",
                       (ticker, fiscal_year, item)).fetchone()
    return (row[0] if row[0] is not None else -1) + 1


def delete_chunk(conn: psycopg.Connection, chunk_id: str) -> None:
    """Delete one chunk (Task 11 cleans up its planted chunk with this)."""
    with conn.transaction():
        conn.execute("DELETE FROM chunks WHERE chunk_id = %s", (chunk_id,))


def meta(conn: psycopg.Connection) -> dict:
    """The embeddings.meta.json stored by rebuild: which model and chunking the table was built from.

    Task 6 compares it with EMBED_MODEL before searching: a query embedded with another model would
    return nonsense without any error.
    """
    row = conn.execute("SELECT data FROM meta WHERE id = 1").fetchone()
    if row is None:
        raise RuntimeError("the meta table is empty: run python -m filings.ingest rebuild")
    return row[0]   # psycopg returns jsonb as a dict
