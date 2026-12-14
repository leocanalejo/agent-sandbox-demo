"""Embed the chunks with Voyage and freeze the vectors to disk, with a token cap per run.

Voyage SDK (voyageai 0.6.1, checked in its source on 2026-12-11):
- voyageai.Client(api_key=None, max_retries=0, timeout=None): with no api_key it reads VOYAGE_API_KEY.
  max_retries > 0 retries RateLimitError, ServiceUnavailableError and Timeout with exponential backoff and
  jitter (1 to 16 s). The default is 0: no retries.
- client.embed(texts, model, input_type, truncation=True, output_dimension=None) -> .embeddings (list of
  lists of floats) and .total_tokens.
- At most 1,000 texts and 1M tokens per request for voyage-4-lite.
"""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from filings.chunk import CHUNK_OVERLAP, CHUNK_SIZE, Chunk

EMBED_MODEL = "voyage-4-lite"
EMBED_DIM = 1024                       # the model's default dimension
MAX_EMBED_TOKENS_PER_RUN = 5_000_000   # the whole corpus is ~1M; 5M stops a bug (a loop, a re-run) early
BATCH_SIZE = 128                       # texts per request (the limit is 1,000); ~70k tokens per request
GROUP_BATCHES = 10                     # batches between two saves of the partial file
MAX_RETRIES = 5                        # passed to voyageai.Client: retries on 429, 503 and timeouts

FILINGS_DIR = Path(__file__).resolve().parent.parent / "data" / "filings"
CHUNKS_FILE = FILINGS_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = FILINGS_DIR / "embeddings.npy"
META_FILE = FILINGS_DIR / "embeddings.meta.json"
PARTIAL_FILE = FILINGS_DIR / "embeddings.partial.npz"   # the progress of an interrupted run (not committed)


class TokenCapExceeded(Exception):
    """The next request would take the run over its token cap. Nothing past the cap was sent."""


def make_client():
    """The real Voyage client, with retries on."""
    # Imported here, not at the top: the offline check and the other commands run without the package.
    import voyageai

    # voyageai.Client() is created even without a key (checked): it would fail only at the first request,
    # with a less clear error. Fail here, before any work, saying where the key goes.
    if not os.getenv("VOYAGE_API_KEY"):
        raise RuntimeError("VOYAGE_API_KEY is not set: add it to .env (see .env.example)")
    # The SDK retries RateLimitError (429), ServiceUnavailableError (503) and Timeout with exponential
    # backoff plus jitter. The default is max_retries=0: without this, one 429 would stop the whole run.
    return voyageai.Client(max_retries=MAX_RETRIES)


def estimate_tokens(text: str) -> int:
    """A rough count before sending: ~4 characters per token in English. Used only against the cap."""
    return len(text) // 4 + 1


def _embed(texts: list[str], client, input_type: str, cap: int) -> tuple[np.ndarray, int]:
    """The batch loop shared by documents and queries: (vectors, tokens billed)."""
    vectors: list[list[float]] = []
    used = 0
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        # The cap is checked BEFORE sending, with an estimate: the real count (total_tokens) exists only
        # after Voyage has processed (and billed) the request. Checking after would always overshoot.
        estimate = sum(estimate_tokens(t) for t in batch)
        if used + estimate > cap:
            raise TokenCapExceeded(f"{used:,} tokens used, the next batch needs ~{estimate:,} and the cap is "
                                   f"{cap:,}: stopped after {i} of {len(texts)} texts")
        # truncation=False: a text over the model's limit is an error, not an embedding of half a chunk.
        result = client.embed(batch, model=EMBED_MODEL, input_type=input_type, truncation=False)
        vectors += result.embeddings
        used += result.total_tokens   # the real count, what Voyage bills
    # float32: half the size of float64 on disk and in memory, and pgvector stores float32 anyway.
    array = np.array(vectors, dtype=np.float32).reshape(len(vectors), EMBED_DIM)
    if array.shape != (len(texts), EMBED_DIM):   # defensive: the API returned fewer vectors than texts
        raise ValueError(f"expected {(len(texts), EMBED_DIM)}, got {array.shape}")
    return array, used


def embed_documents(texts: list[str], client=None, cap: int = MAX_EMBED_TOKENS_PER_RUN) -> np.ndarray:
    """Vectors for the chunks, shape (len(texts), EMBED_DIM), dtype float32, in the same order."""
    if not texts:   # no client needed (and no key): nothing to send
        return np.empty((0, EMBED_DIM), dtype=np.float32)
    vectors, _ = _embed(texts, client or make_client(), "document", cap)
    return vectors


def embed_query(text: str, client=None) -> np.ndarray:
    """The vector of a search query, shape (EMBED_DIM,), float32.

    input_type matters: Voyage prepends a different prompt to queries and to documents, so a question and
    the passage that answers it end up close. Getting it wrong does not fail, it only retrieves worse.
    """
    vectors, _ = _embed([text], client or make_client(), "query", MAX_EMBED_TOKENS_PER_RUN)
    return vectors[0]


def corpus_meta(n: int) -> dict:
    """What the frozen vectors depend on. If any of it changes, the vectors must be recomputed."""
    return {"model": EMBED_MODEL, "dim": EMBED_DIM, "n": n,
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP}


def _digest(chunks: list[Chunk]) -> str:
    """A fingerprint of the chunks' ids and texts, in order.

    Matching ids are not enough: with another CHUNK_SIZE, or after re-extracting a filing, "xom-fy2022-7-0012"
    still exists but holds different words, and its old vector would no longer describe it. The digest
    catches both, without listing every reason the text could change.
    """
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode() + b"\0" + c.text.encode() + b"\0")   # \0 separates, so "ab"+"c" != "a"+"bc"
    return h.hexdigest()


def _write_atomic(path: Path, write) -> None:
    """Write to path.tmp and rename: a crash mid-write never leaves a truncated file under the real name.

    write(f) receives an open binary file. np.save/np.savez get a file object, not a name, because given a
    name they append ".npy"/".npz" when it is missing (path.tmp would become path.tmp.npz).
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    tmp.replace(path)   # atomic on the same filesystem


def _load_partial(chunks: list[Chunk]) -> np.ndarray:
    """The vectors of an interrupted run, if they belong to these chunks; otherwise an empty array."""
    if not PARTIAL_FILE.exists():
        return np.empty((0, EMBED_DIM), dtype=np.float32)
    with np.load(PARTIAL_FILE) as partial:   # .npz: a zip of arrays; strings are stored without pickle
        vectors, meta = partial["vectors"], json.loads(str(partial["meta"]))
    done = len(vectors)
    # "n" is left out on purpose: the partial run covers a prefix, the digest already pins it down.
    # Model and dim must match: vectors of two models live in different spaces and cannot be mixed.
    expected = {"model": EMBED_MODEL, "dim": EMBED_DIM, "digest": _digest(chunks[:done])}
    found = {k: meta.get(k) for k in expected}
    if done <= len(chunks) and found == expected:
        print(f"resuming: {done} of {len(chunks)} chunks already embedded")
        return vectors
    print(f"ignoring {PARTIAL_FILE.name}: it belongs to other chunks or another model, starting over")
    return np.empty((0, EMBED_DIM), dtype=np.float32)


def _save_partial(chunks_done: list[Chunk], vectors: np.ndarray) -> None:
    meta = json.dumps({"model": EMBED_MODEL, "dim": EMBED_DIM, "digest": _digest(chunks_done)})
    _write_atomic(PARTIAL_FILE, lambda f: np.savez(f, vectors=vectors, meta=np.array(meta)))


def _already_frozen(chunks: list[Chunk]) -> bool:
    """True if the frozen files already hold exactly these chunks: a re-run spends nothing."""
    if not (META_FILE.exists() and EMBEDDINGS_FILE.exists() and CHUNKS_FILE.exists()):
        return False
    meta = json.loads(META_FILE.read_text())
    return meta.get("model") == EMBED_MODEL and meta.get("digest") == _digest(chunks)


def embed_corpus(chunks: list[Chunk], client=None, cap: int = MAX_EMBED_TOKENS_PER_RUN) -> int:
    """Embed every chunk, resuming from PARTIAL_FILE, and write the three frozen files. Returns tokens used."""
    if _already_frozen(chunks):
        print(f"{EMBEDDINGS_FILE.name} already matches the {len(chunks)} chunks: nothing to do")
        return 0
    client = client or make_client()

    vectors = _load_partial(chunks)
    used = 0
    group = GROUP_BATCHES * BATCH_SIZE
    while len(vectors) < len(chunks):
        todo = chunks[len(vectors):len(vectors) + group]
        # The cap is per run: each group gets what is left of it. A TokenCapExceeded leaves the partial
        # file as of the last finished group, so the next run (with a higher cap) continues from there.
        new, tokens = _embed([c.text for c in todo], client, "document", cap - used)
        used += tokens
        vectors = np.concatenate([vectors, new])
        _save_partial(chunks[:len(vectors)], vectors)
        print(f"  {len(vectors):,}/{len(chunks):,} chunks, {used:,} tokens this run")

    # The three frozen files, in the same order: row i of embeddings.npy is line i of chunks.jsonl.
    # chunks.jsonl is frozen too (not rebuilt from the .txt later): the vectors describe these exact texts.
    lines = "".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in chunks)
    _write_atomic(CHUNKS_FILE, lambda f: f.write(lines.encode("utf-8")))
    _write_atomic(EMBEDDINGS_FILE, lambda f: np.save(f, vectors))
    meta = corpus_meta(len(chunks)) | {"digest": _digest(chunks)}
    _write_atomic(META_FILE, lambda f: f.write((json.dumps(meta, indent=2) + "\n").encode()))
    PARTIAL_FILE.unlink(missing_ok=True)   # only after the final files exist
    return used


def load_embeddings() -> tuple[list[Chunk], np.ndarray]:
    """The frozen chunks and vectors (Task 5 loads them into Postgres). Fails if they do not match."""
    chunks = [Chunk(**json.loads(line)) for line in CHUNKS_FILE.read_text(encoding="utf-8").splitlines()]
    vectors = np.load(EMBEDDINGS_FILE)
    meta = json.loads(META_FILE.read_text())
    # Three files written together can still be copied, edited or committed apart: check them as a set.
    problems = []
    if not len(chunks) == vectors.shape[0] == meta["n"]:
        problems.append(f"{len(chunks)} chunks, {vectors.shape[0]} vectors, meta n={meta['n']}")
    if vectors.shape[1] != meta["dim"]:
        problems.append(f"vectors of dim {vectors.shape[1]}, meta dim={meta['dim']}")
    if meta.get("digest") != _digest(chunks):
        problems.append("chunks.jsonl does not match the digest the vectors were computed from")
    if problems:
        raise ValueError("frozen embeddings are inconsistent: " + "; ".join(problems))
    return chunks, vectors
