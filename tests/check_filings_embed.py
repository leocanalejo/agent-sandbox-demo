"""Checks the embedding code offline, with a fake Voyage client: no network, no key, no cost.

Usage, from the project root:
    python -m tests.check_filings_embed
"""
import json
import os
from pathlib import Path

import numpy as np

from filings import embed
from filings.chunk import Chunk
from filings.embed import EMBED_DIM, TokenCapExceeded, embed_documents, embed_query


class FakeResult:
    def __init__(self, embeddings: list[list[float]], total_tokens: int):
        self.embeddings = embeddings
        self.total_tokens = total_tokens


class FakeClient:
    """Same embed() signature as voyageai.Client. Records every call, so the checks can look at them."""

    def __init__(self, fail_after: int | None = None):
        self.calls: list[dict] = []   # one {"n": len(texts), "input_type": ..., "truncation": ...} per call
        self.rng = np.random.default_rng(0)
        self.fail_after = fail_after  # raise on call number fail_after + 1: simulates a crash mid-run

    def embed(self, texts, model=None, input_type=None, truncation=True, output_dimension=None):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ConnectionError("simulated crash")
        self.calls.append({"n": len(texts), "texts": list(texts), "input_type": input_type,
                           "truncation": truncation})
        # Lists of floats, like the real client: the code under test must do the float32 conversion.
        vectors = self.rng.standard_normal((len(texts), EMBED_DIM)).tolist()
        return FakeResult(vectors, total_tokens=sum(len(t.split()) for t in texts))


def words(n: int) -> str:
    """A text of n words, ~5 characters each (so estimate_tokens gives ~1.5 tokens per word)."""
    return " ".join(["word"] * n)


def check_shape_and_dtype() -> list[tuple[str, bool, str]]:
    """Shape, dtype and batching of embed_documents."""
    results = []
    fake = FakeClient()
    vectors = embed_documents([words(10)] * 300, client=fake)
    results.append(("documents: shape", vectors.shape == (300, EMBED_DIM), str(vectors.shape)))
    results.append(("documents: float32", vectors.dtype == np.float32, str(vectors.dtype)))
    # BATCH_SIZE 128: 300 texts -> 128 + 128 + 44.
    sizes = [c["n"] for c in fake.calls]
    results.append(("documents: batches", sizes == [128, 128, 44], f"batch sizes {sizes}"))

    fake = FakeClient()
    empty = embed_documents([], client=fake)
    results.append(("documents: empty list", empty.shape == (0, EMBED_DIM) and not fake.calls,
                    f"shape {empty.shape}, {len(fake.calls)} calls"))
    return results


def check_input_type() -> list[tuple[str, bool, str]]:
    """Documents and queries are embedded differently; a mix-up would not fail, only retrieve worse."""
    results = []
    fake = FakeClient()
    embed_documents([words(5)] * 3, client=fake)
    query = embed_query("what did XOM say about Russia?", client=fake)
    types = [c["input_type"] for c in fake.calls]
    results.append(("input_type", types == ["document", "query"], f"calls with {types}"))
    results.append(("truncation off", all(c["truncation"] is False for c in fake.calls),
                    f"{[c['truncation'] for c in fake.calls]}"))
    results.append(("query: shape", query.shape == (EMBED_DIM,) and query.dtype == np.float32,
                    f"{query.shape} {query.dtype}"))
    return results


def check_token_cap() -> list[tuple[str, bool, str]]:
    """The cap stops BEFORE the request that would cross it.

    By hand, with BATCH_SIZE 10, cap 300 and 50 texts of 10 words ("word word ...", 49 characters):
    - estimate per text: 49 // 4 + 1 = 13 -> 130 per batch; the fake bills 10 per text -> 100 per batch;
    - batch 1: 0 + 130 <= 300 -> sent, used 100;
    - batch 2: 100 + 130 <= 300 -> sent, used 200;
    - batch 3: 200 + 130 > 300 -> TokenCapExceeded, not sent. So exactly 2 calls.
    """
    results = []
    saved = embed.BATCH_SIZE
    embed.BATCH_SIZE = 10
    try:
        fake = FakeClient()
        try:
            embed_documents([words(10)] * 50, client=fake, cap=300)
            results.append(("token cap: raises", False, "no TokenCapExceeded"))
        except TokenCapExceeded as e:
            results.append(("token cap: raises", True, str(e)))
        results.append(("token cap: no call past it", len(fake.calls) == 2, f"{len(fake.calls)} calls, expected 2"))
    finally:
        embed.BATCH_SIZE = saved   # restored even if the check fails: the next checks use the real value
    return results


def check_retries_configured() -> list[tuple[str, bool, str]]:
    """The retries live in voyageai.Client (max_retries): check that we turn them on."""
    try:
        import voyageai  # noqa: F401
    except ImportError:
        return [("retries configured", False, "voyageai is not installed: pip install -r requirements.txt")]
    saved = os.environ.get("VOYAGE_API_KEY")
    os.environ["VOYAGE_API_KEY"] = saved or "dummy"   # creating the client makes no request (checked)
    try:
        client = embed.make_client()
        return [("retries configured", client.max_retries > 0, f"max_retries={client.max_retries}")]
    finally:
        if saved is None:
            del os.environ["VOYAGE_API_KEY"]


def fake_chunks(n: int) -> list[Chunk]:
    return [Chunk(f"test-fy2023-1a-{i:04d}", "test", 2023, "1A", i, f"chunk {i} " + words(20)) for i in range(n)]


def check_resume(tmp_dir) -> list[tuple[str, bool, str]]:
    """embed_corpus resumes from the partial file instead of starting over."""
    results = []
    tmp = Path(tmp_dir)
    names = ("CHUNKS_FILE", "EMBEDDINGS_FILE", "META_FILE", "PARTIAL_FILE", "BATCH_SIZE")
    saved = {name: getattr(embed, name) for name in names}
    # embed_corpus reads these module attributes when it runs, so pointing them at tmp_dir is enough:
    # the real data/filings/ is never touched.
    embed.CHUNKS_FILE, embed.EMBEDDINGS_FILE = tmp / "chunks.jsonl", tmp / "embeddings.npy"
    embed.META_FILE, embed.PARTIAL_FILE = tmp / "embeddings.meta.json", tmp / "embeddings.partial.npz"
    embed.BATCH_SIZE = 16   # a group = GROUP_BATCHES (10) * 16 = 160 chunks
    try:
        chunks = fake_chunks(300)

        # Run 1 crashes on call 11: group 1 (calls 1-10, chunks 0-159) was saved, group 2 was not.
        crashing = FakeClient(fail_after=10)
        try:
            embed.embed_corpus(chunks, client=crashing)
            results.append(("resume: first run crashes", False, "no crash"))
        except ConnectionError:
            results.append(("resume: first run crashes", True, ""))
        results.append(("resume: partial saved", embed.PARTIAL_FILE.exists(), ""))

        # Run 2 must send only chunks 160-299.
        fake = FakeClient()
        embed.embed_corpus(chunks, client=fake)
        sent = [t for c in fake.calls for t in c["texts"]]
        expected = [c.text for c in chunks[160:]]
        results.append(("resume: sends only what was missing", sent == expected,
                        f"sent {len(sent)} texts, expected {len(expected)}"))

        loaded, vectors = embed.load_embeddings()
        results.append(("resume: one row per chunk", vectors.shape == (300, EMBED_DIM), str(vectors.shape)))
        results.append(("resume: same ids, same order", [c.chunk_id for c in loaded] == [c.chunk_id for c in chunks], ""))
        results.append(("resume: partial file removed", not embed.PARTIAL_FILE.exists(), ""))

        # Run 3, same chunks: everything is frozen already, nothing is sent (re-running costs nothing).
        fake = FakeClient()
        embed.embed_corpus(chunks, client=fake)
        results.append(("re-run: no calls", not fake.calls, f"{len(fake.calls)} calls"))

        # A partial file from other texts with the same ids (e.g. another CHUNK_SIZE, or a re-extraction)
        # must not be reused: its vectors describe words that are no longer there.
        for path in (embed.CHUNKS_FILE, embed.EMBEDDINGS_FILE, embed.META_FILE):
            path.unlink()   # so the next runs are not skipped as "already frozen"
        try:
            embed.embed_corpus(chunks, client=FakeClient(fail_after=10))   # partial file: chunks 0-159
        except ConnectionError:
            pass
        changed = [Chunk(c.chunk_id, c.ticker, c.fiscal_year, c.item, c.position, c.text + " changed")
                   for c in chunks]
        fake = FakeClient()
        embed.embed_corpus(changed, client=fake)
        sent = sum(c["n"] for c in fake.calls)
        results.append(("resume: changed texts start over", sent == 300, f"sent {sent} texts, expected 300"))

        # load_embeddings refuses a chunks.jsonl that does not match the vectors.
        lines = embed.CHUNKS_FILE.read_text().splitlines()
        first = json.loads(lines[0]) | {"text": "edited by hand"}
        embed.CHUNKS_FILE.write_text("\n".join([json.dumps(first)] + lines[1:]) + "\n")
        try:
            embed.load_embeddings()
            results.append(("load: detects edited chunks", False, "no error"))
        except ValueError as e:
            results.append(("load: detects edited chunks", True, str(e)))
    finally:
        for name, value in saved.items():
            setattr(embed, name, value)
    return results


def main() -> None:
    import tempfile
    results = check_shape_and_dtype() + check_input_type() + check_token_cap() + check_retries_configured()
    with tempfile.TemporaryDirectory() as tmp:
        results += check_resume(tmp)

    failures = [(name, detail) for name, ok, detail in results if not ok]
    for name, detail in failures:
        print(f"FAIL {name}: {detail}")
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
