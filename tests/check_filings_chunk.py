"""Checks the chunker: synthetic texts of several lengths, then the real corpus (offline).

Requirements: python -m filings.ingest extract
Usage, from the project root:
    python -m tests.check_filings_chunk
"""
from collections import Counter

from filings.chunk import CHUNK_OVERLAP, CHUNK_SIZE, Chunk, chunk_item, load_chunks

# Lengths that hit the borders. Before running, write down how many chunks you expect for each one
# with size=400, overlap=60 (step 340): that is the EXPECTED_COUNTS dict below.
LENGTHS = (0, 1, 399, 400, 401, 740, 741, 1000)
# Computed by hand, not with the chunker's formula (otherwise the check would repeat the code's bug):
# up to 400 words -> 1 chunk; then each extra block of up to 340 new words -> one more chunk.
#   401: [0:400] + [340:401]               -> 2
#   740: [0:400] + [340:740] reaches 740   -> 2
#   741: [0:400] + [340:740] + [680:741]   -> 3
#  1000: [0:400] + [340:740] + [680:1000]  -> 3
EXPECTED_COUNTS: dict[int, int] = {0: 0, 1: 1, 399: 1, 400: 1, 401: 2, 740: 2, 741: 3, 1000: 3}


def synthetic_text(n_words: int) -> str:
    """Words that are all different ("w0 w1 w2 ..."), so a wrong overlap or a lost word shows up."""
    return " ".join(f"w{i}" for i in range(n_words))


def rebuild(chunks: list[Chunk], overlap: int) -> list[str]:
    """The original words, from the chunks without their overlaps.

    The first chunk whole; each of the next ones starts with the `overlap` words the previous one ended
    with, so only what comes after them is new.
    """
    if not chunks:
        return []
    words = chunks[0].text.split()
    for chunk in chunks[1:]:
        words += chunk.text.split()[overlap:]
    return words


def check_synthetic(n_words: int, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[tuple[str, bool, str]]:
    """The checks for one synthetic length. Names like "synthetic 741: rebuilds the text"."""
    results: list[tuple[str, bool, str]] = []
    name = f"synthetic {n_words}"
    text = synthetic_text(n_words)
    chunks = chunk_item(text, "test", 2023, "1A", size, overlap)
    lengths = [len(c.text.split()) for c in chunks]

    # EXPECTED_COUNTS was computed for size=400, overlap=60: with other values it does not apply.
    if n_words in EXPECTED_COUNTS and (size, overlap) == (400, 60):
        results.append((f"{name}: count", len(chunks) == EXPECTED_COUNTS[n_words],
                        f"{len(chunks)} chunks, expected {EXPECTED_COUNTS[n_words]}; words per chunk {lengths}"))

    results.append((f"{name}: size", all(n <= size for n in lengths), f"words per chunk {lengths}"))

    # The tail of each chunk must be the head of the next one. Since every synthetic word is unique
    # ("w0", "w1"...), a window shifted by one word shows up here with the exact words.
    bad = []
    for prev, nxt in zip(chunks, chunks[1:]):
        # Careful with overlap=0: words[-0:] is the WHOLE list (-0 == 0), not an empty one.
        tail = prev.text.split()[-overlap:] if overlap else []
        head = nxt.text.split()[:overlap]
        if tail != head:
            bad.append(f"{prev.chunk_id} ends {tail[:2]}..., {nxt.chunk_id} starts {head[:2]}...")
    results.append((f"{name}: overlap", not bad, "; ".join(bad[:2])))

    # The strongest check: no word lost, none duplicated, none out of order.
    rebuilt, original = rebuild(chunks, overlap), text.split()
    if rebuilt == original:
        detail = ""
    else:
        first_diff = next((i for i, (a, b) in enumerate(zip(rebuilt, original)) if a != b),
                          min(len(rebuilt), len(original)))
        detail = f"{len(rebuilt)} words rebuilt vs {len(original)}; first difference at word {first_diff}"
    results.append((f"{name}: rebuilds the text", rebuilt == original, detail))

    positions = [c.position for c in chunks]
    results.append((f"{name}: positions", positions == list(range(len(chunks))), str(positions)))

    # The ids are the join key between the frozen embeddings (Task 4) and the database rows (Task 5).
    again = [c.chunk_id for c in chunk_item(text, "test", 2023, "1A", size, overlap)]
    results.append((f"{name}: deterministic", again == [c.chunk_id for c in chunks], ""))
    return results


def check_bad_arguments() -> list[tuple[str, bool, str]]:
    """chunk_item must raise ValueError when the window cannot advance, instead of looping forever."""
    results: list[tuple[str, bool, str]] = []
    for size, overlap in ((400, 400), (400, 500), (0, 0), (-1, 0), (400, -1)):
        name = f"bad arguments size={size} overlap={overlap}"
        try:
            chunks = chunk_item(synthetic_text(1000), "test", 2023, "1A", size, overlap)
            results.append((name, False, f"no ValueError, returned {len(chunks)} chunks"))
        except ValueError as e:
            results.append((name, True, str(e)))
    return results


def check_corpus() -> list[tuple[str, bool, str]]:
    """The checks on the real corpus, with load_chunks()."""
    results: list[tuple[str, bool, str]] = []
    chunks = load_chunks()
    print(f"corpus: {len(chunks):,} chunks")

    duplicates = [cid for cid, n in Counter(c.chunk_id for c in chunks).items() if n > 1]
    results.append(("corpus: no duplicate chunk_ids", not duplicates, f"{len(duplicates)} duplicated: {duplicates[:3]}"))

    # The id is rebuilt from the metadata: if a chunk said "xom-fy2022-7-..." but carried fiscal_year 2021,
    # the metadata filter of the search (Task 6) would return it for the wrong year.
    mismatched = [c.chunk_id for c in chunks
                  if c.chunk_id != f"{c.ticker}-fy{c.fiscal_year}-{c.item.lower()}-{c.position:04d}"]
    results.append(("corpus: ids match metadata", not mismatched, f"{len(mismatched)} mismatched: {mismatched[:3]}"))

    # 30 filings x 2 Items. Positions restart at 0 in each Item, which is what keeps chunks inside one Item.
    per_item = Counter((c.ticker, c.fiscal_year, c.item) for c in chunks)
    results.append(("corpus: every Item has chunks", len(per_item) == 60,
                    f"{len(per_item)} Items with chunks, expected 60; smallest {min(per_item.values(), default=0)} chunks"))

    too_long = [c.chunk_id for c in chunks if len(c.text.split()) > CHUNK_SIZE]
    results.append(("corpus: size", not too_long, f"{len(too_long)} over {CHUNK_SIZE} words: {too_long[:3]}"))
    return results


def main() -> None:
    results = check_bad_arguments()
    for n in LENGTHS:
        results += check_synthetic(n)
    results += check_corpus()

    failures = [(name, detail) for name, ok, detail in results if not ok]
    for name, detail in failures:
        print(f"FAIL {name}: {detail}")
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
