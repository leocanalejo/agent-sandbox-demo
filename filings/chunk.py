"""Split each extracted Item into overlapping chunks of words. Pure functions plus one loader: no network.

A chunk is the unit that gets embedded, stored and retrieved. Chunks never cross an Item: each one comes
from a single (ticker, fiscal_year, item) file, so its metadata is always exact.
"""
import json
from dataclasses import dataclass

from filings.extract import ITEMS
from filings.ingest import MANIFEST, item_path

CHUNK_SIZE = 400     # words per chunk (~520 tokens); Task 8 tunes it with the retrieval eval
CHUNK_OVERLAP = 60   # words repeated from the previous chunk, so a passage cut at a border is still whole somewhere


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # f"{ticker}-fy{fiscal_year}-{item.lower()}-{position:04d}", e.g. "xom-fy2022-7-0012"
    ticker: str
    fiscal_year: int
    item: str          # "1A" or "7"
    position: int      # 0..n-1 within the Item
    text: str          # the chunk's words joined by single spaces


def chunk_item(text: str, ticker: str, fiscal_year: int, item: str,
               size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Chunks of at most `size` words; each one starts `size - overlap` words after the previous one.

    With size=400, overlap=60 the windows are words [0:400], [340:740], [680:1080]... An empty text gives
    [], a text of up to `size` words gives one chunk, and the last chunk may be shorter than `size`.
    """
    # The window advances `step` words each time. With overlap >= size, step <= 0 and the loop would never
    # end (or walk backwards): fail before starting, with a message that says which value is wrong.
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"need size > 0 and 0 <= overlap < size, got size={size}, overlap={overlap}")
    step = size - overlap

    # split() with no argument splits on ANY whitespace (spaces and the newlines between paragraphs) and
    # drops empty strings. split(" ") would keep "line\nnext" as one "word" and give "" for double spaces.
    words = text.split()

    chunks: list[Chunk] = []
    start = 0
    while start < len(words):   # an empty text never enters: []
        window = words[start:start + size]   # slicing past the end is fine: the last window is just shorter
        position = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{ticker}-fy{fiscal_year}-{item.lower()}-{position:04d}",   # "1A" -> "1a"
            ticker=ticker,
            fiscal_year=fiscal_year,
            item=item,
            position=position,
            text=" ".join(window),
        ))
        # Stop when this window reached the end of the text. Without this check, the next window would
        # start inside this one's last `overlap` words and hold only them: a chunk with nothing new.
        # E.g. 740 words: [0:400], [340:740] reaches the end -> 2 chunks, not a third [680:740].
        if start + size >= len(words):
            break
        start += step
    return chunks


def load_chunks() -> list[Chunk]:
    """Chunks of every frozen Item, in manifest order (ticker, fiscal_year), Item 1A before Item 7."""
    # The manifest is written sorted by (ticker, fiscal_year), so this order (and with it every list of
    # chunks and embeddings built from it) is the same on every run.
    chunks: list[Chunk] = []
    for entry in json.loads(MANIFEST.read_text()):
        for item in ITEMS:
            # read_text() raises FileNotFoundError if an Item is missing: better than a silently smaller
            # corpus, which would only show up later as a retrieval eval that cannot find its passage.
            text = item_path(entry["ticker"], entry["fiscal_year"], item).read_text()
            chunks += chunk_item(text, entry["ticker"], entry["fiscal_year"], item)
    return chunks


if __name__ == "__main__":
    # Quick look: python -m filings.chunk
    chunks = load_chunks()
    print(f"{len(chunks)} chunks")
    print(chunks[0].chunk_id, chunks[0].text[:200])
