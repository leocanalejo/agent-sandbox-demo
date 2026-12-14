# 10-K RAG: how the corpus is built

Notes on everything in `filings/`, written to be read top to bottom. State as of 2026-12-14: Tasks 1-4 of
`docs/superpowers/plans/2026-12-10-10k-rag.md` are implemented; Task 4's real embedding run is still pending.
The design and its reasons are in `docs/superpowers/specs/2026-12-10-10k-rag-design.md`.

## The idea in one sentence

We want the agent to answer "what did Exxon say about Russia in 2022?". We cannot hand it 30 annual
reports (millions of words), so we do what a librarian would: **cut the reports into index cards, give each
card an "address" that says what it is about, and when a question comes in, look for the cards whose address
is closest to the question's.**

A **10-K** is the annual report every US-listed company must file with the SEC (the stock-market regulator).
It is divided into chapters called **Items**. We use two:

- **Item 1A, Risk Factors**: "what could go wrong for us".
- **Item 7, MD&A** (Management's Discussion and Analysis): "what happened this year and why, told by management".

Corpus: 10 companies (AAPL, AMZN, GOOGL, JNJ, JPM, KO, MSFT, NVDA, TSLA, XOM) × fiscal years 2021-2023 =
30 filings, 60 Items, 2,240 chunks.

## The pipeline

```
   EDGAR (the SEC's library, on the internet)
        │
        │ 1. download      edgar.py + ingest.py
        ▼
   data/filings/raw/*.html         the 30 reports as HTML (155 MB; NOT in git, it is a cache)
   data/filings/manifest.json      the list of the 30: company, year, where each one is
        │
        │ 2. extract       extract.py + ingest.py
        ▼
   data/filings/xom/fy2022/item_1a.txt    only the 2 chapters we use, as clean text
   data/filings/xom/fy2022/item_7.txt     (60 files, in git)
        │
        │ 3. chunk         chunk.py
        ▼
   2,240 chunks of ~400 words      (in memory: chunk.py writes nothing)
        │
        │ 4. embed         embed.py   ──► Voyage AI (internet, spends tokens)
        ▼
   data/filings/chunks.jsonl         the chunks, frozen here     ◄─┐ same order:
   data/filings/embeddings.npy       their vectors               ◄─┘ line i ↔ row i
   data/filings/embeddings.meta.json model, sizes and digest
        │
        │ 5-11. (pending) Postgres + search + the agent's tool
        ▼
   the agent asks → we find the closest chunks → we give them to it to answer
```

Each step **reads from disk what the previous one left, and writes its result to disk**. If step 3 fails,
nothing has to be downloaded again. It is an assembly line with boxes between the stations.

Commands, from the project root:

```
python -m filings.ingest download   # the list and the HTML (reuses the manifest; --refresh lists again)
python -m filings.ingest pretty     # indented copies, for reading by hand
python -m filings.ingest extract    # Items 1A and 7 to .txt
python -m filings.ingest embed      # vectors with Voyage (spends tokens)
python -m filings.chunk             # quick look at the chunks
```

Checks, all offline: `python -m tests.check_filings_edgar` (6/6), `check_filings_extract` (303/303),
`check_filings_chunk` (57/57), `check_filings_embed` (19/19).

---

## Step 1: downloading the reports (`edgar.py`)

**EDGAR** (Electronic Data Gathering, Analysis, and Retrieval) is the SEC system that holds every filing.
It is free and needs no key, but it asks you to identify yourself (`SEC_USER_AGENT` in `.env`, with a
contact) and to stay under 10 requests per second.

| Piece | What it does |
|---|---|
| `TICKERS` | The phone book: "AAPL is company 320193", etc. EDGAR does not know tickers, it knows numbers (CIKs). |
| `FilingRef` | A filing's card: company, fiscal year, dates, case number (`accession`) and URL. `frozen`: cannot change once created. |
| `_get(url)` | One request to EDGAR, identifying itself. Waits 0.2 s between requests (`MIN_INTERVAL`) and gives up after 30 s (`TIMEOUT`). |
| `submissions(cik)` | The company's history: everything it filed. |
| `_rows(arrays)` | EDGAR returns the history as separate columns (a list of forms, a list of dates...). This zips them into rows. |
| `list_10k(ticker)` | Finds the 10-Ks of 2021-2023 in the history. If the company filed a lot (JPM: ~26,500 documents a year), it keeps reading older pages. 0 or 2 filings for a year is an error, on purpose. |
| `fiscal_year_of(date)` | Which fiscal year a filing belongs to (see below). |
| `document_url(...)` | Builds the archive URL of the file. |
| `_decode(bytes)` | Bytes to text: UTF-8, or the old Windows encoding (cp1252) if that fails. |
| `fetch(ref)` | Downloads the HTML **once**: if it is already in `raw/`, it reads it from disk. Writes to `.part` and renames, so a crash never leaves half a file. |

Decisions:

- **Fiscal year = the year the period ends**, except periods ending in the first week of January, which count
  as the previous year. This came from a real bug: J&J closes "on the Sunday closest to December 31", so its
  FY2021 ended on 2022-01-02. Without the exception J&J had two "2022" filings and no "2021".
- **XOM uses CIK 34088, not 2115436.** The SEC's ticker list now shows a new "Holdings" entity, but the
  2021-2023 filings were filed by the old one.
- **Fail loudly rather than be quietly wrong**: 0 or 2 filings in a year raises, it never "takes the first".

## The control panel (`ingest.py`)

| Piece | What it does |
|---|---|
| `download()` | If `manifest.json` already has a company, it **does not ask EDGAR again** (0 requests). `--refresh` asks again. If a company fails, it continues with the others but **does not write** the manifest. Sorted output, so the file is always identical. |
| `_frozen_refs()` / `_frozen_refs_flat()` | Read the manifest: grouped by company, or as one list. |
| `pretty()` | SEC HTML comes as one giant line. This writes indented copies to `raw/pretty/xom_fy2022_<accession>.html`; the accession in the name links each copy to its original. |
| `item_path(...)` | Where each chapter goes: `data/filings/xom/fy2022/item_7.txt`. |
| `extract()` | For each filing: read the HTML, turn it into text, cut out the two Items, write them. If one fails, it **deletes the old .txt** (so no stale file remains) and continues. |

Decision: **the manifest is the frozen list.** Downloading it once and reusing it makes everything reproducible
and fast. Before that, each run took ~10 s just because JPM forced reading 37 history pages.

## Step 2: cutting out the chapters (`extract.py`)

Like cutting two chapters out of a book with scissors, without taking the table of contents by mistake.

| Piece | What it does |
|---|---|
| `_parse(html)` | Reads the HTML as a tree of boxes inside boxes. Strict XML first, tolerant HTML parser as a fallback. |
| `_hidden(element)` | Is this box invisible? 10-Ks carry hidden data for machines (`ix:header`, `display:none`) that we do not want. |
| `html_to_text(html)` | Walks the tree and collects the visible text. Each paragraph or table row on its own line, cells separated by a space. Cleans odd spaces. |
| `find_item(text, item)` | Finds one chapter (the "longest span" rule, below). |
| `find_mdna_section(...)` | Plan B for JPM and XOM. |
| `extract_items(text)` | `find_item` for 1A and 7; if Item 7 is too short, plan B. |

**The "longest span" rule.** "Item 7" appears several times in a 10-K:

```
TOC:            "Item 7. Management's Discussion ... 35"   ← 1 line, up to the TOC's "Item 7A"
Real chapter:   "ITEM 7. MANAGEMENT'S DISCUSSION ..."      ← 40 pages, up to the real "Item 7A"
                (text, text, text...)
```

We try every occurrence, measure up to the next chapter's heading and keep **the longest**: the TOC always
loses, because it is short. The heading must also **start a line**, so "see Item 7 of this report" in the
middle of a sentence is not taken for it.

**The odd case of JPM and XOM.** Their "Item 7" is one sentence: "it is on pages 46-154". The real chapter is
later in the same document, under another heading ("Management's discussion and analysis", without "Item").
It is detected because Item 7 has fewer than 2,000 characters (`STUB_MAX_LENGTH`). Then `find_mdna_section`:

- looks for the real heading **after** the sentence that points to it;
- skips headings followed by "Overview 43" (that is a TOC);
- ends at "Management's Report on Internal Control";
- removes the heading repeated at the top of every page (~50 copies in JPM).

Getting there took two mistakes, and the check did not catch one of them (XOM started in its financial-section
TOC and the check still passed 303/303). It was found by reading the file. **A passing check is not proof.**

## Step 3: cutting into chunks (`chunk.py`)

| Piece | What it does |
|---|---|
| `Chunk` | One chunk: `chunk_id` (e.g. `xom-fy2022-7-0012`), company, year, Item, position and text. |
| `chunk_item(...)` | Cuts one chapter into chunks of 400 words; each one **repeats the last 60 words of the previous one**. |
| `load_chunks()` | Chunks of the 60 chapters, always in the same order. A missing `.txt` is an error. |

```
words:  0 ────────── 400
               340 ────────── 740
                         680 ────────── 1080
               └─60─┘    └─60─┘   ← the repeated part (overlap)
```

**Why repeat?** If an important idea falls on the cut ("...the risks of Russia | include sanctions..."), the
overlap keeps it **whole in at least one chunk**.

Decisions:

- **A chunk never mixes two chapters**, so we always know exactly which company and year it belongs to.
- **The `chunk_id` is always the same** for the same input: it is the label that joins a chunk with its vector.
- **No cutting at sentence ends, yet.** Simple version first; Task 8 measures whether it helps.
- **400 and 60 are starting values**, not truths. Task 8 tunes them with the retrieval eval.

## Step 4: each chunk's "address" (`embed.py`)

This is the core of RAG. An **embedding** is a list of 1,024 numbers that works like **coordinates on a map
of meanings**: texts about the same thing end up close on the map, even with different words. "War in Ukraine"
lands near "conflict with Russia" and far from "iPhone sales".

| Piece | What it does |
|---|---|
| `make_client()` | Connects to Voyage. Checks that `VOYAGE_API_KEY` is set (the client is created even without a key and would fail only at the first request) and turns on 5 automatic retries on 429/503/timeouts. |
| `estimate_tokens(text)` | Guesses what a text will cost: about 1 token per 4 characters. |
| `_embed(...)` | Sends the texts 128 at a time (`BATCH_SIZE`). **Before** each request it asks "would this take me over the cap?"; after it, it adds what Voyage billed. |
| `embed_documents(texts)` | Coordinates of the chunks (`input_type="document"`). |
| `embed_query(text)` | Coordinates of a question (`input_type="query"`). Questions and answers are written differently; Voyage treats them differently so that "what risks does XOM have?" lands near the paragraph that describes them. A mix-up does not fail, it only retrieves worse. |
| `_digest(chunks)` | The chunks' fingerprint: a sha256 that changes if **any letter** of any chunk changes. |
| `_write_atomic(...)` | Writes to a temporary file and renames it: never a half-written file. |
| `_load_partial` / `_save_partial` | Save and restore progress, like a video game's save point. |
| `_already_frozen(...)` | "Did I already do exactly this?" If so, a re-run spends nothing. |
| `embed_corpus(chunks)` | The whole job: resume from the save point, embed 1,280 chunks at a time saving after each group, write the 3 files at the end. |
| `load_embeddings()` | Reads the 3 files and checks they match each other (for Task 5). |

Decisions:

- **A cap of 5 million tokens per run.** The corpus uses ~1M (about $0.02, within the free tier). The cap
  exists so a bug (a loop, a repeated run) cannot spend silently.
- **Save points.** If a run is cut halfway, the next one continues where it stopped.
- **The fingerprint is the key.** Change the chunk size to 300: chunk `xom-fy2022-7-0012` still exists, but
  with other words, and its old vector would be **wrong without any error**. Retrieval would return chunks
  that do not say what their vectors claim. The digest catches it and starts over.
- **`truncation=False`**: an over-long text is an error, not a vector of half a chunk.
- **Frozen in git (~9 MB):** anyone who clones the repo gets exactly the same vectors without paying.

### What Voyage is

A **web service with embedding models**: a remote calculator. You send text, it returns numbers.

```
our code                                     Voyage (their servers)
────────                                     ──────────────────────
client.embed(["text 1", "text 2"],      ──►  voyage-4-lite reads each text
             input_type="document")           and computes 1,024 numbers per text
                                        ◄──  .embeddings = [[0.012, -0.08, ...],   ← 1,024 numbers
                                                            [0.031,  0.02, ...]]
                                              .total_tokens = 1,234                 ← what is billed
```

Nothing else comes back: no id, no "saved". Two different questions about storage:

1. **Does Voyage keep our vectors so we can search them later? No.** The embeddings API keeps no index for us;
   each call is independent. If `embeddings.npy` is lost, it has to be paid for again. Voyage's own docs say
   the embeddings are stored "in any database you choose". That is why the frozen files and Postgres exist.
2. **Does Voyage keep our text? By default yes, and it may train on it.** Checked on 2026-12-13 (FAQ updated
   2026-12-10, privacy policy of 2025-02-20): by default you grant a license "to train, improve, and otherwise
   further develop the Service". Opting out is a dashboard toggle (Organization → Terms of Service → "Opted
   Out"), which needs a payment method on file and an organization admin; it cannot be undone from the
   dashboard and covers only what is sent afterwards. With opt-out, inputs are discarded right after
   processing ("zero-day retention"). No retention period is published for the default case.

For this project the risk is low: the chunks are public SEC filings, and the agent's questions (which also go
to Voyage through `embed_query`) are about stocks, with no personal data. With private documents (contracts,
customer data), opting out before sending anything, or a local model, would be the first requirement.

### How a vector finds its chunk again: by position

Voyage knows nothing about `chunk_id`. It returns the vectors **in the order the texts were sent**: vector `i`
belongs to text `i`. (Checked in the installed SDK, voyageai 0.6.1: the API sends an `index` per vector, but
the SDK drops it and appends the vectors in the order they arrive.)

```python
new, tokens = _embed([c.text for c in todo], ...)   # texts sent in the order of `todo`
vectors = np.concatenate([vectors, new])            # appended in the same order
```

At the end `embed_corpus` writes the two files in the same order:

```
data/filings/chunks.jsonl                               data/filings/embeddings.npy
─────────────────────────                               ───────────────────────────
line 0: {"chunk_id": "aapl-fy2021-1a-0000", ...}  ◄──►  row 0: [0.012, -0.08, ...]
line 1: {"chunk_id": "aapl-fy2021-1a-0001", ...}  ◄──►  row 1: [0.031,  0.02, ...]
...                                                     ...
line 2239                                         ◄──►  row 2239
```

There are no ids inside the `.npy`: it is a 2,240 × 1,024 matrix, and a row's "name" is its position.

**Why freeze the chunks too?** If only the `.npy` were saved and the chunks were rebuilt with `load_chunks()`,
a change to `CHUNK_SIZE` or a re-extraction would shift them: row 12 would no longer belong to chunk 12, and
**nothing would fail**. Frozen together, the pair always travels together, and `load_embeddings()` checks
the counts, the dimension and the digest before returning them.

In Postgres (Task 5) the positional link disappears: each row of the table holds the chunk **and** its vector.
Order matters only on the way "Voyage → frozen files".

## Where Postgres comes in

Voyage **computes** coordinates. Postgres **stores and searches**. Two different jobs.

A file (`embeddings.npy`) cannot search. Postgres with the **pgvector** extension is a database that
understands vectors. Task 5 creates a table like this:

```
table chunks
┌─────────────────────┬────────┬──────┬──────┬────────────────┬──────────────────────┐
│ chunk_id            │ ticker │ year │ item │ text           │ embedding            │
├─────────────────────┼────────┼──────┼──────┼────────────────┼──────────────────────┤
│ xom-fy2022-7-0012   │ xom    │ 2022 │ 7    │ "In early..."  │ [0.012, -0.08, ...]  │
│ ...  2,240 rows                                                                     │
└─────────────────────┴────────┴──────┴──────┴────────────────┴──────────────────────┘
```

The vectors go into Postgres **from the frozen files, without calling Voyage**: if the database is lost, it is
rebuilt for free in seconds (the `rebuild` command).

### The path of a question

```
"What did XOM say about Russia in 2022?"
        │
        │ 1. embed_query  ──► Voyage (input_type="query")   ← the ONLY Voyage call in this step
        ▼
   [0.020, -0.07, ...]   the question's coordinates
        │
        │ 2. SQL to Postgres:
        │      SELECT chunk_id, text FROM chunks
        │      WHERE ticker = 'xom' AND fiscal_year = 2022        ← an ordinary SQL filter
        │      ORDER BY embedding <=> '[0.020, -0.07, ...]'        ← "distance" on the map
        │      LIMIT 10;
        ▼
   the 10 chunks closest to the question
        │
        │ 3. (Task 8) rerank ──► Voyage reorders them more carefully
        ▼
   handed to the agent, which answers citing company, year and Item
```

`<=>` is pgvector's **cosine distance** operator: how different the angle between two arrows is. Close to 0
means "about the same thing".

**A rule that cannot be broken: the question must go through the same model as the chunks.** voyage-4-lite and
voyage-4 coordinates are different maps; comparing a question from one with chunks from the other is like
looking for a Buenos Aires street on a map of Madrid. No error, just nonsense results. That is why
`embeddings.meta.json` records the model, and why, if Voyage ever retires voyage-4-lite, everything has to be
recomputed (about $0.02, but it has to be done).

**Is Postgres needed?** Honestly, with 2,240 chunks, no: computing the distance to all of them with numpy takes
about a millisecond. It was chosen in the design for three reasons:

1. **Filters** (company, year, Item) are natural in SQL.
2. **Hybrid search** (Task 7) uses Postgres full-text search, which finds exact words like "Sakhalin" that an
   embedding can miss, combined with the vectors in the same query.
3. **It is the industry setup**, and learning it is the plan's goal.

With millions of chunks Postgres would also use an index (HNSW) to avoid comparing against all of them; with
2,240 it is not needed.

## Three ideas that repeat everywhere

1. **Freeze.** HTML → manifest, text → `.txt`, vectors → `.npy`. Anything expensive, or that can change on the
   internet, is done once and kept. Same as the price CSVs: reproducible.
2. **Fail loudly.** 2 filings in a year, a 300-character Item, a missing file, chunks that do not match their
   vectors: all errors, never "carry on". A RAG that searches broken data does not fail: it **answers wrong,
   with confidence**.
3. **One offline check per step**, and read the output by hand too: the XOM mistake passed every check.

## What is left (plan tasks)

| # | Task | State |
|---|---|---|
| 1 | EDGAR download + manifest | done, committed |
| 2 | Extract Items 1A and 7 | done, committed |
| 3 | Chunking | done, committed |
| 4 | Embeddings with a token cap, frozen | code and offline check done; **real run pending** (`python -m filings.ingest embed`), not committed |
| 5 | Postgres + pgvector (compose on `127.0.0.1:5433`) and `rebuild` from the frozen files | next |
| 6 | Vector search + retrieval eval (questions labeled by a verbatim quote) | |
| 7 | Hybrid search: full-text + vectors, merged with RRF (k=60) | |
| 8 | Reranking with rerank-3-lite; tune chunk size and overlap | |
| 9 | `search_filings` tool for the agent, with citations | |
| 10 | End-to-end eval with an LLM judge | |
| 11 | Indirect injection through a planted chunk | |
| 12 | Docs (README, spec/plan sync) | |
