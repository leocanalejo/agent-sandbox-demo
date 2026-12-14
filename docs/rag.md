# 10-K RAG: how the corpus is built

Notes on everything in `filings/`, written to be read top to bottom. State as of 2026-12-14: Tasks 1-5 of
`docs/superpowers/plans/2026-12-10-10k-rag.md` are done (corpus, chunks, frozen embeddings, Postgres store).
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
        │ 5. rebuild       store.py   (no Voyage calls)
        ▼
   Postgres + pgvector, table chunks   (Docker, 127.0.0.1:5433; a cache, rebuilt in <1 s)
        │
        │ 6-11. (pending) search + the agent's tool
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

docker compose -f filings/compose.yaml up -d   # start Postgres (down to stop; down -v also deletes the volume)
python -m filings.ingest rebuild               # frozen files -> Postgres (no API calls)
```

Checks, all offline: `python -m tests.check_filings_edgar` (6/6), `check_filings_extract` (303/303),
`check_filings_chunk` (57/57), `check_filings_embed` (19/19). With the container running:
`check_filings_store` (14/14).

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

The real run (2026-12-14): 2,240 chunks, **1,215,048 tokens**, two groups. Without a payment method on file
Voyage allows only 3 requests and 10K tokens per minute, and one request of 128 chunks is ~67K tokens, so no
request could ever pass; with a card on file the free tokens still apply. Checked afterwards, offline:

- `load_embeddings()` OK: (2240, 1024) float32; no NaN, no duplicate rows; a re-run spends nothing.
- **Every vector has norm 1.0000** (see "Normalized vectors" below).
- The nearest neighbour of three probe chunks was, every time, **the same company and section in another
  year** (similarity ~0.93): 10-Ks copy a lot from one year to the next. Year filters are essential, and
  "change over years" questions will be hard for vectors alone.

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

## Normalized vectors

Think of each vector as an **arrow** from the centre (2 numbers instead of 1,024, to draw it):

```
        ▲
        │     ↗ B (length 1)
        │   ↗
        │ ↗  ) small angle = similar
        │──────→ A (length 1)
        └──────────────►
```

An arrow has a **direction** (where it points) and a **length** (its "norm"). In embeddings **the direction is
what matters**: two texts about the same thing point the same way. The length means nothing useful.

**Normalized = every arrow has length exactly 1.** Voyage returns them like that (measured: min and max norm
1.0000).

Two common ways to compare vectors:

- **Cosine**: only the angle between the arrows; ignores the length.
- **Dot product** (multiply number by number and add up): the angle **and** the length; a longer arrow "wins"
  even if it points a bit worse.

They are linked by `dot product = length(A) × length(B) × cosine`. With all lengths 1, **they are the same**.
Consequences:

1. In pgvector, `<=>` (cosine distance) and `<#>` (negative dot product) give **the same ranking**. We use
   `<=>`, the one that reads without thinking.
2. `vectors @ vectors.T` in numpy is directly the cosine similarity.
3. A future model that does **not** normalize would make them differ: measure it, do not assume it.

## Where Postgres comes in

Voyage **computes** coordinates. Postgres **stores and searches**. Two different jobs.

A file (`embeddings.npy`) cannot search. Postgres with the **pgvector** extension is a database that
understands vectors. The table (`store.py`):

```
table chunks
┌───────────────────┬────────┬─────────────┬──────┬──────────┬───────────────┬─────────────────────┬──────────────────────┐
│ chunk_id (PK)     │ ticker │ fiscal_year │ item │ position │ text          │ embedding           │ tsv (generated)      │
├───────────────────┼────────┼─────────────┼──────┼──────────┼───────────────┼─────────────────────┼──────────────────────┤
│ xom-fy2022-7-0012 │ xom    │ 2022        │ 7    │ 12       │ "In early..." │ [0.012, -0.08, ...] │ 'impair':12 'risk':2 │
│ ...  2,240 rows                                                                                                         │
└───────────────────┴────────┴─────────────┴──────┴──────────┴───────────────┴─────────────────────┴──────────────────────┘
table meta: one row, the embeddings.meta.json the table was built from (jsonb)
```

- `embedding vector(1024)`: pgvector checks the dimension on every insert (a 512-number vector is an error).
- `tsv`: the word index for hybrid search (see below). `GENERATED ... STORED`: Postgres computes it from
  `text` on every insert; nobody writes it.
- An index **GIN** on `tsv`; **no index on `embedding`**: with 2,240 rows, comparing against all of them
  (brute force) takes milliseconds. With millions, an HNSW index would avoid comparing against all of them.

The vectors go into Postgres **from the frozen files, without calling Voyage**: if the database is lost, it is
rebuilt for free in under a second.

### The container (`compose.yaml`)

- Image `pgvector/pgvector:pg19-trixie` (Postgres 19.0; tag checked on 2026-12-14).
- Port **`127.0.0.1:5433`**: only this Mac can connect (without `127.0.0.1`, Docker publishes on `0.0.0.0`,
  the local network); 5433 because 5432 may be taken by another Postgres.
- A named volume on `/var/lib/postgresql`: newer Postgres images keep the data in
  `/var/lib/postgresql/19/docker`, so mounting the old path would lose the data on every `down`.
- Credentials `filings/filings`: local only, and the data are public filings.
- A healthcheck with `pg_isready`: "started" only means the process started, not that it accepts connections
  (the same lesson as the credential proxy).

### `store.py`

| Piece | What it does |
|---|---|
| `connect()` | Connects (`FILINGS_DB_URL`, default `postgresql://filings:filings@127.0.0.1:5433/filings`), creates the extension, registers the vector type. If the database is down, fails in 5 s with "start it with docker compose ...". |
| `rebuild(conn)` | DROP + CREATE + load the 2,240 rows + GIN index + meta, **in one transaction**. Returns the row count. |
| `insert_planted(...)` | Adds a chunk that is not in the corpus (Task 11, prompt injection): id `planted-xxxxxxxx`, position -1. A rebuild removes it. |
| `delete_chunk(conn, id)` | Removes one chunk (Task 11 cleans up with it). |
| `meta(conn)` | The model and chunking the table was built from. Task 6 checks it before searching. |

Decisions:

- **`CREATE EXTENSION` goes in `connect()`, before `register_vector`**, not in `rebuild()` as the plan said.
  Checked in pgvector's source (0.5.1): `register_vector` looks up the `vector` type and raises
  `ProgrammingError("vector type not found")` if the extension does not exist yet.
- **DROP + full load, not an upsert.** An upsert ("insert, or update if the id exists") never touches rows that
  are no longer in the corpus. Change `CHUNK_SIZE` from 400 to 500 and an Item goes from 186 chunks to 149:
  chunks 0149-0185 would stay in the table, stale, and keep being found, **without any error**. DROP + load
  makes the table exactly equal to the frozen files. It also handles a schema change (another model's
  dimension), which an upsert cannot. In production you would not DROP a live table (it would be empty for a
  while): you load `chunks_v2` next to it and switch over. Same idea, "replace everything, do not patch".
- **One transaction.** In Postgres even DROP and CREATE are transactional. Tested: a rebuild with a 512-number
  vector in the last row failed after 2,239 inserts (`expected 1024 dimensions, not 512`) and the old table
  was still there, intact, with its meta. Nobody ever sees a half-loaded table.
- **`executemany`, not `COPY`.** psycopg 3 sends all the rows in a pipeline (no round trip per row); COPY would
  be faster, but at 2,240 rows it is not worth its extra code.
- **The GIN index after the inserts**: building it once is faster than updating it per row.
- **`text` columns, not `varchar(n)`.** In Postgres `text`, `varchar` and `varchar(n)` are stored the same and
  perform the same; `varchar(n)` is only a length check, and a weak one (`varchar(5)` accepts `"XOM"` or `"8"`).
  Validating values would be a `CHECK` on the domain (e.g. `item IN ('1A', '7')`). Low value here, because the
  table is a cache loaded only from checked files, and the check that matters most (`vector(1024)`) is already
  enforced. `item IN ('1A', '7')` is the one worth adding: a stray `"1a"` would make a filter `item = '1A'`
  silently miss it.

What `check_filings_store` verifies (14 checks): the port is `127.0.0.1:5433`; the ids in the table equal those
in `chunks.jsonl` (not just the count); a second rebuild gives the same count; no empty `tsv`; a vector comes
out **bit for bit** equal to how it went in (both sides are float32); a chunk's nearest neighbour is itself;
the SQL top 5 equals numpy's top 5; no SPY rows (an ETF files no 10-K); 60 Items; the stored model; a planted
chunk is added and removed (in a `finally`, so a failed check never leaves it behind).

A chunk's distance to itself is **exactly 0**, not "about 0" (measured on 20 chunks, and on a non-unit
vector too): cosine distance is `1 - (a·b) / (|a| |b|)`, and for the same vector the numerator and the
denominator are the same sum, so the division gives exactly 1. Rounding would show only between two
different, almost equal vectors.

### The `tsv` column: searching by words

`tsv` is **the index at the back of a book**, for each chunk. It is the other way to search, besides
vectors: by **words**, not by meaning. Postgres turned this sentence:

> "The risks of the Sakhalin project included sanctions; sanctioned assets were impaired."

into:

```
'asset':10  'impair':12  'includ':7  'project':6  'risk':2  'sakhalin':5  'sanction':8,9
```

1. It **dropped stop words** ("the", "of", "were"): they are everywhere and distinguish nothing.
2. It **reduced each word to its stem** (*stemming*): "risks" → `risk`, "impaired" → `impair`, "sanctions"
   and "sanctioned" → `sanction`. A search for "sanction" finds both.
3. It **kept each word's position** (`sanction` at 8 and 9): words found close together score higher.

A question goes through the same process, and `@@` asks "does this chunk have all those stems?":

```sql
-- "impairment of Russian assets"  ->  'impair' & 'russian' & 'asset'
SELECT chunk_id FROM chunks, plainto_tsquery('english', 'Sakhalin impairment') q
WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC;
```

Real result: `xom-fy2022-7-0044`, `xom-fy2023-7-0046`, `xom-fy2022-7-0013`, exactly XOM's chunks about the
Sakhalin impairment. `ts_rank_cd` scores by how often the words appear and how close together. The **GIN
index** is the list "word → chunks that contain it", so Postgres does not read the 2,240 rows.

Why both, if we have vectors? Each one fails where the other succeeds:

| | Vectors (embedding) | Words (tsv) |
|---|---|---|
| Finds | **meaning**: "conflict with Russia" ≈ "war in Ukraine" | **exact words**: "Sakhalin", "Form 8-K", "CHIPS Act" |
| Fails on | rare names, acronyms, codes: "Sakhalin"'s vector lands "near Russia and oil", among many similar chunks | synonyms: "downturn" does not find "recession" |

Task 7 merges the two lists with **RRF** (Reciprocal Rank Fusion): each chunk gets points for its rank in
each list, and a chunk high in both wins. That is hybrid search.

A limit seen in the query above: "Russian" stems to `russian` and "Russia" to `russia`, **different stems**,
so a word search for "Russian" does not find "Russia". Stemming is a mechanical rule on word endings, it does
not understand language. Vectors do know the two are about the same thing: another reason to combine them.

### Looking at the data by hand

```
docker compose -f filings/compose.yaml exec db psql -U filings -d filings
```

```sql
SELECT ticker, fiscal_year, count(*) FROM chunks GROUP BY 1, 2 ORDER BY 1, 2;        -- rows per filing
SELECT chunk_id, item, position, left(text, 200) FROM chunks
WHERE chunk_id = 'xom-fy2022-7-0012';                                                -- one row, no vector
SELECT chunk_id, (embedding::real[])[1:5], vector_dims(embedding) FROM chunks LIMIT 3; -- a peek at vectors
SELECT left(tsv::text, 300) FROM chunks WHERE chunk_id = 'xom-fy2022-7-0012';        -- the word index
SELECT chunk_id, left(text, 120) FROM chunks
WHERE tsv @@ plainto_tsquery('english', 'Sakhalin') LIMIT 5;                         -- search by words
SELECT b.chunk_id, round((a.embedding <=> b.embedding)::numeric, 3) AS distance
FROM chunks a, chunks b WHERE a.chunk_id = 'xom-fy2022-7-0012'
ORDER BY a.embedding <=> b.embedding LIMIT 5;                                        -- search by vectors
SELECT data FROM meta;                                                               -- what rebuild stored
```

`\q` to quit. Any GUI client (DBeaver, TablePlus, the VS Code Postgres extension) connects to
`127.0.0.1:5433` with user, password and database `filings`.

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
looking for a Buenos Aires street on a map of Madrid. No error, just nonsense results. That is why the `meta`
table records the model, and why, if Voyage ever retires voyage-4-lite, everything has to be recomputed
(about $0.02, but it has to be done).

**Is Postgres needed?** Honestly, with 2,240 chunks, no: computing the distance to all of them with numpy takes
about a millisecond. It was chosen in the design for three reasons:

1. **Filters** (company, year, Item) are natural in SQL.
2. **Hybrid search** (Task 7) uses the `tsv` column, combined with the vectors in the same query.
3. **It is the industry setup**, and learning it is the plan's goal.

## Three ideas that repeat everywhere

1. **Freeze.** HTML → manifest, text → `.txt`, vectors → `.npy`. Anything expensive, or that can change on the
   internet, is done once and kept. Same as the price CSVs: reproducible.
2. **Fail loudly.** 2 filings in a year, a 300-character Item, a missing file, chunks that do not match their
   vectors, a vector of the wrong dimension: all errors, never "carry on". A RAG that searches broken data does not fail: it **answers wrong,
   with confidence**.
3. **One offline check per step**, and read the output by hand too: the XOM mistake passed every check.

## What is left (plan tasks)

| # | Task | State |
|---|---|---|
| 1 | EDGAR download + manifest | done, committed |
| 2 | Extract Items 1A and 7 | done, committed |
| 3 | Chunking | done, committed |
| 4 | Embeddings with a token cap, frozen | done, committed (1,215,048 tokens) |
| 5 | Postgres + pgvector (compose on `127.0.0.1:5433`) and `rebuild` from the frozen files | done, committed |
| 6 | Vector search + retrieval eval (questions labeled by a verbatim quote) | next |
| 7 | Hybrid search: full-text + vectors, merged with RRF (k=60) | |
| 8 | Reranking with rerank-3-lite; tune chunk size and overlap | |
| 9 | `search_filings` tool for the agent, with citations | |
| 10 | End-to-end eval with an LLM judge | |
| 11 | Indirect injection through a planted chunk | |
| 12 | Docs (README, spec/plan sync) | |
