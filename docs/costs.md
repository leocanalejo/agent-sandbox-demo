# Costs (week 3 day 5)

## Step 1: prompt caching

### The idea

On every turn the orchestrator sends the whole request again: tools (~2,200 tokens), system prompt (~490),
and the conversation so far. Most of it is identical to the previous request. A `cache_control` marker
tells the API "store everything from the start up to here"; on the next request, if the beginning is
identical up to that marker, the API reads it from the cache instead of processing it again.

Prices (checked 2026-12-15, as multiples of the input price): writing to the cache costs 1.25x with the
default 5-minute TTL (2x with the 1-hour one), reading costs 0.1x on Haiku 5.5 (0.05x on Sonnet 5.5).
Every read renews the 5 minutes. Minimum cacheable prefix on Haiku 5.5: 512 tokens. Caching pays off as
soon as the same prefix is sent twice within 5 minutes (1.25 + 0.1 = 1.35x vs 2x).

### What changed

- `agent/hook.py`: `request_cost(model, usage)`, a pure function. The API splits the prompt in three:
  `input_tokens` (uncached only: with caching on it is ~7 tokens), `cache_read_input_tokens` and
  `cache_creation_input_tokens`. Each is priced at its multiplier; 1-hour writes are taken from
  `usage.cache_creation`. The long-context tier (Haiku 5.5: 5x above 100K prompt tokens) still counts all
  three. Until now every prompt token was priced at 1x (harmless: nothing was cached). `QueryState.tokens`
  sums the four kinds per question and the eval JSONL records them.
- `agent/orchestrator.py`: `cache_args()`, used in `messages.parse`, with two breakpoints:
  1. On the system prompt (sent as a list of one text block, because a plain string cannot carry
     `cache_control`). The API renders tools before system, so this caches tools + system, the part shared
     by every question.
  2. Request-level `cache_control`, which the API places on the last block of `messages`, so it moves
     forward each turn and the next turn of the same question reads the whole conversation so far.
     `parse()` has no `cache_control` parameter in SDK 2.14.0 (`create()` does), so it goes in
     `extra_body`, which is merged into the request JSON as is.

  Both are needed: with only the automatic one, question 2 would not reuse question 1's prefix, because the
  API only finds what was stored at a marker, and question 1's marker sat after its own (different) text.
- `PROMPT_CACHE=on|off` (default on) to measure with and without it using the same code.

```
turn 1: [tools][system]● [question]●                        ● = breakpoint
turn 2: [tools][system]● [question][tool_use][tool_result]●
        └──── read from the cache (0.1x) ─┘└─ new, written (1.25x) ─┘
```

### Results (full eval × 3, Haiku 5.5, Docker)

Prediction written before running: numeric ~$0.0007/run (−40 to −50 %), filings ~−30 %, same accuracy and
turns.

| | v4, no cache | with cache | change |
|---|---|---|---|
| Numeric | 81/81, $0.00130/run, 2.58 turns | 81/81, **$0.00051**, 2.58 turns | **−61 %** |
| Filings | 26/27, $0.00232/run, 2.22 turns | 27/27, **$0.00172**, 2.26 turns | **−26 %** |

Files: `tests/evals/results/20261215-215319_docker_claude-haiku-5-5_x3.jsonl` (v4) and
`20261215-223121_docker_claude-haiku-5-5_x3.jsonl`. 0 answers withheld. The filings 27/27 is noise (the v4
miss was the model leaving out refining margins, unrelated to cost).

Average tokens per run with the cache:

| | uncached | read | written | output |
|---|---|---|---|---|
| Numeric | 7 | 9,067 | 910 | 616 |
| Filings | 7 | 13,112 | 9,163 | 892 |

Numeric beat the prediction: almost everything is the shared prefix, read at 0.1x. Filings gains less, as
predicted: a search result (~3,500 tokens per search) is written at 1.25x and read at most once or twice
before the question ends.

### When caching does not pay

- The last turn of a question writes its new tail and nobody reads it: 0.25x extra on ~1,000 tokens
  (~$0.000025 per question; ~$0.0001 with a search result). Irrelevant next to the ~$0.0008 saved.
- A pause of more than 5 minutes in the chat: the prefix is written again (~2,900 tokens at 1.25x,
  ~$0.0001). The 1-hour TTL (2x per write) does not pay with a prefix this small.
- One request with a big prompt that is never repeated, e.g. long context run once: 1.25x for nothing.
  But `strategies.py` runs the 3 repetitions of a case in a row, so ×3 would cost 1.25 + 0.1 + 0.1 = 1.45x
  instead of 3x (~−50 %; ~$0.26 less per 3 runs of the IRA question). Not re-measured. The real case where
  it shines is long context with follow-up questions on the same documents, which narrows day 3's "long
  context costs ~20x RAG" (measured without cache).

Rule: caching pays when the same prefix is sent twice or more within 5 minutes; it depends on the usage
pattern, not on the size.

### Checks

`python -m tests.check_filings_tool`: 49/49 (7 new cost cases: no cache, read, 5-minute and 1-hour
writes, `None` fields, the long tier counting cached tokens, tokens summed by kind).

## Step 2: the judge in a Message Batch

### The idea

The Message Batches API takes many requests at once and answers within 24 hours (usually minutes) at half
price, input and output. Each request carries a `custom_id`; results come back in any order and are matched
by it; each one is `succeeded`, `errored`, `canceled` or `expired`. Results stay available for 29 days.

A batch request is single-shot: there is no tool loop inside it. The agent is a loop (each turn depends on
the previous tool result) and someone is waiting for its answer, so the agent itself cannot be batched. The
filings judge can: one call per answer, nobody waiting, graded after the run.

### What changed

- `tests/evals/judge.py`: `judge_request(answer, points)` builds the parameters, shared by the online call
  and the batch (same prompt; `--check` validates both). `submit_batch` (validates each `custom_id`:
  letters, digits, `-`, `_`, up to 64), `wait_batch` (asks every `BATCH_POLL_SECONDS` = 60 s and prints
  elapsed time and the request counts; gives up after `MAX_BATCH_WAIT` = 2 h), `batch_verdicts` (matched by
  `custom_id`; a request that did not succeed gets its reason: `errored (invalid_request_error)` is a bug in
  the request, other errors are marked retryable, plus `expired`, `canceled`, "no result"). The client has
  `timeout=60` (the 2.5-hour hang of 2026-12-15).
- `tests/evals/run_evals.py`: `score_text()` (the judge's part of the score, used online right away and by
  the batch later). `--batch-judge`: filings records are written as they finish, as before, with
  `"judge": "pending"` and `ok: false`; at the end one batch goes out (`custom_id` = `<case>-r<run>`), its
  id is saved in the records **before waiting**, and the file is rewritten with the verdicts
  (`"judge": "batch"`). A request that did not succeed fails closed with the reason in `error`
  (`judge batch: expired`). If the wait runs out or the process dies, `--finish-judge <file>` collects the
  saved batch (or submits one if there is no id).
- `python -m tests.check_judge_batch`: 23 offline checks with a fake client (same request as online, id
  validation, waiting and giving up, every result kind out of order, rewriting the file, resuming without
  resubmitting, staying pending on timeout, `score_text` failing closed).

### Result (filings cases × 1, Haiku 5.5, Docker)

9/9, all judged by the batch (`20261216-180055_docker_claude-haiku-5-5.jsonl`). The batch took 2 minutes
(9 requests); judge $0.0006 at half price, against $0.0177 for the agent itself. The money saved is
negligible here (the judge is ~3 % of a filings run): the point is the pattern, separating generating
from grading, which pays off when grading is large (many cases, a bigger judge model) and nobody waits.
Online judging stays the default: it adds no wait.
