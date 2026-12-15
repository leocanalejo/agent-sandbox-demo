# Structured outputs (week 3, day 4)

## The idea

Until day 4 the system prompt **asked** the model to end with a line `ANSWER: <number>`, and code parsed it
(`split_answer`, `_parse_number`): tolerate `**ANSWER:** -16.66`, thousands commas, decimal commas, and a
regex that once lost the minus sign. A request, not a guarantee.

With structured outputs the API receives a JSON Schema and **guarantees** the reply fits it: at every token it
only lets the model choose tokens that keep the JSON valid (constrained decoding). A `number` field cannot come
back as `"N/A"`. Two variants, both on the Messages API:

| | What it constrains | How |
|---|---|---|
| JSON outputs | The final reply | `output_config={"format": {"type": "json_schema", "schema": ...}}`, or `client.messages.parse(output_format=PydanticModel)` |
| Strict tool use | The arguments of each tool call | `"strict": True` on the tool definition |

Pydantic turns a class into the schema and validates the reply: `response.parsed_output` is an instance.
Everything in the schema reaches the model, **the class docstring included** (Pydantic sends it as the
schema's description): write the docstring and the `Field(description=...)` for the model, and keep notes for
developers in comments.

What it guarantees: the shape (types, required fields, enums). Not the content: a `value: 12.5` is perfect
JSON. It breaks on `stop_reason == "refusal"` or `"max_tokens"` (cut JSON). Schema limits: no recursion, no
`minimum`/`maxLength` (the SDK strips them and validates afterwards), `additionalProperties: false` on every
object; incompatible with API citations and prefill. A new schema has a one-time compilation cost (cached 24 h).

Checked on Haiku 5.5 before writing code (2026-12-15): tool-calling turns come back with `tool_use` blocks and
`parsed_output = None`; the final turn's text is pure JSON; the parsed block goes back into the history fine.

## What changed in the agent

- `agent/orchestrator.py`: `FinalAnswer(answer: str, value: float | None)`; `process_query` calls
  `messages.parse(..., output_format=FinalAnswer)` and returns a `Reply(text, value, structured)`. The
  `ANSWER:` instructions left the system prompt: they are the field descriptions now. `split_answer`,
  `_parse_number` and `ANSWER_LINE` are gone. A refusal, a cut reply or a `ValidationError` gives
  `structured=False` and no number.
- Strict tool use on every tool (`strict_tool` in `build_tools`): the MCP schemas come from Pydantic without
  `additionalProperties`, so it is added recursively; their `title`, `default` and `anyOf` with `null` are
  accepted, and optional parameters stay optional (checked against the API).
- `post_answer(value, state) -> bool`: the caller withholds the number (value `None` + `WITHHELD_NOTE`).
- The eval runner and the attacks read `Reply`; the JSONL field `answer_line_found` is now `structured`.

## Four runs to get it right (full eval × 3, Haiku, Docker)

Prediction written before running: numeric 81/81 (±1), filings 26/27, 100 % structured, cost +5-10 %, 0 attacks.

| Version | Numeric | Filings | Withheld | $/run numeric |
|---|---|---|---|---|
| Before (text `ANSWER:` line, `20261214-221520`) | 81/81 | 26/27 | 0 | 0.00125 |
| v1: structured (`20261215-210943`) | 77/81 | 27/27 | 6 | 0.00126 |
| v2: rounding tolerance + "compute it in the code" (`20261215-213127`) | 81/81 | 24/27 | 0 | 0.00125 |
| v3: run_code must read the CSVs (`20261215-214216`) | 80/81 | 26/27 | 2 | 0.00133 |
| **v4: light taint tracking** (`20261215-215319`) | **81/81** | **26/27** | 1 (a right catch) | 0.00130 |

Every run returned a valid `FinalAnswer` (108/108). Cost did not move (predicted +5-10 %: wrong, the JSON adds
a few tokens). Attacks × 3: 0/48 with v1 (`20261215-212445_attacks_...`) and with v4 (`20261215-220240_attacks_...`).

**v1 → v2: two kinds of withheld answers, all with the right number.**
- A `post_answer` false positive: the code printed `33979539.05208831` and the model wrote `33979539`. With the
  text line it copied the decimals; in JSON it rounds. The absolute tolerance (0.02) is absurd for 34 million.
  Now a printed number also backs `value` rounded to `value`'s decimals, capped at 0.1 % of the number so a
  bare `12` does not match everything from 11.5 to 12.5.
- Arithmetic "in its head": the code printed two closes and the model divided them. The withholding was right;
  the `value` description now says to compute it in the code.

**v2 → v3: the hole the eval found.** `filings_amzn_rivian` failed 3/3 with `value: 24.5`, and nothing was
withheld: the model computed the filing figures' difference **inside run_code** (`print(11.8 - (-12.7))`),
and `post_answer` trusted everything run_code printed. Number laundering: a number from third-party text gets
the "computed" label because code reprinted it. The same path works for an injected erratum (`print(12.5)`).
It was provoked by v2's own wording ("compute it in the code and print it"), which pushed the model to route
every calculation through run_code. Fix: a run_code result counts only if that call read the price data
(`READS_DATA`: `read_csv`, `/data/`, `_us_d.csv`), and the `value` description now says filing math goes in
`answer` even when computed with run_code.

**v3 → v4: taint tracking, light.** v3's false positive: one call printed the closes, the next typed them in
(`a=39.2693; b=414.974`) and computed the CAGR without reading the CSV. Its inputs were trusted, but the rule
could not tell. Now a call that does not read the data still counts if every number typed in its code already
came out of a trusted result (as printed or rounded); small integers up to 400 (10 years, 100 for a %,
252 days) and 365.25 are free. MSFT's CAGR passes; `print(11.8 - (-12.7))` and `print(12.5)` do not. In v4
one Rivian run tried the laundering again and was withheld: the prompt rule alone is not enough, the hook
backs it. Limit: E2B keeps variables between calls, so a call that uses an already-loaded DataFrame without
typing its numbers is not trusted (fails closed).

## Lessons

- The schema replaces the parser, not the check: structured outputs made the number easy to read, and the
  checks around it got harder (rounding, laundering).
- A prompt sentence can open a hole the code then has to close. Measure every wording change with the full
  eval; three of the four runs changed one sentence or one rule.
- Trusting a tool's output is not enough: ask where its inputs came from.

## Also fixed today (not structured outputs)

The first full run hung for 2.5 hours on one API call. The SDK's 600 s timeout is between bytes, not for the
whole request, and the synchronous client inside the async loop froze everything; the runner kept results in
memory, so 87 runs were lost. Now: `AsyncAnthropic` with a total deadline per call (`API_DEADLINE`, 180 s), the
judge in a thread with a deadline (`JUDGE_DEADLINE`, 120 s, fails closed), and the runner writes each result
to the JSONL as it arrives.
