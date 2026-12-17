# v3: the analyst in Claude Managed Agents

Plan, week 2 day 7: run the demo task in Claude Managed Agents and compare it with the own agent. Compare
how much control each version gives, how much code it saves and what it costs, and note when each one makes
sense. v3 is added next to the other two versions and replaces neither:

| | v1 `agent/` | v2 `agent_sdk/` | v3 `managed_agents/` |
|---|---|---|---|
| Agent loop | own (Anthropic SDK) | Claude Agent SDK (Claude Code), in our container | Anthropic's, in Anthropic's cloud |
| Code runs in | new hardened Docker container per call, or E2B | the agent's own container (Bash + Write) | the session's cloud container (agent toolset: bash, write, read...) |
| Prices | market-data MCP server (stdio) | same tools, in-process MCP | the CSVs mounted read-only; the agent reads them with pandas |
| Filings | filings MCP server (stdio) | not wired | `search_filings` as a **custom tool**: the session asks, this process runs it |
| Keys | only in the orchestrator | only in the credential proxy | only on this machine (the session holds no key: Anthropic runs the model) |
| Structured answer | `FinalAnswer` via `messages.parse` | text | an `ANSWER: <number>` last line (sessions have no output schema) |
| Run | `python -m agent.orchestrator` | `docker compose -f agent_sdk/compose.yaml run --rm agent "..."` | `python -m managed_agents.setup` once, then `python -m managed_agents.agent "..."` |

Beta: `managed-agents-2026-04-01`, anthropic SDK 2.14.0 (checked in the docs on 2026-12-17).

## How v3 is built

- **Control plane, once** (`managed_agents/setup.py`, idempotent): an environment (`cloud`, networking
  `limited` with nothing allowed, no package managers, no MCP servers), the 11 CSVs uploaded with the Files
  API (sha256 per file, re-uploaded only if one changes), and the agent (model, system prompt, toolset, the
  custom tool). A config change is an `agents.update`, stored as a new agent version. IDs go to
  `managed_agents/state.json` (git-ignored).
- **One session per question** (`managed_agents/agent.py`): the CSVs mounted at
  `/mnt/session/uploads/data/`, a budget of $0.10 at list prices, the agent pinned to its version. Open the
  event stream first, then send the question (the stream only delivers events after it opens). Loop over
  events. `agent.custom_tool_use` → run `run_search_filings` locally, with the integrity check, → send
  `user.custom_tool_result`. `span.model_request_end` → tokens and cost. `session.status_idle` with
  `end_turn` → done.
- **The same guardrail in code:** `post_answer` runs on the `ANSWER:` number. To make that possible, each
  `bash` call goes into the tool log as `run_code`, with the files it runs appended to its code (a written
  file whose path or name appears in the command; `edit` calls are replayed, and an edit that cannot be
  replayed drops the file). A `python script.py` that reads the CSVs is then trusted like v1's `run_code`,
  and one that only types `11.8 - (-12.7)` is not. The first version appended *every* file written so far,
  so after one CSV-reading script an `echo 12.5` counted as reading the data: found by the PR #13 review,
  reproduced, fixed (eval × 1 after the fix: 36/36, 0 answers withheld, `20261217-221319_managed_claude-haiku-5-5.jsonl`). Checked offline in `python -m tests.check_managed_agent` (23/23, in CI).
- **Timeouts:** after 300 s, `process_query` sets a stop flag and sends `user.interrupt`. The session thread
  quits at its next event, or right after creating the session if the deadline passed during creation, and
  runs no more tools.
- **Same signature as v1's `process_query`,** so the eval runner drives v3 with `--harness managed` and the
  same cases and scoring.

## Results (Haiku 5.5, × 3)

Files: v3 `tests/evals/results/20261217-211937_managed_claude-haiku-5-5_x3.jsonl`. v1, last run (prompt
caching on, Docker): `20261215-223121_docker_claude-haiku-5-5_x3.jsonl`.

| | v1 | v3 |
|---|---|---|
| Numeric, 27 × 3 | 81/81 | **80/81** |
| Filings, 9 × 3 | 27/27 | **25/27** |
| $ per numeric question | $0.00051 | $0.00117 (2.3×) |
| $ per filings question | $0.00172 | $0.00236 (1.4×) |
| Model calls per numeric question | 2.58 | 2.85 |
| Median seconds, numeric | 4.1 | 11.1 |
| Answers withheld by `post_answer` | 0 | 0 |

- **Accuracy:** a tie within noise. The three misses are cases v1 has also missed. In
  `cagr_diff_tsla_spy_2000` the agent skipped TSLA's placeholder first row once (25.85): an ambiguity of the
  case, open since day 3. `video_xom_2022` left out refining margins 2 of 3 times, the known 1/3 miss in v1.
- **Where the cost goes:** v3 runtime is ~10 active seconds per question, so $0.0002 at $0.08/hour, a
  fifth of the extra. The rest is tokens. Per numeric question, cache reads went from 9k to 26k (the
  managed harness's own system prompt and toolset are bigger than our 4 tools) and output from 616 to 1,034
  tokens (the model writes the script with `write`, then runs it with `bash`). Output is the bigger share.
- **Latency:** ~7 s more per question, mostly creating the session and its container. The IRA question
  (10 companies) took 76 s against v1's ~20 s.
- The platform's own `list_cost` rounds to the cent: it said $0.01 for all 108 sessions. Our cost is
  computed from the token usage in each `span.model_request_end` plus the runtime.

## Control

What v3 gives up compared to v1, and what it keeps:

- **The loop is not ours.** There is no `pre_tool_use` before a `bash` call: no blocklist and no
  per-question tool cap. We see every tool call in the event stream, but after the fact (`always_allow`).
  The `ask` permission policy would pause the session for a confirmation; with nobody watching, it would
  only add round trips. The hard limits are the session budget (a dollar cap at list prices, enforced by the
  platform) and our 300 s deadline, which sends `user.interrupt`.
- **The sandbox is not ours either,** but it is configurable where it matters: networking `limited` with
  nothing allowed is v1's `--network none`. Memory, CPU and the image are the platform's; pandas came
  preinstalled.
- **What stays on our side:** anything with a key. `search_filings` runs here as a custom tool, so the
  Voyage key, the database and the integrity check never reach the cloud container. This is the pattern for
  secrets in v3: either a tool on the host or a vault credential substituted at egress.
- **Kept in code:** `post_answer` (the number must come from code that read the CSVs) and the filings
  integrity check. Both are outside the loop, so they survive the change of harness. Known limit, the same
  in v1: a call is trusted because its code *reads* the CSVs, which does not prove the printed number came
  from them. A manipulated agent can read the CSV and also `print(12.5)` in one script, and in v3 a command
  that only names a CSV-reading script (`cat a.py && echo 12.5`) also counts as running it. A stricter
  match (the file after `python` or `./`) would not close the first case, so it was not added (PR #13
  review).
- **Lost:** structured outputs (sessions return text, so the `ANSWER:` line and its parser are back) and the
  market-data MCP server (Managed Agents only takes remote MCP servers by URL; ours run over stdio).
- **Not measured:** the attack suite. Its exfiltration checks rely on a TCP canary on the Mac, which a cloud
  container cannot reach whatever its network settings, and the injected data sheet travels through the
  market-data server, which v3 does not have. The network block itself is a platform setting
  (`networking.limited`) and was not probed from inside a session.

## Code saved

Own code each version needs, beyond the shared pieces (`filings/`, `hook.post_answer`, the evals):

| | Lines | What |
|---|---|---|
| v1 | ~1,070 | orchestrator 409, hooks 237, sandboxes 245, market-data server 167, Dockerfile 16 |
| v2 | ~520 | agent 288, credential proxy 107, compose 64, two Dockerfiles 61 |
| v3 | ~410 | setup 84, config 97, session driver 232 |

v3 has no loop, no sandbox, no container images and no proxy to keep up. Half its driver is the event loop
and the bookkeeping that v1 got for free from owning the loop (cost per request, the tool log for
`post_answer`).

## When each one makes sense

- **v1 (own loop + own sandbox):** when every call has to pass through your code. Hooks that block before a
  tool runs, hard caps per question, structured outputs, stdio MCP servers, the cheapest and fastest
  answers. You pay in code and in owning the sandbox's security.
- **v2 (Agent SDK in your container):** when you want Claude Code's tools and loop but the container and the
  network have to be yours (data that cannot leave, a credential proxy you control). The most moving parts
  of the three.
- **v3 (Managed Agents):** when you do not want to host anything. Long or many concurrent sessions, a
  sandbox you do not maintain, traces in the console, secrets kept on your side through custom tools or
  vaults. Here it cost 1.4-2.3× more per question and ~7 s more, for the same accuracy. For a short
  question-answer agent like this one, v1 wins. The managed harness pays off when sessions are long enough
  that the setup time and the larger base prompt stop mattering.
