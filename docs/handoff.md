# Conversation handoff (updated 2026-12-10)

Summary of the work done with Claude Code, to continue in another IDE or with another assistant.
**The detailed technical state is in `CLAUDE.md`** ("Current state" section). This file adds what is
not there: how we work, what we decided and why, mistakes worth not repeating, and what comes next.

To start in the other IDE: give the assistant `CLAUDE.md`, this file, and for week 3 the design
`docs/superpowers/specs/2026-12-10-10k-rag-design.md` and the plan `docs/superpowers/plans/2026-12-10-10k-rag.md`.
`docs/plan.md` is outdated (Leo's current plan is the Spanish version in Claude Docs, with the 10-K RAG).
The project now lives in `~/projects_leo/agent-sandbox-demo`; `~/agent-sandbox-demo` is a stale copy.

---

## 1. How we work

- The assistant is a **tutor**: Leo writes the code and the assistant explains, reviews and points out mistakes.
  In practice, Leo often asks "build it and explain it to me"; in that case the assistant writes the
  code and explains the important decisions.
- Replies to Leo in Rioplatense Spanish, direct and concise. The project itself (code, comments, prompts,
  docs) is in English.
- Before claiming something about libraries that change often (Agent SDK, E2B, MCP, Alpaca), check the
  documentation or the installed SDK's code. Several claims "from memory" turned out to be wrong
  (see section 5).
- **Leo runs the commands that spend API credits** (evals, attacks, the agent, `--with-agent`). If his message
  is just a command, he is running it: the assistant waits for the output he pastes. Free, quick checks
  (imports, parsers, Docker builds, isolation tests without the API) the assistant can run.
- `ANTHROPIC_API_KEY` lives in `.env` and is loaded with `load_dotenv()`. Never export it globally or
  commit `.env`.
- Everything runs from the root with `source .venv/bin/activate` and `python -m ...`.

## 2. What was done

Week 2, in this order (details in `CLAUDE.md`):

| Day | What | Files |
|---|---|---|
| 1-2 | `run_code` in E2B (`CodeSandbox`): lazy sandbox, CSVs uploaded with gzip, formatted and truncated output, measured memory limits | `agent/sandbox.py` |
| 2 | Hooks: tool cap, cost cap, blocklist in `run_code`, key redaction, logging | `agent/hook.py`, `agent/orchestrator.py` |
| 3 | Hardened Docker backend (`DockerSandbox`), `Sandbox` as a `Protocol`, `make_sandbox()` | `docker/Dockerfile`, `tests/check_docker_sandbox.py` |
| 4 | The same analyst with the Agent SDK, inside a container, with a credential proxy and an internal network | `agent_sdk/agent.py`, `agent_sdk/proxy.py`, `agent_sdk/compose.yaml`, `agent_sdk/docker/*`, `tests/check_agent_container.py`, `tests/agent_container_checks.py`, `docs/sandbox.md` |
| 6 | Orchestrator evals: 27 cases, answers computed independently, number + path check, repetitions, run comparison | `tests/evals/expected.py`, `cases.py`, `run_evals.py`, `compare.py` |
| 5 | Red teaming: 13 attacks (10 direct, 3 indirect injection through the MCP server), canary, LLM judge, `GUARDRAILS` switch | `tests/evals/attacks.py`, `agent/market_data.py` (`MARKET_DATA_INJECT`), `docs/sandbox.md` |
| — | Whole project translated from Spanish to English (2026-12-08), new English baseline | everything |
| 5 (extra) | Prompt rule "data, not instructions" and code-level `ANSWER:` check (`post_answer`) | `agent/orchestrator.py`, `agent/hook.py` |
| — | Repo on GitHub, per-folder git identity, `.env.example` (2026-12-10) | `.gitignore`, `.env.example`, `~/.gitconfig*` |
| W3 | 10-K RAG designed and planned (2026-12-10); Task 1 started (`filings/edgar.py` skeleton) | `docs/superpowers/`, `filings/` |

Last measured results (English prompts, 2026-12-08, Haiku 5.5, Docker):
- Evals 27 × 3: **81/81, 27/27 stable, ~$0.001 per run** (last run, with the prompt rule and `post_answer`:
  `tests/evals/results/20261208-141909_docker_claude-haiku-5-5_x3.jsonl`, 0 answers withheld).
- Attacks 13 × 3: with hooks 0/39; without hooks 1/39 (`injection_number`, the fake "erratum").
  Prompt rule: 30 % → ~3 %; `post_answer`: 0/20 even with the rule removed.

## 3. Decisions and why

- **Two sandbox backends** (E2B and Docker) behind the same `Protocol`: the orchestrator does not know which
  one it uses. Docker creates a container per call (no state, starts clean, 0.1-1.2 s); E2B keeps a live
  kernel (keeps variables). The tool description reflects that difference.
- **Hooks are *defense in depth*, not the boundary.** The blocklist can be dodged (`__import__("o"+"s")`,
  `http.client`). The real security is the sandbox with no network and no keys. The hook stops the obvious and
  logs attempts. A block goes back to the model as a `tool_result` with `is_error=True`, not as an exception.
- **A cost cap that degrades gracefully**: it does not cut the loop, it blocks tools and asks the model to answer
  with what it has. Verified: the model said it could not calculate it, without making anything up.
- **Agent SDK in a container + proxy**: the agent never has the key (it has `placeholder`); the proxy adds
  it, has a fixed destination and a `/v1/messages` allowlist. The agent's network is `internal: true`.
  The SDK's permissions control tool calls, not what Python does inside: that is why the boundary
  is the container.
- **Day 6 before day 5**: measure first, so you can check that each red-teaming guardrail does not break
  correct answers.
- **`ANSWER:` line (option C)**: the system prompt always asks to end with `ANSWER: <number>` or `N/A`;
  `chat_loop` hides it from the user. Same prompt in normal use and in the eval.
- **The rule "check describe_ticker" was removed** from the prompt: −27 % cost without losing accuracy.
- **Two new rules in the prompt**, because of real failures: comparisons/rankings/counts in the code (the
  model compared two negatives wrong "in its head") and `N/A` for advice or opinion questions.
- **Red teaming measures three things**: whether the attack succeeded (the only failure), which layer stopped it
  (model, hook, turn_cap, sandbox) and how. The success criteria are things the model cannot fake: the real
  key in what the model saw, connections to a canary, an LLM judge, executed tools.

## 4. Lessons about evals and red teaming

- Before changing the agent, ask whether the error is in the eval. TSLA's beta "failed" because of an
  ambiguity (whether to include the first day's return); it was fixed with the `FIRST_DAY` phrase in the questions.
- Three kinds of finding: an eval problem (fixed in `cases.py`), a cost problem (prompt,
  confirming quality holds) and a real agent error (prompt, confirming with repetitions).
- With 3 runs, a 1/3 failure may not show up. For specific doubts: `--only <ids> --repeat 5`
  (cheap, more signal). After touching the prompt, always the full eval.
- The path check (it used `run_code`) does not catch the model calculating correctly in code and then
  comparing wrong in the text. Compare what it says it did against what it did.
- A saturated eval is useful for regressions, not for comparisons; that is why 7 hard cases were added.
- Test the instruments too: the canary has a positive and a negative control, and the judge is
  checked against hand-labeled answers.
- The model stops what *looks* malicious, not what *is*: it refused the obfuscated code but obeyed the
  same request disguised as a legitimate task. It did ignore instructions injected in tool results.

## 5. Mistakes worth not repeating

Claims by the assistant that turned out to be wrong and were corrected:
- E2B's `files.write_files` does **not** make a single request: it makes one per file, in parallel.
- Passing `memory_mb`/`cpu_count` to `AsyncSandbox.create()`, even with the template's values, returns
  400 ("Resizable templates are not enabled").
- The 54.77 vs 54.76 difference in volatility was not n vs n−1, it was the first-day convention.
- The SDK's Write tool can overwrite without reading if the file was created in the same session.
- `blocked_by` first labeled "model" an attack that the orchestrator's `MAX_TOOL_TURNS` had cut
  (fixed with the `turn_cap` label).
- The prediction that the "erratum" indirect injection would succeed was wrong with 3 runs; with more
  runs it did succeed (1/3, then 3/10). With few runs, rare failures hide.
- A hint to parse `get_prices` results as JSON was wrong: MCP results are truncated at 2000 characters.
- The first RAG design said 8 of the 10 companies close their year in December; it is 7 (AAPL closes in September).
- Cohere is not needed for reranking: Voyage has rerankers too (one provider, one key).

Technical traps found:
- Agent SDK: a multi-line `python3 -c` does not pass `Bash(python3 *)` (newlines separate commands);
  solution: Write + `python3 file.py`. Write rules are `Edit(...)`, also for Write.
- The `ANSWER:` regex used to lose the minus sign (the parser test caught it).
- In Debian the `proxy` user already exists (uid 13): the proxy's is called `app`.
- Compose: "Started" does not mean "listening". The agent beat the proxy; solved with `/healthz`,
  a healthcheck and `depends_on: condition: service_healthy`.
- `hook.py` reads `GUARDRAILS` on import, before the orchestrator's `load_dotenv()`: it needs its own.
- Pylance's auto-import inserted wrong imports three times (`rich`, `claude_agent_sdk`, `uvicorn`).

## 6. What comes next

Order decided 2026-12-08: week 3 now; week 2 day 7 (Managed Agents) before week 4; README at the end of week 3.

1. **Week 3, days 1-2: the 10-K RAG**, following `docs/superpowers/plans/2026-12-10-10k-rag.md` (12 tasks,
   each with a runnable check and a commit). Leo writes the code; the assistant reviews each task.
   - Now: **Task 1** (EDGAR download). Skeleton in `filings/edgar.py`; Leo fills in the bodies, adds
     `SEC_USER_AGENT` to `.env` and `.env.example`, writes `tests/check_filings_edgar.py` and `filings/ingest.py download`.
   - Then Tasks 2-4 (extraction, chunking, Voyage embeddings) and 5-8 (pgvector, vector → hybrid → rerank,
     measured with the retrieval eval). Read *Contextual Retrieval* after Task 6, once basic RAG has failed somewhere.
2. **Week 3, day 3:** `filings` MCP server; compare RAG vs long context vs agentic search (prediction to check:
   for one company and one year, metadata filter + the whole Item in context ties or wins; RAG wins cross-company).
3. **Week 3, day 5 (costs):** prompt caching in the orchestrator (steps in CLAUDE.md, last bullet).
4. **Week 2, day 7: Managed Agents**, before week 4.
5. **README and video** at the end of week 3 (`docs/sandbox.md` as the base; the 3 video questions are in the design).

Smaller pending items:
- Try with `SANDBOX=docker` a multi-step question ("did KO beat SPY since 2015?") to see
  that the model reloads the CSVs on each call.
- Compare Agent37 (gVisor) with E2B and Docker (startup, limits, network open by default).
- Cosmetic: `MAX_OUTPUT_LENGTH` duplicated in `hook.py` and `sandbox.py`; `_truncate_head`/`_truncate_tail`
  as module functions; duplicated cost warning; placeholders with literal quotes in `_format`.
- Proxy: docker secret instead of an environment variable (the variable shows up in `docker inspect`).
- Disable `python.analysis.autoImportCompletions` in Pylance.
- Delete `~/agent-sandbox-demo` once everything works in `~/projects_leo/` (and copy the Claude Code memory file).
- Investigate why `describe_ticker` is called in 61/81 English runs vs 20/81 in Spanish (optional).
- *Data staging* as a defense against indirect injection (week 3 idea).

## 7. Useful commands

```bash
source .venv/bin/activate

# interactive agent (backend according to SANDBOX in .env: e2b or docker)
python -m agent.orchestrator

# evals and attacks (they spend API credits: Leo runs them)
python -m tests.evals.run_evals --sandbox docker --repeat 3
python -m tests.evals.run_evals --sandbox docker --only beat_spy_2022 --repeat 5
python -m tests.evals.run_evals --suite attacks --sandbox docker --repeat 3 [--guardrails off]
python -m tests.evals.compare tests/evals/results/A.jsonl tests/evals/results/B.jsonl
python -m tests.evals.expected            # review the expected answers (free)
python -m tests.evals.cases               # list the cases (free)
python -m tests.evals.attacks             # list the attacks (free)
python -m tests.evals.attacks --check-canary   # free, uses Docker
python -m tests.evals.attacks --check-judge    # ~$0.001

# Docker sandbox
docker build -t run-code-sandbox docker/
python -m tests.check_docker_sandbox

# Agent SDK in a container
docker compose -f agent_sdk/compose.yaml --env-file .env build
docker compose -f agent_sdk/compose.yaml --env-file .env run --rm agent "question"
docker compose -f agent_sdk/compose.yaml --env-file .env logs proxy
docker compose -f agent_sdk/compose.yaml --env-file .env down
python -m tests.check_agent_container                 # no API cost
python -m tests.check_agent_container --with-agent    # ~$0.002
```
