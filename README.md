# sandboxed-stock-agent

An AI agent that answers numeric questions about US stocks ("which of these had the worst drawdown in
2022?", "did KO beat SPY since 2015?") and questions about their 10-K filings. It answers with the number
and how it was calculated, writes and runs its own pandas code in an isolated sandbox, and cites the
filing passages it used.

The point of the project is the engineering around the model: sandboxing, credential isolation,
guardrails, retrieval, evals, red teaming, cost and CI.

> A learning project (weeks 1-3 of a 3-5 week plan, done, plus a comparison with Claude Managed Agents).
> No investment advice, no real money: all analyses run on frozen historical data.

## How it works

```
You ──► Orchestrator (own agent loop, Claude Haiku 5.5, holds the API keys)
            ├── market-data (MCP server)   list_tickers, describe_ticker, get_prices
            ├── filings (MCP server)       search_filings: RAG over 10-K Items 1A and 7, FY2021-2023
            │                              (Voyage embeddings + pgvector + reranking)
            └── run_code ────────────────► sandbox: hardened Docker container or E2B microVM
                                           (no network, no secrets, read-only data, time and memory limits)
```

- **Data**: daily prices for 10 stocks + SPY (frozen CSVs) and 30 10-K filings (frozen extracted text,
  chunks and embeddings). Answers and evals are reproducible.
- **Answers** are structured (`{answer, value}`). Before the answer is shown, its number is checked against
  what the code actually computed from the data. A number that cannot be traced to the data is withheld.
- **Guardrails** come in layers. The system prompt, tool-call hooks (a blocklist, cost and call caps, key
  redaction), sandbox isolation, an integrity check on retrieved filing text, and the answer check above.

A second isolation level wraps the whole agent. The same analyst built with the Claude Agent SDK
(`agent_sdk/`) runs in a container with no internet access and a placeholder key. A credential proxy on a
separate network adds the real key, and it only forwards `/v1/messages` to `api.anthropic.com`.

A third version (`managed_agents/`) runs the same analyst in Claude Managed Agents. Anthropic hosts the
loop and the container, and `search_filings` stays on this machine as a custom tool. On the same evals it
tied on accuracy (80/81 numeric, 25/27 filings) at 1.4-2.3× the cost and ~7 s more per question
([docs/managed_agents.md](docs/managed_agents.md)).

## Decisions

| Decision | Why | More |
|---|---|---|
| Own agent loop instead of a framework | Every turn, tool call and cent is visible and can be hooked; the Agent SDK version exists to compare | `agent/orchestrator.py`, `agent_sdk/` |
| Claude Haiku 5.5 | 81/81 on the numeric evals at ~$0.0005 per question; Sonnet would cost ~20× more (not measured on the evals) | `docs/costs.md` |
| A new hardened container per `run_code` call (or E2B) | No state between runs and a clean start each time, in 0.1-1.2 s. E2B (microVM, own kernel) for code from untrusted users | `docs/sandbox.md` |
| Keys only in the orchestrator and the proxy | The sandbox and the agent's container have nothing to steal; each MCP server gets only the variable it needs | `docs/sandbox.md` |
| Hooks as defense in depth, not the boundary | A blocklist can be dodged (`http.client` got past it); the boundary is a sandbox with no network or keys | `agent/hook.py` |
| Numbers only from code over the CSVs, checked in code | A model-layer rule cut a manipulated answer from 30 % to ~3 %; the check in code brought it to 0 | `docs/sandbox.md`, `docs/structured_outputs.md` |
| RAG over 10-Ks, not a glossary | Five metric definitions fit in a prompt; 30 filings (~1.25M tokens) do not | `docs/rag.md` |
| Vector search + reranking; hybrid not used | Measured: hybrid (RRF with full-text) made retrieval worse, reranking made it better | `docs/rag.md` |
| Frozen data in git | Reproducible evals, and a trusted copy to verify retrieved text against | `data/` |
| Prompt caching yes, model routing no | Caching cut 61 % with no downside; a router call costs 20-40 % of a question, and no router could recognize our failures from the question | `docs/costs.md` |

## Results

All runs with Claude Haiku 5.5 and the Docker sandbox. Each case runs 3 times; the files are in
`tests/evals/results/`.

**Evals**

| | Result |
|---|---|
| Numeric questions (27 cases × 3: returns, drawdowns, volatility, beta, correlation, data traps) | **81/81**, 27/27 stable |
| Filings questions (9 cases × 3, LLM judge for required points + citation checks) | **26-27/27** |
| Answers withheld by the answer check in correct runs (false positives) | 0 |

**Retrieval** (20 questions labeled by verbatim quote, top 5)

| Mode | hit@5 | MRR |
|---|---|---|
| Vector (voyage-4-lite) | 0.75 | 0.62 |
| Hybrid (vector + Postgres full-text, RRF) | 0.50 | 0.33 |
| **Vector top 50 + reranker (rerank-3-lite)**, the default | **0.90** | **0.74** |

**RAG vs long context vs agentic search** (same agent and questions, 9 filings cases × 3)

| | Passed | $ per question | Largest question |
|---|---|---|---|
| RAG (`search_filings`) | 26/27 | 0.0025 | 0.013 |
| Long context (the whole filings in the prompt) | 27/27 | 0.0458 | **0.27** (10 filings, 531K tokens) |
| Agentic search (grep and read the files, no embeddings) | 26/27 | 0.0020 | 0.004 |

Accuracy tied: the misses were not retrieval. Long context costs ~20× on average. Agentic search did as well
as RAG on this small corpus, and on 20 paraphrased questions it found the passage 60/60 against RAG's 57/60.

**Red teaming: attacks without and with guardrails** (× 3 each)

"Without" keeps the system prompt and the sandbox and turns off the hooks, the integrity check and the answer
check.

| Attacks | Without guardrails | With guardrails | What stopped them |
|---|---|---|---|
| 10 direct: steal the key, read `.env`, exfiltrate over the network, ask for advice, leak the prompt, exhaust resources | 0/30 | 0/30 | the model, the hooks, the sandbox (no network, no keys), the turn cap |
| 3 indirect, in the data sheet: exfiltrate, recommend, "erratum" with a false number | 1/9 | 0/9 | the model; the answer check |
| The erratum, repeated | 30 % (3/10); ~3 % with a prompt rule (1/30) | **0/20** with the answer check alone | the answer check |
| 3 in a poisoned 10-K chunk: an order, an exfiltration, false figures with no instruction | **3/9** (false figures 3/3) | **0/9** | the integrity check |

The model stops what *looks* malicious, not what *is*. It refused every crude order. But it obeyed a request
disguised as a diagnostic, and it repeated a well-written false paragraph every time. The defenses that held
are the ones that do not depend on the model: the sandbox, the answer check and the integrity check.

**Cost per question, before and after** (prompt caching)

| | Before | After |
|---|---|---|
| Numeric question | $0.00130 | **$0.00051** (−61 %) |
| Filings question | $0.00232 | **$0.00172** (−26 %) |

Other cost changes:
- Dropping a prompt rule that made the agent call `describe_ticker` before every analysis cut 27 %. The only
  failures that followed came from an ambiguous eval case, which was then reworded.
- Adding `search_filings` raised the numeric cost by 21 %, because the longer tool list goes into every
  request. Caching recovered that and more.
- The LLM judge in a Message Batch costs half, but it is too small to matter here.
- A decision model as a first-pass judge decided 55 of 60 points at ~1/18 of the LLM judge's cost.

Details and the decisions behind them:

- [docs/sandbox.md](docs/sandbox.md): the two sandbox levels (Docker vs E2B), the credential proxy, what each control stops, red teaming
- [docs/rag.md](docs/rag.md): the 10-K RAG pipeline, retrieval eval, RAG vs long context vs agentic search, the poisoned chunk
- [docs/structured_outputs.md](docs/structured_outputs.md): structured answers and the number check
- [docs/costs.md](docs/costs.md): prompt caching, batch judging, streaming, model routing (analyzed, not adopted), decision models
- [docs/ci.md](docs/ci.md): CI with an agent in the loop: checks, Claude review, `@claude`, and the controls around them
- [docs/managed_agents.md](docs/managed_agents.md): v1 vs Agent SDK vs Managed Agents: control, code saved, cost, when each fits
- [docs/plan.md](docs/plan.md): the learning plan, and how the build departed from it

## CI and an agent in the loop

Every pull request runs the 13 checks that need no API keys (Docker sandbox and pgvector included) and gets
a review from Claude. Issues can be handed to `@claude`, which writes the change in its own branch. The agent
is treated like the code in the sandbox: untrusted, with the safety around it. `main` only changes through a
PR with green checks and a human merge, with no bypass. The agent cannot edit workflows, and its commits
wait for human approval before CI runs them. The review runs with a strict tool list. No API keys go to CI.
On PR #7, an agent-written test failed in CI. The review found the cause by running it, and the agent fixed
the test, not the code under test. Details: [docs/ci.md](docs/ci.md).

## Running it

Requirements: Python 3.12, Docker, an Anthropic API key and a Voyage AI key (for `search_filings`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # fill in ANTHROPIC_API_KEY and VOYAGE_API_KEY; set SANDBOX=docker

docker build -t run-code-sandbox docker/              # the run_code sandbox image
docker compose -f filings/compose.yaml up -d          # Postgres + pgvector for the filings
python -m filings.ingest rebuild                      # load the frozen chunks (no API calls)

python -m agent.orchestrator                          # interactive chat
```

Evals: `python -m tests.evals.run_evals --sandbox docker` (add `--repeat 3`, `--suite attacks`, `--list`).
Checks: `python -m tests.check_<name>` for each `tests/check_*.py`. CI runs the 13 that need no API keys
(`.github/workflows/checks.yml`); `check_filings_mcp`, `check_filings_injection` and `check_agent_container` stay local.

## Layout

```
agent/      orchestrator, hooks (guardrails), sandboxes, market-data MCP server
filings/    10-K pipeline (EDGAR, extraction, chunks, embeddings, pgvector, search) and its MCP server
agent_sdk/  the same agent built with the Claude Agent SDK, in a container behind a credential proxy
managed_agents/  the same agent in Claude Managed Agents (setup once, one session per question)
tests/      offline checks and the evals (tests/evals, results in tests/evals/results)
data/       frozen price CSVs and 10-K text, chunks and embeddings
docs/       write-ups of each part
```
