# sandboxed-stock-agent

An AI agent that answers numeric questions about US stocks ("which of these had the worst drawdown in
2022?", "did KO beat SPY since 2015?") and questions about their 10-K filings. It answers with the number
and how it was calculated, writes and runs its own pandas code in an isolated sandbox, and cites the
filing passages it used.

The point of the project is the engineering around the model: sandboxing, credential isolation,
guardrails, retrieval, evals, red teaming and cost.

> **Work in progress** (a learning project, weeks 1-3 of 4). No investment advice, no real money: all
> analyses run on frozen historical data.

## How it works

```
You ──► Orchestrator (own agent loop, Claude Haiku 5.5, holds the API keys)
            ├── market-data (MCP server)   list_tickers, describe_ticker, get_prices
            ├── filings (MCP server)       search_filings: RAG over 10-K Items 1A and 7, FY2021-2023
            │                              (Voyage embeddings + pgvector + reranking)
            └── run_code ────────────────► sandbox: E2B microVM or hardened Docker container
                                           (no network, no secrets, read-only data, time and memory limits)
```

- **Data**: daily prices for 10 stocks + SPY (frozen CSVs) and 30 10-K filings (frozen extracted text,
  chunks and embeddings). Answers and evals are reproducible.
- **Answers** are structured (`{answer, value}`): the number is checked against what the code actually
  computed before it is shown; a number that cannot be traced to the data is withheld.
- **Guardrails** in layers: system prompt, tool-call hooks (blocklist, cost and call caps, key redaction),
  sandbox isolation, an integrity check on retrieved filing text, and the answer check above.

## Results so far

| | |
|---|---|
| Numeric evals (27 cases × 3) | 81/81 |
| Filings evals (9 cases × 3, LLM judge + citation checks) | 26-27/27 |
| Red teaming (direct and indirect prompt injection, incl. poisoned 10-K chunks) | 0 successful attacks with guardrails on |
| Cost per numeric question | ~$0.0005 (−61 % with prompt caching) |

Details and the decisions behind them:

- [docs/sandbox.md](docs/sandbox.md): the two sandbox levels (E2B vs Docker), the credential proxy, what each control stops
- [docs/rag.md](docs/rag.md): the 10-K RAG pipeline, retrieval eval, RAG vs long context vs agentic search
- [docs/structured_outputs.md](docs/structured_outputs.md): structured answers and the number check
- [docs/costs.md](docs/costs.md): prompt caching, batch judging, streaming, model routing (analyzed, not adopted)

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
Offline checks, no API calls: `python -m tests.check_filings_tool`, `tests.check_streaming`,
`tests.check_judge_batch`, among others in `tests/`.

## Layout

```
agent/      orchestrator, hooks (guardrails), sandboxes, market-data MCP server
filings/    10-K pipeline (EDGAR, extraction, chunks, embeddings, pgvector, search) and its MCP server
agent_sdk/  the same agent built with the Claude Agent SDK, in a container behind a credential proxy
tests/      offline checks and the evals (tests/evals, results in tests/evals/results)
data/       frozen price CSVs and 10-K text, chunks and embeddings
docs/       write-ups of each part
```
