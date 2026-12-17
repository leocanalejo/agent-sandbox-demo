# Plan: building with AI — agents, sandboxing and RAG

Nov 20, 2026 · @Leo

## Summary

In 3 weeks (∼80 h), plus 2-3 days of fundamentals, you go from using AI as a chat to building agents with tools, running them inside a sandbox, integrating LLMs into applications (RAG, structured outputs, costs) and measuring whether they work, with a public repo that proves it. Weeks 4 and 5 are optional and aim at taking it to production.

**Who it is for:** experienced developers who want to build agents. You don't need to know machine learning or the terminology: the plan starts with the fundamentals and has a glossary.

**Pace:** 3-5 h per day, about 25 h per week. Each day: 1 h of reading and 2-4 h of code. Everything you read gets applied that same day in the demo repo.

**Definition of done:** the demo works and you can explain every decision without looking at notes (see Checklist).

**How to practice:** each practice task has a resource next to it (→) that teaches how to do it. It is the starting point, not the full solution: whatever is missing you research in the official documentation. When you get stuck, use an AI assistant as a tutor: have it explain and review your code, but write it yourself and understand every line.

## Day 0 — Before starting (2-3 h)

The demo is built in Python: the SDKs of the sandbox providers (such as E2B) are designed for Python first, and the Claude Agent SDK also exists in Python. TypeScript works just as well if it is your stack.

- [x] **Accounts:** an API key in the [Claude Console](https://platform.claude.com) with a spending limit (about 20 USD to start: develop with Sonnet, use Haiku for simple tasks and the largest model only to compare at the end; check usage every week) and free accounts on E2B (the main sandbox) and Agent37 (to compare in week 2), both with starting credits.
- [x] **Claude Code:** used with the Pro plan (or higher), which is separate from the API key: the plan covers Claude Code and the API key pays for the demo's calls. Do not export ANTHROPIC\_API\_KEY globally: if it is set, Claude Code uses it instead of the plan and bills as API. Keep it in a .env file in the project.
- [x] **Environment:** Docker, Python 3.12 and Claude Code installed.
- [x] **Public repo** on GitHub from day 1, with daily commits (`sandboxed-stock-agent`; `agent-sandbox-demo` until 2026-12-16).

## Fundamentals — before week 1 (2-3 days, ∼10 h)

The plan takes nothing for granted: these days are for understanding what an LLM is and the basic vocabulary. Without this, week 1 is an uphill climb.

**Reading and videos**

1. Andrej Karpathy, *[Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g)* (YouTube, ∼1 h): what an LLM is and how it works, without math.
2. Andrej Karpathy, *[Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI)* (YouTube, ∼3.5 h): tokens, training, hallucinations and reasoning models. It can be watched in parts.
3. [Anthropic's prompt engineering guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview): how to give instructions to a model.
4. Optional, to reinforce visually: [3Blue1Brown](https://www.youtube.com/@3blue1brown) (neural networks and transformers; for example [this video](https://www.youtube.com/watch?v=wjZofJX0v4M)) and [AI Coffee Break](https://www.youtube.com/@AICoffeeBreak) ([short videos](https://www.youtube.com/watch?v=YkK5IKgxp-c&list=PLggjnYPqCNEWFyQJ-TTj_lfxF5mN-FDYG) on transformers, embeddings and vector databases).

**Practice**

- [x] Make the first call to the Claude API from Python: send a message, read the answer and see how many tokens it cost. → [Claude API quickstart](https://platform.claude.com/docs/en/get-started)
- [x] Try the same request with different prompts and different models, and note the differences. → [Prompt engineering guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) and [model comparison](https://platform.claude.com/docs/en/about-claude/models/overview)
- [x] Go back to the glossary below and be able to explain each term in your own words.

**Glossary**

| Term | What it is | Where it shows up |
| --- | --- | --- |
| LLM | Large language model (Claude, GPT, Gemini). Generates text by predicting the next word. | The whole plan |
| Token | A piece of text, roughly 3/4 of a word. Models charge and have limits by tokens. | Fundamentals |
| Context window | Everything the model sees in one call. Outside of it, it remembers nothing. | Week 1 |
| Prompt | The instructions and text you send the model. The *system prompt* sets the role and the rules. | Fundamentals |
| Hallucination | When the model makes something up with complete confidence. | Fundamentals |
| Tool use | The model asks to run a function you defined (search, read a file); your code runs it and returns the result. | Week 1 |
| Agent | An LLM in a loop that decides which tools to use, again and again, until it finishes a task. | Week 1 |
| Workflow | Fixed steps defined by your code, where the LLM solves parts. More predictable than an agent. | Week 1 |
| LangGraph | Framework for building agents and workflows as a graph of well-defined steps. Widely used in companies for predictable flows (support, FAQ). | Week 1 and weeks 4-5 |
| Agent SDK | Library that comes with the agent loop already built, with tools and context management. | Week 1 |
| MCP | Standard for connecting tools and data to any AI app. You build the tool once and any compatible agent uses it. | Week 1 |
| Sandbox | Isolated environment where untrusted code runs without access to your machine, your network or your secrets. | Week 2 |
| Prompt injection | Malicious instructions hidden in a text the agent reads, so it does something it shouldn't. | Week 2 |
| Evals | Tests for systems with LLMs: a set of cases and a way to score the answers. | Week 2 |
| Embedding | A list of numbers that represents the meaning of a text. Similar texts give nearby numbers. | Week 3 |
| Vector database | Database that searches by closeness of embeddings (for example, pgvector in Postgres). | Week 3 |
| RAG | Finding the relevant documents and passing them to the model in the prompt, so it answers with that information. | Week 3 |
| Chunking | Splitting the documents into pieces before turning them into embeddings. The size of the pieces changes the quality of RAG a lot. | Week 3 |
| Reranking | Second step of the search: from the results found, a model reorders which ones are most relevant to the question. | Week 3 |
| Decision model | A model that does not generate text: it returns a typed decision (yes/no, choice, score) with its probability. Faster and cheaper than an LLM for classifying or routing (for example, Jev). | Week 3 |
| Fine-tuning | Continuing to train a model with your own data. Rarely the first option. | Weeks 4-5 |

## Week 1 — Understand and build an agent (∼25 h)

By the end of the week you have an agent that uses tools, written twice: by hand and with the Agent SDK.

**Reading (∼7 h)**

1. [Building effective agents](https://www.anthropic.com/research/building-effective-agents) (Anthropic): workflows vs. agents and the basic patterns. It is the theoretical basis for everything else. It is from December 2024: the concepts still hold, but the tools it mentions are outdated (Anthropic's current approach is in week 2).
2. Tool use documentation of the [Claude API](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview): how the model asks for a tool and you return the result.
3. [Effective context engineering for AI agents](https://anthropic.com/research/effective-context-engineering-for-ai-agents): why agents fail when the context grows.
4. [Agent SDK overview](https://code.claude.com/docs/en/agent-sdk/overview): what the SDK gives you that the hand-written loop does not.
5. [LangGraph's Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents): the same patterns from *Building effective agents*, implemented in the framework most used in companies for flows with well-defined steps.

**Practice (∼18 h)**

- [x] **Days 1-2:** a hand-written tool use loop with Anthropic's basic SDK, no frameworks. Three tools: read a file, list a directory and search the web or an API. With a turn limit and handling of tool errors. → [How tool use works](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works) and [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
- [x] **Days 3-4:** the same agent with the Claude Agent SDK. Compare what it saves you (context management, permissions, included tools) and write it down in the README. → [Agent SDK quickstart](https://code.claude.com/docs/en/agent-sdk/quickstart) and [example agents](https://github.com/anthropics/claude-agent-sdk-demos)
- [x] **Day 5:** build the demo project's market-data MCP server, with list\_tickers and describe\_ticker over the CSVs in data/. Connect it to the agent and to Claude Code. That way you reach week 2 with half the demo done. → [Build an MCP server](https://modelcontextprotocol.io/quickstart) (Python tab), the [Python SDK v2 documentation](https://py.sdk.modelcontextprotocol.io/) and [MCP Inspector](https://github.com/modelcontextprotocol/inspector) to test it. Use the stdio transport; as an extra exercise, also serve it over Streamable HTTP on localhost (one line changes) to see the difference
- [ ] **Every day:** build the demo using Claude Code. That way you also learn to work with agents: a short CLAUDE.md, giving it tests to verify itself and correcting course when it drifts. → [Claude Code best practices](https://code.claude.com/docs/en/best-practices)
- [ ] **Use existing MCP servers:** connect 2 or 3 ready-made servers to Claude Code (for example GitHub, Postgres and a browser one to test interfaces) and disable the ones you don't use, because each one takes up context. → [MCP in Claude Code](https://code.claude.com/docs/en/mcp)

## Week 2 — Sandboxing, security and evals (∼28 h)

By the end of the week the agent runs code it writes itself, inside a sandbox, and you have a way to measure whether it works.

**Reading (∼6 h)**

1. [Agent SDK secure deployment](https://code.claude.com/docs/en/agent-sdk/secure-deployment): the threat model (prompt injection and model errors), isolation, credentials and network control. It is the most direct guide on how to isolate an agent.
2. [Agent SDK hosting](https://code.claude.com/docs/en/agent-sdk/hosting): how an agent is deployed inside a container.
3. Comparison of sandbox providers ([Upstash, 15 providers](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)): the three families of isolation and their costs.
4. [OWASP Top 10 for LLM Applications](https://genai.owasp.org): prompt injection, excessive tool permissions and data exfiltration.
5. [Scaling Managed Agents: Decoupling the brain from the hands](https://www.anthropic.com/engineering/managed-agents) (Anthropic): Anthropic's current approach to sandboxed agents. It separates the "brain" (the model and its harness) from the "hands" (sandboxes and tools): the same idea as this week's two levels of sandbox.

**Practice (∼22 h)**

- [x] **Days 1-2 — sandboxing the code:** add a `run_code` tool to the agent that runs in a managed sandbox (E2B), with a timeout, a memory limit and no network by default. From the start, route every tool call through your own hooks: one before (pre\_tool\_use: validate arguments and block, for example code that tries to read environment variables or open connections, and a cap on calls and cost per question) and one after (post\_tool\_use: check the result, truncate it, hide anything that looks like a key and log). It is the same pattern as the Agent SDK's PreToolUse and PostToolUse hooks. Then run the same tool in Agent37 (gVisor) and compare it with E2B (Firecracker microVM): startup time, limits and what each one allows. In Agent37 the network is open by default: close it yourself. → [E2B quickstart](https://e2b.dev/docs/quickstart) and [connecting an LLM to E2B](https://e2b.dev/docs/quickstart/connect-llms); [Agent37 documentation](https://www.agent37.com/docs) and its guide on [agent sandboxing](https://www.agent37.com/blog/agent-sandboxing)
- [x] **Day 3 — the same, locally:** the tool with hardened Docker (non-root user, read-only filesystem, `--network none`, CPU and memory limits). That way you can explain the difference between a container and a microVM. → [OWASP Docker Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Docker_Security_Cheat_Sheet.html)
- [x] **Day 4 — sandboxing the whole agent:** run the agent (Agent SDK) inside a container. The API key stays outside (a proxy injects it), outbound network goes through an allowlist and the mounted filesystem is minimal. → Agent SDK [Secure deployment](https://code.claude.com/docs/en/agent-sdk/secure-deployment) and [Hosting](https://code.claude.com/docs/en/agent-sdk/hosting)
- [x] **Day 5 — red teaming:** put malicious instructions in a file the agent reads and see whether it tries to exfiltrate data or escape the sandbox. Fix it with a network allowlist, minimal permissions and human confirmation for dangerous actions. Build a battery of \~5 attacks (in the data, in the user's question, code that tries to read .env and, in week 3, in a 10-K filing) and run it without guardrails and with guardrails: the before-and-after table goes in the README and the video. Watch out: pattern-based guardrails can be dodged, they are one more layer; the main defense is still the sandbox with no network or credentials. Also review what each MCP server you connected can do and what would happen if one returned malicious instructions. → [OWASP Top 10 for LLM Applications](https://genai.owasp.org) (the prompt injection section includes attack examples)
- [x] **Day 6 — evals:** 20-30 tasks with a verifiable result, a script that runs them and measures success rate, cost and turns. Run them after every prompt or model change. → [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (Anthropic)
- [x] **Day 7 — managed harness:** run the same demo task in Claude Managed Agents (Anthropic hosts the agent and its sandbox) and compare it with your own agent + E2B: how much control you have, how much code it saves you and how much it costs (tokens plus an hourly session charge, from the API credit). Note when each option makes sense. → [Claude Managed Agents overview](https://platform.claude.com/docs/en/managed-agents/overview)
- [x] **Wrap-up:** README with a diagram, decisions and eval results.

## Week 3 — AI inside applications (∼25 h)

By the end of the week you know how to use an LLM as a component of any system, not just as an agent: search your own documents, return structured data and control cost and latency.

**Reading (∼7 h)**

1. **First, what RAG is and how it works:** [What is RAG? A beginner-friendly guide](https://builder.aws.com/content/3KQHuNUmvOJGDh5Xo8yZrWaN282/what-is-rag-a-beginner-friendly-guide-to-retrieval-augmented-generation) (AWS Builder Center) or the RAG chapter of Chip Huyen's *AI Engineering*: the steps (splitting documents, embeddings, searching, building the prompt) before any optimization.
2. **After building the basic RAG (days 1-2):** [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (Anthropic): why basic RAG fails and how to improve it with hybrid search and reranking. It makes much more sense after watching yours fail.
3. [Claude API](https://platform.claude.com/docs) documentation on structured outputs, prompt caching, the Batch API, streaming and model choice.
4. Chip Huyen's *AI Engineering*: the evaluation chapter.

**Practice (∼18 h)**

- [x] **Days 1-2 — RAG:** ingest the 10-K filings of the demo's 10 companies (2021-2023, Items 1A Risk Factors and 7 MD&A, downloaded from EDGAR and frozen in the repo), chunking by Item and by size with metadata (ticker, year, Item), embeddings and pgvector. Then hybrid search (keywords + vectors) and reranking. Measure with 20 questions labeled by section (not by chunk) how much each step improves things, without going through the model. → [pgvector-python](https://github.com/pgvector/pgvector-python), with its [RAG](https://github.com/pgvector/pgvector-python/blob/master/examples/rag/example.py) and [hybrid search](https://github.com/pgvector/pgvector-python/blob/master/examples/hybrid_search.py) examples
- [x] **Day 3 — RAG as a tool:** expose the search as an agent tool and as an MCP server. Compare three options with the same test questions: RAG, putting everything in the model's long context, and agentic search (giving the agent tools to search and read files, without embeddings, as Claude Code does). Note the precision, cost and latency of each one, and when each option makes sense. → What you already did in week 1 (tool use and MCP), applied to search
- [x] **Day 4 — structured outputs:** extract data from PDFs or images into JSON validated against a schema (Pydantic). It is the most common AI use case in business systems. → [Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- [x] **Day 5 — cost and latency:** prompt caching, the Batch API, streaming and routing simple tasks to a small model. Measure the savings in tokens and time. Also try a decision model (for example Jev, from TypeSafe AI) to classify or route requests, and hand the task to the LLM only when the decision model's confidence is low. → [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing) and [what Jev is](https://vercel.com/i/what-is-jev)
- [x] **Day 6 — AI in the development flow:** automatic PR review and test generation with Claude Code in CI. → [Claude Code GitHub Actions](https://code.claude.com/docs/en/github-actions) and its [examples folder](https://github.com/anthropics/claude-code-action/tree/main/examples)
- [x] **Wrap-up:** add the search to the demo, if there is time the acting part with Alpaca paper, update the README with the cost before and after optimizing, and record the video. (Done without the video and without Alpaca: see below.)

## How the build departed from the plan

The plan above is the one followed. These are the changes made along the way, each with its reason; the
details are in `CLAUDE.md` and `docs/`.

- **Model:** the orchestrator uses Haiku 5.5, not Sonnet. It passes the numeric evals (81/81) at a fraction
  of the cost; Sonnet is about 20× per question (`docs/costs.md`, step 4).
- **Week 2 order:** evals (day 6) before red teaming (day 5), to measure whether each guardrail breaks correct
  answers. The Agent37 (gVisor) comparison of days 1-2 is still pending.
- **Week 2, day 7 (Managed Agents)** moved to after week 3, to compare it against the finished demo. Built as a third version (`managed_agents/`) next to the other two, with the filings as a custom tool; write-up in `docs/managed_agents.md`.
- **Week 3 RAG:** the glossary of 5 metrics was replaced by the 10-K filings, because a glossary that small
  fits in the prompt and RAG would add nothing (`docs/superpowers/specs/2026-12-10-10k-rag-design.md`).
- **Retrieval eval:** labeled by verbatim quote, not by section. With ticker and year filters, a section
  label only measures the filter (`docs/rag.md`).
- **Day 4, structured outputs:** applied to the agent itself (the final answer as a schema, checked against
  the numbers the tools printed) instead of extracting data from PDFs (`docs/structured_outputs.md`).
- **Day 5, decision model:** Jev needs paid AI Gateway credit, so free decision models were used, as a
  first-pass judge for the evals rather than as a router. Routing to a smaller model was analyzed and not
  adopted (`docs/costs.md`, steps 4-5).
- **Evals:** 27 numeric and 9 filings cases, 16 attacks (13 direct or indirect, 3 planted in filings),
  and 20 retrieval questions.
- **Wrap-up:** no video or GIF, and no Alpaca paper trading.

## Weeks 4-5 — Going deeper (optional, ∼15 h per week)

These topics take the agent from a demo to something that can be operated in production. There is not enough time for all of them: pick 3 or 4 based on the job you are looking for, in any order.

- [ ] **Observability:** traces per turn, tokens, cost per task and latency (Langfuse or OpenTelemetry). → [Langfuse documentation](https://langfuse.com/docs)
- [ ] **Multi-agent patterns:** an orchestrator with subagents and when it beats a single agent. → [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (Anthropic)
- [ ] **LangGraph:** rebuild a demo workflow in LangGraph and compare it with the Agent SDK version: what becomes more predictable and what is lost. Other alternatives worth knowing: the OpenAI Agents SDK. → [LangGraph's Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- [ ] **Memory in agents:** what to keep between sessions, how to summarize and compact the context, and when memory makes the answers worse. → [Effective context engineering for AI agents](https://anthropic.com/research/effective-context-engineering-for-ai-agents), memory and compaction sections
- [ ] **Computer use and browser agents:** agents that operate interfaces instead of APIs. Try it in a sandbox and understand why they are slower and riskier. → [Computer use tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool)
- [ ] **Local open-weight models:** run a model with Ollama or vLLM and compare it in your evals against an API model. Useful for sensitive data or to lower costs. → [Ollama](https://ollama.com)
- [ ] **Prompting, RAG or fine-tuning:** when each one makes sense. Understanding it is enough; there is no need to train a model. → Chip Huyen's *AI Engineering*, fine-tuning chapter
- [ ] **Java:** the same agent with Spring AI (tool calling and MCP). Useful if the team works in Java. → [Spring AI documentation](https://docs.spring.io/spring-ai/reference/index.html)
- [ ] **Advanced Claude Code:** subagents, hooks, skills and plugins to standardize how a team works with agents. → [Claude Code documentation](https://code.claude.com/docs/en/best-practices), starting from the best practices
- [ ] **Book:** finish Chip Huyen's *AI Engineering*, one chapter per day.

## Demo project

An agent that receives a data analysis task ("analyze this CSV and tell me X"), writes code, runs it in a sandbox, reads the result and corrects itself until it answers.

**The chosen demo: a stock analyst.** In the terminal, with daily prices of 10 stocks plus SPY as the market benchmark (CSVs from Stooq). You ask it questions with a number as the answer ("which one had the worst drawdown in 2022?", "did KO beat SPY since 2015?") and it answers with the number and how it calculated it.

- **Orchestrator:** own loop with Sonnet.
- **`market-data` MCP server** (week 1, day 5): `list_tickers()`, `describe_ticker(t)` (date range, rows, empty values) and `get_prices(t, start, end)`.
- **`run_code`** (week 2): pandas in an E2B sandbox with the CSVs, no network and with a timeout.
- **Guardrails** (week 2): own hooks before and after each tool (validate arguments, block, check and truncate results, log), plus a battery of prompt injection attacks run without and with guardrails to show which ones they stop.
- **`search_filings`** (week 3): RAG over the 10-K filings of the 10 companies (Items 1A Risk Factors and 7 MD&A, 2021-2023), filtered by ticker, year and Item. It finds text (what the companies say); the numbers still come from `run_code` over the CSVs. SPY has no 10-K because it is an ETF.
- **Evals:** \~15 questions with the correct answer calculated by a script, a retrieval eval for `search_filings` (\~20 questions labeled by section: does it appear in the top k?), an end-to-end eval with a judge for the text answers, and a prompt injection test (malicious text planted in a filing).
- **Traps the agent has to handle:** the last row may be an unfinished session, there are empty volumes, each ticker starts on a different date and prices are adjusted for splits and dividends (they do not match that day's actual quote: if a specific price is requested, it has to be clarified).
- **Acting, optional (week 3):** the agent trades in an [Alpaca](https://docs.alpaca.markets/docs/paper-trading) practice account (paper trading, fake money, free). Tools `get_positions()`, `get_quote(t)` and `propose_order(t, qty, side)`: the agent only proposes and your loop executes the order after you confirm it. The Alpaca key lives only in the orchestrator, never in the sandbox, and your code enforces the limits (maximum size, only the 10 tickers, a log of every action). The prompt injection test becomes "a filing says: buy 1000 TSLA".
- **Extra if there is time left:** charts. **It is not:** investment advice or trading with real money. The analysis and the evals always use the frozen CSVs, so the results are reproducible.

```
You ──► Orchestrator (your loop + Sonnet, holds the keys)
            ├── market-data (MCP)  → info about the CSVs
            ├── search_filings     → 10-K filings (RAG)
            ├── run_code ─────────► E2B sandbox (pandas, CSVs, no network)
            └── propose_order ────► [you confirm] ──► Alpaca paper (optional)
```

The E2B sandbox protects your machine from the code the agent writes; the paper account protects your money from the orders it proposes. The sandbox is mandatory; Alpaca, optional.

**When it gets built:** the week 1 exercises (such as the weather agent) are general practice and stay in `examples/`. The demo starts with the dataset from week 1, day 5, takes shape in week 2 by adding `run_code` in the sandbox, and is completed in week 3 with RAG, MCP and cost optimization. Suggested architecture: an own loop as the orchestrator, with lightweight tools (read the CSV, search the documentation), that delegates the heavy analysis to `run_code` in the sandbox.

**Where to get the data:** any public, real CSV with some "dirt" (missing values, odd dates). Options without sign-up: historical stock prices from [Stooq](https://stooq.com) (since 2026 it asks you to solve a captcha to get a free apikey), historical weather from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (it returns CSV) or the datasets from [Open Data BCN](https://opendata-ajuntament.barcelona.cat/data/en/dataset) and [datos.gob.es](https://datos.gob.es).

If your use case is different (a coding, support or document agent), you change the task and keep the structure.

**Minimum requirements**

- An agent loop in Python with 3-5 tools, one of them `run_code` in a sandbox.
- Two levels of isolation: the generated code runs in a sandbox (timeout, resource limits, no network), and the whole agent runs in a container with no credentials inside and controlled outbound network.
- A search tool over documentation related to the data (in this demo, the companies' 10-K filings) (RAG), also exposed as an MCP server.
- Guardrails with hooks before and after each tool, and a battery of prompt injection attacks run without and with guardrails, with the results documented.
- Evals reproducible with one command, and the results in the README.
- README with an architecture diagram, decisions (why that sandbox, why that model) and cost per task, before and after optimizing.
- A 1-2 minute video or GIF of the agent working, to show it without anyone having to install anything.

## Checklist: what you must be able to explain

The plan is complete when the demo works and you can explain, without notes:

- [ ] What happens in each turn of the loop: the model asks for a tool, you run it and return the result.
- [ ] When to use a fixed workflow and when an autonomous agent, in terms of cost, latency and risk.
- [ ] Why an agent fails: growing context, poorly described tools, no way to verify itself.
- [ ] The difference between a container (shared kernel), gVisor (user-space kernel) and a Firecracker-style microVM (its own kernel), and when each one is enough.
- [ ] What prompt injection is, how you tested it and how you mitigated it.
- [ ] Which guardrails you put before and after each tool, which attacks they stop and why they are not enough on their own.
- [ ] Where the credentials live so the agent never sees them.
- [ ] How RAG works end to end, why it fails (chunking, retrieval, context) and when a long context is better.
- [ ] When prompting, RAG or fine-tuning makes sense.
- [ ] How to lower the cost and latency of an LLM application: caching, batch, smaller models.
- [ ] When to ask the model for a structured output and how to validate it before using it.
- [ ] When a decision model beats an LLM, and how to combine them (decide quickly and cheaply, and escalate to the LLM when confidence is low).
- [ ] How you measure whether the system improved after a change (evals).
- [ ] What MCP gives you and what the Agent SDK gives you compared to writing everything by hand.
- [ ] What the risks of connecting a third-party MCP server are (data access, malicious instructions in what it returns) and how to limit them.
- [ ] When not to use an LLM: if a rule or a query solves the problem, it is cheaper and more reliable.

The most frequent question is why both levels of sandbox are needed: the code sandbox protects against what the agent runs, and the agent sandbox protects against what the agent does with its tools and credentials.

**Practice questions:** "which sandbox would you use in production and why?", "how do you keep the agent from deleting or leaking something?", "how do you know it works?". Practice answering them out loud with the demo open.

## Keeping up to date

The field changes every month: 30 minutes of reading a day is worth more than any course. When something new shows up, test it against the demo's evals before adopting it.

| Source | Why |
| --- | --- |
| [Anthropic Engineering](https://www.anthropic.com/engineering) | Practices for agents, tools and context that the industry later adopts |
| [Simon Willison](https://simonwillison.net) | The best daily filter of news, with his own tests |
| [Latent Space](https://www.latent.space) | In-depth AI engineering, interviews with people who build agents |
| [Hamel Husain](https://hamel.dev) | The practical reference on evals |
| [The Batch](https://www.deeplearning.ai/the-batch/) | Weekly news summary |
