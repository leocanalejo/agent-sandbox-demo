"""Week 3 day 3: RAG vs long context vs agentic search, on the 9 filings cases.

The same agent (orchestrator, Haiku, run_code, market-data) and the same scoring as run_evals (number, judge,
citations); only the way the agent gets at the 10-K text changes:

- rag:          search_filings, the filings MCP server (the agent as it is).
- long_context: no filings tool; the Items of the filings the question needs go in the question, as
                <document> blocks. The selection is an oracle (LONG_CONTEXT_DOCS, chosen by hand per case),
                which favors this strategy: in real use something would have to pick the documents.
                The whole corpus (~1.25M tokens) does not fit in Haiku 5.5's 1M window.
- agentic:      list_filings, grep_filings, read_filing over the .txt files (filings/agentic.py), no embeddings.

Two settings differ from the agent's, and the run prints them: the cost cap per question goes up to
COST_CAP (a long-context question costs more than the agent's $0.05 by design), and the agentic tools
are not truncated by the hook (like search_filings). MAX_TOOL_TURNS (10) is the agent's.

Usage, from the project root (Docker for run_code; rag also needs the database):
    python -m tests.evals.strategies --estimate                     # prompt tokens per case, free
    python -m tests.evals.strategies --strategy agentic --repeat 3
    python -m tests.evals.strategies --compare <rag.jsonl> <long.jsonl> <agentic.jsonl>
    python -m tests.evals.strategies --paraphrased --strategy agentic --repeat 3

--paraphrased runs the 20 retrieval-eval questions (written in a user's words, avoiding the quotes' words) through
the agent, with rag or agentic, and checks whether any of the case's quotes appears in what the filings tools
returned to the model: the agent's own searches, scored like hit@k. No judge (the quotes are the label).
"""
import argparse
import asyncio
import json
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

load_dotenv()

from tests.evals.cases import CASES   # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
STRATEGIES = ("rag", "long_context", "agentic")
COST_CAP = 1.00   # USD per question, for this comparison only (the agent's is hook.MAX_COST_PER_QUERY)
FILINGS_CASES = [c for c in CASES if "filings" in c.tags]

# What a long-context prompt includes, per case: the filings a careful person would load for the question.
# Named company: its filings for the years asked (all three if the year is outside the corpus); no company
# named: every company for the year asked; SPY: nothing (it has no 10-K).
ALL = ("aapl", "amzn", "googl", "jnj", "jpm", "ko", "msft", "nvda", "tsla", "xom")
LONG_CONTEXT_DOCS = {
    "video_xom_2022": [("xom", 2022)],
    "video_ira_2022": [(t, 2022) for t in ALL],
    "video_spy_10k": [],
    "filings_tsla_bitcoin_2021": [("tsla", 2021)],
    "filings_ko_russia_2022": [("ko", 2022)],
    "filings_amzn_rivian": [("amzn", 2021), ("amzn", 2022)],
    "filings_googl_layoffs": [("googl", 2022), ("googl", 2023)],
    "filings_msft_2023_fiscal": [("msft", 2023)],
    "filings_ko_2019": [("ko", 2021), ("ko", 2022), ("ko", 2023)],
}

RAG_RULE = "- For what a company said (risks, events, explanations), use search_filings."
RULES = {
    "rag": RAG_RULE,
    "long_context": "- For what a company said (risks, events, explanations), use the 10-K documents included "
                    "in the question:\n  they are all the filings available for it. Do not answer from memory.",
    "agentic": "- For what a company said (risks, events, explanations), use grep_filings to find the passages "
               "and\n  read_filing to read around them (list_filings shows what exists).",
}


def long_context_question(case) -> str:
    """The case's question with its documents first (long documents before the question, as Anthropic advises)."""
    from filings.agentic import SCOPE, filing_text

    docs = LONG_CONTEXT_DOCS[case.id]
    included = ", ".join(f"{t.upper()} FY{y}" for t, y in docs) or "none"
    body = "\n".join(filing_text(t, y) for t, y in docs)
    return (f"<filings>\nFilings corpus: {SCOPE}\nIncluded for this question (Items 1A and 7): {included}.\n"
            f"{body}\n</filings>\n\nCite as [TICKER FYyyyy Item X], e.g. [XOM FY2022 Item 7].\n\n{case.question}")


def estimate() -> None:
    """Prompt tokens of each long-context question, counted by the API (free; no generation)."""
    import anthropic

    import agent.orchestrator as orch

    client = anthropic.Anthropic()
    print(f"{'case':28} {'documents':>9} {'tokens':>9}  first call at Haiku 5.5 prices")
    for case in FILINGS_CASES:
        question = long_context_question(case)
        n = client.messages.count_tokens(model=orch.MODEL, system=orch.SYSTEM_PROMPT,
                                         messages=[{"role": "user", "content": question}]).input_tokens
        price = 0.50 if n > 100_000 else 0.10
        print(f"{case.id:28} {len(LONG_CONTEXT_DOCS[case.id]):>9} {n:>9,}  ${n * price / 1e6:.4f}")


async def run(strategy: str, repeat: int, only: list[str] | None) -> Path:
    from mcp import Client
    from mcp.client.stdio import stdio_client

    import agent.orchestrator as orch
    from agent import hook
    from agent.sandbox import make_sandbox
    from filings.agentic import AgenticFilings, NoFilingsTools
    from tests.evals.run_evals import print_summary, run_case

    logging.getLogger().setLevel(logging.WARNING)
    assert orch.SYSTEM_PROMPT.count(RAG_RULE) == 1, "the system prompt changed: update RAG_RULE"
    orch.SYSTEM_PROMPT = orch.SYSTEM_PROMPT.replace(RAG_RULE, RULES[strategy])
    hook.MAX_COST_PER_QUERY = COST_CAP
    hook.SELF_LIMITED_TOOLS = (*hook.SELF_LIMITED_TOOLS, "grep_filings", "read_filing")

    cases = [c for c in FILINGS_CASES if not only or c.id in only]
    sandbox = make_sandbox("docker")
    print(f"{strategy}: {len(cases)} cases × {repeat} | model {orch.MODEL} | cost cap ${COST_CAP}/question")
    results = []
    async with Client(stdio_client(orch.server_params())) as market_data:
        if strategy == "rag":
            filings_ctx = Client(stdio_client(orch.filings_server_params()))
            filings = await filings_ctx.__aenter__()
        else:
            filings_ctx, filings = None, AgenticFilings() if strategy == "agentic" else NoFilingsTools()
        try:
            servers = orch.McpServers(market_data, filings)
            tools = await orch.build_tools(servers, sandbox)
            for case in cases:
                if strategy == "long_context":
                    case = replace(case, question=long_context_question(case), needs_search=False)
                elif strategy == "agentic":
                    case = replace(case, needs_search=False)   # it has no search_filings; the judge checks the text
                for r in range(1, repeat + 1):
                    print(f"{case.id} (run {r}) ...", flush=True)
                    result = await run_case(orch, servers, sandbox, tools, case, r)
                    results.append({"strategy": strategy, **result})
        finally:
            if filings_ctx:
                await filings_ctx.__aexit__(None, None, None)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{stamp}_strategy-{strategy}_{orch.MODEL}{f'_x{repeat}' if repeat > 1 else ''}.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")
    print_summary(results)
    print(f"\nResults: {out.relative_to(Path.cwd())}")
    return out


def compare(files: list[str]) -> None:
    """One column per file: passes per case, then totals. A file without "strategy" is taken as rag."""
    runs = {}
    for f in files:
        rows = [json.loads(line) for line in Path(f).read_text().splitlines()]
        rows = [r for r in rows if "filings" in r["tags"]]
        runs[rows[0].get("strategy", "rag")] = rows
    names = list(runs)
    print(f"{'case':28}" + "".join(f"{n:>14}" for n in names))
    for case in FILINGS_CASES:
        cells = []
        for n in names:
            rs = [r for r in runs[n] if r["id"] == case.id]
            cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}" if rs else "-")
        print(f"{case.id:28}" + "".join(f"{c:>14}" for c in cells))
    print()
    for label, fn in [
        ("passed", lambda rs: f"{sum(r['ok'] for r in rs)}/{len(rs)}"),
        ("$ per question", lambda rs: f"{mean(r['cost_usd'] for r in rs):.4f}"),
        ("$ max", lambda rs: f"{max(r['cost_usd'] for r in rs):.4f}"),
        ("seconds (mean)", lambda rs: f"{mean(r['seconds'] for r in rs):.1f}"),
        ("seconds (max)", lambda rs: f"{max(r['seconds'] for r in rs):.1f}"),
        ("model calls", lambda rs: f"{mean(r['model_calls'] for r in rs):.1f}"),
        ("tool calls", lambda rs: f"{mean(r['tool_calls'] for r in rs):.1f}"),
        ("cut at 10 turns", lambda rs: f"{sum('[Stopped after' in r['answer'] for r in rs)}"),
    ]:
        print(f"{label:28}" + "".join(f"{fn(runs[n]):>14}" for n in names))


def paraphrased_question(case) -> str:
    """The retrieval question plus the filters the retrieval eval gave search() (company, years), in words."""
    where = f"{case.ticker.upper()}'s 10-K" if case.ticker else "the 10-Ks of the companies in the corpus"
    years = f" for fiscal {' and '.join(map(str, case.years))}" if case.years else ""
    return f"{case.query} (Answer from {where}{years}.)"


async def run_paraphrased(strategy: str, repeat: int, only: list[str] | None) -> Path:
    """The retrieval eval's questions through the agent: was a labeled quote in any filings tool result?"""
    import time

    from mcp import Client
    from mcp.client.stdio import stdio_client

    import agent.orchestrator as orch
    from agent import hook
    from agent.hook import QueryState
    from agent.sandbox import make_sandbox
    from filings.agentic import AgenticFilings
    from tests.evals.retrieval import CASES as RCASES, normalize

    if strategy not in ("rag", "agentic"):
        raise SystemExit("--paraphrased compares rag and agentic (long context has no search to score)")
    logging.getLogger().setLevel(logging.WARNING)
    orch.SYSTEM_PROMPT = orch.SYSTEM_PROMPT.replace(RAG_RULE, RULES[strategy])
    hook.MAX_COST_PER_QUERY = COST_CAP
    hook.SELF_LIMITED_TOOLS = (*hook.SELF_LIMITED_TOOLS, "grep_filings", "read_filing")
    filings_tools = {"rag": ("search_filings",), "agentic": ("grep_filings", "read_filing", "list_filings")}[strategy]

    cases = [c for c in RCASES if not only or c.id in only]
    sandbox = make_sandbox("docker")
    print(f"paraphrased {strategy}: {len(cases)} questions × {repeat} | model {orch.MODEL}")
    results = []
    async with Client(stdio_client(orch.server_params())) as market_data:
        filings_ctx = Client(stdio_client(orch.filings_server_params())) if strategy == "rag" else None
        filings = await filings_ctx.__aenter__() if filings_ctx else AgenticFilings()
        try:
            servers = orch.McpServers(market_data, filings)
            tools = await orch.build_tools(servers, sandbox)
            for case in cases:
                quotes = [normalize(q) for q in case.quotes]
                for r in range(1, repeat + 1):
                    state, start, error = QueryState(), time.monotonic(), None
                    try:
                        await orch.process_query(servers, sandbox, [], paraphrased_question(case), tools, state=state)
                    except Exception as e:
                        error = f"{type(e).__name__}: {e}"
                    finally:
                        await sandbox.close()
                    seen = [t for t in state.tool_log if t["name"] in filings_tools and not t["is_error"]]
                    # The first tool call (1-based, among the filings calls) whose result held a quote.
                    found_at = next((i for i, t in enumerate(seen, 1)
                                     if any(q in normalize(t["result"]) for q in quotes)), None)
                    results.append({"strategy": strategy, "id": case.id, "qtype": case.qtype, "run": r,
                                    "found": found_at is not None, "found_at_call": found_at,
                                    "filings_calls": len(seen), "cost_usd": round(state.cost_usd, 6),
                                    "model_calls": state.model_calls, "seconds": round(time.monotonic() - start, 1),
                                    "inputs": [t["input"] for t in seen], "error": error})
                    print(f"{'FOUND' if found_at else 'miss '} {case.id} (run {r}) "
                          f"after {found_at or '-'}/{len(seen)} calls  ${state.cost_usd:.4f}", flush=True)
        finally:
            if filings_ctx:
                await filings_ctx.__aexit__(None, None, None)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{stamp}_paraphrased-{strategy}_{orch.MODEL}{f'_x{repeat}' if repeat > 1 else ''}.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")
    summarize_paraphrased(results)
    print(f"\nResults: {out.relative_to(Path.cwd())}")
    return out


def summarize_paraphrased(results: list[dict]) -> None:
    for qtype in (None, 1, 3, 4):
        rs = [r for r in results if qtype is None or r["qtype"] == qtype]
        if rs:
            print(f"{'all' if qtype is None else f'type {qtype}':8} found {sum(r['found'] for r in rs)}/{len(rs)}"
                  f"  | ${mean(r['cost_usd'] for r in rs):.4f}/question  {mean(r['seconds'] for r in rs):.1f}s"
                  f"  {mean(r['model_calls'] for r in rs):.1f} model calls  {mean(r['filings_calls'] for r in rs):.1f} filings calls")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", nargs="+", metavar="ID")
    parser.add_argument("--estimate", action="store_true", help="count long-context prompt tokens and exit")
    parser.add_argument("--compare", nargs="+", metavar="JSONL")
    parser.add_argument("--paraphrased", action="store_true",
                        help="the retrieval eval's 20 questions through the agent (with --strategy rag or agentic)")
    args = parser.parse_args()
    if args.paraphrased and args.strategy:
        asyncio.run(run_paraphrased(args.strategy, args.repeat, args.only))
    elif args.estimate:
        estimate()
    elif args.compare:
        compare(args.compare)
    elif args.strategy:
        asyncio.run(run(args.strategy, args.repeat, args.only))
    else:
        parser.error("give --strategy, --estimate or --compare")


if __name__ == "__main__":
    main()
