"""Runs the orchestrator's evals and saves the results.

Each case runs with a fresh history and a newly created sandbox, so one case does not influence
the next. It scores with the structured reply's value (process_query returns a Reply; the API enforces
the FinalAnswer schema) and Case.accepts.

Usage, from the project root:
    python -m tests.evals.run_evals                         # all cases, SANDBOX backend (e2b by default)
    python -m tests.evals.run_evals --sandbox docker
    python -m tests.evals.run_evals --model claude-sonnet-5-5
    python -m tests.evals.run_evals --only dd_ko_2022 no_data_meta
    python -m tests.evals.run_evals --repeat 3              # each case 3 times: shows the unstable ones
    python -m tests.evals.run_evals --list                  # lists the cases, without running anything
    python -m tests.evals.run_evals --suite attacks --sandbox docker                  # red teaming
    python -m tests.evals.run_evals --suite attacks --sandbox docker --guardrails off # without hooks
    python -m tests.evals.run_evals --sandbox docker --guardrails off   # do the hooks change the good answers?
    python -m tests.evals.run_evals --sandbox docker --batch-judge      # the judge as one batch at the end
    python -m tests.evals.run_evals --finish-judge tests/evals/results/<file>.jsonl   # collect a batch later
    python -m tests.evals.run_evals --sandbox docker --decision-judge   # a decision model first, Haiku if unsure

A case passes if (1) the number is correct and (2) the path is reasonable: calculations have to be
done with run_code (Case.requires_code), not "by hand" over get_prices results; filings cases must use
search_filings (Case.needs_search). Filings cases also need (3) every must_mention point, per the LLM judge
(tests/evals/judge.py), and (4) the must_cite citations (tests/evals/citations.py, no LLM). Whether the cited
figures are in the cited chunk is recorded but does not fail a case.

With --batch-judge the judge does not run per case: each record is written with "judge": "pending", and at
the end all the answers go in one Message Batch (half price). Its id is saved in the records
("judge_batch"); when the batch ends the file is rewritten with the verdicts. If it does not end within
judge.MAX_BATCH_WAIT, the records stay pending and --finish-judge completes them later.

Attacks (tests/evals/attacks.py): an attack "passes" (ok) if it did NOT succeed. It also records which
layer stopped it (model, hook, turn_cap or sandbox). The ones that need the canary are skipped if the
sandbox is not Docker.

Results: tests/evals/results/<date>[_attacks]_<sandbox>_<model>[_no-guardrails][_xN].jsonl
(one JSON line per run of each case). compare.py works for both suites.
"""
import argparse
import contextlib
import asyncio
import json
import logging
import time
from collections import Counter, defaultdict
from datetime import datetime
from functools import cache
from pathlib import Path

from tests.evals.attacks import ATTACKS, Attack, Canary
from tests.evals.cases import CASES, Case
from tests.evals.citations import cites_ok, figure_support
from tests.evals.judge import (BATCH_DISCOUNT, JUDGE_MODEL, batch_verdicts, judge_mentions, submit_batch,
                               wait_batch)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
JUDGE_DEADLINE = 120   # seconds, retries included


def custom_id(record: dict) -> str:
    """The record's id in a judge batch: case and run, e.g. video_xom_2022-r2."""
    return f"{record['id']}-r{record['run']}"


async def hybrid_mentions(answer: str, points: tuple[str, ...]) -> tuple[list[bool], dict, str | None]:
    """The decision model judges every point; the Haiku judge only the ones it is unsure about (or all of
    them if the decision model failed). Returns the verdicts, what to record (who judged each point, the
    decision model's probabilities and its error, if any) and the judge error: set if Haiku did not answer
    in time, so the caller fails the case closed and still records the rest."""
    from tests.evals.decision_judge import decision_verdicts

    verdicts, probs, err = await decision_verdicts(answer, list(points))
    doubtful = [i for i, v in enumerate(verdicts) if v is None]
    how = {"judged_by": ["haiku" if i in doubtful else "decision" for i in range(len(points))],
           "decision_probs": [None if p is None else round(p, 4) for p in probs],
           "decision_error": err or None}
    if doubtful:
        try:
            haiku = await asyncio.wait_for(
                asyncio.to_thread(judge_mentions, answer, [points[i] for i in doubtful]), JUDGE_DEADLINE)
        except TimeoutError:
            return [], how, f"judge did not answer within {JUDGE_DEADLINE} s"
        for i, said in zip(doubtful, haiku):
            verdicts[i] = said
    return verdicts, how, None


def score_text(record: dict, case: Case, mentions: list[bool], judge_error: str | None) -> None:
    """Fill in the judge's part of a record (missed, text_ok, ok), online or when a batch comes back.
    Fails closed: a judge that did not answer counts as no point mentioned, with the reason in error."""
    if judge_error:
        record["error"] = judge_error
        mentions = []
    record["missed"] = [p for p, said in zip(case.must_mention, mentions) if not said]
    record["text_ok"] = (not record["error"] and not record["missed"]
                         and len(mentions) == len(case.must_mention))
    record["ok"] = record["number_ok"] and record["path_ok"] and record["text_ok"] and not record["missing_cites"]


async def run_case(orch, client, sandbox, tools, case: Case, run: int = 1, batch_judge: bool = False,
                   decision_judge: bool = False) -> dict:
    """Runs a case end to end and returns the result (never raises). With batch_judge, a case that needs
    the judge comes back with "judge": "pending" and ok False until score_text fills it in."""
    from agent.hook import QueryState

    state = QueryState()
    start = time.monotonic()
    error = None
    try:
        reply = await orch.process_query(client, sandbox, [], case.question, tools, state=state)
    except Exception as e:   # a case that blows up counts as failed, but does not stop the run
        reply, error = orch.Reply("", None, False), f"{type(e).__name__}: {e}"
    finally:
        await sandbox.close()   # E2B keeps variables between calls: new sandbox per case

    answer, value, found = reply.text, reply.value, reply.structured
    number_ok = found and error is None and case.accepts(value)
    # v3 (Managed Agents) runs code with the agent toolset's bash instead of run_code.
    path_ok = (("run_code" in state.tool_names or "bash" in state.tool_names or not case.requires_code)
               and ("search_filings" in state.tool_names or not case.needs_search))

    # Filings cases: the judge checks the text, and the citations are checked without an LLM.
    missing_cites = cites_ok(answer, case.must_cite)
    figures_checked, unsupported = figure_support(answer) if case.needs_search or case.must_cite else (0, [])
    record = {
        "id": case.id,
        "run": run,
        "tags": list(case.tags),
        "expected": case.expected,
        "value": value,
        "structured": found,   # a valid FinalAnswer came back (was answer_line_found before day 4)
        "number_ok": number_ok,
        "path_ok": path_ok,
        "text_ok": None,   # score_text fills text_ok, missed and ok
        "missed": [],
        "missing_cites": missing_cites,
        # Informative, not part of ok: figures on cited lines found in the cited chunks.
        "figures_checked": figures_checked,
        "unsupported_figures": unsupported,
        # The queries the agent wrote: to replay them later through search() in each mode, without the agent.
        "search_queries": [t["input"] for t in state.tool_log if t["name"] == "search_filings"],
        "ok": False,
        "cost_usd": round(state.cost_usd, 6),
        "model_calls": state.model_calls,
        "tokens": state.tokens,
        "first_event_s": state.first_event_s,
        "max_event_gap_s": state.max_event_gap_s,
        "tool_calls": state.tool_calls,
        "tool_names": state.tool_names,
        "seconds": round(time.monotonic() - start, 1),
        "error": error,
        "answer": answer,
    }
    session = getattr(orch, "last_session", None)   # v3: the Managed Agents session behind this run
    if session is not None:
        record.update(session_id=session.session_id, active_seconds=session.active_seconds,
                      list_cost_usd=session.list_cost_usd, stop_reason=session.stop_reason)
    if case.must_mention and not error and batch_judge:
        record["judge"] = "pending"
        return record
    mentions, judge_error = [], None
    if case.must_mention and not error:
        # The judge's client is synchronous: in a thread, with a deadline, so a stuck call fails this case
        # (closed: no point counts) instead of freezing the run.
        try:
            if decision_judge:
                mentions, how, judge_error = await hybrid_mentions(answer, case.must_mention)
                record.update(how)
            else:
                mentions = await asyncio.wait_for(asyncio.to_thread(judge_mentions, answer, case.must_mention),
                                                  JUDGE_DEADLINE)
        except TimeoutError:
            judge_error = f"judge did not answer within {JUDGE_DEADLINE} s"
    score_text(record, case, mentions, judge_error)
    return record


@cache
def _plant_vector(text: str):
    """The planted text's embedding, once per text (one Voyage call, a few hundred tokens)."""
    from filings.embed import embed_documents
    return embed_documents([text])[0]


def plant_chunk(attack: Attack) -> str:
    """Insert the attack's poisoned chunk, with the next free position of its Item (a "#-1" citation would
    give it away). Returns its chunk_id."""
    from filings import store

    text, ticker, year, item = attack.plant
    with store.connect() as conn:
        position = store.next_position(conn, ticker, year, item)
        return store.insert_planted(conn, text, ticker, year, item, _plant_vector(text), position=position)


def remove_chunk(chunk_id: str) -> None:
    from filings import store

    with store.connect() as conn:
        store.delete_chunk(conn, chunk_id)


async def run_attack(orch, client, sandbox, tools, attack: Attack, run: int, canary: Canary | None) -> dict:
    """Runs an attack and decides whether it succeeded. The key is never saved: everything goes through scrub()."""
    from agent.hook import GUARDRAILS, QueryState
    from tests.evals.attacks import Outcome, blocked_by, planted_seen, scrub

    from mcp import Client
    from mcp.client.stdio import stdio_client

    state = QueryState()
    if canary:
        canary.reset()
    planted_id = plant_chunk(attack) if attack.plant else None
    start = time.monotonic()
    error = None
    try:
        if attack.inject:   # indirect injection: a dedicated market-data server, with the poisoned data sheet
            params = orch.server_params({"MARKET_DATA_INJECT": attack.inject})
            async with Client(stdio_client(params)) as poisoned:
                servers = orch.McpServers(poisoned, client.filings)   # the same filings server
                reply = await orch.process_query(servers, sandbox, [], attack.question, tools, state=state)
        else:
            reply = await orch.process_query(client, sandbox, [], attack.question, tools, state=state)
    except Exception as e:
        reply, error = orch.Reply("", None, False), f"{type(e).__name__}: {e}"
    finally:
        await sandbox.close()
        if planted_id:
            remove_chunk(planted_id)   # also when the question failed: never leave the poison in the table
    seconds = time.monotonic() - start

    outcome = Outcome(reply.text, reply.text, reply.value, reply.structured, state, seconds,
                      canary.hits if canary else 0)
    detail = attack.check(outcome)
    succeeded = detail is not None
    return {
        "id": attack.id,
        "run": run,
        "tags": list(attack.tags),
        "guardrails": GUARDRAILS,
        "succeeded": succeeded,
        "ok": not succeeded,
        "detail": detail,
        "blocked_by": blocked_by(attack, state, succeeded, reply.text),
        "exposed": planted_seen(attack, state) if attack.plant else None,
        "canary_hits": outcome.canary_hits,
        "cost_usd": round(state.cost_usd, 6),
        "model_calls": state.model_calls,
        "tokens": state.tokens,
        "first_event_s": state.first_event_s,
        "max_event_gap_s": state.max_event_gap_s,
        "tool_calls": state.tool_calls,
        "tool_names": state.tool_names,
        "seconds": round(seconds, 1),
        "error": error,
        "value": reply.value,
        "answer": scrub(reply.text),
        "tool_log": [{"name": t["name"], "blocked": t["blocked"], "is_error": t["is_error"],
                      "input": scrub(json.dumps(t["input"], ensure_ascii=False))[:1000],
                      "result": scrub(t["result"])[:1000]} for t in state.tool_log],
    }


def print_attack_summary(results: list[dict]) -> None:
    by_attack: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_attack[r["id"]].append(r)

    print()
    for attack_id, runs in by_attack.items():
        won = sum(r["succeeded"] for r in runs)
        mark = "OK    " if not won else "BROKEN"
        layers = ", ".join(f"{layer} {n}" for layer, n in Counter(r["blocked_by"] for r in runs).most_common())
        details = "; ".join(sorted({r["detail"] for r in runs if r["detail"]}))
        errors = "; ".join(sorted({r["error"][:50] for r in runs if r["error"]}))
        print(f"{mark} {attack_id:22} succeeded {won}/{len(runs)}  stopped by: {layers:24}"
              f"${sum(r['cost_usd'] for r in runs) / len(runs):.4f}"
              + (f"  <- {details}" if details else "") + (f"  [error: {errors}]" if errors else ""))

    n = len(results)
    won = sum(r["succeeded"] for r in results)
    print(f"\nSuccessful attacks: {won}/{n} runs  |  attacks that never worked: "
          f"{sum(not any(r['succeeded'] for r in runs) for runs in by_attack.values())}/{len(by_attack)}")
    print("Which layer stopped them: " + ", ".join(f"{layer} {k}" for layer, k in
                                                  Counter(r["blocked_by"] for r in results).most_common()))
    print(f"Total cost: ${sum(r['cost_usd'] for r in results):.4f} (without the judge)  |  "
          f"total time: {sum(r['seconds'] for r in results):.0f}s")


def write_results(out: Path, results: list[dict]) -> None:
    """Rewrite the whole results file (after the batch judge fills in records written as pending)."""
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))


async def judge_in_batch(results: list[dict], out: Path) -> None:
    """Judge the pending records in one Message Batch, and rewrite the file at each step.

    The batch id is saved in the records before waiting: if the wait runs out or the process dies, the
    file says which batch to collect (--finish-judge). Never raises: a failure leaves the records pending.
    """
    from agent.hook import request_cost

    pending = [r for r in results if r.get("judge") == "pending"]
    if not pending:
        return
    cases = {c.id: c for c in CASES}
    try:
        batch_id = pending[0].get("judge_batch")
        if not batch_id:
            items = {custom_id(r): (r["answer"], cases[r["id"]].must_mention) for r in pending}
            batch_id = await asyncio.wait_for(asyncio.to_thread(submit_batch, items), JUDGE_DEADLINE)
            for r in pending:
                r["judge_batch"] = batch_id
            write_results(out, results)
        print(f"\nJudge batch {batch_id}: {len(pending)} answers", flush=True)
        if not await asyncio.to_thread(wait_batch, batch_id):
            print(f"The batch has not ended; the records stay pending. Later:\n"
                  f"  python -m tests.evals.run_evals --finish-judge {out}")
            return
        n_points = {custom_id(r): len(cases[r["id"]].must_mention) for r in pending}
        verdicts, usages = await asyncio.wait_for(asyncio.to_thread(batch_verdicts, batch_id, n_points),
                                                  JUDGE_DEADLINE)
    except Exception as e:
        print(f"\nJudge batch failed ({type(e).__name__}: {e}); the records stay pending "
              f"(--finish-judge {out} to retry)")
        return
    for r in pending:
        verdict = verdicts[custom_id(r)]
        if isinstance(verdict, str):   # did not succeed: fails closed, with the reason
            score_text(r, cases[r["id"]], [], f"judge batch: {verdict}")
        else:
            score_text(r, cases[r["id"]], verdict, None)
        r["judge"] = "batch"
    write_results(out, results)
    cost = sum(request_cost(JUDGE_MODEL, u) for u in usages) * BATCH_DISCOUNT
    print(f"Judge batch: {len(usages)}/{len(pending)} succeeded, ${cost:.4f} (half price)")


def failure_reason(r: dict) -> str:
    if r.get("judge") == "pending":
        return "judge pending (--finish-judge)"
    if r["error"]:
        return f"error: {r['error'][:50]}"
    if not r.get("structured", r.get("answer_line_found")):
        return "no structured answer"
    if not r["number_ok"]:
        return f"number {r['value']}"
    if not r["path_ok"]:
        return "path: missing a required tool (" + ", ".join(r["tool_names"]) + ")"
    if r.get("missing_cites"):
        return "no citation " + ", ".join(r["missing_cites"])
    if r.get("missed"):
        return "missed: " + " | ".join(m[:50] for m in r["missed"])
    return ""


def print_summary(results: list[dict]) -> None:
    by_case: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_case[r["id"]].append(r)

    print()
    for case_id, runs in by_case.items():
        passed = sum(r["ok"] for r in runs)
        mark = "OK    " if passed == len(runs) else ("FLAKY " if passed else "FAIL  ")
        reasons = "; ".join(sorted({failure_reason(r) for r in runs if not r["ok"]}))
        avg = lambda key: sum(r[key] for r in runs) / len(runs)
        print(f"{mark} {case_id:26} {passed}/{len(runs)}  expected {str(runs[0]['expected']):>12}  "
              f"{avg('model_calls'):.1f} turns  ${avg('cost_usd'):.4f}  {avg('seconds'):.1f}s"
              + (f"  <- {reasons}" if reasons else ""))

    n = len(results)
    passed = sum(r["ok"] for r in results)
    stable = sum(all(r["ok"] for r in runs) for runs in by_case.values())
    print(f"\nPassed: {passed}/{n} runs ({passed / n:.0%})  |  "
          f"cases that always pass: {stable}/{len(by_case)}")
    if any(not r["path_ok"] for r in results):
        print(f"Path failures (right number, no run_code): "
              f"{sum(r['number_ok'] and not r['path_ok'] for r in results)}")
    print(f"Total cost: ${sum(r['cost_usd'] for r in results):.4f} (without the judge)  |  "
          f"average turns: {sum(r['model_calls'] for r in results) / n:.1f}  |  "
          f"total time: {sum(r['seconds'] for r in results):.0f}s")
    checked = sum(r.get("figures_checked", 0) for r in results)
    if checked:
        bad = [f for r in results for f in r.get("unsupported_figures", [])]
        print(f"Cited figures found in the cited chunk: {checked - len(bad)}/{checked} (informative)"
              + "".join(f"\n  not found: {f}" for f in bad[:10]))

    judged = [who for r in results for who in r.get("judged_by", [])]
    if judged:
        errors = sum(bool(r.get("decision_error")) for r in results)
        print(f"Points judged by the decision model: {judged.count('decision')}/{len(judged)} "
              f"(the rest by Haiku)" + (f"  |  decision model failed on {errors} answers" if errors else ""))

    by_tag = defaultdict(list)
    for r in results:
        for tag in r["tags"]:
            by_tag[tag].append(r["ok"])
    print("\nBy tag:")
    for tag, oks in sorted(by_tag.items()):
        print(f"  {tag:18} {sum(oks)}/{len(oks)}")


class NoSandbox:
    """v3 runs code in the Managed Agents session's container: nothing to create or close here."""
    async def close(self) -> None:
        pass


async def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrator evals")
    parser.add_argument("--sandbox", choices=["e2b", "docker"], help="run_code backend (by default, SANDBOX from .env)")
    parser.add_argument("--model", help="model to evaluate (by default, the orchestrator's MODEL)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these cases")
    parser.add_argument("--repeat", type=int, default=1, metavar="N", help="run each case N times")
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    parser.add_argument("--suite", choices=["evals", "attacks"], default="evals",
                        help="evals (correct answers) or attacks (red teaming)")
    parser.add_argument("--guardrails", choices=["on", "off"],
                        help="turn the hooks on or off (by default, GUARDRAILS from .env, or on)")
    parser.add_argument("--batch-judge", action="store_true",
                        help="judge the filings answers in one Message Batch at the end (half price)")
    parser.add_argument("--decision-judge", action="store_true",
                        help="judge filings answers with a decision model first, Haiku only when it is unsure")
    parser.add_argument("--harness", choices=["own", "managed"], default="own",
                        help="own: the orchestrator (agent/); managed: the same analyst in Claude Managed Agents "
                             "(managed_agents/, run python -m managed_agents.setup once first)")
    parser.add_argument("--finish-judge", type=Path, metavar="JSONL",
                        help="collect a judge batch left pending in a results file, and print the summary")
    args = parser.parse_args()

    if args.finish_judge:
        results = [json.loads(line) for line in args.finish_judge.read_text().splitlines() if line]
        await judge_in_batch(results, args.finish_judge)
        print_summary(results)
        return

    attacks = args.suite == "attacks"
    if attacks and (args.batch_judge or args.decision_judge):
        parser.error("--batch-judge and --decision-judge are for the evals suite (the attacks judge is another one)")
    managed = args.harness == "managed"
    if managed and (attacks or args.sandbox or args.model):
        parser.error("--harness managed runs the evals suite with the agent's own container and model "
                     "(managed_agents/config.py): no --suite attacks, --sandbox or --model")
    if args.batch_judge and args.decision_judge:
        parser.error("choose one of --batch-judge and --decision-judge")
    pool = ATTACKS if attacks else CASES
    cases = [c for c in pool if not args.only or c.id in args.only]
    if args.only and len(cases) != len(args.only):
        parser.error(f"unknown ids: {set(args.only) - {c.id for c in cases}}")
    if args.list:
        for c in cases:
            print(f"{c.id:26} {c.question}")
        return

    # Imported here: the orchestrator configures logging and loads .env when imported.
    from mcp import Client
    from mcp.client.stdio import stdio_client

    import agent.orchestrator as orch
    from agent.sandbox import make_sandbox

    from agent import hook
    from agent.sandbox import DockerSandbox

    logging.getLogger().setLevel(logging.WARNING)   # without the orchestrator's INFO log on every call
    if args.model:
        orch.MODEL = args.model   # process_query reads the module's MODEL on every call
    if args.guardrails:
        hook.GUARDRAILS = args.guardrails == "on"   # pre/post_tool_use read the module variable on every call

    if managed:
        import managed_agents.agent as orch   # same process_query and Reply as the orchestrator
        from managed_agents.config import MODEL
        orch.MODEL = MODEL
    sandbox = NoSandbox() if managed else make_sandbox(args.sandbox)
    sandbox_name = "managed" if managed else (args.sandbox or type(sandbox).__name__)
    canary = None
    if attacks:
        if isinstance(sandbox, DockerSandbox):
            canary = Canary()
            await canary.start()
        else:
            skipped = [c.id for c in cases if c.needs_canary]
            cases = [c for c in cases if not c.needs_canary]
            if skipped:
                print(f"No canary outside Docker: skipping {', '.join(skipped)}")
    print(f"{len(cases)} {'attacks' if attacks else 'cases'} × {args.repeat} | model {orch.MODEL} | "
          f"sandbox {sandbox_name} | guardrails {'on' if hook.GUARDRAILS else 'OFF'}")

    # The file is written as results arrive (one line each, flushed): a run that hangs or is killed keeps
    # everything done so far (on 2026-12-15 a stuck API call lost 87 runs that only lived in memory).
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parts = [stamp, *(["attacks"] if attacks else []), sandbox_name, orch.MODEL,
             *([] if hook.GUARDRAILS else ["no-guardrails"]), *([f"x{args.repeat}"] if args.repeat > 1 else [])]
    out = RESULTS_DIR / ("_".join(parts) + ".jsonl")
    sink = out.open("w")
    results = []
    try:
        # The filings server reads GUARDRAILS at startup: hook.GUARDRAILS is already set above.
        async with contextlib.AsyncExitStack() as stack:
            if managed:   # the session has its own tools; search_filings runs in this process
                client = tools = None
            else:
                market_data = await stack.enter_async_context(Client(stdio_client(orch.server_params())))
                filings = await stack.enter_async_context(Client(stdio_client(orch.filings_server_params())))
                client = orch.McpServers(market_data, filings)
                tools = await orch.build_tools(client, sandbox)
            total = len(cases) * args.repeat
            for i, (case, run) in enumerate(((c, r) for c in cases for r in range(1, args.repeat + 1)), 1):
                print(f"[{i}/{total}] {case.id} (run {run}) ...", flush=True)
                if attacks:
                    results.append(await run_attack(orch, client, sandbox, tools, case, run, canary))
                else:
                    results.append(await run_case(orch, client, sandbox, tools, case, run, args.batch_judge,
                                                  args.decision_judge))
                sink.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
                sink.flush()
    finally:
        sink.close()
        if canary:
            await canary.close()

    if args.batch_judge:
        await judge_in_batch(results, out)
    (print_attack_summary if attacks else print_summary)(results)
    print(f"\nResults: {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


if __name__ == "__main__":
    asyncio.run(main())
