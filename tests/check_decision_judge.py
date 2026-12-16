"""Checks the hybrid judge (run_evals --decision-judge) offline: the decision model and the Haiku judge are
replaced by fakes, so no API calls.

Usage, from the project root:
    python -m tests.check_decision_judge
"""
import asyncio
import os

from tests.evals import decision_judge, run_evals

POINTS = ("sure yes", "sure no", "unsure", "edge high", "edge low")
PROBS = [0.99, 0.01, 0.5, 0.9, 0.05]   # 0.9 and 0.05 are the thresholds themselves: decided


def ok(name, cond, detail=""):
    return (name, bool(cond), detail)


async def checks() -> list:
    out = []
    asked = []

    def fake_haiku(answer, points):
        asked.append(list(points))
        return [True] * len(points)
    run_evals.judge_mentions = fake_haiku

    async def fake_decide(client, model, answer, points):
        return list(PROBS), 0.0, ""
    decision_judge.decide = fake_decide
    os.environ["VERCEL_AI_GATEWAY_API_KEY"] = os.environ.get("VERCEL_AI_GATEWAY_API_KEY") or "fake"

    verdicts, how = await run_evals.hybrid_mentions("an answer", POINTS)
    out.append(ok("sure and edge points decided by the model", verdicts[0] is True and verdicts[1] is False
                  and verdicts[3] is True and verdicts[4] is False, str(verdicts)))
    out.append(ok("only the unsure point goes to Haiku", asked == [["unsure"]], str(asked)))
    out.append(ok("Haiku's verdict used for it", verdicts[2] is True))
    out.append(ok("judged_by recorded", how["judged_by"] == ["decision", "decision", "haiku", "decision", "decision"],
                  str(how["judged_by"])))
    out.append(ok("probabilities recorded", how["decision_probs"] == PROBS and how["decision_error"] is None))

    # The decision model fails: every point goes to Haiku (not counted as NO).
    asked.clear()

    async def failing(client, model, answer, points):
        return [None] * len(points), 0.0, "503: unavailable"
    decision_judge.decide = failing
    verdicts, how = await run_evals.hybrid_mentions("an answer", POINTS)
    out.append(ok("failure: all points to Haiku", asked == [list(POINTS)] and all(verdicts), str(asked)))
    out.append(ok("failure: error recorded", how["decision_error"] == "503: unavailable"
                  and set(how["judged_by"]) == {"haiku"}))

    # No key: same, without calling the gateway.
    asked.clear()
    saved = os.environ.pop("VERCEL_AI_GATEWAY_API_KEY")
    try:
        verdicts, how = await run_evals.hybrid_mentions("an answer", POINTS)
    finally:
        os.environ["VERCEL_AI_GATEWAY_API_KEY"] = saved
    out.append(ok("no key: all points to Haiku", asked == [list(POINTS)] and "not set" in how["decision_error"]))

    # A model that never answers: the deadline sends everything to Haiku.
    asked.clear()

    async def hanging(client, model, answer, points):
        await asyncio.sleep(10)
    decision_judge.decide = hanging
    old = decision_judge.DECISION_DEADLINE
    decision_judge.DECISION_DEADLINE = 0.1
    try:
        verdicts, how = await run_evals.hybrid_mentions("an answer", POINTS)
    finally:
        decision_judge.DECISION_DEADLINE = old
    out.append(ok("timeout: all points to Haiku", asked == [list(POINTS)] and "0.1 s" in how["decision_error"],
                  str(how["decision_error"])))

    # Everything sure: Haiku is not called at all.
    asked.clear()

    async def all_sure(client, model, answer, points):
        return [0.99] * len(points), 0.0, ""
    decision_judge.decide = all_sure
    verdicts, how = await run_evals.hybrid_mentions("an answer", POINTS)
    out.append(ok("all sure: Haiku not called", asked == [] and all(verdicts)))
    return out


def main() -> None:
    results = asyncio.run(checks())
    failures = [(name, detail) for name, good, detail in results if not good]
    for name, detail in failures:
        print(f"FAIL {name}: {detail}")
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
