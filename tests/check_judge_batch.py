"""Checks the batch judge offline: a fake Anthropic client stands in for the Batches API, so no API calls.

Usage, from the project root:
    python -m tests.check_judge_batch
"""
import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

from tests.evals import judge, run_evals
from tests.evals.cases import CASES

FILINGS = [c for c in CASES if c.must_mention][:3]


def message(text: str):
    return NS(content=[NS(type="text", text=text)],
              usage=NS(input_tokens=1_000, output_tokens=100, cache_read_input_tokens=0,
                       cache_creation_input_tokens=0, cache_creation=None))


class FakeBatches:
    """Records what was sent; retrieve() reports 'in_progress' `polls_before_end` times, then 'ended'."""
    def __init__(self, results, polls_before_end=0):
        self.sent, self.items, self.polls_left, self.retrieved = None, results, polls_before_end, 0

    def create(self, requests):
        self.sent = requests
        return NS(id="msgbatch_fake")

    def retrieve(self, batch_id):
        self.retrieved += 1
        status = "ended" if self.polls_left <= 0 else "in_progress"
        self.polls_left -= 1
        return NS(processing_status=status, request_counts=NS(processing=0, succeeded=1, errored=0,
                                                              expired=0, canceled=0))

    def results(self, batch_id):
        return iter(self.items)


def use(batches: FakeBatches) -> FakeBatches:
    judge._client = NS(messages=NS(batches=batches))
    return batches


def ok(name, cond, detail=""):
    return (name, bool(cond), detail)


def check_judge() -> list:
    out = []
    # The batch request is exactly the online one.
    b = use(FakeBatches([]))
    judge.submit_batch({"a-r1": ("The answer.", ("p1", "p2")), "b-r1": ("No points.", ())})
    out.append(ok("batch request == online request",
                  b.sent == [{"custom_id": "a-r1", "params": judge.judge_request("The answer.", ("p1", "p2"))}],
                  str(b.sent)))
    out.append(ok("items without points are not sent", len(b.sent) == 1))
    for bad in ("has space-r1", "x" * 65, "a.b-r1"):
        try:
            judge.submit_batch({bad: ("x", ("p",))})
            out.append(ok(f"custom_id rejected: {bad[:12]}", False))
        except ValueError:
            out.append(ok(f"custom_id rejected: {bad[:12]}", True))

    # Waiting: ends after two in-progress polls; gives up when max_wait runs out.
    b = use(FakeBatches([], polls_before_end=2))
    out.append(ok("wait: ends", judge.wait_batch("x", poll=0, max_wait=10) and b.retrieved == 3, b.retrieved))
    b = use(FakeBatches([], polls_before_end=99))
    out.append(ok("wait: gives up at max_wait", judge.wait_batch("x", poll=1, max_wait=0.5) is False))

    # Results in any order, every failure kind, and one missing.
    def err(kind):
        return NS(type="errored", error=NS(error=NS(type=kind)))
    b = use(FakeBatches([
        NS(custom_id="c-r1", result=NS(type="succeeded", message=message("1: NO\n2: YES"))),
        NS(custom_id="a-r1", result=NS(type="succeeded", message=message("1: YES\n2: YES"))),
        NS(custom_id="d-r1", result=err("invalid_request_error")),
        NS(custom_id="e-r1", result=err("overloaded_error")),
        NS(custom_id="f-r1", result=NS(type="expired")),
    ]))
    verdicts, usages = judge.batch_verdicts("x", {k: 2 for k in ("a-r1", "c-r1", "d-r1", "e-r1", "f-r1", "g-r1")})
    out.append(ok("verdicts matched by custom_id", verdicts["a-r1"] == [True, True]
                  and verdicts["c-r1"] == [False, True], str(verdicts)))
    out.append(ok("invalid request: not retryable", verdicts["d-r1"] == "errored (invalid_request_error)"))
    out.append(ok("server error: retryable", verdicts["e-r1"] == "errored (overloaded_error, retryable)"))
    out.append(ok("expired", verdicts["f-r1"] == "expired"))
    out.append(ok("missing result", verdicts["g-r1"] == "no result in the batch"))
    out.append(ok("usage of succeeded only", len(usages) == 2))
    return out


def record(case, run=1, judge_state="pending"):
    return {"id": case.id, "run": run, "number_ok": True, "path_ok": True, "missing_cites": [],
            "error": None, "answer": "an answer", "ok": False, "text_ok": None, "missed": [],
            "judge": judge_state, "tags": [], "expected": None, "value": None, "model_calls": 1,
            "cost_usd": 0.0, "seconds": 0.0}


def check_runner() -> list:
    out = []
    a, b, c = FILINGS
    results = [record(a), record(b), record(c), {**record(a, 2), "judge": None, "ok": True}]
    results[3].pop("judge")
    n = {r: len(r.must_mention) for r in FILINGS}
    fake = use(FakeBatches([
        NS(custom_id=f"{a.id}-r1", result=NS(type="succeeded",
                                             message=message("\n".join(f"{i}: YES" for i in range(1, n[a] + 1))))),
        NS(custom_id=f"{b.id}-r1", result=NS(type="succeeded", message=message("1: NO"))),
        NS(custom_id=f"{c.id}-r1", result=NS(type="expired")),
    ]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.jsonl"
        run_evals.write_results(path, results)
        asyncio.run(run_evals.judge_in_batch(results, path))
        saved = [json.loads(line) for line in path.read_text().splitlines()]
    out.append(ok("only pending records sent", len(fake.sent) == 3, len(fake.sent)))
    out.append(ok("all points YES -> ok", saved[0]["ok"] and saved[0]["text_ok"] and saved[0]["judge"] == "batch",
                  str(saved[0])))
    out.append(ok("a NO -> missed, not ok", not saved[1]["ok"] and saved[1]["missed"]
                  and saved[1]["error"] is None))
    out.append(ok("expired -> fails closed with the reason", not saved[2]["ok"]
                  and saved[2]["error"] == "judge batch: expired"))
    out.append(ok("batch id saved", all(r.get("judge_batch") == "msgbatch_fake" for r in saved[:3])))
    out.append(ok("record without judge untouched", saved[3]["ok"] and "judge_batch" not in saved[3]))

    # Resume: records already carry a batch id -> nothing is resubmitted, only collected.
    results = [{**record(a), "judge_batch": "msgbatch_old"}]
    fake = use(FakeBatches([NS(custom_id=f"{a.id}-r1", result=NS(type="succeeded", message=message("1: YES")))]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.jsonl"
        asyncio.run(run_evals.judge_in_batch(results, path))
    out.append(ok("resume: no new batch", fake.sent is None and results[0]["judge"] == "batch"))

    # The batch does not end in time -> records stay pending, with the id, and the file says so.
    results = [record(a)]
    use(FakeBatches([], polls_before_end=99))
    old = judge.MAX_BATCH_WAIT, judge.BATCH_POLL_SECONDS
    judge.MAX_BATCH_WAIT, judge.BATCH_POLL_SECONDS = 0.0, 0.01
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            asyncio.run(run_evals.judge_in_batch(results, path))
            saved = json.loads(path.read_text())
    finally:
        judge.MAX_BATCH_WAIT, judge.BATCH_POLL_SECONDS = old
    out.append(ok("timeout: stays pending with the id", saved["judge"] == "pending"
                  and saved["judge_batch"] == "msgbatch_fake"))

    # The online path still scores the same way (score_text), including a judge timeout.
    r = record(a, judge_state=None)
    run_evals.score_text(r, a, [True] * len(a.must_mention), None)
    out.append(ok("score_text: all mentioned -> ok", r["ok"] and r["text_ok"]))
    r = record(a, judge_state=None)
    run_evals.score_text(r, a, [], "judge did not answer within 120 s")
    out.append(ok("score_text: judge error fails closed", not r["ok"] and not r["text_ok"] and r["error"]))
    return out


def main() -> None:
    results = check_judge() + check_runner()
    failures = [(name, detail) for name, good, detail in results if not good]
    for name, detail in failures:
        print(f"FAIL {name}: {detail}")
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
