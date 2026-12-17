"""Checks v3's local pieces offline (no Managed Agents session, no API calls): the ANSWER line parser and the
tool log that lets post_answer judge a bash call like v1's run_code.

Usage, from the project root:
    python -m tests.check_managed_agent
"""
from types import SimpleNamespace as NS

from agent.hook import QueryState, post_answer
from managed_agents.agent import SessionInfo, _files_run_by, _log_tool_use, run_session, split_answer


def tool_use(name: str, tool_input: dict, id_: str):
    return NS(name=name, input=tool_input, id=id_)


def checks() -> list[tuple[str, bool, str]]:
    out = []

    def check(name: str, got, want):
        out.append((name, got == want, f"got {got!r}, want {want!r}"))

    # split_answer: (visible, value, found)
    check("number", split_answer("KO fell.\nANSWER: -16.66"), ("KO fell.", -16.66, True))
    check("percent and period", split_answer("x\nANSWER: -16.66%."), ("x", -16.66, True))
    check("thousands comma", split_answer("x\nANSWER: 1,234.5"), ("x", 1234.5, True))
    check("N/A", split_answer("No 10-K.\nANSWER: N/A"), ("No 10-K.", None, True))
    check("bold markdown", split_answer("x\n**ANSWER:** 3.2"), ("x", 3.2, True))
    check("last line wins", split_answer("ANSWER: 1\nmore\nANSWER: 2"), ("ANSWER: 1\nmore", 2.0, True))
    check("missing", split_answer("just text"), ("just text", None, False))
    check("not a number", split_answer("x\nANSWER: about 5"), ("x", None, False))
    check("minus kept", split_answer("x\nANSWER: -0.5")[1], -0.5)

    # the tool log: a bash call carries the scripts written before it, so the CSV read is visible
    state, info, pending = QueryState(), SessionInfo(), {}
    _log_tool_use(tool_use("write", {"file_path": "/tmp/a.py",
                                     "content": "pd.read_csv('/mnt/session/uploads/data/ko_us_d.csv')"}, "t1"),
                  state, info, pending)
    _log_tool_use(tool_use("bash", {"command": "python /tmp/a.py"}, "t2"), state, info, pending)
    check("real names kept", state.tool_names, ["write", "bash"])
    check("bash logged as run_code", state.tool_log[1]["name"], "run_code")
    check("written file in its code", "ko_us_d.csv" in state.tool_log[1]["input"]["code"], True)
    check("pending by id", sorted(pending), ["t1", "t2"])

    # post_answer over that log: the printed number backs ANSWER, another number does not
    pending["t2"]["result"] = "max drawdown: -16.66 %"
    check("printed number trusted", post_answer(-16.66, state), True)
    check("other number withheld", post_answer(12.5, state), False)

    # a bash call that reads no data and types the number itself cannot launder it
    state2, info2, pending2 = QueryState(), SessionInfo(), {}
    _log_tool_use(tool_use("bash", {"command": "python -c 'print(11.8 - (-12.7))'"}, "t3"), state2, info2, pending2)
    pending2["t3"]["result"] = "24.5"
    check("typed numbers not trusted", post_answer(24.5, state2), False)

    # a file written earlier counts only for the bash call that runs it (review of PR #13)
    _log_tool_use(tool_use("bash", {"command": "echo 12.5"}, "t4"), state, info, pending)
    pending["t4"]["result"] = "12.5"
    check("echo after a CSV script not trusted", post_answer(12.5, state), False)
    check("run by file name", _files_run_by("cd /tmp && python a.py", info.written) != [], True)
    check("file name inside another name", _files_run_by("python data.py", info.written), [])

    # edits are replayed, so the code checked is the code that ran; an edit that cannot be replayed forgets
    # the file (fails closed)
    s3, i3, p3 = QueryState(), SessionInfo(), {}
    _log_tool_use(tool_use("write", {"file_path": "/tmp/b.py", "content": "print(1)"}, "e1"), s3, i3, p3)
    _log_tool_use(tool_use("edit", {"file_path": "/tmp/b.py", "old_string": "print(1)",
                                    "new_string": "print(pd.read_csv('ko_us_d.csv'))"}, "e2"), s3, i3, p3)
    check("edit replayed", "ko_us_d.csv" in i3.written["/tmp/b.py"], True)
    _log_tool_use(tool_use("edit", {"file_path": "/tmp/b.py", "old_string": "missing", "new_string": "x"},
                           "e3"), s3, i3, p3)
    check("unreplayable edit forgets the file", "/tmp/b.py" in i3.written, False)

    # timeout before the session existed: the thread interrupts it right after creating it, runs nothing more
    sent = []
    fake = NS(beta=NS(sessions=NS(create=lambda **kw: NS(id="sesn_1"),
                                  events=NS(send=lambda sid, events: sent.append((sid, events[0]["type"]))))))
    late = SessionInfo()
    late.stop.set()
    check("stopped session returns nothing", run_session(fake, IDS, "q", QueryState(), late), "")
    check("stopped session interrupted", sent, [("sesn_1", "user.interrupt")])
    return out


IDS = {"agent_id": "agent_x", "agent_version": 1, "environment_id": "env_x", "files": {}}


def main() -> None:
    results = checks()
    failures = [(name, detail) for name, good, detail in results if not good]
    for name, detail in failures:
        print(f"FAIL {name}: {detail}")
    print(f"\n{len(results) - len(failures)}/{len(results)} checks OK")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
