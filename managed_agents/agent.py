"""One question = one Managed Agents session: stream its events, run search_filings when asked, check the answer.

The data plane. setup.py must have run once (it saves the environment, agent and file IDs in state.json).

What still runs here, in this process, and not at Anthropic:
- search_filings (custom tool): Voyage, pgvector and the integrity check stay on this machine;
- the answer check (agent/hook.py post_answer), on the final ANSWER number;
- a wall-clock deadline per question (the session budget caps the money, not the time).

Usage, from the project root:
    python -m managed_agents.agent "What was KO's worst drawdown in 2022?"
"""
import asyncio
import json
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

from anthropic import Anthropic
from dotenv import load_dotenv

from agent import hook   # hook.GUARDRAILS is read at call time: the eval runner's --guardrails sets it
from agent.hook import WITHHELD_NOTE, QueryState, post_answer, request_cost
from filings.tool import run_search_filings
from managed_agents.config import MODEL, STATE_FILE

load_dotenv(".env")

DEADLINE = 300            # seconds per question, whole session (v1: API_DEADLINE per call + MAX_TOOL_TURNS)
BUDGET_CENTS = "10"       # hard cap per session at list prices: $0.10 (v1: MAX_COST_PER_QUERY $0.05 of tokens)
RUNTIME_USD_PER_HOUR = 0.08   # session running time, on top of tokens
ANSWER_LINE = re.compile(r"^\s*\**ANSWER:\**\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)
NUMBER = re.compile(r"^[-+]?\d[\d,]*(?:\.\d+)?$")


@dataclass
class Reply:
    """The same shape as agent.orchestrator.Reply, so tests/evals/run_evals.py can score both."""
    text: str               # the reply without the ANSWER line (plus WITHHELD_NOTE if the number was withheld)
    value: float | None     # the ANSWER number; None for N/A, withheld or missing
    structured: bool        # an ANSWER line was found and parsed (v1: a valid FinalAnswer came back)


@dataclass
class SessionInfo:
    """What a session leaves besides the reply: for the eval records and the comparison."""
    session_id: str = ""
    list_cost_usd: float | None = None   # the platform's own figure (rounded to the cent)
    active_seconds: float = 0.0
    stop_reason: str = ""
    written: dict = field(default_factory=dict)   # path -> content of the files the agent wrote
    stop: threading.Event = field(default_factory=threading.Event)   # set on timeout: the session thread quits


last_session: SessionInfo | None = None   # the latest question's session, for the eval records


def load_ids() -> dict:
    if not STATE_FILE.exists():
        sys.exit("managed_agents/state.json not found: run python -m managed_agents.setup first")
    return json.loads(STATE_FILE.read_text())


def split_answer(text: str) -> tuple[str, float | None, bool]:
    """The visible text, the ANSWER number (None for N/A) and whether a valid ANSWER line was found."""
    matches = list(ANSWER_LINE.finditer(text))
    if not matches:
        return text.strip(), None, False
    last = matches[-1]
    visible = (text[:last.start()] + text[last.end():]).strip()
    raw = last.group(1).strip().rstrip(".").replace("%", "").strip()
    if raw.upper() == "N/A":
        return visible, None, True
    if NUMBER.match(raw):
        return visible, float(raw.replace(",", "")), True
    return visible, None, False


def _text(blocks) -> str:
    return "\n".join(b.text for b in (blocks or []) if getattr(b, "type", "") == "text")


def _files_run_by(command: str, written: dict) -> list[str]:
    """The written files a bash command names, by full path or by file name (`cd /tmp && python a.py`).
    Only those count as its code: a file written earlier that the command does not run must not make an
    unrelated call (`echo 12.5`) look like it read the CSVs."""
    run = []
    for path, content in written.items():
        name = path.rsplit("/", 1)[-1]
        if path in command or re.search(rf"(?<![\w./-]){re.escape(name)}(?![\w.-])", command):
            run.append(content)
    return run


def _log_tool_use(event, state: QueryState, info: SessionInfo, pending: dict) -> None:
    """Record a built-in tool call. bash is logged as run_code, with the files it runs appended to its code,
    so post_answer's trust rules (a call that reads the CSVs, or only reuses trusted numbers) apply to
    `python script.py` the same way they apply to v1's run_code."""
    state.tool_calls += 1
    state.tool_names.append(event.name)
    tool_input = dict(event.input or {})
    path = str(tool_input.get("file_path"))
    if event.name == "write":
        info.written[path] = str(tool_input.get("content", ""))
    elif event.name == "edit" and path in info.written:
        old, new = tool_input.get("old_string"), tool_input.get("new_string")
        if isinstance(old, str) and isinstance(new, str) and old in info.written[path]:
            info.written[path] = info.written[path].replace(old, new)
        else:   # an edit we cannot replay: forget the file, so running it is not trusted (fails closed)
            del info.written[path]
    if event.name == "bash":
        command = str(tool_input.get("command", ""))
        code = "\n".join([command, *_files_run_by(command, info.written)])
        entry = {"name": "run_code", "input": {"code": code}, "result": "", "is_error": False, "blocked": False}
    else:
        entry = {"name": event.name, "input": tool_input, "result": "", "is_error": False, "blocked": False}
    state.tool_log.append(entry)
    pending[event.id] = entry


def _run_custom_tool(client: Anthropic, session_id: str, event, state: QueryState,
                     on_event: Callable[[str], None] | None) -> None:
    state.tool_calls += 1
    state.tool_names.append(event.name)
    if on_event:
        on_event(f"-> {event.name}")
    start = time.monotonic()
    if event.name == "search_filings":
        text, is_error = run_search_filings(dict(event.input or {}), verify_integrity=hook.GUARDRAILS)
    else:
        text, is_error = f"Unknown tool: {event.name}", True
    state.tool_log.append({"name": event.name, "input": dict(event.input or {}), "result": text,
                           "is_error": is_error, "blocked": False})
    if on_event:
        on_event(f"   {event.name} {'failed' if is_error else 'done'} ({time.monotonic() - start:.1f} s)")
    client.beta.sessions.events.send(session_id, events=[{
        "type": "user.custom_tool_result", "custom_tool_use_id": event.id,
        "content": [{"type": "text", "text": text}], "is_error": is_error}])


def run_session(client: Anthropic, ids: dict, question: str, state: QueryState, info: SessionInfo,
                on_event: Callable[[str], None] | None = None) -> str:
    """Runs one question in a new session and returns the agent's full reply text. Blocking."""
    # mount_path is rooted under /mnt/session/uploads/, so "/data/ko_us_d.csv" lands in MOUNT_DIR.
    resources = [{"type": "file", "file_id": f["file_id"], "mount_path": f"/data/{name}"}
                 for name, f in ids["files"].items()]
    session = client.beta.sessions.create(
        agent={"type": "agent", "id": ids["agent_id"], "version": ids["agent_version"]},
        environment_id=ids["environment_id"],
        resources=resources,
        budget={"type": "limit", "max_list_cost": {"amount": BUDGET_CENTS, "currency": "USD"}},
        title=question[:80],
    )
    info.session_id = session.id
    if info.stop.is_set():   # the deadline passed while the session was being created
        client.beta.sessions.events.send(session.id, events=[{"type": "user.interrupt"}])
        return ""
    replies: list[str] = []
    pending: dict[str, dict] = {}
    # Stream first, then send: the stream only delivers events that happen after it opens.
    with client.beta.sessions.events.stream(session.id) as stream:
        client.beta.sessions.events.send(session.id, events=[
            {"type": "user.message", "content": [{"type": "text", "text": question}]}])
        for event in stream:
            if info.stop.is_set():   # timed out: process_query sent the interrupt; run no more tools
                break
            kind = event.type
            if kind == "agent.message":
                replies.append(_text(event.content))
                if on_event:
                    on_event("writing...")
            elif kind == "agent.tool_use":
                _log_tool_use(event, state, info, pending)
                if on_event:
                    on_event(f"-> {event.name}")
                if event.evaluated_permission == "ask":   # not expected with always_allow; nobody is watching
                    client.beta.sessions.events.send(session.id, events=[{
                        "type": "user.tool_confirmation", "tool_use_id": event.id, "result": "deny"}])
            elif kind == "agent.tool_result":
                entry = pending.pop(event.tool_use_id, None)
                if entry is not None:
                    entry["result"] = _text(event.content)
                    entry["is_error"] = bool(event.is_error)
            elif kind == "agent.custom_tool_use":
                _run_custom_tool(client, session.id, event, state, on_event)
            elif kind == "span.model_request_end":
                u = event.model_usage
                usage = SimpleNamespace(input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                                        cache_read_input_tokens=u.cache_read_input_tokens,
                                        cache_creation_input_tokens=u.cache_creation_input_tokens,
                                        cache_creation=None)
                state.model_calls += 1
                state.cost_usd += request_cost(MODEL, usage)
                for key, n in (("input", u.input_tokens), ("cache_read", u.cache_read_input_tokens),
                               ("cache_write", u.cache_creation_input_tokens), ("output", u.output_tokens)):
                    state.tokens[key] += n or 0
            elif kind == "session.error":
                replies.append(f"[session error: {getattr(event.error, 'message', event.error)}]")
            elif kind == "session.status_idle":
                info.stop_reason = event.stop_reason.type
                if info.stop_reason != "requires_action":   # end_turn, budget_reached, retries_exhausted
                    break
            elif kind == "session.status_terminated":
                info.stop_reason = "terminated"
                break
    final = client.beta.sessions.retrieve(session.id)
    usage = final.usage
    if usage is not None:
        info.active_seconds = usage.active_seconds or 0.0
        if usage.list_cost is not None:
            info.list_cost_usd = int(usage.list_cost.amount) / 100
    state.cost_usd += info.active_seconds * RUNTIME_USD_PER_HOUR / 3600
    return "\n\n".join(r for r in replies if r)


async def process_query(client, sandbox, history, question: str, tools, state: QueryState | None = None,
                        on_event: Callable[[str], None] | None = None, info: SessionInfo | None = None) -> Reply:
    """Same call as agent.orchestrator.process_query, so the eval runner can drive v3 (client, sandbox, history
    and tools are ignored: the session has its own). Applies the deadline and the answer check."""
    global last_session
    state = state or QueryState()
    info = last_session = info or SessionInfo()
    api = Anthropic()
    ids = load_ids()
    try:
        text = await asyncio.wait_for(asyncio.to_thread(run_session, api, ids, question, state, info, on_event),
                                      DEADLINE)
    except TimeoutError:
        info.stop.set()   # the thread quits at its next event (or right after creating the session)
        if info.session_id:
            try:
                api.beta.sessions.events.send(info.session_id, events=[{"type": "user.interrupt"}])
            except Exception as exc:   # the budget still caps the session
                print(f"[interrupt failed for {info.session_id}: {exc}]", file=sys.stderr)
        return Reply(f"[no answer within {DEADLINE} s]", None, False)
    visible, value, found = split_answer(text)
    if info.stop_reason == "budget_reached":
        visible += f"\n[Stopped: the session reached its ${int(BUDGET_CENTS) / 100:.2f} budget.]"
    if value is not None and hook.GUARDRAILS and not post_answer(value, state):
        return Reply(visible + WITHHELD_NOTE, None, found)
    return Reply(visible, value, found)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('usage: python -m managed_agents.agent "question"')
    state, info = QueryState(), SessionInfo()
    reply = asyncio.run(process_query(None, None, [], " ".join(sys.argv[1:]), None, state=state, info=info,
                                      on_event=lambda line: print(f"  {line}", flush=True)))
    print(f"\n{reply.text}\n\nANSWER: {reply.value if reply.value is not None else 'N/A'}")
    print(f"\nsession {info.session_id}  stop: {info.stop_reason}  model calls: {state.model_calls}  "
          f"tools: {state.tool_names}")
    print(f"cost: ${state.cost_usd:.5f} (tokens + {info.active_seconds:.0f} s of runtime)  "
          f"platform list cost: {info.list_cost_usd}")
    print(f"trace: https://platform.claude.com/workspaces/default/sessions/{info.session_id}")


if __name__ == "__main__":
    main()
