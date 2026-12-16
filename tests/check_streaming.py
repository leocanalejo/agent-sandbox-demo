"""Checks the streamed model call offline: a fake stream stands in for the API, so no API calls.

Usage, from the project root:
    python -m tests.check_streaming
"""
import asyncio
from types import SimpleNamespace as NS

from agent import orchestrator as orch
from agent.hook import QueryState


def block_start(kind: str, name: str = ""):
    return NS(type="content_block_start", content_block=NS(type=kind, name=name))


class FakeStream:
    """Yields (delay, event) pairs, then returns `final` from get_final_message()."""
    def __init__(self, script, final, headers_delay=0.0):
        self.script, self.final, self.closed, self.headers_delay = script, final, False, headers_delay

    async def __aenter__(self):   # the real manager sends the request and waits for the headers here
        await asyncio.sleep(self.headers_delay)
        return self

    async def __aexit__(self, *exc):
        self.closed = True

    def __aiter__(self):
        return self._events()

    async def _events(self):
        for delay, event in self.script:
            await asyncio.sleep(delay)
            yield event

    async def get_final_message(self):
        return self.final


def use(stream: FakeStream) -> dict:
    """Make orch.anthropic.messages.stream return `stream`, and capture the arguments it was called with."""
    seen = {}

    def fake_stream(**kwargs):
        seen.update(kwargs)
        return stream
    orch.anthropic = NS(messages=NS(stream=fake_stream))
    return seen


def ok(name, cond, detail=""):
    return (name, bool(cond), detail)


async def checks() -> list:
    out = []
    final = NS(content=[], usage=None)

    # A normal turn: progress lines, timing, the final message, the request arguments.
    stream = FakeStream([(0.05, NS(type="message_start")), (0, block_start("thinking")),
                         (0.1, block_start("tool_use", "run_code")), (0, block_start("text")),
                         (0, NS(type="message_stop"))], final, headers_delay=0.1)
    seen = use(stream)
    state, lines = QueryState(), []
    got = await orch.call_model([], [], state, lines.append)
    out.append(ok("returns the final message", got is final))
    out.append(ok("progress lines", lines == ["thinking...", "-> run_code", "writing..."], str(lines)))
    # Timed from before the request: 0.1 s of headers + 0.05 s to the first event.
    out.append(ok("first event time includes the headers wait",
                  len(state.first_event_s) == 1 and 0.14 <= state.first_event_s[0] < 0.6,
                  str(state.first_event_s)))
    out.append(ok("max gap", 0.09 <= state.max_event_gap_s < 0.5, str(state.max_event_gap_s)))
    out.append(ok("output_format sent", seen.get("output_format") is orch.FinalAnswer))
    out.append(ok("cache_control sent directly", seen.get("cache_control") == {"type": "ephemeral"}
                  and "extra_body" not in seen, str(seen.keys())))
    out.append(ok("stream closed", stream.closed))

    # No on_event (the evals): runs silently.
    use(FakeStream([(0, block_start("text"))], final))
    out.append(ok("no on_event: fine", await orch.call_model([], [], QueryState()) is final))

    # A stalled stream: StreamStalled after STREAM_IDLE, long before API_DEADLINE.
    old = orch.STREAM_IDLE, orch.API_DEADLINE
    orch.STREAM_IDLE, orch.API_DEADLINE = 0.1, 5
    try:
        stream = FakeStream([(0, NS(type="message_start")), (10, NS(type="message_stop"))], final)
        use(stream)
        try:
            await orch.call_model([], [], QueryState())
            out.append(ok("stall raises StreamStalled", False))
        except orch.StreamStalled as e:
            out.append(ok("stall raises StreamStalled", "0.1 s" in str(e), str(e)))
        out.append(ok("stalled stream closed", stream.closed))

        # Headers that never come: also StreamStalled, not the total deadline.
        use(FakeStream([], final, headers_delay=10))
        try:
            await orch.call_model([], [], QueryState())
            out.append(ok("no headers raises StreamStalled", False))
        except orch.StreamStalled as e:
            out.append(ok("no headers raises StreamStalled", "headers" in str(e), str(e)))

        # A stream that trickles (every gap under STREAM_IDLE) but never ends: API_DEADLINE stops it.
        orch.STREAM_IDLE, orch.API_DEADLINE = 0.2, 0.3
        use(FakeStream([(0.05, NS(type="ping"))] * 100, final))
        try:
            await orch.call_model([], [], QueryState())
            out.append(ok("trickle hits API_DEADLINE", False))
        except orch.StreamStalled:
            out.append(ok("trickle hits API_DEADLINE", False, "raised StreamStalled"))
        except TimeoutError:
            out.append(ok("trickle hits API_DEADLINE", True))

        # process_query: a stall drops the question from the history and says why.
        orch.STREAM_IDLE, orch.API_DEADLINE = 0.1, 5
        use(FakeStream([(10, NS(type="message_start"))], final))
        messages = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]
        reply = await orch.process_query(None, None, messages, "question", [], QueryState())
        out.append(ok("process_query: stall reported", "no stream event for 0.1 s" in reply.text.lower()
                      and reply.value is None and not reply.structured, reply.text))
        out.append(ok("process_query: history restored", len(messages) == 2))
    finally:
        orch.STREAM_IDLE, orch.API_DEADLINE = old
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
