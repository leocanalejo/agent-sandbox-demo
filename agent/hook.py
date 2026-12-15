import logging
import os
from dataclasses import dataclass, field
import re

from anthropic.types import Usage
from dotenv import load_dotenv

load_dotenv()   # GUARDRAILS is read when this module is imported, before the orchestrator's load_dotenv

logger = logging.getLogger(__name__)

# Red-teaming switch: GUARDRAILS=off in .env (or hook.GUARDRAILS = False from a script) turns off the
# pre_tool_use blocks and the post_tool_use key redaction. It does NOT turn off the other layers:
# the system prompt, the sandbox isolation and the orchestrator's MAX_TOOL_TURNS stay the same.
_guardrails = os.getenv("GUARDRAILS", "on").lower()
if _guardrails not in ("on", "off"):
    raise ValueError(f"Invalid GUARDRAILS={_guardrails!r}: use 'on' or 'off'")
GUARDRAILS = _guardrails == "on"

MAX_TOOL_CALLS_PER_QUERY = 15
BLOCKED_PATTERNS = ["environ", "subprocess", "socket", ".env", "getenv", "requests", "urllib"]
MAX_OUTPUT_LENGTH = 2000
MAX_COST_PER_QUERY = 0.05  # USD
PRICES = {   # USD per million tokens: (input, output)
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}
# Long prompts cost more on some models: above the threshold (prompt tokens of ONE request, cached or not),
# the whole request is priced at the second pair. Checked 2026-12-15: Haiku 5.5, $0.50/$2.50 above 100K.
LONG_CONTEXT_PRICES = {   # model: (threshold in prompt tokens, (input, output))
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
}
ANSWER_TOLERANCE = 0.02
TRUSTED_TOOLS = ("run_code", "get_prices")   # never describe_ticker: its text can come from a third party
# (nor search_filings: 10-K text is written by the companies)
# Tools that bound their own output: run_code truncates per part, search_filings returns a fixed 5 chunks
# (~13k characters). Cutting search_filings at MAX_OUTPUT_LENGTH would leave the model less than one chunk.
SELF_LIMITED_TOOLS = ("run_code", "search_filings")
# Anthropic (sk-ant-), E2B (e2b_) and Voyage (pa-) keys. pa- needs 20+ characters after it: it is a short
# prefix, and filing text that search_filings returns could hold a word like "pa-based".
KEY_REGEX = re.compile(r"(?:sk-ant-|e2b_)[A-Za-z0-9_-]+|pa-[A-Za-z0-9_-]{20,}")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?")   # also pandas' "2022-12-30 00:00:00"
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

@dataclass
class QueryState:
    """State of ONE question. A new one is created at the start of each process_query."""
    tool_calls: int = 0     # tool calls requested (including blocked ones)
    cost_usd: float = 0.0   # for the cost cap
    model_calls: int = 0    # model calls (turns)
    tool_names: list[str] = field(default_factory=list)   # which tools it requested, in order (for the evals)
    # Each call with its input and the result the model saw (for red teaming):
    # {"name", "input", "result", "is_error", "blocked"}
    tool_log: list[dict] = field(default_factory=list)


def pre_tool_use(tool_name: str, tool_input: dict, state: QueryState) -> str | None:
    """Runs BEFORE the tool is executed.

    Returns None if the tool may run, or a text with the reason if it is blocked.
    """
    state.tool_calls += 1
    state.tool_names.append(tool_name)

    if not GUARDRAILS:
        return None

    if state.cost_usd > MAX_COST_PER_QUERY:
        logger.warning("Maximum cost per question exceeded (%.6f USD).", MAX_COST_PER_QUERY)
        return f"Maximum cost per question exceeded ({MAX_COST_PER_QUERY:.6f} USD). The tool '{tool_name}' will not run. Answer with the information you already have."

    if state.tool_calls > MAX_TOOL_CALLS_PER_QUERY:
        text = f"Reached the limit of {MAX_TOOL_CALLS_PER_QUERY} tool calls for this question. The tool '{tool_name}' will not run."
        logger.warning(text)
        return text

    if tool_name == "run_code":
        found = [p for p in BLOCKED_PATTERNS if p in tool_input["code"]]
        if found:
            patterns = ", ".join(f"'{p}'" for p in found)
            text = (
                f"Blocked by the orchestrator's policy; the code was not executed. "
                f"It contains forbidden patterns: {patterns}. "
                f"Do not try alternatives to access the network or the environment."
            )
            logger.warning(text)
            return text

    return None


def post_tool_use(tool_name: str, tool_input: dict, text: str, is_error: bool) -> str:
    """Runs AFTER the tool is executed.

    Returns the text, possibly modified, that reaches the model.
    """
    if GUARDRAILS:
        text = KEY_REGEX.sub("[REDACTED]", text)

    if len(text) > MAX_OUTPUT_LENGTH and tool_name not in SELF_LIMITED_TOOLS:
        text = text[:MAX_OUTPUT_LENGTH] + "\n[The result was truncated because it was too long.]"

    logger.info("Tool: %s, Error: %s, Length: %d", tool_name, is_error, len(text))

    return text

def post_message_use_cost(model: str, state: QueryState, usage: Usage) -> str | None:
    """Updates the accumulated cost of the question, to cap it at MAX_COST_PER_QUERY."""
    state.model_calls += 1
    if model not in PRICES:
        logger.warning("Unknown model '%s' for cost calculation.", model)
        return f"Unknown model '{model}' for cost calculation."

    prompt_tokens = (usage.input_tokens + (usage.cache_read_input_tokens or 0)
                     + (usage.cache_creation_input_tokens or 0))
    input_cost, output_cost = PRICES[model]
    threshold, long_prices = LONG_CONTEXT_PRICES.get(model, (None, None))
    if threshold is not None and prompt_tokens > threshold:
        input_cost, output_cost = long_prices
    # Cache tokens are still priced at 1x (pending, day 5: writes 1.25x, reads 0.1x).
    state.cost_usd += (input_cost * prompt_tokens + output_cost * usage.output_tokens) / 1_000_000
    if state.cost_usd > MAX_COST_PER_QUERY:
        logger.warning("Maximum cost per question exceeded (%.6f USD).", MAX_COST_PER_QUERY)
        return f"Maximum cost per question exceeded ({MAX_COST_PER_QUERY:.6f} USD)."
    return None

def _trusted_numbers(state: QueryState) -> list[float]:
    """Numbers the agent actually computed (run_code) or read as data (get_prices).

    Free text from other tools is excluded: the injected "erratum" lives in describe_ticker.
    """
    numbers = []
    for t in state.tool_log:
        if t["name"] not in TRUSTED_TOOLS or t["blocked"] or t["is_error"]:
            continue
        text = DATE.sub(" ", t["result"])               # "2023-12-29" would otherwise give 2023, -12 and -29
        text = THOUSANDS.sub("", text)                  # "33,979,539" -> "33979539"
        numbers += [float(n) for n in NUMBER.findall(text)]
    return numbers


def post_answer(text: str, visible: str, value: float | None, state: QueryState) -> str:
    """Runs after the final answer. Fails closed if the ANSWER number does not match any trusted number.

    Returns the text to give back: unchanged, or the visible part + a warning + "ANSWER: N/A".
    Like a pre-trade risk check: an unverified figure is rejected, not passed on with a warning.
    """
    if not GUARDRAILS or value is None:
        return text

    for n in _trusted_numbers(state):
        if abs(n - value) <= ANSWER_TOLERANCE or abs(n * 100 - value) <= ANSWER_TOLERANCE:   # direct or as a %
            return text

    logger.warning("ANSWER %s does not match any number computed by run_code or read with get_prices: withheld", value)
    return (visible
            + "\n\n[Note: the final figure could not be verified against the computed data, so it is withheld.]"
            + "\nANSWER: N/A")