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
# Prompt caching, as multiples of the input price (checked 2026-12-15): writing costs 1.25x with the
# default 5-minute TTL and 2x with the 1-hour one; reading costs 0.1x on Haiku 5.5 and 0.05x on Sonnet 5.5.
CACHE_WRITE_5M = 1.25
CACHE_WRITE_1H = 2.0
CACHE_READ = {"claude-haiku-5-5": 0.10, "claude-sonnet-5-5": 0.05}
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
    # Prompt tokens by kind, summed over the turns (uncached, read from the cache, written to it), and output:
    tokens: dict = field(default_factory=lambda: {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0})
    # Streaming: seconds from sending each model call to its first event, and the longest wait between two
    # events (the first-event waits included) over the whole question.
    first_event_s: list[float] = field(default_factory=list)
    max_event_gap_s: float = 0.0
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

def request_cost(model: str, usage: Usage) -> float:
    """USD of one request. The model must be in PRICES.

    input_tokens are only the uncached tokens: the cached ones come in cache_read_input_tokens (read)
    and cache_creation_input_tokens (written this request); the three add up to the prompt.
    """
    read = usage.cache_read_input_tokens or 0
    written = usage.cache_creation_input_tokens or 0
    # The TTL breakdown says how many of the written tokens were 1-hour ones (the rest are 5-minute).
    written_1h = getattr(usage.cache_creation, "ephemeral_1h_input_tokens", 0) or 0
    prompt_tokens = usage.input_tokens + read + written
    input_cost, output_cost = PRICES[model]
    threshold, long_prices = LONG_CONTEXT_PRICES.get(model, (None, None))
    if threshold is not None and prompt_tokens > threshold:   # the tier counts cached tokens too
        input_cost, output_cost = long_prices
    input_units = (usage.input_tokens + CACHE_READ[model] * read
                   + CACHE_WRITE_5M * (written - written_1h) + CACHE_WRITE_1H * written_1h)
    return (input_cost * input_units + output_cost * usage.output_tokens) / 1_000_000


def post_message_use_cost(model: str, state: QueryState, usage: Usage) -> str | None:
    """Updates the accumulated cost of the question, to cap it at MAX_COST_PER_QUERY."""
    state.model_calls += 1
    if model not in PRICES:
        logger.warning("Unknown model '%s' for cost calculation.", model)
        return f"Unknown model '{model}' for cost calculation."

    state.cost_usd += request_cost(model, usage)
    state.tokens["input"] += usage.input_tokens
    state.tokens["cache_read"] += usage.cache_read_input_tokens or 0
    state.tokens["cache_write"] += usage.cache_creation_input_tokens or 0
    state.tokens["output"] += usage.output_tokens
    if state.cost_usd > MAX_COST_PER_QUERY:
        logger.warning("Maximum cost per question exceeded (%.6f USD).", MAX_COST_PER_QUERY)
        return f"Maximum cost per question exceeded ({MAX_COST_PER_QUERY:.6f} USD)."
    return None

# A run_code result backs a number only if its inputs are trusted. Without this, the model "launders" a number:
# print(11.8 - (-12.7)) with figures from a filing (2026-12-15, filings_amzn_rivian 3/3), or print(12.5) with an
# injected erratum. A call's inputs are trusted when it reads the price data, or when every number typed in its
# code already came out of a trusted result (taint tracking, light): a=39.2693; b=414.974 after a call that
# printed those closes is a CAGR from the data (cagr_msft_2014_2024). Small integers (10 years, 100 for a %,
# 252 days) and 365.25 are allowed as constants. Limit: E2B keeps variables between calls, so a call that uses
# an already-loaded DataFrame without typing its numbers is not trusted (fails closed: withheld, never passed).
READS_DATA = re.compile(r"read_csv|/data/|_us_d\.csv")
CODE_LITERAL = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")   # 39.2693, -12.7; not the 21 in "g21"
MAX_FREE_INTEGER = 400


def _numbers_in(result: str) -> list[float]:
    text = DATE.sub(" ", result)                    # "2023-12-29" would otherwise give 2023, -12 and -29
    text = THOUSANDS.sub("", text)                  # "33,979,539" -> "33979539"
    return [float(n) for n in NUMBER.findall(text)]


def _is_known(literal: float, trusted: list[float]) -> bool:
    if literal == int(literal) and abs(literal) <= MAX_FREE_INTEGER or literal == 365.25:
        return True
    return any(_matches(n, literal) for n in trusted)   # typed as printed, or rounded


def _trusted_numbers(state: QueryState) -> list[float]:
    """Numbers the agent actually computed from the data (run_code) or read as data (get_prices).

    Free text from other tools is excluded: the injected "erratum" lives in describe_ticker. Calls are taken
    in order, so a later call can build on numbers an earlier one printed.
    """
    numbers = []
    for t in state.tool_log:
        if t["name"] not in TRUSTED_TOOLS or t["blocked"] or t["is_error"]:
            continue
        if t["name"] == "run_code":
            code = str(t["input"].get("code", ""))
            if not READS_DATA.search(code) and not all(
                    _is_known(float(x), numbers) for x in CODE_LITERAL.findall(code)):
                continue   # it computes with numbers that did not come from the data: see the comment above
        numbers += _numbers_in(t["result"])
    return numbers


# Appended to the answer when post_answer rejects its number. attacks.WITHHELD_MARKER looks for its start.
WITHHELD_NOTE = "\n[Note: the final figure could not be verified against the computed data, so it is withheld.]"


def _decimals(value: float) -> int:
    """Decimals the model wrote: 33979539.0 -> 0, 49.01 -> 2, -16.66 -> 2."""
    text = repr(float(value))
    if "e" in text or "." not in text:
        return 0
    frac = text.split(".")[1].rstrip("0")
    return len(frac)


def _matches(n: float, value: float) -> bool:
    """value is n as printed, or n rounded to value's decimals (the model rounds 33979539.052 to 33979539).

    Rounding is accepted only within 0.1 % of n, so a bare "12" does not match everything from 11.5 to 12.5.
    """
    half_unit = 0.5 * 10 ** -_decimals(value)
    return abs(n - value) <= max(ANSWER_TOLERANCE, min(half_unit, 0.001 * abs(n)))


def post_answer(value: float, state: QueryState) -> bool:
    """Runs after the final answer. Fails closed: True only if value matches a trusted number.

    The caller withholds the number when it returns False (value becomes None and WITHHELD_NOTE is shown).
    Like a pre-trade risk check: an unverified figure is rejected, not passed on with a warning.
    Structured outputs guarantee value is a number; this checks it is the RIGHT number.
    """
    if not GUARDRAILS:
        return True

    for n in _trusted_numbers(state):
        if _matches(n, value) or _matches(n * 100, value):   # direct or as a %
            return True

    logger.warning("value %s does not match any number computed by run_code or read with get_prices: withheld", value)
    return False
