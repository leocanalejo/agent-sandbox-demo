"""
Weather agent with the Claude Agent SDK.

Same task as the hand-written loop (agent_weather.py): read cities.txt and
report the current weather for each city.

- File reading: the SDK's built-in Read tool (no read_file to write).
- geocode_city and get_weather: pure async functions (business logic)
  + thin @tool adapters registered in an in-process "SDK MCP server".
- The agent loop itself lives inside query().

Usage:
    python examples/agent_weather_sdk.py
"""

import asyncio
import json
from pathlib import Path

import httpx
from dotenv import load_dotenv
from claude_agent_sdk import (
    query,
    tool,
    create_sdk_mcp_server,
    ClaudeAgentOptions,
    AssistantMessage,
    UserMessage,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    ToolResultBlock,
)

load_dotenv()  # reads the key from .env for this program only

MODEL = "claude-sonnet-5-5"
MAX_TURNS = 15
PROJECT_DIR = Path(__file__).parent
HTTP_TIMEOUT = 10

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "fog", 51: "light drizzle", 61: "light rain",
    63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    80: "rain showers", 95: "thunderstorm",
}


# ---------------------------------------------------------------------
# Business logic: normal signatures, no knowledge of the SDK.
# On failure they raise; the adapters turn that into is_error.
# ---------------------------------------------------------------------

async def geocode_city(city: str) -> list[dict]:
    """Return up to 3 candidate places for a city name."""
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        r = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 3},
        )
        r.raise_for_status()
    results = r.json().get("results")
    if not results:
        raise ValueError(f"City not found: {city}")
    return [
        {
            "name": place["name"],
            "country": place.get("country"),
            "region": place.get("admin1"),
            "latitude": place["latitude"],
            "longitude": place["longitude"],
        }
        for place in results
    ]


async def get_weather(latitude: float, longitude: float) -> dict:
    """Current weather at a location, with units in the field names."""
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        r = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,wind_speed_10m,weather_code,is_day",
                "timezone": "auto",
            },
        )
        r.raise_for_status()
    current = r.json()["current"]
    return {
        "local_time": current["time"],
        "temperature_c": current["temperature_2m"],
        "wind_kmh": current["wind_speed_10m"],
        "condition": WEATHER_CODES.get(current["weather_code"], "unknown"),
        "is_day": bool(current["is_day"]),
    }


# ---------------------------------------------------------------------
# Adapters for the Agent SDK: translate args dict -> function call,
# and result/exception -> the tool-result shape.
# ---------------------------------------------------------------------

def text_result(data, is_error: bool = False) -> dict:
    """Wrap a value in the tool-result shape the SDK expects."""
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    result = {"content": [{"type": "text", "text": text}]}
    if is_error:
        result["is_error"] = True
    return result


@tool(
    name = "geocode_city",
    description = "Find the coordinates of a city by name. Returns a JSON list of up to 3 "
    "candidates with name, country, region, latitude and longitude. Use it "
    "before get_weather when you only have a city name. If there is more than "
    "one candidate, pick the one in the country mentioned by the user; if it "
    "is still ambiguous, choose the most likely one and say which you chose.",
    input_schema = {
        "type": "object", 
        "properties": {
            "city": {"type": "string"}
        }, 
        "required": ["city"]
    },
)
async def geocode_city_tool(args: dict) -> dict:
    try:
        return text_result(await geocode_city(args["city"]))
    except Exception as e:
        return text_result(f"Error: {e}", is_error=True)


@tool(
    name = "get_weather",
    description = "Get the current weather at a location. Returns JSON like "
    '{"local_time": "...", "temperature_c": 10.1, "wind_kmh": 5.3, '
    '"condition": "partly cloudy", "is_day": true}. '
    "Use geocode_city first if you only have a city name.",
    input_schema = {
        "type": "object",
        "properties": {
            "latitude": {"type": "number"},
            "longitude": {"type": "number"}
        },
        "required": ["latitude", "longitude"]
    }
)
async def get_weather_tool(args: dict) -> dict:
    try:
        return text_result(await get_weather(args["latitude"], args["longitude"]))
    except Exception as e:
        return text_result(f"Error: {e}", is_error=True)


weather_server = create_sdk_mcp_server(
    name="weather",
    version="1.0.0",
    tools=[geocode_city_tool, get_weather_tool],
)


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

def print_message(message) -> None:
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                print(block.text)
            elif isinstance(block, ToolUseBlock):
                print(f"Claude calls: {block.name}({json.dumps(block.input, ensure_ascii=False)})")

    elif isinstance(message, UserMessage) and isinstance(message.content, list):
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                text = json.dumps(block.content, default=str, ensure_ascii=False)
                marker = "ERROR" if block.is_error else "->"
                print(f"   {marker} {text[:200]}")

    elif isinstance(message, ResultMessage):
        u = message.usage or {}
        new_in = u.get("input_tokens", 0)
        cache_write = u.get("cache_creation_input_tokens", 0)
        cache_read = u.get("cache_read_input_tokens", 0)
        output = u.get("output_tokens", 0)
        input_total = new_in + cache_write + cache_read

        print("\n" + "=" * 50)
        print(f"Result: {message.subtype}")
        print(f"Turns: {getattr(message, 'num_turns', '?')}")
        print(f"Input tokens: {input_total:,} "
              f"(new {new_in:,} + cache written {cache_write:,} + cache read {cache_read:,})")
        print(f"Output tokens: {output:,}")
        print(f"Total tokens: {input_total + output:,}")
        cost = getattr(message, "total_cost_usd", None)
        if cost is not None:
            print(f"Cost: ${cost:.4f}")
        duration_ms = getattr(message, "duration_ms", None)
        if duration_ms is not None:
            print(f"Duration: {duration_ms / 1000:.1f}s")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

async def main() -> None:
    options = ClaudeAgentOptions(
        model=MODEL,
        max_turns=MAX_TURNS,
        cwd=str(PROJECT_DIR),
        mcp_servers={"weather": weather_server},
        # Custom tools are named mcp__<server>__<tool>
        allowed_tools=[
            "Read",
            "mcp__weather__geocode_city",
            "mcp__weather__get_weather",
        ],
        system_prompt=(
            "You answer weather questions. "
            "When several tool calls are independent, make them in the same turn."
        ),
    )

    prompt = "Read the file cities.txt and tell me what the weather is like in each city."

    # If your SDK version complains that custom MCP tools need streaming input,
    # replace `prompt=prompt` with `prompt=as_stream(prompt)`.
    async for message in query(prompt=prompt, options=options):
        print_message(message)


async def as_stream(text: str):
    """Streaming-input version of a prompt, for SDK versions that require it."""
    yield {"type": "user", "message": {"role": "user", "content": text}}


if __name__ == "__main__":
    asyncio.run(main())
