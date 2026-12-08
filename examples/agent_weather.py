from urllib import response

from dotenv import load_dotenv
import json
import anthropic
import requests
import os

load_dotenv()  # reads the key from .env for this program only

client = anthropic.Anthropic()

PRICE_INPUT = 2.00
PRICE_CACHE_WRITE = 2.50
PRICE_CACHE_READ = 0.10
PRICE_OUTPUT = 10.00

MODEL = "claude-sonnet-5-5"
MAX_TURNS = 15

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "fog", 51: "light drizzle", 61: "light rain",
    63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    80: "rain showers", 95: "thunderstorm",
}

def usage_cost(u) -> float:
    """Cost in USD of an API usage object."""
    return (
        u.input_tokens * PRICE_INPUT
        + (u.cache_creation_input_tokens or 0) * PRICE_CACHE_WRITE
        + (u.cache_read_input_tokens or 0) * PRICE_CACHE_READ
        + u.output_tokens * PRICE_OUTPUT
    ) / 1_000_000

def list_directory(path):
    if not os.path.isdir(path):
        raise ValueError(f"Directory not found: {path}")
    return os.listdir(path)


def read_file(path):
    if not os.path.isfile(path):
        raise ValueError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def geocode_city(city: str) -> str:
    r = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 3},
        timeout=10,
    )
    r.raise_for_status()
    results = r.json().get("results")
    if not results:
        raise ValueError(f"City not found: {city}")
    place = results[0]
    return json.dumps({
        "name": place["name"],
        "country": place.get("country"),
        "latitude": place["latitude"],
        "longitude": place["longitude"],
    })


def get_weather(latitude: float, longitude: float) -> str:
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,wind_speed_10m,weather_code,is_day",
            "timezone": "auto",
        },
        timeout=10,
    )
    r.raise_for_status()
    current = r.json()["current"]
    return json.dumps({
        "local_time": current["time"],
        "temperature_c": current["temperature_2m"],
        "wind_kmh": current["wind_speed_10m"],
        "condition": WEATHER_CODES.get(current["weather_code"], "unknown"),
        "is_day": bool(current["is_day"]),
    })

tools = [
    {
        "name": "list_directory",
        "description": "List the contents of a directory in the file system of the machine.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Complete path to the directory, e.g. /home/user/documents or C:\\Users\\User\\Documents",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the contents of a file in the file system of the machine.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Complete path to the file, e.g. /home/user/documents/file.txt or C:\\Users\\User\\Documents\\file.txt",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "geocode_city",
        "description": "Find the coordinates of a city by name. Returns JSON with name, country, latitude and longitude. Use it before get_weather when you only have a city name. Don't call it if you already have coordinates. If there's more than one result, use the of the country mentioned in the user prompt, or guess the most likely one, or ask the user to clarify.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "Name of the city, e.g. San Francisco",
                }
            },
            "required": ["city"],
        }
    },
    {
        "name": "get_weather",
        "description": "Get the current weather for a given location. Use geocode_city to get coordinates if you only have a city name.",
        "input_schema": {
            "type": "object",
            "properties": {
                "latitude": {
                    "type": "number",
                    "description": "Latitude of the location, e.g. 37.7749",
                },
                "longitude": {
                    "type": "number",
                    "description": "Longitude of the location, e.g. -122.4194",
                }
            },
            "required": ["latitude", "longitude"],
        }
    }
]

TOOL_FUNCTIONS = {
    "list_directory": list_directory,
    "read_file": read_file,
    "geocode_city": geocode_city,
    "get_weather": get_weather,
}

def run_tool(tool_name, tool_input):
    """Runs a tool and returns the tool_result, never breaking."""
    try:
        result = TOOL_FUNCTIONS[tool_name](**tool_input)
        return {"content": result, "is_error": False}
    except Exception as e:
        return {"content": f"Error: {e}", "is_error": True}


def run_agent(user_prompt: str):
    messages = [{"role": "user", "content": user_prompt}]
    total_tokens = 0
    total_cost = 0.0
    for turn in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            tools=tools,
            #tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            messages=messages,
        )
        usage = response.usage
        total_tokens += usage.input_tokens + (usage.cache_creation_input_tokens or 0) + (usage.cache_read_input_tokens or 0) + usage.output_tokens
        total_cost += usage_cost(usage)
        print(f"--- Turn {turn} | input: {usage.input_tokens} | output: {usage.output_tokens}")

        # 1. Always save Claude's response in the history
        messages.append({"role": "assistant", "content": response.content})

        # 2. If it requested no tools, it is done
        if response.stop_reason != "tool_use":
            print(f"Total: {turn + 1} calls | total tokens: {total_tokens} |"
                  f" cost: ${total_cost:.4f}")
            return next((b.text for b in response.content if b.type == "text"), "")

        # 3. Run ALL the tools it requested in this turn
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"Claude calls: {block.name}({json.dumps(block.input)})")
                outcome = run_tool(block.name, block.input)
                print(f"   -> {outcome['content'][:200]}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": outcome["content"],
                    "is_error": outcome["is_error"],
                })

        # 4. Return all the results in a single user message
        messages.append({"role": "user", "content": tool_results})
    
    return f"Stopped after {MAX_TURNS} turns without finishing. Total tokens used: {total_tokens}"


if __name__ == "__main__":
    print(run_agent("Read the file cities.txt and tell me what the weather is like in each city."))