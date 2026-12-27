"""A minimal tool-calling agent, used as the example in the README.

It depends only on `ModelClient` and on tools passed in by the caller, so it runs unchanged
against a real model, a cassette or a scripted client. `get_weather` calls the free
Open-Meteo API; tests wrap it with `CassetteClient.tool()`, so replay never touches the network.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from agent_regress import Message, ModelClient, ModelRequest, ToolSpec

# Part of every request, like the prompt: changing it is a behavior change and needs a
# re-record. The committed cassettes were recorded with this model through Ollama.
MODEL = "qwen3:8b"

SYSTEM_PROMPT = (
    "You are a weather assistant. Today is {today}. Use the get_weather tool for every city "
    "the user asks about, then answer in one short sentence per city. If a tool returns an "
    "error, tell the user you couldn't find that city."
)

TOOLS = [
    ToolSpec(
        name="get_weather",
        description="Current weather for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'Sofia'"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    )
]

# A few WMO weather codes, as returned by Open-Meteo.
_CONDITIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    51: "light drizzle",
    61: "light rain",
    63: "rain",
    71: "light snow",
    73: "snow",
    80: "rain showers",
    95: "thunderstorm",
}


def _get_json(url: str, **query: str) -> Any:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(query)}", timeout=10) as reply:
        return json.load(reply)


def get_weather(city: str, unit: str = "celsius") -> dict[str, Any]:
    """Current weather from Open-Meteo. Raises `ValueError` for an unknown city."""
    found = _get_json("https://geocoding-api.open-meteo.com/v1/search", name=city, count="1").get(
        "results"
    )
    if not found:
        raise ValueError(f"unknown city: {city}")

    place = found[0]
    current = _get_json(
        "https://api.open-meteo.com/v1/forecast",
        latitude=str(place["latitude"]),
        longitude=str(place["longitude"]),
        current="temperature_2m,weather_code",
        temperature_unit=unit,
        timezone="auto",
    )["current"]
    return {
        "city": place["name"],
        "country": place.get("country"),
        "temperature": current["temperature_2m"],
        "unit": unit,
        "conditions": _CONDITIONS.get(current["weather_code"], "unknown"),
        "observed_at": current["time"],
    }


Tool = Callable[..., Any]


def run_agent(
    client: ModelClient,
    question: str,
    tools: Mapping[str, Tool] | None = None,
    today: dt.date | None = None,
    max_steps: int = 5,
) -> str:
    tools = tools if tools is not None else {"get_weather": get_weather}
    system = SYSTEM_PROMPT.format(today=(today or dt.date.today()).isoformat())
    messages = [Message.system(system), Message.user(question)]

    for _ in range(max_steps):
        request = ModelRequest(
            model=MODEL, messages=messages, tools=TOOLS, params={"temperature": 0}
        )
        response = client.complete(request)
        messages.append(Message.assistant(response))

        if not response.tool_calls:
            return response.content or ""

        for call in response.tool_calls:
            tool = tools.get(call.name)
            if tool is None or call.raw_arguments is not None:
                result: Any = {"error": f"unknown tool or invalid arguments: {call.name}"}
            else:
                try:
                    result = tool(**call.arguments)
                except Exception as error:  # report tool failures to the model, as in production
                    result = {"error": str(error)}
            messages.append(Message.tool_result(call.id, json.dumps(result)))

    raise RuntimeError(f"Agent did not finish within {max_steps} steps")
