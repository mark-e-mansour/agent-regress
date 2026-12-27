"""Regression tests for the example weather agent.

`pytest` replays the cassettes in ./cassettes: no model, no weather API, no network.
To re-record against a real model, run the "Record example cassettes" workflow on GitHub,
or with Ollama running locally:

    OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \\
        pytest examples --agent-record
"""

from agent_regress import (
    ISO_DATE,
    called_tool,
    check,
    max_model_calls,
    no_tool_errors,
    not_called,
    output_contains,
    redact_secrets,
    scrub,
    tool_calls_valid,
    tool_order,
)
from agent_regress.adapters.openai import OpenAIChatClient

from .agent import get_weather, run_agent

# The prompt contains today's date and weather results contain timestamps. Neither means
# the agent's behavior changed, so both are normalized instead of breaking replay every day.
# redact_secrets() is a cheap habit: credentials never reach a committed cassette.
NORMALIZE = [scrub(ISO_DATE, "<date>"), redact_secrets()]


def test_looks_up_the_requested_city(agent_cassette):
    client = agent_cassette(real=OpenAIChatClient, normalize=NORMALIZE)
    tools = {"get_weather": client.tool(get_weather)}

    run_agent(client, "What's the weather in Sofia right now?", tools)

    check(
        client.trace,
        called_tool("get_weather", args={"city": "Sofia"}, times=1),
        tool_calls_valid(),
        no_tool_errors(),
        max_model_calls(3),
        output_contains("Sofia"),
    )


def test_compares_two_cities_without_extra_lookups(agent_cassette):
    client = agent_cassette(real=OpenAIChatClient, normalize=NORMALIZE)
    tools = {"get_weather": client.tool(get_weather)}

    run_agent(client, "Is it warmer in Lisbon or Berlin right now?", tools)

    check(
        client.trace,
        called_tool("get_weather", args={"city": "Lisbon"}, times=1),
        called_tool("get_weather", args={"city": "Berlin"}, times=1),
        not_called("get_forecast"),
        tool_calls_valid(),
        no_tool_errors(),
        max_model_calls(3),
        output_contains("Lisbon"),
    )


def test_tells_the_user_when_a_city_does_not_exist(agent_cassette):
    client = agent_cassette(real=OpenAIChatClient, normalize=NORMALIZE)
    tools = {"get_weather": client.tool(get_weather)}

    run_agent(client, "What's the weather in Blorptown?", tools)

    check(
        client.trace,
        called_tool("get_weather", times=1),
        tool_order(["get_weather"]),
        tool_calls_valid(),
        max_model_calls(3),
        output_contains("Blorptown"),
    )
