"""Tests the OpenAI adapter against the real SDK, with HTTP intercepted by httpx2.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx2
from openai import OpenAI

from agent_regress import Message, ModelRequest, ModelResponse, ToolCall
from agent_regress.adapters.openai import OpenAIChatClient

from .helpers import WEATHER_TOOL


def client_returning(message: dict[str, Any], captured: list[dict[str, Any]]) -> OpenAIChatClient:
    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-test",
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            },
        )

    sdk = OpenAI(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return OpenAIChatClient(sdk)


def tool_call_message(arguments: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": arguments},
            }
        ],
    }


def test_sends_messages_tools_and_params() -> None:
    captured: list[dict[str, Any]] = []
    client = client_returning({"role": "assistant", "content": "Hi"}, captured)

    previous_call = ToolCall(id="call_0", name="get_weather", arguments={"city": "Sofia"})
    client.complete(
        ModelRequest(
            model="gpt-test",
            messages=[
                Message.system("Be brief."),
                Message.user("Sofia?"),
                Message.assistant(ModelResponse(tool_calls=[previous_call])),
                Message.tool_result("call_0", '{"temperature": -2}'),
            ],
            tools=[WEATHER_TOOL],
            params={"temperature": 0},
        )
    )

    [body] = captured
    assert body["model"] == "gpt-test"
    assert body["temperature"] == 0
    assert body["tools"][0]["function"]["name"] == "get_weather"
    assert body["messages"][2]["tool_calls"][0]["function"] == {
        "name": "get_weather",
        "arguments": '{"city": "Sofia"}',
    }
    assert body["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_0",
        "content": '{"temperature": -2}',
    }


def test_parses_tool_calls() -> None:
    client = client_returning(tool_call_message('{"city": "Sofia"}'), [])
    response = client.complete(ModelRequest(model="gpt-test", messages=[Message.user("Sofia?")]))

    assert response.tool_calls == [
        ToolCall(id="call_1", name="get_weather", arguments={"city": "Sofia"})
    ]
    assert response.finish_reason == "tool_calls"


def test_keeps_invalid_json_arguments_for_reporting() -> None:
    client = client_returning(tool_call_message('{"city": "Sofia"'), [])
    response = client.complete(ModelRequest(model="gpt-test", messages=[Message.user("Sofia?")]))

    [call] = response.tool_calls
    assert call.arguments == {}
    assert call.raw_arguments == '{"city": "Sofia"'


def test_round_trips_invalid_arguments_unchanged() -> None:
    captured: list[dict[str, Any]] = []
    client = client_returning({"role": "assistant", "content": "ok"}, captured)
    bad = ToolCall(id="call_1", name="get_weather", raw_arguments='{"city":')

    client.complete(
        ModelRequest(
            model="gpt-test",
            messages=[Message.user("x"), Message.assistant(ModelResponse(tool_calls=[bad]))],
        )
    )
    assert captured[0]["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"city":'
