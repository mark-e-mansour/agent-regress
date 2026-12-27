from __future__ import annotations

import pytest

from agent_regress import Interaction, ModelResponse, ScriptedClient, ToolCall, Trace

from .helpers import request, text_response, tool_response


def test_scripted_client_returns_responses_in_order_and_traces_them() -> None:
    client = ScriptedClient([tool_response(city="Sofia"), text_response("Cold.")])
    first = client.complete(request())
    second = client.complete(request())

    assert first.tool_calls[0].arguments == {"city": "Sofia"}
    assert second.content == "Cold."
    assert client.trace.tool_names == ["get_weather"]
    assert client.trace.final_output == "Cold."


def test_scripted_client_fails_clearly_when_exhausted() -> None:
    client = ScriptedClient([text_response("only one")])
    client.complete(request())
    with pytest.raises(RuntimeError, match=r"call #2.*only 1 response"):
        client.complete(request())


def test_summary_shows_tool_calls_answers_and_invalid_json() -> None:
    bad = ToolCall(id="1", name="get_weather", raw_arguments="{oops")
    trace = Trace(
        (
            Interaction(request=request(), response=tool_response(city="Sofia")),
            Interaction(request=request(), response=ModelResponse(tool_calls=[bad])),
            Interaction(request=request(), response=text_response("x " * 100)),
        )
    )
    lines = trace.summary().splitlines()

    assert lines[0] == "  1. model → get_weather(city='Sofia')"
    assert lines[1] == "  2. model → get_weather(<invalid JSON: '{oops'>)"
    assert lines[2].startswith("  3. model → answer: 'x x")
    assert lines[2].endswith("…'")


def test_empty_trace() -> None:
    trace = Trace(())
    assert trace.final_output is None
    assert trace.summary() == "  (no model calls)"
