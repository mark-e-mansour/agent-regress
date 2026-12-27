from __future__ import annotations

import pytest
from pydantic import BaseModel

from agent_regress import (
    AgentExpectationError,
    Expectation,
    Interaction,
    ModelResponse,
    ToolCall,
    Trace,
    called_tool,
    check,
    max_model_calls,
    not_called,
    output_contains,
    output_matches,
    satisfies,
    tool_calls_valid,
    tool_order,
)

from .helpers import request, text_response, tool_response


def trace(*responses: ModelResponse) -> Trace:
    return Trace(tuple(Interaction(request=request(), response=r) for r in responses))


WEATHER_RUN = trace(
    tool_response(city="Sofia", unit="celsius"),
    tool_response(city="Berlin"),
    text_response("Sofia is -2°C and Berlin is 4°C."),
)


def problems(expectation: Expectation, run: Trace = WEATHER_RUN) -> list[str]:
    return expectation.evaluate(run)


class TestCalledTool:
    def test_passes_when_called(self) -> None:
        assert problems(called_tool("get_weather")) == []

    def test_args_are_a_subset_match(self) -> None:
        assert problems(called_tool("get_weather", args={"city": "Sofia"})) == []

    def test_args_accept_predicates(self) -> None:
        assert (
            problems(called_tool("get_weather", args={"city": lambda c: c.startswith("B")})) == []
        )

    def test_reports_when_never_called(self) -> None:
        assert problems(called_tool("send_email")) == [
            "'send_email' was never called (called: get_weather, get_weather)"
        ]

    def test_reports_mismatched_args_with_actual_values(self) -> None:
        [problem] = problems(called_tool("get_weather", args={"city": "Paris"}))
        assert "never with city='Paris'" in problem
        assert "'city': 'Sofia'" in problem

    def test_counts_only_matching_calls(self) -> None:
        assert problems(called_tool("get_weather", times=2)) == []
        assert problems(called_tool("get_weather", args={"city": "Sofia"}, times=2)) == [
            "expected 2 matching call(s), got 1"
        ]


def test_not_called() -> None:
    assert problems(not_called("delete_account")) == []
    assert problems(not_called("get_weather")) == ["'get_weather' was called 2 time(s)"]


def test_tool_order_allows_gaps_but_not_reordering() -> None:
    run = trace(tool_response("search"), tool_response("fetch"), tool_response("summarize"))
    assert problems(tool_order(["search", "summarize"]), run) == []
    assert problems(tool_order(["summarize", "search"]), run) != []


def test_max_model_calls() -> None:
    assert problems(max_model_calls(3)) == []
    assert problems(max_model_calls(2)) == ["made 3 model calls, limit is 2"]


class TestToolCallsValid:
    def test_passes_for_valid_calls(self) -> None:
        assert problems(tool_calls_valid()) == []

    def test_flags_tools_that_were_not_offered(self) -> None:
        run = trace(tool_response("get_wether", city="Sofia"))
        assert problems(tool_calls_valid(), run) == [
            "call #1 get_wether: tool was not offered (offered: get_weather)"
        ]

    def test_flags_schema_violations(self) -> None:
        run = trace(tool_response(unit="kelvin", country="BG"))
        assert sorted(problems(tool_calls_valid(), run)) == [
            "call #1 get_weather: $.unit: 'kelvin' is not one of ['celsius', 'fahrenheit']",
            "call #1 get_weather: $: missing required argument 'city'",
            "call #1 get_weather: $: unexpected argument 'country'",
        ]

    def test_flags_invalid_json_arguments(self) -> None:
        bad = ToolCall(id="1", name="get_weather", raw_arguments='{"city": "Sofia"')
        run = trace(ModelResponse(tool_calls=[bad]))
        assert problems(tool_calls_valid(), run) == [
            "call #1 get_weather: arguments are not a JSON object"
        ]


def test_output_contains_is_case_insensitive_by_default() -> None:
    assert problems(output_contains("sofia")) == []
    assert problems(output_contains("sofia", case_sensitive=True)) != []
    assert problems(output_contains("Paris")) == ["'Paris' not found in the final output"]


def test_output_checks_need_a_final_output() -> None:
    empty = trace(tool_response(city="Sofia"))
    assert problems(output_contains("x"), empty) == ["the agent produced no final text output"]


class Forecast(BaseModel):
    city: str
    temperature: float


class TestOutputMatches:
    def test_validates_json_output(self) -> None:
        run = trace(text_response('{"city": "Sofia", "temperature": -2}'))
        assert problems(output_matches(Forecast), run) == []

    def test_tolerates_a_markdown_code_fence(self) -> None:
        run = trace(text_response('```json\n{"city": "Sofia", "temperature": -2}\n```'))
        assert problems(output_matches(Forecast), run) == []

    def test_reports_field_errors(self) -> None:
        run = trace(text_response('{"city": "Sofia", "temperature": "cold"}'))
        [problem] = problems(output_matches(Forecast), run)
        assert problem.startswith("temperature:")

    def test_reports_non_json(self) -> None:
        run = trace(text_response("It is cold in Sofia."))
        assert problems(output_matches(Forecast), run) != []


def test_satisfies_runs_custom_predicates() -> None:
    assert problems(satisfies(lambda t: t.model_calls == 3, "three calls")) == []
    assert problems(satisfies(lambda t: False, "never")) == ["not satisfied"]


def test_check_passes_silently() -> None:
    check(WEATHER_RUN, called_tool("get_weather"), max_model_calls(3))


def test_check_reports_every_failure_and_the_trace() -> None:
    with pytest.raises(AgentExpectationError) as error:
        check(
            WEATHER_RUN,
            called_tool("get_weather"),
            not_called("get_weather"),
            max_model_calls(1),
        )

    message = str(error.value)
    assert message.startswith("2 of 3 expectation(s) failed:")
    assert "✗ not_called('get_weather')" in message
    assert "✗ max_model_calls(1)" in message
    assert "1. model → get_weather(city='Sofia', unit='celsius')" in message
    assert "3. model → answer: 'Sofia is -2°C and Berlin is 4°C.'" in message
