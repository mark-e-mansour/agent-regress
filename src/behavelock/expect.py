"""Expectations about an agent run.

Each expectation inspects a `Trace` and reports what is wrong. `check()` evaluates all of them
and fails once with every problem listed, plus a summary of what the agent actually did.

    check(
        client.trace,
        called_tool("get_weather", args={"city": "Sofia"}),
        tool_calls_valid(),
        max_model_calls(3),
    )
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from ._schema import validate
from .trace import Trace


class AgentExpectationError(AssertionError):
    """Raised by `check()` when one or more expectations fail."""


@dataclass(frozen=True)
class Expectation:
    description: str
    evaluate: Callable[[Trace], list[str]]
    """Returns the problems found, or an empty list when the expectation holds."""


def check(trace: Trace, *expectations: Expectation) -> None:
    """Evaluates every expectation and raises one error listing all failures."""
    failed = [(e, problems) for e in expectations if (problems := e.evaluate(trace))]
    if not failed:
        return

    lines = [f"{len(failed)} of {len(expectations)} expectation(s) failed:"]
    for expectation, problems in failed:
        lines.append(f"  ✗ {expectation.description}")
        lines.extend(f"      {problem}" for problem in problems)
    lines.extend(["", "What the agent did:", trace.summary()])
    raise AgentExpectationError("\n".join(lines))


def _describe_value(value: Any) -> str:
    return "<predicate>" if callable(value) else repr(value)


def _describe_args(args: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={_describe_value(value)}" for key, value in args.items())


def _args_match(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    for key, want in expected.items():
        if key not in actual:
            return False
        if callable(want):
            if not want(actual[key]):
                return False
        elif actual[key] != want:
            return False
    return True


def called_tool(
    name: str, args: Mapping[str, Any] | None = None, times: int | None = None
) -> Expectation:
    """The model called `name`, optionally with matching arguments and an exact number of times.

    `args` is a subset match: listed keys must be present with equal values, other keys are
    allowed. A value can also be a predicate, e.g. `{"days": lambda d: 1 <= d <= 7}`.
    """
    description = f"called_tool({name!r}" + (f", {_describe_args(args)}" if args else "") + ")"
    if times is not None:
        description = description[:-1] + f", times={times})"

    def evaluate(trace: Trace) -> list[str]:
        calls = [c for c in trace.tool_calls if c.name == name]
        if not calls:
            called = ", ".join(trace.tool_names) or "no tools"
            return [f"{name!r} was never called (called: {called})"]

        matching = [c for c in calls if _args_match(c.arguments, args or {})]
        if args and not matching:
            actual = "; ".join(repr(c.arguments) for c in calls)
            return [f"{name!r} was called, but never with {_describe_args(args)} (got: {actual})"]
        if times is not None and len(matching) != times:
            return [f"expected {times} matching call(s), got {len(matching)}"]
        return []

    return Expectation(description, evaluate)


def not_called(name: str) -> Expectation:
    """The model never called `name`."""

    def evaluate(trace: Trace) -> list[str]:
        count = trace.tool_names.count(name)
        return [f"{name!r} was called {count} time(s)"] if count else []

    return Expectation(f"not_called({name!r})", evaluate)


def tool_order(names: Sequence[str]) -> Expectation:
    """The tools in `names` were called in this order. Other calls may happen in between."""

    def evaluate(trace: Trace) -> list[str]:
        remaining = iter(trace.tool_names)
        if all(name in remaining for name in names):
            return []
        return [f"expected order {list(names)}, actual calls: {trace.tool_names}"]

    return Expectation(f"tool_order({list(names)!r})", evaluate)


def max_model_calls(limit: int) -> Expectation:
    """The agent finished in at most `limit` model calls, a guard against loops and cost creep."""

    def evaluate(trace: Trace) -> list[str]:
        if trace.model_calls <= limit:
            return []
        return [f"made {trace.model_calls} model calls, limit is {limit}"]

    return Expectation(f"max_model_calls({limit})", evaluate)


def tool_calls_valid() -> Expectation:
    """Every tool call names a tool that was offered, with arguments that match its schema.

    Catches hallucinated tool names, malformed JSON and arguments that drift from the schema,
    which are common failure modes after a model or prompt change.
    """

    def evaluate(trace: Trace) -> list[str]:
        problems: list[str] = []
        for number, interaction in enumerate(trace.interactions, start=1):
            offered = {tool.name: tool for tool in interaction.request.tools}
            for call in interaction.response.tool_calls:
                where = f"call #{number} {call.name}"
                spec = offered.get(call.name)
                if spec is None:
                    known = ", ".join(sorted(offered)) or "none"
                    problems.append(f"{where}: tool was not offered (offered: {known})")
                elif call.raw_arguments is not None:
                    problems.append(f"{where}: arguments are not a JSON object")
                else:
                    problems.extend(
                        f"{where}: {p}" for p in validate(call.arguments, spec.parameters)
                    )
        return problems

    return Expectation("tool_calls_valid()", evaluate)


def no_tool_errors() -> Expectation:
    """No recorded tool raised. Needs tools wrapped with `CassetteClient.tool()`."""

    def evaluate(trace: Trace) -> list[str]:
        return [
            f"{run.name}({_describe_args(run.arguments)}) raised {run.error_type}: "
            f"{run.error_message}"
            for run in trace.tool_errors
        ]

    return Expectation("no_tool_errors()", evaluate)


def output_contains(text: str, case_sensitive: bool = False) -> Expectation:
    """The final answer contains `text`."""

    def evaluate(trace: Trace) -> list[str]:
        output = trace.final_output
        if output is None:
            return ["the agent produced no final text output"]
        haystack, needle = (output, text) if case_sensitive else (output.lower(), text.lower())
        return [] if needle in haystack else [f"{text!r} not found in the final output"]

    return Expectation(f"output_contains({text!r})", evaluate)


_CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def output_matches(model: type[BaseModel]) -> Expectation:
    """The final answer is JSON that validates against the Pydantic `model`.

    A surrounding Markdown code fence (```json ... ```) is tolerated, because models add one often.
    """

    def evaluate(trace: Trace) -> list[str]:
        output = trace.final_output
        if output is None:
            return ["the agent produced no final text output"]
        fenced = _CODE_FENCE.match(output)
        try:
            model.model_validate_json(fenced.group(1) if fenced else output)
        except ValidationError as error:
            return [
                f"{'.'.join(str(p) for p in e['loc']) or '$'}: {e['msg']}" for e in error.errors()
            ]
        return []

    return Expectation(f"output_matches({model.__name__})", evaluate)


def satisfies(predicate: Callable[[Trace], bool], description: str) -> Expectation:
    """A custom check over the whole trace."""
    return Expectation(description, lambda trace: [] if predicate(trace) else ["not satisfied"])
