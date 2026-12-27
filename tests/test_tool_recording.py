from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from agent_regress import (
    CassetteClient,
    CassetteExhaustedError,
    CassetteMismatchError,
    RecordedToolError,
    ScriptedClient,
    UnplayedInteractionsError,
    check,
    no_tool_errors,
)

from .helpers import request, text_response, tool_response


class CountingTool:
    """A fake tool that counts how often it really ran."""

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.result = result
        self.error = error
        self.__name__ = "get_weather"

    def __call__(self, **arguments: Any) -> Any:
        self.calls.append(arguments)
        if self.error:
            raise self.error
        return self.result


def run(client: CassetteClient, tool: Any, city: str = "Sofia") -> Any:
    """A two-step agent: ask the model, run the tool, ask again."""
    client.complete(request("first"))
    try:
        result = tool(city=city)
    except Exception as error:
        result = {"error": str(error)}
    client.complete(request(f"tool said {result}"))
    return result


def record(path: Path, tool: CountingTool, city: str = "Sofia") -> Any:
    scripted = ScriptedClient([tool_response(city=city), text_response("done")])
    with CassetteClient(path, mode="record", inner=scripted) as client:
        return run(client, client.tool(tool), city)


def test_replay_returns_the_recorded_result_without_running_the_tool(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    live = CountingTool(result={"temperature": -2, "observed": ("a", "b")})
    recorded = record(path, live)
    assert live.calls == [{"city": "Sofia"}]
    # Results are stored as JSON, and the tool returns the JSON form in both modes.
    assert recorded == {"temperature": -2, "observed": ["a", "b"]}

    replay_tool = CountingTool(result="must not be used")
    with CassetteClient(path) as replay:
        assert run(replay, replay.tool(replay_tool)) == recorded
        assert replay.trace.tool_runs[0].after_model_call == 1
    assert replay_tool.calls == []


def test_tool_errors_are_recorded_and_raised_again_on_replay(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    recorded = record(path, CountingTool(error=ValueError("unknown city")))
    assert recorded == {"error": "unknown city"}

    replay = CassetteClient(path)
    replay.complete(request("first"))
    with pytest.raises(RecordedToolError) as raised:
        replay.tool(CountingTool())(city="Sofia")
    # Same message as the original, so the agent's next prompt is identical.
    assert str(raised.value) == "unknown city"
    assert raised.value.error_type == "ValueError"


def test_a_replayed_tool_error_leads_to_the_same_conversation(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    recorded = record(path, CountingTool(error=ValueError("unknown city")))

    with CassetteClient(path) as replay:
        assert run(replay, replay.tool(CountingTool())) == recorded


def test_failures_swallowed_by_the_agent_are_raised_again(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(result="ok"))

    replay = CassetteClient(path)
    # `run` catches the tool mismatch like a production agent would, then calls the model.
    with pytest.raises(CassetteMismatchError, match="Tool run #1"):
        run(replay, replay.tool(CountingTool()), city="Berlin")
    with pytest.raises(CassetteMismatchError, match="Tool run #1"):
        replay.close()


def test_changed_tool_arguments_fail_with_a_diff(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(result="ok"))

    replay = CassetteClient(path)
    with pytest.raises(CassetteMismatchError, match="Tool run #1") as raised:
        run(replay, replay.tool(CountingTool()), city="Berlin")
    assert '-    "city": "Sofia"' in str(raised.value)
    assert '+    "city": "Berlin"' in str(raised.value)


def test_tool_run_at_a_different_point_in_the_conversation_fails(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(result="ok"))

    replay = CassetteClient(path)
    wrapped = replay.tool(CountingTool())
    with pytest.raises(CassetteMismatchError, match="after_model_call"):
        wrapped(city="Sofia")  # before the first model call this time


def test_extra_tool_run_fails(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(result="ok"))

    replay = CassetteClient(path)
    wrapped = replay.tool(CountingTool())
    run(replay, wrapped)
    with pytest.raises(CassetteExhaustedError, match="tool run #2"):
        wrapped(city="Sofia")


def test_skipped_tool_run_fails_on_close(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(result="ok"))

    replay = CassetteClient(path)
    replay.complete(request("first"))
    replay.complete(request("tool said ok"))
    with pytest.raises(UnplayedInteractionsError, match="tool runs"):
        replay.close()


def test_recorded_tools_take_keyword_arguments_only(tmp_path: Path) -> None:
    client = CassetteClient(tmp_path / "c.json", mode="record", inner=ScriptedClient([]))
    with pytest.raises(TypeError, match="keyword arguments only"):
        client.tool(CountingTool())("Sofia")


def test_unserializable_results_fail_clearly_while_recording(tmp_path: Path) -> None:
    client = CassetteClient(tmp_path / "c.json", mode="record", inner=ScriptedClient([]))
    with pytest.raises(TypeError, match="must be JSON-serializable"):
        client.tool(CountingTool(result=object()))(city="Sofia")


def test_replayed_results_are_copies(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(result={"items": [1]}))

    replay = CassetteClient(path)
    replay.complete(request("first"))
    replay.tool(CountingTool())(city="Sofia")["items"].append(2)
    assert replay.trace.tool_runs[0].result == {"items": [1]}


def test_tool_runs_appear_in_the_trace_and_in_failures(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(error=ValueError("unknown city")))

    with CassetteClient(path) as replay:
        run(replay, replay.tool(CountingTool()))

    with pytest.raises(AssertionError) as raised:
        check(replay.trace, no_tool_errors())
    message = str(raised.value)
    assert "get_weather(city='Sofia') raised ValueError: unknown city" in message
    assert "     ↳ get_weather(city='Sofia') raised ValueError: unknown city" in message


CITIES = ["Sofia", "Berlin", "Lisbon", "Madrid", "Oslo"]


def parallel_agent(client: CassetteClient, tool: Any, cities: list[str]) -> list[Any]:
    """Asks the model, runs one tool call per city in parallel, then asks again."""
    client.complete(request("first"))
    with ThreadPoolExecutor(len(cities)) as pool:
        results = list(pool.map(lambda city: tool(city=city), cities))
    client.complete(request(f"tool said {results}"))
    return results


def jittery(city: str) -> dict[str, str]:
    time.sleep(random.random() / 100)  # finish in a random order
    return {"city": city}


def record_parallel(path: Path, cities: list[str]) -> None:
    scripted = ScriptedClient([tool_response(city="x"), text_response("done")])
    with CassetteClient(path, mode="record", inner=scripted) as client:
        parallel_agent(client, client.tool(jittery), cities)


def test_parallel_tool_runs_replay_in_any_order(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record_parallel(path, CITIES)

    for _ in range(20):
        with CassetteClient(path) as replay:
            results = parallel_agent(replay, replay.tool(jittery), CITIES)
        assert results == [{"city": city} for city in CITIES]


def test_parallel_recordings_are_saved_in_start_order(tmp_path: Path) -> None:
    entered = {city: threading.Event() for city in CITIES}
    release = {city: threading.Event() for city in CITIES}

    def controlled(city: str) -> dict[str, str]:
        entered[city].set()
        release[city].wait(timeout=5)
        return {"city": city}

    scripted = ScriptedClient([tool_response(city="x"), text_response("done")])
    with CassetteClient(tmp_path / "c.json", mode="record", inner=scripted) as client:
        client.complete(request("first"))
        wrapped = client.tool(controlled)
        threads = [threading.Thread(target=wrapped, kwargs={"city": city}) for city in CITIES]
        for city, thread in zip(CITIES, threads, strict=True):
            thread.start()
            assert entered[city].wait(timeout=5)  # started, in list order
        for city in reversed(CITIES):
            release[city].set()  # finish in reverse order
        for thread in threads:
            thread.join()
        client.complete(request("second"))

    assert [run.arguments["city"] for run in client.trace.tool_runs] == CITIES


def test_a_parallel_run_with_different_arguments_still_fails(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record_parallel(path, CITIES)

    replay = CassetteClient(path)
    with pytest.raises(CassetteMismatchError, match="Tool run #"):
        parallel_agent(replay, replay.tool(jittery), [*CITIES[:-1], "Paris"])


def test_tool_runs_still_cannot_move_to_another_step(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, CountingTool(result="ok"))

    replay = CassetteClient(path)
    replay.complete(request("first"))
    replay.complete(request("tool said ok"))
    # The recorded run was between model calls 1 and 2; now it comes after call 2.
    with pytest.raises(CassetteMismatchError, match="after_model_call"):
        replay.tool(CountingTool())(city="Sofia")


def test_identical_calls_in_one_step_are_each_matched_once(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record_parallel(path, ["Sofia", "Sofia"])

    replay = CassetteClient(path)
    replay.complete(request("first"))
    wrapped = replay.tool(jittery)
    wrapped(city="Sofia")
    wrapped(city="Sofia")
    with pytest.raises(CassetteExhaustedError):
        wrapped(city="Sofia")


def test_async_tools_are_rejected_with_a_clear_message(tmp_path: Path) -> None:
    async def get_weather(city: str) -> dict[str, str]:
        return {"city": city}

    client = CassetteClient(tmp_path / "c.json", mode="record", inner=ScriptedClient([]))
    with pytest.raises(TypeError, match="async tools aren't supported yet"):
        client.tool(get_weather)
