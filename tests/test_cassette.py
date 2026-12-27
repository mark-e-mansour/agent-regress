from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent_regress import (
    CassetteClient,
    CassetteError,
    CassetteExhaustedError,
    CassetteMismatchError,
    CassetteNotFoundError,
    Message,
    ModelRequest,
    ModelResponse,
    ScriptedClient,
    UnplayedInteractionsError,
)
from agent_regress.cassette import CASSETTE_VERSION

from .helpers import request, text_response, tool_response


def record(path: Path, *responses: ModelResponse) -> list[ModelRequest]:
    """Records one request per response and returns the requests that were sent."""
    requests = [request(f"question {i}") for i in range(len(responses))]
    with CassetteClient(path, mode="record", inner=ScriptedClient(responses)) as client:
        for r in requests:
            client.complete(r)
    return requests


def test_record_then_replay_returns_the_same_responses(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    responses = [tool_response(city="Sofia"), text_response("It's -2°C in Sofia.")]
    requests = record(path, *responses)

    with CassetteClient(path) as replay:
        assert [replay.complete(r) for r in requests] == responses
        assert replay.trace.model_calls == 2
        assert replay.trace.final_output == "It's -2°C in Sofia."


def test_cassette_is_readable_json_with_a_version(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "c.json"
    record(path, text_response("hi"))

    data = json.loads(path.read_text())
    assert data["version"] == CASSETTE_VERSION
    assert data["interactions"][0]["response"]["content"] == "hi"
    assert data["tool_runs"] == []


def test_version_1_cassettes_still_replay(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    sent = request("question")
    interaction = {"request": sent.model_dump(mode="json"), "response": {"content": "hi"}}
    path.write_text(json.dumps({"version": 1, "interactions": [interaction]}))

    with CassetteClient(path) as replay:
        assert replay.complete(sent).content == "hi"


def test_changed_prompt_fails_with_a_diff(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, text_response("hi"))

    changed = request("question 0").model_copy(
        update={"messages": [Message.system("You are terse."), Message.user("question 0")]}
    )
    with pytest.raises(CassetteMismatchError) as error:
        CassetteClient(path).complete(changed)

    message = str(error.value)
    assert "Model call #1 differs" in message
    assert '-      "content": "You are helpful.",' in message
    assert '+      "content": "You are terse.",' in message
    assert "--agent-record" in message


@pytest.mark.parametrize(
    "change",
    [{"model": "other-model"}, {"tools": []}, {"params": {"temperature": 0.7}}],
    ids=["model", "tools", "params"],
)
def test_any_request_change_is_detected(tmp_path: Path, change: dict[str, Any]) -> None:
    path = tmp_path / "c.json"
    record(path, text_response("hi"))

    with pytest.raises(CassetteMismatchError):
        CassetteClient(path).complete(request("question 0").model_copy(update=change))


def test_extra_model_call_fails(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    requests = record(path, text_response("hi"))

    replay = CassetteClient(path)
    replay.complete(requests[0])
    with pytest.raises(CassetteExhaustedError, match=r"model call #2.*only has 1 recorded"):
        replay.complete(request("question 1"))


def test_fewer_model_calls_fail_on_close(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    requests = record(path, text_response("a"), text_response("b"))

    replay = CassetteClient(path)
    replay.complete(requests[0])
    with pytest.raises(UnplayedInteractionsError, match=r"made 1 model call.*has 2 recorded"):
        replay.close()


def test_mismatch_errors_are_assertion_errors(tmp_path: Path) -> None:
    # So test runners report them as test failures, not as crashes.
    assert issubclass(CassetteMismatchError, AssertionError)
    assert issubclass(CassetteExhaustedError, AssertionError)
    assert issubclass(UnplayedInteractionsError, AssertionError)


def test_missing_cassette_explains_how_to_record(tmp_path: Path) -> None:
    with pytest.raises(CassetteNotFoundError, match="--agent-record"):
        CassetteClient(tmp_path / "missing.json")


def test_recording_requires_a_real_client(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inner"):
        CassetteClient(tmp_path / "c.json", mode="record")


def test_unknown_cassette_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"version": 99, "interactions": []}))
    with pytest.raises(CassetteError, match="v99"):
        CassetteClient(path)


def crashing_run(client: CassetteClient, question: str) -> None:
    """Uses the client inside its context manager, then fails like a buggy agent would."""
    with client:
        client.complete(request(question))
        raise RuntimeError("agent crashed")


def test_failed_recording_is_not_saved(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    client = CassetteClient(path, mode="record", inner=ScriptedClient([text_response("hi")]))

    with pytest.raises(RuntimeError, match="agent crashed"):
        crashing_run(client, "question")
    assert not path.exists()


def test_failure_during_replay_is_not_masked(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, text_response("a"), text_response("b"))

    # Only one of two calls is made, but the original error must surface, not the unplayed one.
    with pytest.raises(RuntimeError, match="agent crashed"):
        crashing_run(CassetteClient(path), "question 0")


def test_save_is_only_for_record_mode(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, text_response("hi"))
    with pytest.raises(CassetteError, match="record mode"):
        CassetteClient(path).save()


def test_mismatch_names_the_first_difference(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    (sent,) = record(path, text_response("hi"))
    changed = sent.model_copy(update={"messages": [sent.messages[0], Message.user("other")]})

    with pytest.raises(
        CassetteMismatchError, match=r"First difference at \$\.messages\[1\]\.content"
    ):
        CassetteClient(path).complete(changed)


def test_a_new_message_is_reported_where_it_starts(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    (sent,) = record(path, text_response("hi"))
    longer = sent.model_copy(update={"messages": [*sent.messages, Message.user("one more")]})

    with pytest.raises(CassetteMismatchError, match=r"First difference at \$\.messages\[2\]"):
        CassetteClient(path).complete(longer)


def test_long_diffs_are_capped(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    (sent,) = record(path, text_response("hi"))
    many = [Message.user(f"line {i}") for i in range(100)]
    changed = sent.model_copy(update={"messages": many})

    with pytest.raises(CassetteMismatchError) as raised:
        CassetteClient(path).complete(changed)
    message = str(raised.value)
    assert "more diff line(s)" in message
    assert message.count("\n") < 80
