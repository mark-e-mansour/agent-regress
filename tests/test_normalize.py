from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from agent_regress import (
    ISO_DATE,
    UUID,
    CassetteClient,
    CassetteMismatchError,
    Message,
    ModelRequest,
    ModelResponse,
    ScriptedClient,
    ToolCall,
    scrub,
)

from .helpers import WEATHER_TOOL, text_response


def dated_request(date: str, question: str = "Weather in Sofia?") -> ModelRequest:
    return ModelRequest(
        model="test-model",
        messages=[Message.system(f"Today is {date}."), Message.user(question)],
        tools=[WEATHER_TOOL],
    )


def test_scrub_replaces_every_match() -> None:
    normalizer = scrub(ISO_DATE, "<date>")
    assert normalizer("from 2026-12-27 to 2027-01-04T10:00") == "from <date> to <date>T10:00"
    assert normalizer(normalizer("2026-12-27")) == "<date>"


def test_scrub_rejects_a_replacement_that_changes_when_normalized_again() -> None:
    with pytest.raises(ValueError, match="changes it"):
        scrub("a", "aa")


def test_a_valid_placeholder_keeps_working_for_agents_that_parse_values(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    dates = [scrub(ISO_DATE, "2000-01-01")]

    def agenda(day: str) -> dict[str, str]:
        return {"weekday": dt.date.fromisoformat(day).strftime("%A")}

    def agent(client: CassetteClient) -> str:
        response = client.complete(dated_request("2026-12-27"))
        day = response.tool_calls[0].arguments["day"]
        return str(client.tool(agenda)(day=dt.date.fromisoformat(day).isoformat()))

    call = ToolCall(id="1", name="agenda", arguments={"day": "2026-12-27"})
    scripted = ScriptedClient([ModelResponse(tool_calls=[call])])
    with CassetteClient(path, mode="record", inner=scripted, normalize=dates) as recorder:
        assert agent(recorder) == "{'weekday': 'Sunday'}"

    # The replayed response carries the placeholder, which the agent can still parse.
    # The tool doesn't run during replay, so the recorded result comes back unchanged.
    with CassetteClient(path, normalize=dates) as replay:
        assert agent(replay) == "{'weekday': 'Sunday'}"
        assert replay.trace.tool_runs[0].arguments == {"day": "2000-01-01"}


def test_uuid_pattern() -> None:
    assert scrub(UUID, "<id>")("req 123e4567-e89b-12d3-a456-426614174000 ok") == "req <id> ok"


def test_normalized_values_replay_on_another_day(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    dates = [scrub(ISO_DATE, "<date>")]
    with CassetteClient(
        path, mode="record", inner=ScriptedClient([text_response("ok")]), normalize=dates
    ) as recorder:
        assert recorder.complete(dated_request("2026-12-27")).content == "ok"

    with CassetteClient(path, normalize=dates) as replay:
        assert replay.complete(dated_request("2027-03-01")).content == "ok"


def test_without_normalizers_the_date_change_is_a_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    with CassetteClient(path, mode="record", inner=ScriptedClient([text_response("ok")])) as c:
        c.complete(dated_request("2026-12-27"))

    with pytest.raises(CassetteMismatchError, match="2027-03-01"):
        CassetteClient(path).complete(dated_request("2027-03-01"))


def test_a_normalizer_added_later_does_not_need_a_re_record(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    with CassetteClient(path, mode="record", inner=ScriptedClient([text_response("ok")])) as c:
        c.complete(dated_request("2026-12-27"))

    with CassetteClient(path, normalize=[scrub(ISO_DATE, "<date>")]) as replay:
        replay.complete(dated_request("2027-03-01"))


def test_secrets_never_reach_the_cassette(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    secret = scrub(r"sk-[A-Za-z0-9]+", "<api-key>")
    scripted = ScriptedClient([text_response("Your key sk-live123 is set.")])
    with CassetteClient(path, mode="record", inner=scripted, normalize=[secret]) as recorder:
        # The agent itself still gets the real values while recording.
        reply = recorder.complete(dated_request("2026-12-27", "Is my key sk-live123 set?"))
        assert reply.content == "Your key sk-live123 is set."
        recorder.tool(lambda **_: {"token": "sk-abc"}, name="lookup")(user="sk-xyz")

    text = path.read_text()
    assert "sk-" not in text
    stored = json.loads(text)
    assert stored["tool_runs"][0] == {
        "name": "lookup",
        "arguments": {"user": "<api-key>"},
        "after_model_call": 1,
        "result": {"token": "<api-key>"},
        "error_type": None,
        "error_message": None,
    }
