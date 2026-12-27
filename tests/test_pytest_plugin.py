"""End-to-end tests of the pytest plugin, run in an isolated pytest session via `pytester`."""

from __future__ import annotations

import pytest

TEST_FILE = """
from agent_regress import Message, ModelRequest, ModelResponse, ScriptedClient, called_tool, check
from agent_regress import ToolCall

PROMPT = {prompt!r}

def fake_model():
    call = ToolCall(id="1", name="get_weather", arguments={{"city": "Sofia"}})
    return ScriptedClient([ModelResponse(tool_calls=[call]), ModelResponse(content="Cold.")])

def run(client):
    messages = [Message.system(PROMPT), Message.user("Sofia?")]
    for _ in range(2):
        client.complete(ModelRequest(model="m", messages=messages))

def test_agent(agent_cassette):
    client = agent_cassette(real=fake_model)
    run(client)
    check(client.trace, called_tool("get_weather", args={{"city": "Sofia"}}))
"""


def write_test(pytester: pytest.Pytester, prompt: str = "Be brief.") -> None:
    pytester.makepyfile(test_agent=TEST_FILE.format(prompt=prompt))


def test_record_then_replay(pytester: pytest.Pytester) -> None:
    write_test(pytester)

    pytester.runpytest("--agent-record").assert_outcomes(passed=1)
    assert (pytester.path / "cassettes" / "test_agent" / "test_agent.json").exists()

    pytester.runpytest().assert_outcomes(passed=1)


def test_replay_without_cassette_errors_with_instructions(pytester: pytest.Pytester) -> None:
    write_test(pytester)

    result = pytester.runpytest()
    result.assert_outcomes(errors=0, failed=1)
    result.stdout.fnmatch_lines(["*CassetteNotFoundError*--agent-record*"])


def test_prompt_change_fails_replay_with_a_diff(pytester: pytest.Pytester) -> None:
    write_test(pytester, prompt="Be brief.")
    pytester.runpytest("--agent-record").assert_outcomes(passed=1)

    write_test(pytester, prompt="Be detailed.")
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(['*-*"content": "Be brief."*', '*+*"content": "Be detailed."*'])


def test_failed_recording_keeps_the_old_cassette(pytester: pytest.Pytester) -> None:
    write_test(pytester)
    pytester.runpytest("--agent-record").assert_outcomes(passed=1)
    cassette = pytester.path / "cassettes" / "test_agent" / "test_agent.json"
    original = cassette.read_text()

    pytester.makepyfile(
        test_agent=TEST_FILE.format(prompt="Be brief.").replace(
            'args={"city": "Sofia"}', 'args={"city": "Paris"}'
        )
    )
    pytester.runpytest("--agent-record").assert_outcomes(failed=1)
    assert cassette.read_text() == original


def test_record_without_real_client_explains_the_fix(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        def test_agent(agent_cassette):
            agent_cassette()
        """
    )
    result = pytester.runpytest("--agent-record")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*needs the real client: agent_cassette(real=...)*"])


DATED_TOOL_TEST = """
import datetime as dt
import os

from agent_regress import ISO_DATE, Message, ModelRequest, ModelResponse, ScriptedClient, scrub

def fake_model():
    return ScriptedClient([ModelResponse(content="ok")])

def lookup(city):
    os.environ["LOOKUP_RAN"] = "yes"
    return {"city": city, "observed_at": dt.datetime.now().isoformat()}

def test_agent(agent_cassette):
    client = agent_cassette(real=fake_model, normalize=[scrub(ISO_DATE, "<date>")])
    result = client.tool(lookup)(city="Sofia")
    today = os.environ.get("FAKE_TODAY", dt.date.today().isoformat())
    client.complete(ModelRequest(model="m", messages=[Message.user(f"{today}: {result}")]))
    # Plain values only: asserting on os.environ would print the whole environment on failure.
    ran, expected = os.environ.get("LOOKUP_RAN", ""), os.environ["EXPECT_LOOKUP"]
    assert ran == expected
"""


def test_fixture_records_tools_and_applies_normalizers(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytester.makepyfile(test_agent=DATED_TOOL_TEST)

    monkeypatch.setenv("EXPECT_LOOKUP", "yes")
    pytester.runpytest_inprocess("--agent-record").assert_outcomes(passed=1)
    cassette = (pytester.path / "cassettes" / "test_agent" / "test_agent.json").read_text()
    assert '"observed_at": "<date>T' in cassette

    # Another day, and the tool must not run: replay still passes.
    monkeypatch.delenv("LOOKUP_RAN")
    monkeypatch.setenv("EXPECT_LOOKUP", "")
    monkeypatch.setenv("FAKE_TODAY", "2031-05-17")
    pytester.runpytest_inprocess().assert_outcomes(passed=1)
