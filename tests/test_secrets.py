"""The secret guard and `redact_secrets()`.

Fake credentials are assembled at runtime so this file never contains anything a secret
scanner would flag.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from agent_regress import (
    CassetteClient,
    CassetteSecretError,
    Normalizer,
    ScriptedClient,
    redact_secrets,
)
from agent_regress.normalize import find_secrets

from .helpers import request, text_response

FAKE = {
    "OpenAI or Anthropic API key": "sk-" + "proj-" + "A1b2" * 8,
    "ElevenLabs API key": "sk_" + "ab12" * 12,
    "GitHub token": "ghp" + "_" + "x9Y8" * 10,
    "AWS access key ID": "AKIA" + "ABCD" * 4,
    "Google API key": "AIza" + "Sy" + "a" * 33,
    "Slack token": "xoxb" + "-" + "1234567890-abcdef",
    "JSON Web Token": "eyJ"
    + "hbGciOiJIUzI1NiJ9"
    + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0"
    + ".abcdefghijklmnop",
    "Bearer token": "Bearer " + "abc.DEF_123" * 3,
    "private key": "-----BEGIN " + "RSA PRIVATE KEY-----",
}


@pytest.mark.parametrize(("kind", "secret"), FAKE.items())
def test_each_credential_format_is_detected_and_redacted(kind: str, secret: str) -> None:
    text = f"my credential is {secret} ok"
    assert (("$", kind)) in find_secrets(text)
    redacted = redact_secrets()(text)
    assert find_secrets(redacted) == []
    assert redacted.startswith("my credential is <redacted>")


def test_ordinary_text_is_not_flagged() -> None:
    text = "In Sofia it is 3.3°C. Ticket ABC-123, commit 53dc48f, sk-short, 2026-12-27."
    assert find_secrets(text) == []


def record(
    path: Path, content: str, normalize: Sequence[Normalizer] = (), check_secrets: bool = True
) -> None:
    scripted = ScriptedClient([text_response("ok")])
    with CassetteClient(
        path, mode="record", inner=scripted, normalize=normalize, check_secrets=check_secrets
    ) as client:
        client.complete(request(content))


def test_saving_a_cassette_with_a_credential_fails_without_leaking_it(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    secret = FAKE["GitHub token"]

    with pytest.raises(CassetteSecretError) as raised:
        record(path, f"use token {secret}")

    message = str(raised.value)
    assert "$.interactions[0].request.messages[1].content: looks like a GitHub token" in message
    assert secret not in message
    assert not path.exists()


def test_redact_secrets_lets_the_cassette_be_saved(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, f"use token {FAKE['GitHub token']}", normalize=[redact_secrets()])

    assert "use token <redacted>" in path.read_text()


def test_the_guard_can_be_turned_off_for_false_positives(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, f"example key {FAKE['AWS access key ID']}", check_secrets=False)

    assert path.exists()


def test_tool_results_are_checked_too(tmp_path: Path) -> None:
    client = CassetteClient(tmp_path / "c.json", mode="record", inner=ScriptedClient([]))
    client.tool(lambda **_: {"key": FAKE["Slack token"]}, name="lookup")(user="me")

    with pytest.raises(CassetteSecretError, match=r"\$\.tool_runs\[0\]\.result\.key"):
        client.save()


def test_a_committed_cassette_with_a_credential_fails_replay(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    record(path, "hello")
    secret = FAKE["OpenAI or Anthropic API key"]
    path.write_text(path.read_text().replace("hello", f"hello {secret}"))

    with pytest.raises(CassetteSecretError, match="revoke them") as raised:
        CassetteClient(path)
    assert "c.json contains what looks like credentials" in str(raised.value)
    assert secret not in str(raised.value)

    CassetteClient(path, check_secrets=False)  # explicit opt-out for false positives
