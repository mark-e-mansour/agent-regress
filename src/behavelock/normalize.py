"""Normalizers: rules that rewrite strings before cassettes are compared or saved.

Use them for values that change on every run but don't mean the agent's behavior changed
(today's date, request IDs), and to keep secrets and personal data out of cassettes:

    agent_cassette(real=OpenAIChatClient, normalize=[scrub(ISO_DATE, "<date>")])

A normalizer is any `str -> str` function. It is applied to every string value in model
requests and responses and in tool arguments and results (not to dictionary keys).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

Normalizer = Callable[[str], str]

ISO_DATE = r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"
"""Matches dates such as 2026-12-27, including the date part of ISO timestamps."""

UUID = (
    r"(?<![0-9a-fA-F-])"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"(?![0-9a-fA-F-])"
)
"""Matches UUIDs such as request or trace IDs."""

_Model = TypeVar("_Model", bound=BaseModel)


def scrub(pattern: str | re.Pattern[str], replacement: str = "<scrubbed>") -> Normalizer:
    """Replaces every match of `pattern` with `replacement`.

    During replay the agent sees normalized values and sends them back, so normalizing a
    second time must change nothing. A replacement such as `"<date>"` or a fixed valid
    value such as `"2000-01-01"` both work. Prefer a valid value when the agent parses it:
    `date.fromisoformat("<date>")` would fail during replay.
    """
    compiled = re.compile(pattern)
    if compiled.sub(replacement, replacement) != replacement:
        raise ValueError(
            f"Normalizing {replacement!r} again with {compiled.pattern!r} changes it, so replay "
            "would not be stable. Choose a replacement that stays the same."
        )

    def normalizer(text: str) -> str:
        return compiled.sub(replacement, text)

    normalizer.__name__ = f"scrub({compiled.pattern!r})"
    return normalizer


def apply(value: Any, normalizers: Sequence[Normalizer]) -> Any:
    """Applies the normalizers to every string inside a JSON-compatible value."""
    if not normalizers:
        return value
    if isinstance(value, str):
        for normalizer in normalizers:
            value = normalizer(value)
        return value
    if isinstance(value, dict):
        return {key: apply(item, normalizers) for key, item in value.items()}
    if isinstance(value, list):
        return [apply(item, normalizers) for item in value]
    return value


def apply_to_model(model: _Model, normalizers: Sequence[Normalizer]) -> _Model:
    if not normalizers:
        return model
    return type(model).model_validate(apply(model.model_dump(mode="json"), normalizers))


SECRET_PATTERNS: dict[str, str] = {
    "OpenAI or Anthropic API key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "ElevenLabs API key": r"\bsk_[a-f0-9]{40,}",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})",
    "AWS access key ID": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "Google API key": r"\bAIza[0-9A-Za-z_-]{35}",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "JSON Web Token": r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "Bearer token": r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}
"""Common credential formats. Used by `redact_secrets()` and by the check before saving."""

_SECRETS = {kind: re.compile(pattern) for kind, pattern in SECRET_PATTERNS.items()}


def redact_secrets(replacement: str = "<redacted>") -> Normalizer:
    """Replaces anything that looks like a credential (see `SECRET_PATTERNS`)."""
    scrubbers = [scrub(pattern, replacement) for pattern in _SECRETS.values()]

    def normalizer(text: str) -> str:
        for scrubber in scrubbers:
            text = scrubber(text)
        return text

    normalizer.__name__ = "redact_secrets()"
    return normalizer


def find_secrets(value: Any, path: str = "$") -> list[tuple[str, str]]:
    """Returns `(location, kind)` for every string that looks like a credential.

    The matched text itself is never returned, so the result is safe to print.
    """
    if isinstance(value, str):
        return [(path, kind) for kind, pattern in _SECRETS.items() if pattern.search(value)]
    if isinstance(value, dict):
        return [hit for key, item in value.items() for hit in find_secrets(item, f"{path}.{key}")]
    if isinstance(value, list):
        return [hit for i, item in enumerate(value) for hit in find_secrets(item, f"{path}[{i}]")]
    return []
