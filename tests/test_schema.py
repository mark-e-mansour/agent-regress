from __future__ import annotations

from typing import Any

import pytest

from agent_regress._schema import validate

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "temperature": {"type": "number"},
        "alerts": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "unit": {"type": "string", "enum": ["c", "f"]},
        "note": {"type": ["string", "null"]},
    },
    "required": ["city"],
    "additionalProperties": False,
}


def test_valid_value_has_no_problems() -> None:
    value = {
        "city": "Sofia",
        "days": 3,
        "temperature": 1.5,
        "alerts": True,
        "tags": ["a"],
        "unit": "c",
        "note": None,
    }
    assert validate(value, SCHEMA) == []


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ({}, "$: missing required argument 'city'"),
        ({"city": 1}, "$.city: expected string, got int"),
        ({"city": "x", "days": 1.5}, "$.days: expected integer, got float"),
        ({"city": "x", "days": True}, "$.days: expected integer, got bool"),
        ({"city": "x", "temperature": False}, "$.temperature: expected number, got bool"),
        ({"city": "x", "tags": ["a", 2]}, "$.tags[1]: expected string, got int"),
        ({"city": "x", "unit": "k"}, "$.unit: 'k' is not one of ['c', 'f']"),
        ({"city": "x", "extra": 1}, "$: unexpected argument 'extra'"),
        ({"city": "x", "note": 5}, "$.note: expected string or null, got int"),
    ],
)
def test_reports_problems(value: dict[str, Any], problem: str) -> None:
    assert validate(value, SCHEMA) == [problem]


def test_additional_properties_allowed_unless_forbidden() -> None:
    assert validate({"a": 1, "b": 2}, {"type": "object", "properties": {"a": {}}}) == []


def test_unknown_keywords_are_ignored() -> None:
    assert validate("abc", {"type": "string", "minLength": 10, "format": "email"}) == []
