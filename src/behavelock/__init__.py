"""Regression tests for LLM agents: record model calls once, replay them, assert on behavior."""

from .cassette import (
    CassetteClient,
    CassetteError,
    CassetteExhaustedError,
    CassetteMismatchError,
    CassetteNotFoundError,
    CassetteSecretError,
    Mode,
    RecordedToolError,
    UnplayedInteractionsError,
)
from .client import ModelClient, ScriptedClient
from .expect import (
    AgentExpectationError,
    Expectation,
    called_tool,
    check,
    max_model_calls,
    no_tool_errors,
    not_called,
    output_contains,
    output_matches,
    satisfies,
    tool_calls_valid,
    tool_order,
)
from .normalize import ISO_DATE, SECRET_PATTERNS, UUID, Normalizer, redact_secrets, scrub
from .trace import Trace
from .types import Interaction, Message, ModelRequest, ModelResponse, ToolCall, ToolRun, ToolSpec

__version__ = "0.1.0"

__all__ = [
    "ISO_DATE",
    "SECRET_PATTERNS",
    "UUID",
    "AgentExpectationError",
    "CassetteClient",
    "CassetteError",
    "CassetteExhaustedError",
    "CassetteMismatchError",
    "CassetteNotFoundError",
    "CassetteSecretError",
    "Expectation",
    "Interaction",
    "Message",
    "Mode",
    "ModelClient",
    "ModelRequest",
    "ModelResponse",
    "Normalizer",
    "RecordedToolError",
    "ScriptedClient",
    "ToolCall",
    "ToolRun",
    "ToolSpec",
    "Trace",
    "UnplayedInteractionsError",
    "called_tool",
    "check",
    "max_model_calls",
    "no_tool_errors",
    "not_called",
    "output_contains",
    "output_matches",
    "redact_secrets",
    "satisfies",
    "scrub",
    "tool_calls_valid",
    "tool_order",
]
