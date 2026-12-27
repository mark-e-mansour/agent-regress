"""Provider-neutral data model for one model call: the agent's request and the model's response.

Cassettes store these types, and expectations inspect them. Adapters (see `agent_regress.adapters`)
translate between them and a specific provider's API.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolCall(_Frozen):
    """A tool call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    """The original argument string, kept only when it was not a valid JSON object."""


class ToolSpec(_Frozen):
    """A tool offered to the model. `parameters` is a JSON Schema for the arguments."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class Message(_Frozen):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, response: ModelResponse) -> Message:
        """The assistant turn to append to the conversation after receiving `response`."""
        return cls(role="assistant", content=response.content, tool_calls=response.tool_calls)

    @classmethod
    def tool_result(cls, tool_call_id: str, content: str) -> Message:
        return cls(role="tool", tool_call_id=tool_call_id, content=content)


class ModelRequest(_Frozen):
    model: str
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    """Provider parameters such as temperature, passed through unchanged."""


class ModelResponse(_Frozen):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None


class Interaction(_Frozen):
    """One model call: what the agent asked and what the model answered."""

    request: ModelRequest
    response: ModelResponse


class ToolRun(_Frozen):
    """One execution of a recorded tool: its arguments and what it returned or raised."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    after_model_call: int
    """How many model calls the agent had made when it ran the tool."""
    result: Any = None
    """The JSON-compatible return value. `None` when the tool raised."""
    error_type: str | None = None
    """Exception class name when the tool raised, for example `"ValueError"`."""
    error_message: str | None = None

    @property
    def failed(self) -> bool:
        return self.error_type is not None
