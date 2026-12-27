"""Adapter for OpenAI-compatible Chat Completions APIs.

Works with OpenAI and with any server that speaks the same API, such as Ollama, vLLM or
LM Studio, by passing a configured `openai.OpenAI(base_url=..., api_key=...)`.

Requires the optional dependency: `pip install "agent-regress[openai]"`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast

from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageFunctionToolCall

from ..types import Message, ModelRequest, ModelResponse, ToolCall


class OpenAIChatClient:
    def __init__(self, client: OpenAI | None = None) -> None:
        self._client = client or OpenAI()

    def complete(self, request: ModelRequest) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": [to_openai_message(m) for m in request.messages],
            **request.params,
        }
        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]

        create = cast(Callable[..., ChatCompletion], self._client.chat.completions.create)
        choice = create(**kwargs).choices[0]
        return ModelResponse(
            content=choice.message.content,
            tool_calls=[from_openai_tool_call(c) for c in choice.message.tool_calls or []],
            finish_reason=choice.finish_reason,
        )


def to_openai_message(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}

    result: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    # Send back exactly what the model produced, even if it was invalid JSON.
                    "arguments": call.raw_arguments
                    if call.raw_arguments is not None
                    else json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    return result


def from_openai_tool_call(call: object) -> ToolCall:
    if not isinstance(call, ChatCompletionMessageFunctionToolCall):
        raise ValueError(f"Unsupported tool call type: {type(call).__name__}")

    raw = call.function.arguments
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError:
        arguments = None

    if isinstance(arguments, dict):
        return ToolCall(id=call.id, name=call.function.name, arguments=arguments)
    # Keep malformed arguments visible instead of failing here: tool_calls_valid() reports them.
    return ToolCall(id=call.id, name=call.function.name, raw_arguments=raw)
