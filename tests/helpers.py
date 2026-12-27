from __future__ import annotations

from agent_regress import Message, ModelRequest, ModelResponse, ToolCall, ToolSpec

WEATHER_TOOL = ToolSpec(
    name="get_weather",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}, "unit": {"enum": ["celsius", "fahrenheit"]}},
        "required": ["city"],
        "additionalProperties": False,
    },
)


def request(text: str = "Weather in Sofia?", **overrides: object) -> ModelRequest:
    fields: dict[str, object] = {
        "model": "test-model",
        "messages": [Message.system("You are helpful."), Message.user(text)],
        "tools": [WEATHER_TOOL],
    }
    fields.update(overrides)
    return ModelRequest.model_validate(fields)


def tool_response(name: str = "get_weather", **arguments: object) -> ModelResponse:
    return ModelResponse(tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=arguments)])


def text_response(content: str) -> ModelResponse:
    return ModelResponse(content=content, finish_reason="stop")
