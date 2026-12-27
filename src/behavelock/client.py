from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from .trace import Trace
from .types import Interaction, ModelRequest, ModelResponse


@runtime_checkable
class ModelClient(Protocol):
    """The one method an agent needs from a model. Agents under test should depend on this."""

    def complete(self, request: ModelRequest) -> ModelResponse: ...


class ScriptedClient:
    """Returns predefined responses in order, ignoring the request.

    Useful for unit-testing an agent's control flow (tool dispatch, loop limits, error handling)
    without any model at all.
    """

    def __init__(self, responses: Iterable[ModelResponse]) -> None:
        self._responses = list(responses)
        self._interactions: list[Interaction] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        index = len(self._interactions)
        if index >= len(self._responses):
            raise RuntimeError(
                f"ScriptedClient received model call #{index + 1}, "
                f"but only {len(self._responses)} response(s) were scripted."
            )
        response = self._responses[index]
        self._interactions.append(Interaction(request=request, response=response))
        return response

    @property
    def trace(self) -> Trace:
        return Trace(tuple(self._interactions))
