from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .types import Interaction, ToolCall, ToolRun

_PREVIEW_LENGTH = 80


def _preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _PREVIEW_LENGTH else flat[: _PREVIEW_LENGTH - 1] + "…"


@dataclass(frozen=True)
class Trace:
    """Everything the agent did during one run: its model calls and its recorded tool runs."""

    interactions: Sequence[Interaction]
    tool_runs: Sequence[ToolRun] = ()

    @property
    def model_calls(self) -> int:
        return len(self.interactions)

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Tool calls requested by the model, in order."""
        return [call for i in self.interactions for call in i.response.tool_calls]

    @property
    def tool_names(self) -> list[str]:
        return [call.name for call in self.tool_calls]

    @property
    def tool_errors(self) -> list[ToolRun]:
        """Recorded tool runs that raised."""
        return [run for run in self.tool_runs if run.failed]

    @property
    def final_output(self) -> str | None:
        """Text content of the last model response, usually the agent's answer."""
        return self.interactions[-1].response.content if self.interactions else None

    def summary(self) -> str:
        """A short, numbered description of the run, used in failure messages."""
        if not self.interactions:
            return "  (no model calls)"

        lines = [f"  ↳ {_format_run(run)}" for run in self.tool_runs if run.after_model_call == 0]
        for number, interaction in enumerate(self.interactions, start=1):
            response = interaction.response
            steps = [f"{c.name}({_format_args(c)})" for c in response.tool_calls]
            if response.content:
                steps.append(f"answer: {_preview(response.content)!r}")
            lines.append(f"  {number}. model → {', '.join(steps) or '(empty response)'}")
            lines.extend(
                f"     ↳ {_format_run(run)}"
                for run in self.tool_runs
                if run.after_model_call == number
            )
        return "\n".join(lines)


def _format_args(call: ToolCall) -> str:
    if call.raw_arguments is not None:
        return f"<invalid JSON: {_preview(call.raw_arguments)!r}>"
    return ", ".join(f"{key}={value!r}" for key, value in call.arguments.items())


def _format_run(run: ToolRun) -> str:
    args = ", ".join(f"{key}={value!r}" for key, value in run.arguments.items())
    if run.failed:
        outcome = f"raised {run.error_type}: {_preview(run.error_message or '')}"
    else:
        outcome = f"returned {_preview(repr(run.result))}"
    return f"{run.name}({args}) {outcome}"
