"""Record model calls and tool runs to a JSON file once, then replay them deterministically.

Replay is strict on purpose: the n-th request must be identical to the n-th recorded request,
and the n-th tool run must have the same tool, arguments and position in the conversation.
Any change to the prompt, the tools, the model name or the parameters fails with a diff, so
behavior can never change silently. Re-recording is an explicit, reviewable step.

Values that legitimately change between runs, such as dates, are handled with explicit
normalizers (see `agent_regress.normalize`), never with hidden fuzzy matching.
"""

from __future__ import annotations

import copy
import difflib
import functools
import json
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any

from pydantic import BaseModel, Field

from .client import ModelClient
from .normalize import Normalizer, apply, apply_to_model, find_secrets
from .trace import Trace
from .types import Interaction, ModelRequest, ModelResponse, ToolRun

CASSETTE_VERSION = 2
_READABLE_VERSIONS = {1, 2}
_RERECORD_HINT = "re-record with --agent-record and review the cassette diff."


class Mode(str, Enum):
    REPLAY = "replay"
    RECORD = "record"


class CassetteError(Exception):
    """Base class for cassette problems."""


class CassetteNotFoundError(CassetteError):
    pass


class CassetteMismatchError(CassetteError, AssertionError):
    """The agent sent a request, or ran a tool, differently from the recording."""


class CassetteExhaustedError(CassetteError, AssertionError):
    """The agent made more model calls or tool runs than were recorded."""


class UnplayedInteractionsError(CassetteError, AssertionError):
    """The agent made fewer model calls or tool runs than were recorded."""


class CassetteSecretError(CassetteError):
    """The cassette would contain something that looks like a credential, so it wasn't saved."""


class RecordedToolError(Exception):
    """Raised during replay when the tool raised while it was being recorded.

    `str(error)` is the original message, so an agent that reports the error to the model
    sends the same text as during recording. The original exception class isn't re-created:
    agents should catch tool failures broadly (`except Exception`) and read `error_type`
    instead of `type(error).__name__`.
    """

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message


class _CassetteFile(BaseModel):
    version: int = CASSETTE_VERSION
    interactions: list[Interaction] = Field(default_factory=list)
    tool_runs: list[ToolRun] = Field(default_factory=list)


def canonical_json(value: BaseModel | dict[str, Any]) -> str:
    """Stable, human-readable form of a request or tool run, used for comparison and diffs."""
    data = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False)


def _diff(recorded: str, current: str) -> str:
    lines = difflib.unified_diff(
        recorded.splitlines(),
        current.splitlines(),
        fromfile="recorded",
        tofile="current",
        lineterm="",
    )
    return "\n".join(lines)


def request_diff(recorded: ModelRequest, current: ModelRequest) -> str:
    return _diff(canonical_json(recorded), canonical_json(current))


def _to_json(value: Any, what: str) -> Any:
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"{what} must be JSON-serializable to be recorded: {error}") from None


def _tool_key(run: ToolRun) -> dict[str, Any]:
    """The part of a tool run that replay compares: what the agent asked for, and when."""
    return {"name": run.name, "arguments": run.arguments, "after_model_call": run.after_model_call}


class CassetteClient:
    """A `ModelClient` that records to, or replays from, a cassette file.

    Use it as a context manager, or call `close()` when the agent run is done:
    in record mode that saves the cassette, and in replay mode it checks that every
    recorded model call and tool run was used.

    Wrap the agent's tools with `tool()` so that replay doesn't run them either.
    """

    def __init__(
        self,
        path: str | Path,
        mode: Mode | str = Mode.REPLAY,
        inner: ModelClient | None = None,
        normalize: Sequence[Normalizer] = (),
        check_secrets: bool = True,
    ) -> None:
        self.path = Path(path)
        self._check_secrets = check_secrets
        self.mode = Mode(mode)
        self._inner = inner
        self._normalizers = tuple(normalize)
        self._played: list[Interaction] = []
        self._recorded: list[Interaction] = []
        self._tool_runs: list[ToolRun] = []
        self._recorded_tool_runs: list[ToolRun] = []
        self._failure: CassetteError | None = None

        if self.mode is Mode.RECORD:
            if inner is None:
                raise ValueError("Recording needs the real model client: pass inner=...")
            return

        if not self.path.exists():
            raise CassetteNotFoundError(
                f"No cassette at {self.path}. Record it first, for example with "
                "`pytest --agent-record`."
            )
        cassette = _CassetteFile.model_validate_json(self.path.read_text(encoding="utf-8"))
        if cassette.version not in _READABLE_VERSIONS:
            raise CassetteError(
                f"{self.path} uses cassette format v{cassette.version}; this version of "
                f"agent-regress reads v{min(_READABLE_VERSIONS)} to v{CASSETTE_VERSION}. "
                "Re-record it."
            )
        self._recorded = cassette.interactions
        self._recorded_tool_runs = cassette.tool_runs

    def _fail(self, error: CassetteError) -> CassetteError:
        """Remembers the first replay failure, so the agent's error handling can't hide it.

        Agents often catch broad exceptions around model and tool calls (retries, fallbacks).
        Raising the first failure again on every later call and on close keeps the real cause
        in the test report, instead of a confusing follow-up mismatch.
        """
        if self._failure is None:
            self._failure = error
        return self._failure

    def _raise_earlier_failure(self) -> None:
        if self._failure is not None:
            raise self._failure

    # Model calls

    def complete(self, request: ModelRequest) -> ModelResponse:
        if self.mode is Mode.RECORD:
            assert self._inner is not None
            response = self._inner.complete(request)
            self._played.append(
                Interaction(
                    request=apply_to_model(request, self._normalizers),
                    response=apply_to_model(response, self._normalizers),
                )
            )
            return response

        self._raise_earlier_failure()
        index = len(self._played)
        if index >= len(self._recorded):
            raise self._fail(
                CassetteExhaustedError(
                    f"The agent made model call #{index + 1}, but {self.path.name} only has "
                    f"{len(self._recorded)} recorded. Its behavior changed; if that is intended, "
                    f"{_RERECORD_HINT}"
                )
            )

        recorded = self._recorded[index]
        # Normalizing the recording too means a normalizer added later doesn't force a re-record.
        expected = canonical_json(apply_to_model(recorded.request, self._normalizers))
        actual = canonical_json(apply_to_model(request, self._normalizers))
        if expected != actual:
            raise self._fail(
                CassetteMismatchError(
                    f"Model call #{index + 1} differs from the recording in {self.path.name}:\n\n"
                    f"{_diff(expected, actual)}\n\n"
                    f"If this change is intended (new prompt, tool, model or parameters), "
                    f"{_RERECORD_HINT}"
                )
            )

        self._played.append(recorded)
        return recorded.response

    # Tool runs

    def tool(self, fn: Callable[..., Any], name: str | None = None) -> Callable[..., Any]:
        """Wraps a tool so its runs are recorded, and replayed without calling `fn`.

            tools = {"get_weather": client.tool(get_weather)}

        The wrapped tool takes keyword arguments only, as tool calls from a model do.
        Results are stored as JSON, so the tool returns the JSON form of its result
        (lists instead of tuples, for example) in both modes.
        """
        tool_name = name or fn.__name__

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError(
                    f"Recorded tools take keyword arguments only: call {tool_name}(**arguments)."
                )
            if self.mode is Mode.RECORD:
                return self._record_tool(tool_name, fn, kwargs)
            return self._replay_tool(tool_name, kwargs)

        return run

    def _record_tool(self, name: str, fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
        run = {
            "name": name,
            "arguments": apply(_to_json(arguments, f"Arguments of {name}"), self._normalizers),
            "after_model_call": len(self._played),
        }
        try:
            result = _to_json(fn(**arguments), f"The result of {name}")
        except Exception as error:
            self._tool_runs.append(
                ToolRun(**run, error_type=type(error).__name__, error_message=str(error))
            )
            raise
        self._tool_runs.append(ToolRun(**run, result=apply(result, self._normalizers)))
        return result

    def _replay_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self._raise_earlier_failure()
        index = len(self._tool_runs)
        if index >= len(self._recorded_tool_runs):
            raise self._fail(
                CassetteExhaustedError(
                    f"The agent ran {name} (tool run #{index + 1}), but {self.path.name} only has "
                    f"{len(self._recorded_tool_runs)} recorded. Its behavior changed; if that is "
                    f"intended, {_RERECORD_HINT}"
                )
            )

        recorded = self._recorded_tool_runs[index]
        current = ToolRun(name=name, arguments=arguments, after_model_call=len(self._played))
        expected = canonical_json(apply(_tool_key(recorded), self._normalizers))
        actual = canonical_json(apply(_to_json(_tool_key(current), name), self._normalizers))
        if expected != actual:
            raise self._fail(
                CassetteMismatchError(
                    f"Tool run #{index + 1} differs from the recording in {self.path.name}:\n\n"
                    f"{_diff(expected, actual)}\n\n"
                    f"If this change is intended, {_RERECORD_HINT}"
                )
            )

        self._tool_runs.append(recorded)
        if recorded.failed:
            raise RecordedToolError(
                recorded.error_type or "Exception", recorded.error_message or ""
            )
        return copy.deepcopy(recorded.result)

    # Results

    @property
    def trace(self) -> Trace:
        return Trace(tuple(self._played), tuple(self._tool_runs))

    def save(self) -> None:
        if self.mode is not Mode.RECORD:
            raise CassetteError("save() is only available in record mode.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cassette = _CassetteFile(interactions=self._played, tool_runs=self._tool_runs)
        if self._check_secrets:
            self._refuse_secrets(cassette)
        self.path.write_text(cassette.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def _refuse_secrets(self, cassette: _CassetteFile) -> None:
        found = find_secrets(cassette.model_dump(mode="json"))
        if not found:
            return
        locations = "\n".join(f"  {where}: looks like a {kind}" for where, kind in found[:10])
        more = f"\n  ... and {len(found) - 10} more" if len(found) > 10 else ""
        raise CassetteSecretError(
            f"Not saving {self.path.name}: it would contain what looks like credentials.\n"
            f"{locations}{more}\n\n"
            "Add normalize=[redact_secrets()] (or a scrub() for your format). If these are "
            "false positives, pass check_secrets=False."
        )

    def assert_all_played(self) -> None:
        if self.mode is not Mode.REPLAY:
            return
        self._raise_earlier_failure()
        if len(self._played) < len(self._recorded):
            raise UnplayedInteractionsError(
                f"The agent made {len(self._played)} model call(s), but {self.path.name} has "
                f"{len(self._recorded)} recorded. Its behavior changed; if that is intended, "
                f"{_RERECORD_HINT}"
            )
        if len(self._tool_runs) < len(self._recorded_tool_runs):
            raise UnplayedInteractionsError(
                f"The agent ran {len(self._tool_runs)} tool(s), but {self.path.name} has "
                f"{len(self._recorded_tool_runs)} recorded tool runs. Its behavior changed; "
                f"if that is intended, {_RERECORD_HINT}"
            )

    def close(self) -> None:
        if self.mode is Mode.RECORD:
            self.save()
        else:
            self.assert_all_played()

    def __enter__(self) -> CassetteClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        # On failure, don't save a partial recording, and don't mask the original error.
        if exc_type is None:
            self.close()
