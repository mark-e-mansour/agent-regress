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
import inspect
import json
import threading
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


_MAX_DIFF_LINES = 60
_MISSING = object()


def _first_difference(recorded: Any, current: Any, path: str = "$") -> str:
    """JSON path of the first place where two JSON values differ, such as `$.messages[2]`."""
    if isinstance(recorded, dict) and isinstance(current, dict):
        for key in sorted(recorded.keys() | current.keys()):
            if recorded.get(key, _MISSING) != current.get(key, _MISSING):
                if key not in recorded or key not in current:
                    return f"{path}.{key}"
                return _first_difference(recorded[key], current[key], f"{path}.{key}")
    if isinstance(recorded, list) and isinstance(current, list):
        for index, (old, new) in enumerate(zip(recorded, current, strict=False)):
            if old != new:
                return _first_difference(old, new, f"{path}[{index}]")
        if len(recorded) != len(current):
            return f"{path}[{min(len(recorded), len(current))}]"
    return path


def _diff(recorded: str, current: str) -> str:
    """A unified diff, led by the location of the first difference and capped in length.

    Requests contain the whole conversation, so long runs would otherwise produce diffs
    that bury the change that matters.
    """
    lines = list(
        difflib.unified_diff(
            recorded.splitlines(),
            current.splitlines(),
            fromfile="recorded",
            tofile="current",
            lineterm="",
        )
    )
    if len(lines) > _MAX_DIFF_LINES:
        hidden = len(lines) - _MAX_DIFF_LINES
        lines = [*lines[:_MAX_DIFF_LINES], f"... {hidden} more diff line(s)"]
    where = _first_difference(json.loads(recorded), json.loads(current))
    return f"First difference at {where}\n\n" + "\n".join(lines)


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
        self._used_tool_runs: set[int] = set()
        # Record mode: (start order, run). Saved in start order, so cassettes don't depend on
        # which of several parallel tools happened to finish first.
        self._started_tool_runs: list[tuple[int, ToolRun]] = []
        self._tool_starts = 0
        # Agents may run tools from several threads at once.
        self._lock = threading.RLock()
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
        if check_secrets:
            self._refuse_secrets(
                cassette,
                f"{self.path.name} contains what looks like credentials",
                "Treat them as leaked: revoke them, then re-record with "
                "normalize=[redact_secrets()]. If these are false positives, pass "
                "check_secrets=False.",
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
            interaction = Interaction(
                request=apply_to_model(request, self._normalizers),
                response=apply_to_model(response, self._normalizers),
            )
            with self._lock:
                self._played.append(interaction)
            return response

        with self._lock:
            return self._replay_complete(request)

    def _replay_complete(self, request: ModelRequest) -> ModelResponse:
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
        It may be called from several threads at once: runs between two model calls are
        matched by tool name and arguments, in any order.
        Results are stored as JSON, so the tool returns the JSON form of its result
        (lists instead of tuples, for example) in both modes.
        """
        tool_name = name or fn.__name__
        if inspect.iscoroutinefunction(fn):
            raise TypeError(
                f"{tool_name} is async, and async tools aren't supported yet. Wrap a "
                "synchronous version of it, for example one that calls asyncio.run()."
            )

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
        with self._lock:
            start = self._tool_starts
            self._tool_starts += 1
            run = {
                "name": name,
                "arguments": apply(_to_json(arguments, f"Arguments of {name}"), self._normalizers),
                "after_model_call": len(self._played),
            }

        def finish(tool_run: ToolRun) -> None:
            with self._lock:
                self._started_tool_runs.append((start, tool_run))
                self._started_tool_runs.sort(key=lambda started: started[0])
                self._tool_runs = [started_run for _, started_run in self._started_tool_runs]

        try:
            value = fn(**arguments)
            if inspect.isawaitable(value):
                if inspect.iscoroutine(value):
                    value.close()
                raise TypeError(f"{name} returned an awaitable; async tools aren't supported yet.")
            result = _to_json(value, f"The result of {name}")
        except Exception as error:
            finish(ToolRun(**run, error_type=type(error).__name__, error_message=str(error)))
            raise
        finish(ToolRun(**run, result=apply(result, self._normalizers)))
        return result

    def _replay_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        with self._lock:
            recorded = self._match_tool_run(name, arguments)
            self._tool_runs.append(recorded)
        if recorded.failed:
            raise RecordedToolError(
                recorded.error_type or "Exception", recorded.error_message or ""
            )
        return copy.deepcopy(recorded.result)

    def _match_tool_run(self, name: str, arguments: dict[str, Any]) -> ToolRun:
        """Finds the recorded run for this call. Order matters between model calls only.

        Tool runs between two model calls can happen in any order (agents often run them in
        parallel), so they are matched by name and arguments. The model's own order of tool
        calls is still checked, because it is part of the next recorded request.
        """
        self._raise_earlier_failure()
        number = len(self._tool_runs) + 1
        current = ToolRun(name=name, arguments=arguments, after_model_call=len(self._played))
        actual = canonical_json(apply(_to_json(_tool_key(current), name), self._normalizers))

        unused = [
            (index, run)
            for index, run in enumerate(self._recorded_tool_runs)
            if index not in self._used_tool_runs
        ]
        same_step = [(i, run) for i, run in unused if run.after_model_call == len(self._played)]
        for index, run in same_step:
            if canonical_json(apply(_tool_key(run), self._normalizers)) == actual:
                self._used_tool_runs.add(index)
                return run

        if not unused:
            raise self._fail(
                CassetteExhaustedError(
                    f"The agent ran {name} (tool run #{number}), but {self.path.name} only has "
                    f"{len(self._recorded_tool_runs)} recorded. Its behavior changed; if that is "
                    f"intended, {_RERECORD_HINT}"
                )
            )

        _, closest = (same_step or unused)[0]
        expected = canonical_json(apply(_tool_key(closest), self._normalizers))
        raise self._fail(
            CassetteMismatchError(
                f"Tool run #{number} differs from the recording in {self.path.name}:\n\n"
                f"{_diff(expected, actual)}\n\n"
                f"If this change is intended, {_RERECORD_HINT}"
            )
        )

    # Results

    @property
    def trace(self) -> Trace:
        with self._lock:
            return Trace(tuple(self._played), tuple(self._tool_runs))

    def save(self) -> None:
        if self.mode is not Mode.RECORD:
            raise CassetteError("save() is only available in record mode.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cassette = _CassetteFile(interactions=self._played, tool_runs=self._tool_runs)
        if self._check_secrets:
            self._refuse_secrets(
                cassette,
                f"Not saving {self.path.name}: it would contain what looks like credentials",
                "Add normalize=[redact_secrets()] (or a scrub() for your format). If these are "
                "false positives, pass check_secrets=False.",
            )
        self.path.write_text(cassette.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def _refuse_secrets(self, cassette: _CassetteFile, problem: str, advice: str) -> None:
        found = find_secrets(cassette.model_dump(mode="json"))
        if not found:
            return
        locations = "\n".join(f"  {where}: looks like a {kind}" for where, kind in found[:10])
        more = f"\n  ... and {len(found) - 10} more" if len(found) > 10 else ""
        raise CassetteSecretError(f"{problem}.\n{locations}{more}\n\n{advice}")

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
