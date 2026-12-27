# Architecture and design decisions

This document explains how behavelock is put together and why. Each decision lists the alternatives that were considered and what the choice costs, so a later change can revisit it with the original reasoning in view.

## Overview

behavelock is a test double for the model and the tools, not for the agent. The agent under test runs unchanged. Only the client it uses to call the model, and the tool functions it is given, are replaced.

```mermaid
flowchart LR
    test["pytest test"] -->|"agent_cassette(real=...)"| fixture["agent_cassette fixture"]
    fixture --> cassette["CassetteClient"]
    test --> agent["your agent"]
    agent -->|"complete(ModelRequest)"| cassette
    agent -->|"tool(**arguments)"| wrapped["client.tool(fn)"]
    wrapped --> cassette
    cassette -->|"record mode"| real["real client<br/>(OpenAIChatClient, ...)"]
    cassette -->|"record mode"| tools["real tools<br/>(APIs, databases)"]
    real --> provider["model provider"]
    cassette <-->|"read / write"| file[("cassette JSON")]
    cassette -->|".trace"| check["check(trace, expectations...)"]
```

In **replay** mode (the default), `CassetteClient` answers each model request and each wrapped tool run from the cassette file, and fails if either differs from the recording. In **record** mode (`--agent-record`), it forwards them to the real client and the real tools and saves what happened. Normalizers rewrite volatile values before anything is compared or saved. In both modes it builds a `Trace` that the expectations run against.

## Module map

| Module | Responsibility | Depends on |
| --- | --- | --- |
| `types.py` | Provider-neutral data model: `ModelRequest`, `ModelResponse`, `Message`, `ToolCall`, `ToolSpec`, `Interaction`, `ToolRun` | pydantic |
| `normalize.py` | Normalizers (`scrub`, `redact_secrets`, `ISO_DATE`, `UUID`), applying them to any JSON value, and credential detection | pydantic |
| `client.py` | The `ModelClient` protocol and `ScriptedClient` for hand-written responses | `types` |
| `trace.py` | `Trace`: read-only view of a run (model calls, tool calls, tool runs, final output, readable summary) | `types` |
| `cassette.py` | `CassetteClient`: record and strict replay of model calls and tool runs, file format, errors with diffs | `types`, `trace`, `client`, `normalize` |
| `expect.py` | Expectations and `check()` | `trace`, `_schema` |
| `_schema.py` | Small JSON Schema validator for tool arguments (private) | none |
| `pytest_plugin.py` | `agent_cassette` fixture and `--agent-record` option | `cassette`, pytest |
| `adapters/openai.py` | Maps the neutral model to and from OpenAI chat completions | `types`, openai (optional extra) |

Dependencies only point downward. The core (`types`, `normalize`, `client`, `trace`, `cassette`, `expect`) imports no provider SDK and no pytest internals, so it can be used from any test runner or script.

## Decisions

### 1. Intercept at the model client, not over HTTP

**Decision.** Agents call a `ModelClient` protocol with one method, `complete(request) -> response`. Recording and replay happen behind that interface.

**Alternatives.** HTTP-level recording (vcrpy, respx) needs no change to the agent, but cassettes then hold provider wire formats, auth headers and streaming chunks. Tests break when an SDK changes its HTTP layer, and the cassettes are tied to one provider. Patching SDK methods with monkeypatch is fragile across SDK versions.

**Consequences.** The agent has to receive its client by injection. That is one constructor argument, and it is good design anyway. In return the cassettes are small and readable, the same tests work for any provider, and the library never handles API keys or HTTP headers.

### 2. A provider-neutral data model

**Decision.** Requests and responses are described by our own frozen Pydantic models. Adapters translate them to and from provider formats.

**Alternatives.** Storing OpenAI's types directly would be less code, but it would make OpenAI's format the cassette format and the expectation API.

**Consequences.** Every provider needs an adapter, and features we don't model (images, audio, provider-specific parameters outside `params`) aren't covered yet. Frozen models mean a recorded request can't be changed by accident after it is compared or saved, and `extra="forbid"` turns typos in hand-written cassettes into errors.

### 3. Strict, sequential replay

**Decision.** Call *N* must equal recorded call *N*, compared as canonical JSON (sorted keys). Extra calls, missing calls and any difference in model, messages, tools or parameters fail the test with a unified diff.

**Alternatives.** Fuzzy matching (ignore the system prompt, match on the last user message, match by hash in any order) passes in more cases. It also hides the changes this library exists to catch. Order-independent lookup would hide an agent that calls tools in a different order.

Tool runs are matched almost the same way. Each run must have the same tool name, the same arguments and the same position in the conversation (the number of model calls before it). Within one position, that is between two model calls, runs are matched by name and arguments in any order. Agents often run the model's tool calls in parallel, and which thread finishes first is not behavior. The model's order of tool calls is still checked exactly, because it is part of the next recorded request. Recording saves runs in the order they started, so cassettes don't change with thread timing. An earlier version matched runs one by one in order, and every parallel agent failed replay. Recording logged runs as they finished, while replay matched them as they started.

**Consequences.** Any intended change to a prompt means re-recording the affected cassettes. That cost is accepted: the diff shows what changed, and re-recording becomes a reviewed change to committed files instead of something that happens silently. Values that change on every run without meaning anything are handled by explicit normalizers (decision 14), not by loosening the matching.

### 4. Cassettes are JSON files next to the tests

**Decision.** One cassette per test at `<test dir>/cassettes/<test module>/<test name>.json`, indented JSON with a `version` field. Version 2 added `tool_runs`. Version 1 files are still read, as cassettes with no tool runs, so upgrading the library doesn't force a re-record.

**Alternatives.** YAML is easier to read but adds a dependency and has parsing surprises. One shared database file per suite causes merge conflicts and makes review harder.

**Consequences.** Cassettes show up in pull requests as normal diffs, so a re-recording can be reviewed line by line. The `version` field lets a future format change give a clear "re-record this" error instead of a confusing parse failure.

### 5. Assert on behavior, not on exact text

**Decision.** Expectations check what the agent did: which tools, which arguments (subset match or predicates), the order, the number of model calls, schema validity. Text checks are limited to `output_contains` and structured parsing with `output_matches`.

**Alternatives.** Snapshot testing the final answer is simple but breaks on harmless rewording after every re-record. LLM-as-judge scoring is useful for answer quality, but it is slow, costs money and isn't deterministic.

**Consequences.** Tests survive re-recording when behavior stays correct, which keeps re-recording cheap. Answer quality is out of scope for now. An optional judge expectation is on the roadmap as an opt-in.

### 6. Report every failed expectation at once

**Decision.** `check()` runs all expectations and raises a single `AgentExpectationError` listing each failure plus a numbered summary of what the agent did.

**Alternatives.** One plain `assert` per expectation stops at the first failure and doesn't show the run.

**Consequences.** One test run shows the whole picture. Custom checks go through `satisfies(predicate, description)` so they report the same way.

### 7. Never save a partial or failing recording

**Decision.** The pytest fixture only closes cassettes (save in record mode, "all calls used" check in replay mode) when the test body passed. The context manager does the same when the block raises.

**Alternatives.** Always saving would leave a broken recording behind after a crash or a failed assertion, and the next replay would pass against bad data.

**Consequences.** A failed recording leaves the old cassette untouched. To get the test result in fixture teardown, the plugin uses a `pytest_runtest_makereport` wrapper hook and stores the report in `item.stash`, which is the supported pytest API for this.

### 8. The real client is a factory

**Decision.** `agent_cassette(real=OpenAIChatClient)` takes a zero-argument factory, and the plugin only calls it in record mode.

**Alternatives.** Passing an instance would construct the OpenAI client, and read `OPENAI_API_KEY`, on every run.

**Consequences.** Replay in CI needs no key and no SDK configuration. Forgetting `real=` while recording raises a clear error.

### 9. A small built-in JSON Schema validator

**Decision.** `tool_calls_valid()` uses a private validator that supports `type`, `enum`, `required`, `properties`, `additionalProperties: false` and `items`.

**Alternatives.** The `jsonschema` package is complete, but it adds a dependency for a feature most tool schemas need only a small part of.

**Consequences.** Schemas using `oneOf`, `$ref`, `pattern` or numeric bounds are only checked for the supported keywords. The validator is private (`_schema.py`), so it can be replaced with `jsonschema` later without breaking the public API.

### 10. Keep invalid tool-call JSON instead of throwing it away

**Decision.** If the model sends arguments that aren't a valid JSON object, the adapter keeps the original string in `ToolCall.raw_arguments` and sends it back unchanged on the next turn.

**Alternatives.** Raising in the adapter would crash the agent on a model mistake, and silently using `{}` would hide it.

**Consequences.** The agent can handle bad tool calls the way it would in production, the trace shows `<invalid JSON: ...>`, and `tool_calls_valid()` reports the failure.

### 11. Synchronous first

**Decision.** `ModelClient.complete` is synchronous in 0.1.

**Alternatives.** Supporting async and streaming from the start would double the API surface before the core design was proven.

**Consequences.** Async agents can't use the library yet. An async protocol and streaming (recording the assembled response, not the chunks) are the next planned features.

### 12. Tooling: uv, hatchling, strict typing

**Decision.** uv for environments and the lock file, hatchling for builds, ruff for lint and format, mypy in strict mode, a `py.typed` marker, and CI on every supported Python version (3.10 to 3.15). CI also enforces at least 95% branch coverage, measured with `coverage run -m pytest` (pytest-cov starts too late, after the plugin has imported the package). It checks that the built wheel works without pytest and registers the plugin with the `pytest` extra. Dependabot keeps actions and dependencies current, and every action is pinned to a commit SHA. Releases go to PyPI from a tag through trusted publishing, behind an approval step, with attestations, so no long-lived PyPI token exists that could leak. pytest is an optional extra, not a dependency, because the core works with any test runner (decision 1).

**Consequences.** Users get type hints in their editors, CI installs the exact locked versions, and packaging mistakes (such as a missing entry point, or a core module that imports pytest) fail CI instead of showing up after a release. Users who want the fixture have to install `behavelock[pytest]`.

### 13. Record tool runs, not just model calls

**Decision.** `CassetteClient.tool(fn)` wraps a tool function. While recording it runs the tool and stores the arguments, the JSON result or the exception type and message, and how many model calls came before it. During replay it returns the stored result without running the tool.

**Alternatives.** Faking only the model leaves real tools running in replay. Tests then need network and credentials, have side effects, and fail whenever live data changes, because the tool result becomes part of the next model request. Asking users to mock every tool by hand works, but the mocks drift from what the tool really returned.

**Consequences.** Replay is hermetic: the example suite passes with sockets disabled. The agent has to receive its tools from the caller, as it already receives its model client. Tools take keyword arguments only (model tool calls are JSON objects) and must return JSON-compatible values. The JSON form is returned in both modes, so record and replay behave the same.

A tool that raised during recording raises `RecordedToolError` during replay. Its message is the original message, because agents usually send the error text back to the model, and a different text would change the next request. The original exception class isn't re-created. Rebuilding arbitrary exception types from a name is unreliable, and agents that report tool errors to the model catch broadly anyway. The class name is available as `error_type`.

### 14. Normalizers are explicit and run on both sides

**Decision.** `normalize=[...]` takes `str -> str` functions, usually `scrub(pattern, replacement)`. They apply to every string value in requests, responses, tool arguments and tool results, before comparing and before saving. During replay they also run on the recorded data.

**Alternatives.** Matcher options such as "ignore the system prompt" hide too much (decision 3). Normalizing only the current request would mean that adding a normalizer later requires re-recording every cassette.

**Consequences.** What is ignored is visible in the test file and in review. The same mechanism handles redaction: secrets and personal data can be replaced before they reach the cassette, while the agent still gets the real values during recording.

Replay depends on normalizing being idempotent: the agent sees normalized responses during replay and sends them back, and normalizing them again must change nothing. `scrub` checks this by applying itself to its replacement, which must come out unchanged. That allows a valid placeholder such as `"2000-01-01"` for dates, which matters when the agent parses the value: during replay it gets the placeholder, and `"<date>"` would make `date.fromisoformat` fail during replay only. Custom normalizers have to keep this property themselves.

### 15. A replay failure is raised again until the test ends

**Decision.** The first mismatch or exhaustion error is stored on the client. Every later model call, tool run and the final close raise that same error again.

**Alternatives.** Making cassette errors `BaseException` subclasses (as pytest does for `pytest.fail`) would get past `except Exception`, but it would also get past code that legitimately catches everything, and it surprises users.

**Consequences.** Production agents catch broad exceptions around tools and model calls for retries and fallbacks. Without this, a tool mismatch would be swallowed and the test would fail one call later with a confusing diff, or not fail at all. Now the report always shows the first, real cause.

### 16. Fail closed on credentials

**Decision.** Saving a cassette scans it for common credential formats first (`SECRET_PATTERNS`), and loading one for replay scans it again. When saving, a match means nothing is written. When loading, a match fails the test, which catches credentials that reached a committed cassette by a hand edit, an older version or `check_secrets=False`. In both cases the error lists the JSON path and the kind of credential but never the matched text. `redact_secrets()` is the matching fix, and `check_secrets=False` turns the guard off for one cassette.

**Alternatives.** Redacting automatically would change test data without anyone noticing, and could replace values the agent's behavior depends on. A warning is easy to miss in CI output, and by then the file is written and may already be committed. Relying on documentation alone means the first leak is found after the push.

**Consequences.** Accidentally recording an API key is a failed test, not a leaked credential, and a credential that is already committed fails CI with the advice to revoke it. The patterns can't catch everything (personal data, internal URLs, unusual token formats), so SECURITY.md still asks for review of new cassettes. False positives cost one explicit opt-out. The test suite builds its fake credentials at runtime, so the repository itself doesn't trip secret scanners.

## Extending

- **New provider.** Add `adapters/<provider>.py` with a class that implements `complete()`, and put the SDK in an optional extra in `pyproject.toml`. The core must not import it.
- **New expectation.** Add a function in `expect.py` that returns an `Expectation(description, evaluate)`, where `evaluate(trace)` returns a list of failure messages (empty when it passes). Export it from `__init__.py`.
- **New normalizer.** Any `str -> str` function works. Keep it idempotent (decision 14), and add a pattern constant to `normalize.py` if it is generally useful.
- **Cassette format change.** Bump `CASSETTE_VERSION`. If old files can be read as the new format with defaults, add the old version to `_READABLE_VERSIONS`. Otherwise they fail with a clear "re-record" error.
