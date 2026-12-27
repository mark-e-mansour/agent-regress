# behavelock

[![CI](https://github.com/mark-e-mansour/behavelock/actions/workflows/ci.yml/badge.svg)](https://github.com/mark-e-mansour/behavelock/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/behavelock)](https://pypi.org/project/behavelock/)
[![Python](https://img.shields.io/pypi/pyversions/behavelock)](https://pypi.org/project/behavelock/)

**A lockfile for your agent's behavior.** Regression tests for LLM agents: record the model calls and tool runs once, replay them in CI, and assert on what the agent **did**: which tools it called, with which arguments, in what order, and how many model calls it needed.

```python
def test_looks_up_the_requested_city(agent_cassette):
    client = agent_cassette(real=OpenAIChatClient, normalize=[scrub(ISO_DATE, "<date>")])
    tools = {"get_weather": client.tool(get_weather)}

    run_agent(client, "What's the weather in Sofia right now?", tools)

    check(
        client.trace,
        called_tool("get_weather", args={"city": "Sofia"}, times=1),
        tool_calls_valid(),
        no_tool_errors(),
        max_model_calls(3),
        output_contains("Sofia"),
    )
```

```console
$ pytest                  # replays cassettes: no model, no tool side effects, no network
$ pytest --agent-record   # calls the real model and real tools, and rewrites the cassettes
```

## Why

Agent bugs are usually behavior bugs, not crashes. Someone edits the system prompt, renames a tool or switches the model, and the agent quietly starts calling the wrong tool, calling the right one twice, or skipping it and guessing. Unit tests around the tool functions don't catch that. Running the real model in CI is slow, costs money and gives different results from run to run.

behavelock sits between your agent and the model:

1. **Record.** Run the test once against the real model and real tools. Every model request and response, and every tool run, is saved to a JSON cassette next to the test.
2. **Replay.** In normal runs the cassette answers instead of the model and the tools, so the test is fast, free, hermetic and deterministic.
3. **Detect drift.** If the agent sends a request that differs from the recorded one, the test fails with a diff. A prompt change, a new tool or a different parameter shows up in code review instead of in production.
4. **Assert on behavior.** `check()` runs readable expectations against the trace of what happened.

## Install

```console
pip install "behavelock[pytest,openai]"
```

Requires Python 3.10 or newer. Both extras are optional: `pytest` adds the `agent_cassette` fixture and `--agent-record` (the plugin registers itself), and `openai` adds the OpenAI adapter. The core works with any test runner, or none.

## How it works

### Framework-agnostic by design

Your agent talks to a small protocol instead of a vendor SDK:

```python
class ModelClient(Protocol):
    def complete(self, request: ModelRequest) -> ModelResponse: ...
```

`ModelRequest` (model, messages, tools, params) and `ModelResponse` (content, tool calls, finish reason) are frozen Pydantic models. An adapter maps them to a provider. The package ships `OpenAIChatClient`, which also works with any OpenAI-compatible server such as Ollama, vLLM or LM Studio. Supporting another SDK means writing one class with one method.

`CassetteClient` implements the same protocol and wraps the real client, so the agent code is the same in production, while recording and during replay.

### Tools are recorded too

Faking only the model isn't enough. In a real agent, tools call APIs and databases. If they ran during replay, tests would need network and credentials, and a changed tool result (new weather, a new row) would look like a regression. So tools are wrapped as well:

```python
tools = {"get_weather": client.tool(get_weather)}
```

While recording, the wrapped tool runs and its arguments, result or exception are saved. During replay it returns the saved result without running. It fails if the agent calls a different tool, passes different arguments, or calls it at a different point in the conversation. Tools may run in parallel: runs between two model calls are matched by name and arguments, in any order. A tool that raised while recording raises `RecordedToolError` with the same message during replay, so error handling can be tested too.

This means the agent has to receive its tools from the caller, the same way it receives its model client.

### Strict, sequential matching

During replay, model call *N* must match recorded call *N* exactly, compared as canonical JSON. On a mismatch the test fails with a diff. This is the real output after adding one word to the example agent's system prompt (the date is normalized, see below):

```text
CassetteMismatchError: Model call #1 differs from the recording in test_looks_up_the_requested_city.json:

First difference at $.messages[0].content

--- recorded
+++ current
@@ -1,7 +1,7 @@
 {
   "messages": [
     {
-      "content": "You are a weather assistant. Today is <date>. Use the get_weather tool for every city the user asks about, then answer in one short sentence per city. If a tool returns an error, tell the user you couldn't find that city.",
+      "content": "You are a helpful weather assistant. Today is <date>. Use the get_weather tool for every city the user asks about, then answer in one short sentence per city. If a tool returns an error, tell the user you couldn't find that city.",
       "role": "system",
       "tool_call_id": null,
       "tool_calls": []

If this change is intended (new prompt, tool, model or parameters), re-record with --agent-record and review the cassette diff.
```

The error starts with the JSON path of the first difference, and long diffs are cut off, because every request repeats the whole conversation. The test also fails if the agent makes more model calls or tool runs than were recorded, or stops before using all of them. Extra or missing calls are exactly the regressions this library is meant to catch.

If the agent catches the error itself (a retry loop or a broad `except Exception` around tools), the client raises the same error again on the next call and when the test ends, so the real cause stays in the test report.

Strict matching is a deliberate choice. Fuzzy matching ("ignore the system prompt", "match only the last user message") lets tests pass in more situations, and that is the problem: the point is to notice when the model's input changes. With a diff in front of you, re-recording becomes a decision instead of a surprise.

### Normalizers: explicit rules for values that change on every run

Some values change on every run without meaning anything: today's date in the prompt, timestamps in tool results, request IDs. Normalizers rewrite them before cassettes are compared or saved:

```python
from behavelock import ISO_DATE, UUID, scrub

agent_cassette(
    real=OpenAIChatClient,
    normalize=[
        scrub(ISO_DATE, "<date>"),
        scrub(UUID, "<id>"),
        redact_secrets(),  # API keys, tokens and private keys never reach the cassette
    ],
)
```

A normalizer is any `str -> str` function. It applies to every string in model requests and responses and in tool arguments and results. While recording, the agent still sees the real values and only the cassette stores normalized ones. Normalizers also run on the recording during replay, so adding one later doesn't force a re-record.

During replay the agent gets the normalized values. If it parses them, use a valid placeholder such as `scrub(ISO_DATE, "2000-01-01")` instead of `"<date>"`, because `date.fromisoformat("<date>")` would fail during replay only.

Unlike fuzzy matching, normalizers are written in the test, so reviewers can see exactly what is ignored.

### Secrets never get saved by accident

Before a cassette is written, it is scanned for common credential formats (OpenAI, Anthropic, ElevenLabs, GitHub, AWS, Google and Slack keys, JWTs, bearer tokens, private keys). If anything matches, the recording fails and nothing is saved. Cassettes are scanned again when they are loaded for replay, so a credential that reached a committed cassette some other way (a hand edit, `check_secrets=False`) fails CI too. The error shows where, never the value:

```text
CassetteSecretError: Not saving test_agent.json: it would contain what looks like credentials.
  $.interactions[0].request.messages[1].content: looks like a GitHub token

Add normalize=[redact_secrets()] (or a scrub() for your format). If these are false positives, pass check_secrets=False.
```

See [SECURITY.md](https://github.com/mark-e-mansour/behavelock/blob/main/SECURITY.md) for what cassettes contain and how to record safely.

### Expectations

| Expectation | Fails when |
| --- | --- |
| `called_tool(name, args=None, times=None)` | the tool wasn't called, wasn't called with arguments matching `args`, or wasn't called exactly `times` times. `args` is a subset match, and a value can be a predicate such as `lambda d: 1 <= d <= 7` |
| `not_called(name)` | the tool was called |
| `tool_order([...])` | the tools weren't called in this order (other calls in between are allowed) |
| `max_model_calls(n)` | the agent needed more than `n` model calls |
| `tool_calls_valid()` | the model called a tool it wasn't offered, sent invalid JSON, or sent arguments that don't match the tool's JSON schema |
| `no_tool_errors()` | a recorded tool raised |
| `output_contains(text)` | the final answer doesn't contain `text` (case-insensitive by default) |
| `output_matches(PydanticModel)` | the final answer doesn't parse as that model (a fenced json block is accepted) |
| `satisfies(predicate, description)` | your own check over the `Trace` returns false |

`check()` evaluates all of them, reports every failure at once and shows what the agent did:

```text
AgentExpectationError: 1 of 5 expectation(s) failed:
  ✗ called_tool('get_weather', city='Sofia', times=1)
      expected 1 matching call(s), got 2

What the agent did:
  1. model → get_weather(city='Sofia')
     ↳ get_weather(city='Sofia') returned {'city': 'Sofia', 'country': 'Bulgaria', 'temperature': 3.3, 'unit': 'celsius',…
  2. model → get_weather(city='Sofia')
     ↳ get_weather(city='Sofia') returned {'city': 'Sofia', 'country': 'Bulgaria', 'temperature': 3.3, 'unit': 'celsius',…
  3. model → answer: "It's 3.3°C and partly cloudy in Sofia."
```

## Usage

### With pytest

The `agent_cassette` fixture keeps cassettes at `<test dir>/cassettes/<test module>/<test name>.json`:

```python
def test_agent(agent_cassette):
    client = agent_cassette(real=OpenAIChatClient)  # a factory, only called with --agent-record
    run_my_agent(client)
    check(client.trace, ...)
```

Commit the cassettes. They are indented JSON, so changes are easy to review. A failing test never overwrites its cassette.

`OpenAIChatClient()` reads the usual `OPENAI_API_KEY` and `OPENAI_BASE_URL` environment variables, so recording against a local model with [Ollama](https://ollama.com) needs no code change:

```console
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \
    pytest --agent-record
```

### Without pytest

```python
from behavelock import CassetteClient, Mode

with CassetteClient("cassettes/smoke.json", mode=Mode.REPLAY) as client:
    run_my_agent(client)
```

In record mode, pass the real client as `inner=` and the cassette is saved when the block exits. In replay mode, exiting the block checks that every recorded model call and tool run was used. If the block raises, nothing is saved. `client.tool(...)` and `normalize=` work the same way as with the fixture.

### Hand-written responses

`ScriptedClient` returns responses you write yourself. Use it to test how the agent handles cases that are hard to get from a real model, such as a tool call with the wrong argument type:

```python
client = ScriptedClient(
    [
        ModelResponse(tool_calls=[ToolCall(id="1", name="get_weather", arguments={"city": 42})]),
        ModelResponse(content="Done."),
    ]
)
```

## Example

[examples/weather_agent](https://github.com/mark-e-mansour/behavelock/tree/main/examples/weather_agent) is a small tool-calling agent that gets live weather from the free [Open-Meteo](https://open-meteo.com) API. Its three regression tests cover a single lookup, a comparison of two cities and an unknown city, and they run as part of the test suite without network access. Its system prompt includes today's date, which the tests normalize.

To re-record the example, run the **Record example cassettes** workflow from the Actions tab. It starts Ollama on the GitHub runner, records against the model set in [agent.py](https://github.com/mark-e-mansour/behavelock/blob/main/examples/weather_agent/agent.py), replays the result, and uploads the new cassettes as an artifact to review and commit:

```console
gh run download --name example-cassettes --dir /tmp/cassettes
tar -xzf /tmp/cassettes/cassettes.tar.gz   # from the repository root
```

Nothing needs to be installed locally. With Ollama on your own machine, the same thing is:

```console
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \
    pytest examples --agent-record
```

The reasoning behind each design choice, and the alternatives considered, is in [docs/ARCHITECTURE.md](https://github.com/mark-e-mansour/behavelock/blob/main/docs/ARCHITECTURE.md).

## Trade-offs and limitations

- **Synchronous only.** `ModelClient.complete` and wrapped tools are sync. Wrapping an async tool raises a clear error. Async and streaming come next.
- **Partial JSON Schema support.** `tool_calls_valid()` understands `type`, `enum`, `required`, `properties`, `additionalProperties: false` and `items`. That covers typical tool schemas, not all of JSON Schema.
- **The secret guard uses patterns.** It catches common credential formats, not personal data, internal URLs or unusual token formats. Add `scrub()` rules for those, and review new cassettes before committing them.
- **Any request change means re-recording.** A prompt edit invalidates every cassette that used that prompt. That is the cost of strict matching.
- **Tools must be injected.** Only tools wrapped with `client.tool()` are recorded. A tool the agent imports and calls directly still runs during replay.
- **Replay catches changes on your side, not the model's.** A cassette is one recorded sample. If the provider changes the model behind a name, replay won't notice until you re-record.
- **Not an evaluation framework.** It checks that behavior stays the same and follows explicit rules. It doesn't score answer quality.

## Roadmap

- Live mode: run the same tests against the real model N times and report a pass rate, for a scheduled CI job that catches model drift
- Async clients and streaming responses
- Adapters for the Anthropic and Gemini SDKs
- An optional LLM-as-judge expectation for free-text answers

## Development

```console
uv sync --all-extras
uv run pytest
uv run coverage run -m pytest && uv run coverage report   # CI requires 95%
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

See [CONTRIBUTING.md](https://github.com/mark-e-mansour/behavelock/blob/main/CONTRIBUTING.md) for what a pull request needs, and [CHANGELOG.md](https://github.com/mark-e-mansour/behavelock/blob/main/CHANGELOG.md) for changes and the versioning policy. CI runs these checks, the tests on Python 3.10 through 3.15, branch coverage with a 95% minimum, and a build that checks the wheel works without pytest and registers the plugin with it. A separate, manually triggered workflow re-records the example cassettes with Ollama.

## License

[MIT](https://github.com/mark-e-mansour/behavelock/blob/main/LICENSE)
