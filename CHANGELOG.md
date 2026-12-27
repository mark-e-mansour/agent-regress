# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Versioning

behavelock follows [Semantic Versioning](https://semver.org/). Before 1.0, a minor release (0.x) may include breaking changes, and they are always listed under **Changed** or **Removed**.

The public contract covers:

- everything exported from `behavelock` and `behavelock.adapters`
- the `agent_cassette` fixture and the `--agent-record` option
- **the cassette format.** A release that changes it bumps the format version in the file. Older formats keep replaying whenever they can be read with sensible defaults, as v1 does. If an old format can't be read, the error says so and asks for a re-record, and the release notes say so too.

Modules starting with an underscore, such as `behavelock._schema`, are internal and may change at any time.

## [Unreleased]

## [0.1.0] - 2026-12-27

First release.

### Added

- Record and replay model calls with `CassetteClient`, matching requests strictly and showing a diff that starts with the location of the first difference.
- Record and replay tool runs with `client.tool(fn)`, including tool errors. Tool runs between two model calls may happen in parallel and in any order.
- Normalizers for values that change on every run (`scrub`, `ISO_DATE`, `UUID`).
- A secret guard that refuses to save, or replay, a cassette containing what looks like a credential, plus `redact_secrets()`.
- Behavior expectations and `check()`: `called_tool`, `not_called`, `tool_order`, `max_model_calls`, `tool_calls_valid`, `no_tool_errors`, `output_contains`, `output_matches`, `satisfies`.
- The pytest plugin (`agent_cassette` fixture, `--agent-record`) as the optional `pytest` extra.
- `OpenAIChatClient` for OpenAI and OpenAI-compatible servers such as Ollama, as the optional `openai` extra.
- `ScriptedClient` for hand-written model responses.
- Cassette format v2, which adds tool runs. v1 cassettes still replay.

[Unreleased]: https://github.com/mark-e-mansour/behavelock/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/mark-e-mansour/behavelock/releases/tag/v0.1.0
