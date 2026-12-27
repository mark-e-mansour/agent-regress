# Security

## Reporting a vulnerability

Please report vulnerabilities privately through [GitHub's private vulnerability reporting](https://github.com/mark-e-mansour/agent-regress/security/advisories/new), not in a public issue. Include the version, what you found and how to reproduce it.

You can expect an acknowledgement within 7 days. Fixes are released for the latest minor version.

## What cassettes contain

A cassette is a full record of a test run: every prompt, every model response, and every argument and result of the tools wrapped with `client.tool()`. Treat cassettes like source code that may contain data.

agent-regress helps keep sensitive data out of them:

- **Secret guard (on by default).** Before saving, the cassette is scanned for common credential formats: OpenAI, Anthropic, ElevenLabs, GitHub, AWS, Google and Slack keys, JSON Web Tokens, bearer tokens and private keys. If anything matches, the cassette is not written. Cassettes are scanned again when they are loaded for replay, so a committed cassette with a credential fails CI. The error names the location and the kind of credential, never the value.
- **`redact_secrets()`** replaces those formats before saving. While recording, the agent still sees the real values.
- **`scrub(pattern, replacement)`** covers anything else: internal hostnames, customer IDs, email addresses.

The guard uses patterns, so it can't find everything. Personal data, internal URLs and credentials in unusual formats aren't detected. Review new and re-recorded cassettes before committing them, as you would review any other diff.

## Recording safely

- Record against test accounts and test data, not production systems. Wrapped tools really run while recording.
- Keep API keys in environment variables, never in prompts or tool arguments.
- `check_secrets=False` turns the guard off for one cassette. Use it only for confirmed false positives.

## Replay

Replay doesn't call the model or the wrapped tools, and it needs no credentials. If a replay fails because a cassette contains a credential, treat that credential as leaked: revoke it, then re-record with `redact_secrets()`. Removing it from the latest commit isn't enough once it has been pushed. A cassette is plain JSON and is parsed with Pydantic. It never runs as code.
