# Contributing

Thanks for helping. Bug reports, fixes, new adapters and new expectations are all welcome.

## Setup

You need [uv](https://docs.astral.sh/uv/).

```console
git clone https://github.com/mark-e-mansour/agent-regress
cd agent-regress
uv sync --all-extras
```

## Checks

CI runs these on every pull request. Run them before you push:

```console
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run coverage run -m pytest && uv run coverage report   # at least 95%, branch coverage
```

The tests run offline. None of them needs an API key or network access.

## What a good pull request has

- **Tests for the change**, including the failure path. For bugs, a test that fails without the fix.
- **Error messages that say what to do next.** Most of this library's value is in its failure messages.
- **An updated decision record** in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) when the change affects a design decision, or a new one for a new decision. Each record lists the alternatives considered and what the choice costs.
- **A line in [CHANGELOG.md](CHANGELOG.md)** under *Unreleased*, for any change users can notice.
- **No credentials in tests.** Build fake keys at runtime, as [tests/test_secrets.py](tests/test_secrets.py) does, so secret scanners don't flag the repository.

For larger changes, such as a new cassette format or a new public API, open an issue first so we can agree on the approach.

## Common changes

- **A new provider adapter:** add `src/agent_regress/adapters/<provider>.py` with a class that implements `complete()`, put the SDK in an optional extra in `pyproject.toml`, and test it against the real SDK with a mocked transport, as [tests/test_openai_adapter.py](tests/test_openai_adapter.py) does. The core must not import provider SDKs.
- **A new expectation:** add a function in [expect.py](src/agent_regress/expect.py) that returns an `Expectation`, export it from `__init__.py`, and add it to the README table.
- **Re-recording the example cassettes:** run the *Record example cassettes* workflow and commit the downloaded cassettes in a separate commit. See the README.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`, in the imperative and without a trailing period, for example `fix: replay parallel tool runs in any order`.

## Security issues

Don't open a public issue. See [SECURITY.md](SECURITY.md).
