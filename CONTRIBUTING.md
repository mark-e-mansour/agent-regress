# Contributing

Thanks for helping. Bug reports, fixes, new adapters and new expectations are all welcome.

## Setup

You need [uv](https://docs.astral.sh/uv/).

```console
git clone https://github.com/mark-e-mansour/behavelock
cd behavelock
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

- **A new provider adapter:** add `src/behavelock/adapters/<provider>.py` with a class that implements `complete()`, put the SDK in an optional extra in `pyproject.toml`, and test it against the real SDK with a mocked transport, as [tests/test_openai_adapter.py](tests/test_openai_adapter.py) does. The core must not import provider SDKs.
- **A new expectation:** add a function in [expect.py](src/behavelock/expect.py) that returns an `Expectation`, export it from `__init__.py`, and add it to the README table.
- **Re-recording the example cassettes:** run the *Record example cassettes* workflow and commit the downloaded cassettes in a separate commit. See the README.

## Releasing (maintainers)

Releases are published to PyPI by the [Release workflow](.github/workflows/release.yml) with trusted publishing, so no API token is stored anywhere.

1. In a pull request, set `__version__` in `src/behavelock/__init__.py`, and move the *Unreleased* entries in CHANGELOG.md under a new `## [x.y.z] - YYYY-MM-DD` heading, with a compare link at the bottom.
2. Optional dry run: run the Release workflow by hand on your branch. It builds and checks the package without publishing.
3. After merging, tag the merge commit on `main` and push the tag: `git tag -s vX.Y.Z -m "vX.Y.Z" && git push origin vX.Y.Z`.
4. Approve the `pypi` deployment. The workflow publishes the package with attestations and creates the GitHub release from the changelog.

The workflow refuses to publish if the tag doesn't match `__version__`, the tagged commit isn't on `main`, or CHANGELOG.md has no entry for the version.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`, in the imperative and without a trailing period, for example `fix: replay parallel tool runs in any order`.

## Security issues

Don't open a public issue. See [SECURITY.md](SECURITY.md).
