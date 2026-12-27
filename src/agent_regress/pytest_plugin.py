"""pytest integration: the `agent_cassette` fixture and the `--agent-record` option.

Cassettes live next to the test file: `cassettes/<test module>/<test name>.json`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Sequence
from pathlib import Path

import pytest

from .cassette import CassetteClient, Mode
from .client import ModelClient
from .normalize import Normalizer

_RECORD_OPTION = "--agent-record"
_REPORT_KEY = pytest.StashKey[pytest.TestReport]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("agent-regress")
    group.addoption(
        _RECORD_OPTION,
        action="store_true",
        default=False,
        help="Call the real model and overwrite cassettes instead of replaying them.",
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.when == "call":
        item.stash[_REPORT_KEY] = report
    return report


def _cassette_path(request: pytest.FixtureRequest, name: str | None) -> Path:
    test_file = Path(request.node.path)
    file_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name or request.node.name).strip("_")
    return test_file.parent / "cassettes" / test_file.stem / f"{file_name}.json"


CassetteFactory = Callable[..., CassetteClient]


@pytest.fixture
def agent_cassette(request: pytest.FixtureRequest) -> Generator[CassetteFactory, None, None]:
    """Creates `CassetteClient`s bound to the current test.

        client = agent_cassette(real=OpenAIChatClient)

    `real` is a zero-argument factory for the real model client. It is only called when
    recording, so replaying needs no API key. Pass `name=` to use several cassettes in one test,
    and `normalize=` to scrub values such as dates (see `agent_regress.normalize`).
    Saving fails if a cassette still looks like it contains credentials, unless
    `check_secrets=False`.
    """
    record = bool(request.config.getoption(_RECORD_OPTION))
    clients: list[CassetteClient] = []

    def make(
        real: Callable[[], ModelClient] | None = None,
        name: str | None = None,
        normalize: Sequence[Normalizer] = (),
        check_secrets: bool = True,
    ) -> CassetteClient:
        if record and real is None:
            raise ValueError(f"{_RECORD_OPTION} needs the real client: agent_cassette(real=...)")
        client = CassetteClient(
            _cassette_path(request, name),
            mode=Mode.RECORD if record else Mode.REPLAY,
            inner=real() if record and real is not None else None,
            normalize=normalize,
            check_secrets=check_secrets,
        )
        clients.append(client)
        return client

    yield make

    report = request.node.stash.get(_REPORT_KEY, None)
    if report is not None and report.passed:
        for client in clients:
            client.close()
