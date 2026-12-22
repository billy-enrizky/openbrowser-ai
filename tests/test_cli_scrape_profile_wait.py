"""Bounded shared-profile wait for the CLI browser scrape path."""

from __future__ import annotations

import asyncio

import pytest

from openbrowser import cli
from openbrowser.browser.watchdogs.profile_lease import ProfileInUseError


class FakeSession:
    def __init__(self, outcome: Exception | None, log: dict):
        self.outcome = outcome
        self.log = log

    async def start(self) -> None:
        self.log["starts"] += 1
        if self.outcome is not None:
            raise self.outcome

    async def kill(self) -> None:
        self.log["kills"] += 1


def _factory(outcomes: list[Exception | None], log: dict):
    pending = list(outcomes)

    def create():
        outcome = pending.pop(0) if pending else None
        log["creates"] += 1
        return FakeSession(outcome, log)

    return create


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)


def test_retries_until_the_lease_frees():
    log = {"creates": 0, "starts": 0, "kills": 0}
    session = asyncio.run(
        cli._start_session_with_profile_wait(
            _factory([ProfileInUseError("/tmp/p"), ProfileInUseError("/tmp/p"), None], log),
            wait_seconds=10.0,
        )
    )
    assert session is not None
    assert log == {"creates": 3, "starts": 3, "kills": 2}


def test_zero_wait_fails_fast_after_one_attempt():
    log = {"creates": 0, "starts": 0, "kills": 0}
    with pytest.raises(ProfileInUseError):
        asyncio.run(
            cli._start_session_with_profile_wait(
                _factory([ProfileInUseError("/tmp/p")], log),
                wait_seconds=0.0,
            )
        )
    assert log == {"creates": 1, "starts": 1, "kills": 1}


def test_other_start_errors_propagate_without_retry():
    log = {"creates": 0, "starts": 0, "kills": 0}
    with pytest.raises(RuntimeError):
        asyncio.run(
            cli._start_session_with_profile_wait(
                _factory([RuntimeError("boom")], log),
                wait_seconds=10.0,
            )
        )
    assert log == {"creates": 1, "starts": 1, "kills": 1}


def test_deadline_bounds_total_attempts():
    # Deadline is set at t=1000.0 with a 1.5 s budget. The first retry observes
    # t=1001.0 and waits; the second observes t=1002.0 past the deadline and raises.
    ticks = iter([1000.0, 1001.0, 1002.0, 1003.0])

    async def fake_sleep(_seconds):
        return None

    log = {"creates": 0, "starts": 0, "kills": 0}
    with pytest.raises(ProfileInUseError):
        asyncio.run(
            cli._start_session_with_profile_wait(
                _factory([ProfileInUseError("/tmp/p")] * 8, log),
                wait_seconds=1.5,
                clock=lambda: next(ticks),
                sleep=fake_sleep,
            )
        )
    assert log == {"creates": 2, "starts": 2, "kills": 2}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 30.0),
        ("12.5", 12.5),
        ("abc", 30.0),
        ("-1", 0.0),
        ("9999", 300.0),
        ("nan", 0.0),
    ],
)
def test_profile_wait_env_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(cli._PROFILE_WAIT_ENV, raising=False)
    else:
        monkeypatch.setenv(cli._PROFILE_WAIT_ENV, raw)
    assert cli._profile_wait_seconds() == expected
