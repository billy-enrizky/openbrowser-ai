"""Regression tests for browser fallback startup cleanup.

A browser search can launch Chromium and then fail or hang in ``start()``.
The session must still be killed, startup must stay inside the caller's
budget, and cleanup must be allowed to finish.
"""

from __future__ import annotations

import asyncio
import time
from typing import ClassVar

import pytest

import openbrowser
from openbrowser import web_search as module


def _request() -> module._WebSearchRequest:
    return module._WebSearchRequest(
        query="openbrowser",
        max_results=5,
        backend="auto",
        region="us-en",
        safe_search="moderate",
        timelimit=None,
    )


class _FakeSession:
    """Fake BrowserSession that records lifecycle calls."""

    instances: ClassVar[list[_FakeSession]] = []
    start_mode = "raise"
    cleanup_seconds = 0.0
    cleanup_raises = False

    def __init__(self, *args, **kwargs):
        self.start_calls = 0
        self.kill_calls = 0
        self.kill_completed = False
        type(self).instances.append(self)

    async def start(self) -> None:
        self.start_calls += 1
        mode = type(self).start_mode
        if mode == "raise":
            raise RuntimeError("connect failed after Chromium launch")
        if mode == "hang":
            await asyncio.sleep(30)

    async def kill(self) -> None:
        self.kill_calls += 1
        if type(self).cleanup_seconds:
            await asyncio.sleep(type(self).cleanup_seconds)
        if type(self).cleanup_raises:
            raise RuntimeError("injected cleanup failure")
        self.kill_completed = True


@pytest.fixture(autouse=True)
def _reset_fake_session():
    _FakeSession.instances = []
    _FakeSession.start_mode = "raise"
    _FakeSession.cleanup_seconds = 0.0
    _FakeSession.cleanup_raises = False
    yield


def _install_fake(monkeypatch, mode: str, cleanup_seconds: float = 0.0, cleanup_raises: bool = False) -> None:
    _FakeSession.start_mode = mode
    _FakeSession.cleanup_seconds = cleanup_seconds
    _FakeSession.cleanup_raises = cleanup_raises
    monkeypatch.setattr(openbrowser, "BrowserSession", _FakeSession)
    monkeypatch.setattr(openbrowser, "BrowserProfile", lambda *args, **kwargs: object())


def _only_session() -> _FakeSession:
    assert len(_FakeSession.instances) == 1
    return _FakeSession.instances[0]


@pytest.mark.asyncio
async def test_start_failure_still_kills_session(monkeypatch):
    _install_fake(monkeypatch, "raise")

    with pytest.raises(RuntimeError, match="connect failed"):
        await module._browser_search_async(_request(), 1.0)

    session = _only_session()
    assert session.start_calls == 1
    assert session.kill_calls == 1
    assert session.kill_completed is True


@pytest.mark.asyncio
async def test_hung_start_is_bounded_and_killed(monkeypatch):
    _install_fake(monkeypatch, "hang")
    started = time.monotonic()

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(module._browser_search_async(_request(), 0.2), timeout=2.0)

    elapsed = time.monotonic() - started
    session = _only_session()
    assert elapsed < 1.5, elapsed
    assert session.kill_calls == 1
    assert session.kill_completed is True


@pytest.mark.asyncio
async def test_slow_cleanup_is_not_cancelled(monkeypatch):
    _install_fake(monkeypatch, "raise", cleanup_seconds=0.5)
    started = time.monotonic()

    with pytest.raises(RuntimeError, match="connect failed"):
        await module._browser_search_async(_request(), 0.1)

    elapsed = time.monotonic() - started
    session = _only_session()
    assert session.kill_calls == 1
    assert session.kill_completed is True
    assert elapsed >= 0.5


def test_public_wrapper_returns_empty_and_cleans_up(monkeypatch):
    _install_fake(monkeypatch, "raise")

    assert module._browser_search_once(_request(), 0.5) == []

    session = _only_session()
    assert session.kill_calls == 1
    assert session.kill_completed is True


@pytest.mark.asyncio
async def test_cleanup_failure_is_visible_to_direct_caller(monkeypatch):
    _install_fake(monkeypatch, "raise", cleanup_raises=True)

    with pytest.raises(RuntimeError, match="injected cleanup failure"):
        await module._browser_search_async(_request(), 0.5)

    session = _only_session()
    assert session.kill_calls == 1
    assert session.kill_completed is False


def test_public_wrapper_collapses_cleanup_failure_to_empty(monkeypatch):
    _install_fake(monkeypatch, "raise", cleanup_raises=True)

    assert module._browser_search_once(_request(), 0.5) == []

    session = _only_session()
    assert session.kill_calls == 1
    assert session.kill_completed is False
