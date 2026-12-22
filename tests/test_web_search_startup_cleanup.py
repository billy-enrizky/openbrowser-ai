"""Regression tests for browser fallback startup cleanup.

A browser search can launch Chromium and then fail or hang in ``start()``.
The session must still be killed, startup must stay inside the caller's
budget, and cleanup must be allowed to finish.
"""

from __future__ import annotations

import asyncio
import logging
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

    async def navigate_to(self, *args, **kwargs) -> None:
        return None

    async def get_current_page(self):
        return None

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


@pytest.mark.asyncio
async def test_cleanup_failure_logs_type_only_warning_and_preserves_exception(monkeypatch, caplog):
    cleanup_error = RuntimeError("exception=EXC_SENTINEL")

    class PrivacyPage:
        async def evaluate(self, expression):
            return "PAGE_SENTINEL"

    class CleanupFailureSession(_FakeSession):
        async def start(self) -> None:
            self.start_calls += 1

        async def get_current_page(self):
            return PrivacyPage()

        async def kill(self) -> None:
            self.kill_calls += 1
            raise cleanup_error

    request = module._WebSearchRequest(
        query="QUERY_SENTINEL",
        max_results=5,
        backend="auto",
        region="us-URL_SENTINEL",
        safe_search="moderate",
        timelimit=None,
    )
    monkeypatch.setattr(openbrowser, "BrowserSession", CleanupFailureSession)
    monkeypatch.setattr(openbrowser, "BrowserProfile", lambda *args, **kwargs: object())
    module_logger = logging.getLogger(module.__name__)
    module_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(RuntimeError) as caught:
            await module._browser_search_async(request, 0.5)
    finally:
        module_logger.removeHandler(caplog.handler)

    assert caught.value is cleanup_error
    records = [record for record in caplog.records if record.name == module.__name__]
    assert len(records) == 1
    assert records[0].name == module.__name__
    assert records[0].levelno == logging.WARNING
    assert records[0].getMessage() == (
        "Browser search cleanup failed (RuntimeError); browser resources may remain"
    )
    assert records[0].exc_info is None
    assert records[0].stack_info is None
    message = records[0].getMessage()
    for sentinel in ("EXC_SENTINEL", "QUERY_SENTINEL", "URL_SENTINEL", "PAGE_SENTINEL"):
        assert sentinel not in message
    assert "Traceback" not in message


def test_public_cleanup_failure_logs_warning_and_stays_empty(monkeypatch, caplog):
    cleanup_error = RuntimeError("exception=EXC_SENTINEL")
    request = module._WebSearchRequest(
        query="QUERY_SENTINEL",
        max_results=5,
        backend="auto",
        region="us-en",
        safe_search="moderate",
        timelimit=None,
    )

    class CleanupFailureSession(_FakeSession):
        async def kill(self) -> None:
            self.kill_calls += 1
            raise cleanup_error

    monkeypatch.setattr(openbrowser, "BrowserSession", CleanupFailureSession)
    monkeypatch.setattr(openbrowser, "BrowserProfile", lambda *args, **kwargs: object())
    _FakeSession.start_mode = "raise"

    module_logger = logging.getLogger(module.__name__)
    module_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=module.__name__):
            assert module._browser_search_once(request, 0.5) == []
    finally:
        module_logger.removeHandler(caplog.handler)

    records = [record for record in caplog.records if record.name == module.__name__]
    assert len(records) == 1
    assert records[0].name == module.__name__
    assert records[0].levelno == logging.WARNING
    assert "RuntimeError" in records[0].getMessage()
    for sentinel in ("EXC_SENTINEL", "QUERY_SENTINEL"):
        assert sentinel not in records[0].getMessage()


@pytest.mark.asyncio
async def test_successful_cleanup_does_not_log_warning(monkeypatch, caplog):
    _install_fake(monkeypatch, "ok")

    module_logger = logging.getLogger(module.__name__)
    module_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=module.__name__):
            assert await module._browser_search_async(_request(), 0.5) == []
    finally:
        module_logger.removeHandler(caplog.handler)

    assert [record for record in caplog.records if record.name == module.__name__] == []


@pytest.mark.asyncio
async def test_body_failure_with_successful_cleanup_does_not_log_warning(monkeypatch, caplog):
    class BodyFailureSession(_FakeSession):
        async def navigate_to(self, *args, **kwargs) -> None:
            raise RuntimeError("body failed")

    _install_fake(monkeypatch, "ok")
    monkeypatch.setattr(openbrowser, "BrowserSession", BodyFailureSession)

    module_logger = logging.getLogger(module.__name__)
    module_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(
            RuntimeError, match="body failed"
        ):
            await module._browser_search_async(_request(), 0.5)
    finally:
        module_logger.removeHandler(caplog.handler)

    assert [record for record in caplog.records if record.name == module.__name__] == []


@pytest.mark.asyncio
async def test_logging_handler_failure_does_not_replace_cleanup_exception(monkeypatch):
    cleanup_error = RuntimeError("original cleanup failure")

    class CleanupFailureSession(_FakeSession):
        async def kill(self) -> None:
            self.kill_calls += 1
            raise cleanup_error

    class RaisingHandler(logging.Handler):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def emit(self, record) -> None:
            self.calls += 1
            raise RuntimeError("logging handler failure")

    monkeypatch.setattr(openbrowser, "BrowserSession", CleanupFailureSession)
    monkeypatch.setattr(openbrowser, "BrowserProfile", lambda *args, **kwargs: object())
    _FakeSession.start_mode = "raise"
    module_logger = logging.getLogger(module.__name__)
    handler = RaisingHandler()
    old_level = module_logger.level
    old_disable = logging.root.manager.disable
    module_logger.addHandler(handler)
    module_logger.setLevel(logging.WARNING)
    logging.disable(logging.NOTSET)
    try:
        with pytest.raises(RuntimeError) as caught:
            await module._browser_search_async(_request(), 0.5)
    finally:
        module_logger.removeHandler(handler)
        module_logger.setLevel(old_level)
        logging.disable(old_disable)

    assert caught.value is cleanup_error
    assert handler.calls == 1


@pytest.mark.asyncio
async def test_cleanup_cancellation_does_not_log_warning(monkeypatch, caplog):
    class CancellingCleanupSession(_FakeSession):
        async def kill(self) -> None:
            self.kill_calls += 1
            raise asyncio.CancelledError()

    monkeypatch.setattr(openbrowser, "BrowserSession", CancellingCleanupSession)
    monkeypatch.setattr(openbrowser, "BrowserProfile", lambda *args, **kwargs: object())
    _FakeSession.start_mode = "raise"
    module_logger = logging.getLogger(module.__name__)
    module_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(asyncio.CancelledError):
            await module._browser_search_async(_request(), 0.5)
    finally:
        module_logger.removeHandler(caplog.handler)

    assert [record for record in caplog.records if record.name == module.__name__] == []


def test_public_cleanup_cancellation_escapes_without_warning(monkeypatch, caplog):
    class CancellingCleanupSession(_FakeSession):
        async def kill(self) -> None:
            self.kill_calls += 1
            raise asyncio.CancelledError()

    monkeypatch.setattr(openbrowser, "BrowserSession", CancellingCleanupSession)
    monkeypatch.setattr(openbrowser, "BrowserProfile", lambda *args, **kwargs: object())
    _FakeSession.start_mode = "raise"
    module_logger = logging.getLogger(module.__name__)
    module_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(asyncio.CancelledError):
            module._browser_search_once(_request(), 0.5)
    finally:
        module_logger.removeHandler(caplog.handler)

    assert [record for record in caplog.records if record.name == module.__name__] == []
