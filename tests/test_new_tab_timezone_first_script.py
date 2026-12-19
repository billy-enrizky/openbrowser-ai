"""Ordering and readiness tests for paused new-target emulation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from test_session_manager import _make_mock_browser_session

from openbrowser.browser import BrowserProfile, BrowserSession
from openbrowser.browser.session_manager import SessionManager, _AttachContext


def _session(locale: str | None = "ja-JP", timezone_id: str | None = "Asia/Tokyo") -> BrowserSession:
    return BrowserSession(browser_profile=BrowserProfile(headless=True, locale=locale, timezone_id=timezone_id))


class _RawRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict, str]] = []
        self.release = asyncio.Event()
        self.failures: dict[str, str] = {}

    async def send_raw(self, method: str, params: dict, session_id: str) -> dict:
        self.calls.append((method, params, session_id))
        if method in self.failures:
            raise RuntimeError(self.failures[method])
        await self.release.wait()
        return {}


@pytest.mark.asyncio
async def test_dispatch_emulation_does_not_wait_for_paused_ack():
    session = _session()
    root = _RawRecorder()

    dispatched = await session._dispatch_context_emulation(root, "S1")

    assert [method for method, _params, _session_id in root.calls] == [
        "Emulation.setUserAgentOverride",
        "Emulation.setLocaleOverride",
        "Emulation.setTimezoneOverride",
    ]
    assert len(dispatched) == 3
    assert root.release.is_set() is False
    assert all(not task.done() for _method, task, _tolerated in dispatched)

    root.release.set()
    await session._settle_dispatched_emulation(dispatched, wait_seconds=1.0)
    assert all(task.done() for _method, task, _tolerated in dispatched)


@pytest.mark.asyncio
async def test_settle_tolerates_duplicate_context_overrides():
    session = _session()
    root = _RawRecorder()
    root.release.set()
    root.failures = {
        "Emulation.setLocaleOverride": "Another locale override is already in effect",
        "Emulation.setTimezoneOverride": "Timezone override is already in effect",
    }

    dispatched = await session._dispatch_context_emulation(root, "S1")
    await session._settle_dispatched_emulation(dispatched, wait_seconds=1.0)

    assert all(task.done() for _method, task, _tolerated in dispatched)


@pytest.mark.asyncio
async def test_create_new_page_defers_navigation_until_target_ready():
    session = _session()
    root = MagicMock()
    root.send.Target.createTarget = AsyncMock(return_value={"targetId": "T1"})
    root.send.Page.navigate = AsyncMock(return_value={})
    target_session = SimpleNamespace(session_id="S1", cdp_client=root)
    session._cdp_client_root = root
    session._wait_for_target_ready = AsyncMock(return_value=target_session)

    target_id = await session._cdp_create_new_page("https://example.com")

    assert target_id == "T1"
    root.send.Target.createTarget.assert_awaited_once_with(
        params={"url": "about:blank", "newWindow": False, "background": False}
    )
    root.send.Page.navigate.assert_awaited_once_with(params={"url": "https://example.com"}, session_id="S1")


@pytest.mark.asyncio
async def test_create_new_page_keeps_direct_url_without_emulation():
    session = _session(locale=None, timezone_id=None)
    root = MagicMock()
    root.send.Target.createTarget = AsyncMock(return_value={"targetId": "T1"})
    session._cdp_client_root = root
    session._wait_for_target_ready = AsyncMock()

    target_id = await session._cdp_create_new_page("https://example.com")

    assert target_id == "T1"
    root.send.Target.createTarget.assert_awaited_once_with(
        params={"url": "https://example.com", "newWindow": False, "background": False}
    )
    session._wait_for_target_ready.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_page_routes_through_emulated_creation():
    session = _session()
    session._cdp_client_root = MagicMock()
    session._cdp_create_new_page = AsyncMock(return_value="T1")

    page = await session.new_page("https://example.com")

    session._cdp_create_new_page.assert_awaited_once_with("https://example.com")
    assert page._target_id == "T1"


def _manager_session(locale: str | None = "ja-JP", timezone_id: str | None = "Asia/Tokyo"):
    session = _make_mock_browser_session()
    session.browser_profile = SimpleNamespace(locale=locale, timezone_id=timezone_id)
    return session


def _attached_event(*, waiting: bool = True) -> dict:
    return {
        "sessionId": "session-1",
        "targetInfo": {
            "targetId": "target-1",
            "type": "page",
            "title": "Popup",
            "url": "",
        },
        "waitingForDebugger": waiting,
    }


@pytest.mark.asyncio
async def test_paused_target_dispatches_before_resume_and_releases_gate():
    session = _manager_session()
    order: list[str] = []

    async def dispatch(_root, _session_id):
        order.append("dispatch")
        return [("setTimezoneOverride", asyncio.create_task(asyncio.sleep(0)), None)]

    async def resume(**_kwargs):
        order.append("resume")
        return {}

    async def settle(_dispatched):
        order.append("settle")

    session._dispatch_context_emulation = AsyncMock(side_effect=dispatch)
    session._settle_dispatched_emulation = AsyncMock(side_effect=settle)
    session._cdp_client_root.send.Runtime.runIfWaitingForDebugger = AsyncMock(side_effect=resume)
    manager = SessionManager(session)
    context = _AttachContext(root=session._cdp_client_root, generation=manager._session_connection_generation())
    manager._attach_context = context
    manager._register_paused_ready("target-1")
    waiter = asyncio.create_task(manager.wait_for_paused_ready("target-1", wait_seconds=1.0))

    with patch("openbrowser.browser.session.CDPSession"):
        await manager._handle_target_attached_and_notify(_attached_event(waiting=True), "session-1", (), context)

    assert order == ["dispatch", "resume", "settle"]
    await asyncio.wait_for(waiter, timeout=1.0)
    assert "target-1" not in manager._paused_ready
    assert "session-1" in session._cdp_resumed_sessions


@pytest.mark.asyncio
async def test_no_emulation_resumes_without_dispatch():
    session = _manager_session(locale=None, timezone_id=None)
    session._dispatch_context_emulation = AsyncMock()
    manager = SessionManager(session)

    with patch("openbrowser.browser.session.CDPSession"):
        await manager._handle_target_attached(_attached_event(waiting=True))

    session._dispatch_context_emulation.assert_not_awaited()
    session._cdp_client_root.send.Runtime.runIfWaitingForDebugger.assert_awaited_once_with(session_id="session-1")


@pytest.mark.asyncio
async def test_get_live_session_waits_for_paused_ready_gate():
    session = _manager_session()
    manager = SessionManager(session)
    manager._target_sessions["target-1"] = {"session-1"}
    manager._register_paused_ready("target-1")

    with patch("openbrowser.browser.session.CDPSession") as session_class:
        session_class.side_effect = lambda **kwargs: SimpleNamespace(session_id=kwargs["session_id"])
        lookup = asyncio.create_task(manager.get_live_session_for_target("target-1"))
        await asyncio.sleep(0.02)
        assert lookup.done() is False

        manager._resolve_paused_ready("target-1")
        result = await asyncio.wait_for(lookup, timeout=1.0)

    assert result is not None
    assert result.session_id == "session-1"


@pytest.mark.asyncio
async def test_wait_for_paused_ready_timeout_does_not_raise():
    session = _manager_session()
    manager = SessionManager(session)
    manager._register_paused_ready("target-1")

    await manager.wait_for_paused_ready("target-1", wait_seconds=0.01)

    manager._resolve_paused_ready("target-1")


@pytest.mark.asyncio
async def test_clear_releases_paused_ready_waiters():
    session = _manager_session()
    manager = SessionManager(session)
    manager._register_paused_ready("target-1")
    waiter = asyncio.create_task(manager.wait_for_paused_ready("target-1"))

    await manager.clear()

    await asyncio.wait_for(waiter, timeout=1.0)
    assert manager._paused_ready == {}
