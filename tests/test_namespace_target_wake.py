"""Popup discovery uses attach events only as sleep hints, never target proof."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from openbrowser.browser.session_manager import SessionManager, _AttachContext
from openbrowser.code_use.namespace import create_namespace

SOURCE = {"targetId": "source", "type": "page"}
DETAIL = {"targetId": "detail", "type": "page", "openerId": "source"}


def setup_helper(*, manager=True):
    root = SimpleNamespace(
        send=SimpleNamespace(
            Target=SimpleNamespace(getTargets=AsyncMock()),
            Input=SimpleNamespace(dispatchMouseEvent=AsyncMock(return_value={})),
        )
    )
    browser: Any = SimpleNamespace(
        logger=logging.getLogger("target-wake-test"),
        _cdp_client_root=root,
        cdp_client=root,
        focus_snapshot=lambda: SimpleNamespace(target_id="source", generation=1),
        get_or_create_cdp_session=AsyncMock(
            return_value=SimpleNamespace(target_id="source", session_id="session", cdp_client=root)
        ),
    )
    sm = SessionManager(browser)
    sm._attach_context = _AttachContext(root=root, generation=None)
    browser._session_manager = sm if manager else None
    tools: Any = SimpleNamespace(registry=SimpleNamespace(registry=SimpleNamespace(actions={}), exclude_actions=[]))
    namespace = create_namespace(browser, tools=tools)
    namespace["evaluate"] = AsyncMock(return_value={"status": "special", "x": 10.0, "y": 20.0})
    return namespace["click_selector_and_wait_for_new_tab"], browser, sm, root


def emit(sm, target):
    for callback in tuple(sm._target_attached_observers.values()):
        callback({"sessionId": "new-session", "targetInfo": target, "waitingForDebugger": False}, None)


@pytest.mark.asyncio
async def test_event_during_stale_snapshot_wakes_without_poll_sleep(monkeypatch):
    helper, _browser, sm, root = setup_helper()
    snapshots = 0

    async def targets():
        nonlocal snapshots
        snapshots += 1
        if snapshots == 2:
            emit(sm, DETAIL)
        return {"targetInfos": [SOURCE, DETAIL] if snapshots >= 3 else [SOURCE]}

    root.send.Target.getTargets.side_effect = targets
    real_sleep = asyncio.sleep

    async def sleep(delay):
        assert delay == 0, "event must avoid the fallback poll sleep"
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    assert await helper("#compare") == "detail"
    assert snapshots == 3
    assert sm._target_attached_observers == {}
    assert [c.kwargs["params"]["type"] for c in root.send.Input.dispatchMouseEvent.await_args_list] == [
        "mouseMoved",
        "mousePressed",
        "mouseReleased",
    ]


@pytest.mark.parametrize("manager", [False, True])
@pytest.mark.asyncio
async def test_event_loss_or_missing_manager_keeps_five_ms_poll_fallback(monkeypatch, manager):
    helper, _, sm, root = setup_helper(manager=manager)
    root.send.Target.getTargets.side_effect = [
        {"targetInfos": [SOURCE]},
        {"targetInfos": [SOURCE]},
        {"targetInfos": [SOURCE, DETAIL]},
    ]
    real_sleep = asyncio.sleep
    real_wait = asyncio.wait_for
    waits = []

    async def sleep(delay):
        if delay:
            waits.append(delay)
        await real_sleep(0)

    async def wait(awaitable, timeout):  # noqa: ASYNC109 - fake mirrors asyncio.wait_for
        if getattr(awaitable, "cr_code", None) and awaitable.cr_code.co_name == "wait":
            waits.append(timeout)
            awaitable.close()
            raise TimeoutError
        return await real_wait(awaitable, timeout)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(asyncio, "wait_for", wait)
    assert await helper("#compare") == "detail"
    assert waits == [0.005]
    assert sm._target_attached_observers == {}


@pytest.mark.asyncio
async def test_event_never_selects_target_without_authoritative_snapshot():
    helper, _, sm, root = setup_helper()
    count = 0

    async def targets():
        nonlocal count
        count += 1
        if count > 1:
            emit(sm, DETAIL)
        return {"targetInfos": [SOURCE]}

    root.send.Target.getTargets.side_effect = targets
    with pytest.raises(TimeoutError, match="No new page target"):
        await helper("#compare", timeout=0.001)
    assert sm._target_attached_observers == {}


@pytest.mark.parametrize(
    "pages,expected",
    [
        ([DETAIL, {"targetId": "foreign", "type": "page", "openerId": "other"}], "detail"),
        ([DETAIL, {"targetId": "second", "type": "page", "openerId": "source"}], None),
    ],
)
@pytest.mark.asyncio
async def test_opener_priority_and_multiple_target_error_are_preserved(pages, expected):
    helper, _, sm, root = setup_helper()
    root.send.Target.getTargets.side_effect = [{"targetInfos": [SOURCE]}, {"targetInfos": [SOURCE, *pages]}]
    if expected:
        assert await helper("#compare") == expected
    else:
        with pytest.raises(RuntimeError, match="more than one"):
            await helper("#compare")
    assert sm._target_attached_observers == {}


@pytest.mark.asyncio
async def test_cancel_and_concurrent_calls_remove_only_their_own_observers():
    helper, _, sm, root = setup_helper()
    root.send.Target.getTargets.return_value = {"targetInfos": [SOURCE]}
    first = asyncio.create_task(helper("#one"))
    second = asyncio.create_task(helper("#two"))
    for _ in range(30):
        await asyncio.sleep(0)
        if len(sm._target_attached_observers) == 2:
            break
    assert len(sm._target_attached_observers) == 2
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert len(sm._target_attached_observers) == 1
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    assert sm._target_attached_observers == {}


@pytest.mark.asyncio
async def test_rebind_makes_old_callback_inert_but_snapshot_fallback_still_works(monkeypatch):
    helper, _, sm, root = setup_helper()
    seen = []

    async def targets():
        seen.append(True)
        if len(seen) == 2:
            saved = next(iter(sm._target_attached_observers.values()))
            sm._attach_context = _AttachContext(root=root, generation=None)
            payload: Any = {"targetInfo": DETAIL}
            saved(payload, None)
        return {"targetInfos": [SOURCE, DETAIL] if len(seen) >= 3 else [SOURCE]}

    root.send.Target.getTargets.side_effect = targets
    real_wait = asyncio.wait_for
    waits = []

    async def wait(awaitable, timeout):  # noqa: ASYNC109 - fake mirrors asyncio.wait_for
        if getattr(awaitable, "cr_code", None) and awaitable.cr_code.co_name == "wait":
            event = awaitable.cr_frame.f_locals["self"]
            assert not event.is_set()
            waits.append(timeout)
            awaitable.close()
            raise TimeoutError
        return await real_wait(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", wait)
    assert await helper("#compare") == "detail"
    assert waits == [0.005]
    assert sm._target_attached_observers == {}


@pytest.mark.asyncio
async def test_no_event_timeout_is_bounded_and_removes_observer():
    helper, _, sm, root = setup_helper()
    root.send.Target.getTargets.return_value = {"targetInfos": [SOURCE]}
    with pytest.raises(TimeoutError, match="No new page target"):
        await helper("#compare", timeout=0.001)
    assert sm._target_attached_observers == {}


@pytest.mark.parametrize("target", [{"targetId": "iframe", "type": "iframe"}, SOURCE])
@pytest.mark.asyncio
async def test_non_new_page_event_does_not_wake_poll(monkeypatch, target):
    helper, _, sm, root = setup_helper()
    snapshots = 0

    async def targets():
        nonlocal snapshots
        snapshots += 1
        if snapshots == 2:
            emit(sm, target)
        return {"targetInfos": [SOURCE, DETAIL] if snapshots >= 3 else [SOURCE]}

    root.send.Target.getTargets.side_effect = targets
    real_wait = asyncio.wait_for
    waits = []

    async def wait(awaitable, timeout):  # noqa: ASYNC109 - fake mirrors asyncio.wait_for
        if getattr(awaitable, "cr_code", None) and awaitable.cr_code.co_name == "wait":
            assert not awaitable.cr_frame.f_locals["self"].is_set()
            waits.append(timeout)
            awaitable.close()
            raise TimeoutError
        return await real_wait(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", wait)
    assert await helper("#compare") == "detail"
    assert waits == [0.005]
    assert sm._target_attached_observers == {}
