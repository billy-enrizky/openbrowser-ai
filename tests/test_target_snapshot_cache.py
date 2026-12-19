"""One target snapshot is shared by every handler of one browser state request."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest
from bubus import EventBus

from openbrowser.browser.profile import BrowserProfile
from openbrowser.browser.session import BrowserSession
from openbrowser.browser.watchdog_base import BaseWatchdog


def _session():
    session = BrowserSession(browser_profile=BrowserProfile(headless=True))
    client = MagicMock()
    session._cdp_client_root = client
    return session, client


def _targets(marker: str):
    return [{"targetId": marker, "url": f"https://example.test/{marker}", "type": "page"}]


@pytest.mark.asyncio
async def test_same_event_fetches_once_and_returns_a_copy():
    session, client = _session()
    client.send.Target.getTargets = AsyncMock(return_value={"targetInfos": _targets("t1")})

    first = await session.get_target_infos("event-1")
    second = await session.get_target_infos("event-1")

    assert client.send.Target.getTargets.await_count == 1
    assert first == second
    assert first is not second


@pytest.mark.asyncio
async def test_different_events_fetch_again_and_never_reuse_stale_targets():
    session, client = _session()
    client.send.Target.getTargets = AsyncMock(
        side_effect=[
            {"targetInfos": _targets("t1")},
            {"targetInfos": _targets("t2")},
        ]
    )

    first = await session.get_target_infos("event-1")
    second = await session.get_target_infos("event-2")

    assert client.send.Target.getTargets.await_count == 2
    assert first[0]["targetId"] == "t1"
    assert second[0]["targetId"] == "t2"


@pytest.mark.asyncio
async def test_refresh_replaces_the_cached_snapshot_for_the_event():
    session, client = _session()
    client.send.Target.getTargets = AsyncMock(
        side_effect=[
            {"targetInfos": _targets("t1")},
            {"targetInfos": _targets("t2")},
        ]
    )

    await session.get_target_infos("event-1")
    refreshed = await session.get_target_infos("event-1", refresh=True)
    cached = await session.get_target_infos("event-1")

    assert client.send.Target.getTargets.await_count == 2
    assert refreshed[0]["targetId"] == "t2"
    assert cached[0]["targetId"] == "t2"


@pytest.mark.asyncio
async def test_concurrent_events_never_share_a_snapshot():
    session, client = _session()
    calls = {"count": 0}

    async def responder(*_args, **_kwargs):
        calls["count"] += 1
        marker = f"t{calls['count']}"
        await asyncio.sleep(0.05 if calls["count"] == 1 else 0)
        return {"targetInfos": _targets(marker)}

    client.send.Target.getTargets = AsyncMock(side_effect=responder)

    first, second = await asyncio.gather(
        session.get_target_infos("event-a"),
        session.get_target_infos("event-b"),
    )

    assert calls["count"] == 2
    assert {first[0]["targetId"], second[0]["targetId"]} == {"t1", "t2"}


def _mock_session():
    session = create_autospec(BrowserSession, instance=True)
    session.logger = logging.getLogger("test_target_snapshot_cache")
    session.event_bus = EventBus()
    session.get_target_infos = AsyncMock(return_value=_targets("t1"))
    return session


@pytest.mark.asyncio
async def test_watchdog_snapshot_passes_event_id_and_refresh():
    session = _mock_session()
    watchdog = BaseWatchdog(event_bus=EventBus(), browser_session=session)

    await watchdog._get_target_snapshot(event_id="event-1")
    session.get_target_infos.assert_awaited_with("event-1", refresh=False)

    await watchdog._get_target_snapshot(event_id="event-1", refresh=True)
    session.get_target_infos.assert_awaited_with("event-1", refresh=True)


@pytest.mark.asyncio
async def test_dom_state_snapshot_refreshes_when_focus_target_is_missing():
    from openbrowser.browser.watchdogs.dom_watchdog import DOMWatchdog

    session = _mock_session()
    session.agent_focus = MagicMock()
    session.agent_focus.target_id = "focus-1"
    session.get_target_infos = AsyncMock(
        side_effect=[
            _targets("other"),
            _targets("focus-1"),
        ]
    )
    watchdog = DOMWatchdog(event_bus=EventBus(), browser_session=session)

    targets = await watchdog._get_target_snapshot_for_state(event_id="event-1")

    assert session.get_target_infos.await_args_list[0].args == ("event-1",)
    assert session.get_target_infos.await_args_list[1].kwargs == {"refresh": True}
    assert targets is not None and targets[0]["targetId"] == "focus-1"


@pytest.mark.asyncio
async def test_dom_state_snapshot_reuses_when_focus_target_is_present():
    from openbrowser.browser.watchdogs.dom_watchdog import DOMWatchdog

    session = _mock_session()
    session.agent_focus = MagicMock()
    session.agent_focus.target_id = "focus-1"
    session.get_target_infos = AsyncMock(return_value=_targets("focus-1"))
    watchdog = DOMWatchdog(event_bus=EventBus(), browser_session=session)

    await watchdog._get_target_snapshot_for_state(event_id="event-1")

    assert session.get_target_infos.await_count == 1
