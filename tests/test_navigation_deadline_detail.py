"""Navigation deadline failures carry request, elapsed, and recovery evidence."""

from __future__ import annotations

import asyncio

import pytest

from openbrowser.browser.navigation import (
    NavigationOperation,
    NavigationTimeoutError,
    navigation_deadline_detail,
)


def _operation(**overrides):
    values = {
        "navigation_id": "n1",
        "generation": 1,
        "requested_url": "https://x.com/home",
        "wait_until": "load",
    }
    values.update(overrides)
    return NavigationOperation(**values)


def test_deadline_detail_includes_request_elapsed_observed_and_recovery():
    operation = _operation(
        started_at=10.0,
        deadline=16.0,
        observed_url="https://x.com/login",
        target_id="T1",
    )

    detail = navigation_deadline_detail(operation, now=16.0)

    assert "https://x.com/home" in detail
    assert "load" in detail
    assert "6.0s" in detail
    assert "https://x.com/login" in detail
    assert "T1" in detail
    assert 'wait_until="domcontentloaded"' in detail
    assert "lifecycle_snapshot()" in detail
    assert "reset_browser" in detail


def test_deadline_detail_without_start_or_observed_url():
    operation = _operation()

    detail = navigation_deadline_detail(operation, now=5.0)

    assert "0.0s" in detail
    assert "Last observed URL" not in detail
    assert "unknown" in detail


def test_check_navigation_owner_uses_the_detail():
    from openbrowser.browser.session import BrowserSession

    session = object.__new__(BrowserSession)
    operation = _operation(
        started_at=0.0,
        deadline=0.0,
        observed_url="https://x.com/login",
        target_id="T1",
    )

    async def run() -> str:
        with pytest.raises(NavigationTimeoutError) as exc:
            session._check_navigation_owner(operation, root=None)
        return str(exc.value)

    detail = asyncio.run(run())

    assert "https://x.com/home" in detail
    assert "https://x.com/login" in detail
    assert "reset_browser" in detail
