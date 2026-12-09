"""Tests for the per-request private network policy used by Fetch interception."""

from __future__ import annotations

import pytest

from openbrowser.browser import BrowserProfile, BrowserSession
from openbrowser.browser.watchdogs import security_watchdog


def _session(policy: bool = True) -> BrowserSession:
    return BrowserSession(
        browser_profile=BrowserProfile(
            block_private_networks=policy,
            block_private_network_requests=policy,
        )
    )


@pytest.mark.asyncio
async def test_private_network_request_blocked_literal_ranges() -> None:
    session = _session(True)
    assert await session._private_network_request_blocked("http://127.0.0.1:8000/") is True
    assert await session._private_network_request_blocked("http://169.254.169.254/latest/meta-data") is True
    assert await session._private_network_request_blocked("http://10.0.0.5/") is True
    assert await session._private_network_request_blocked("http://192.168.1.1/") is True
    assert await session._private_network_request_blocked("http://[::1]/") is True
    assert await session._private_network_request_blocked("https://8.8.8.8/") is False
    assert await session._private_network_request_blocked("data:text/html,hello") is False
    assert await session._private_network_request_blocked("about:blank") is False


@pytest.mark.asyncio
async def test_private_network_request_blocked_is_off_by_default() -> None:
    session = _session(False)
    assert await session._private_network_request_blocked("http://127.0.0.1:8000/") is False


@pytest.mark.asyncio
async def test_private_network_request_blocked_caches_hostname_results(monkeypatch) -> None:
    calls: list[str] = []

    async def fake_resolve(host: str) -> bool:
        calls.append(host)
        return host == "public.example"

    monkeypatch.setattr(security_watchdog, "_host_resolves_public", fake_resolve)
    session = _session(True)

    assert await session._private_network_request_blocked("http://cache.example/a") is True
    assert await session._private_network_request_blocked("http://cache.example/b") is True
    assert calls == ["cache.example"]
    assert await session._private_network_request_blocked("https://public.example/a") is False
    assert calls == ["cache.example", "public.example"]
