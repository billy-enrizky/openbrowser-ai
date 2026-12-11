"""Zombie browser processes are already gone and must not fail cleanup."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import psutil
import pytest

from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog


def _record(pid: int = 123, start_time: float = 20.0) -> dict[str, float | int]:
    return {"pid": pid, "start_time": start_time}


def test_recorded_process_state_treats_zombie_as_gone():
    process = MagicMock()
    process.pid = 123
    process.create_time.side_effect = psutil.ZombieProcess(123)

    assert LocalBrowserWatchdog._recorded_process_state(process, _record()) == "gone"


@pytest.mark.asyncio
async def test_cleanup_process_treats_zombie_root_as_gone():
    process = MagicMock()
    process.pid = 123
    process.children.return_value = []
    process.create_time.side_effect = psutil.ZombieProcess(123)
    process.is_running.return_value = True

    with patch.object(
        LocalBrowserWatchdog,
        "_find_owned_descendants",
        return_value=([], True),
    ):
        assert await LocalBrowserWatchdog._cleanup_process(process, browser_record=_record()) is True


@pytest.mark.asyncio
async def test_cleanup_process_skips_zombie_descendant():
    zombie_child = MagicMock()
    zombie_child.pid = 124
    zombie_child.cmdline.return_value = ["chrome", "--headless"]
    zombie_child.create_time.side_effect = psutil.ZombieProcess(124)

    process = MagicMock()
    process.pid = 123
    process.children.return_value = [zombie_child]
    process.create_time.return_value = 20.0
    process.is_running.return_value = False

    with patch.object(
        LocalBrowserWatchdog,
        "_find_owned_descendants",
        return_value=([], True),
    ):
        assert await LocalBrowserWatchdog._cleanup_process(process, browser_record=_record()) is True


@pytest.mark.asyncio
async def test_wait_for_process_exit_treats_zombie_as_exited():
    process = MagicMock()
    process.status.return_value = psutil.STATUS_ZOMBIE
    process.is_running.return_value = True

    assert await LocalBrowserWatchdog._wait_for_process_exit(process) is True
