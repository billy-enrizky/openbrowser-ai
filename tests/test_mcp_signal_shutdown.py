"""Unit coverage for the SDK transport's termination-signal path."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from openbrowser.mcp import server as server_module


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal delivery")
@pytest.mark.asyncio
async def test_sdk_main_routes_sigterm_into_shutdown(monkeypatch):
    started = asyncio.Event()

    class FakeServer:
        _telemetry = None
        _start_time = 0.0

        def __init__(self, *args, **kwargs):
            pass

        async def run(self):
            started.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(server_module, "MCP_AVAILABLE", True)
    monkeypatch.setattr(server_module, "OpenBrowserServer", FakeServer)
    monkeypatch.setattr(server_module, "TELEMETRY_AVAILABLE", False)
    task = asyncio.create_task(server_module.main())
    await asyncio.wait_for(started.wait(), timeout=5)
    os.kill(os.getpid(), signal.SIGTERM)
    await asyncio.wait_for(task, timeout=5)
    assert task.cancelled() is False


def _status_or_gone(pid: int) -> str:
    """Return the process status, treating an exited process as gone without a race."""
    try:
        return psutil.Process(pid).status()
    except psutil.NoSuchProcess:
        return "gone"


def test_status_or_gone_reports_an_exited_process():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait(timeout=10)
    assert _status_or_gone(process.pid) == "gone"


@pytest.mark.skipif(sys.platform != "linux", reason="PR_SET_PDEATHSIG is Linux-only")
def test_parent_death_preexec_kills_child_when_parent_dies(tmp_path):
    script = """
import subprocess, sys, time
from openbrowser.browser.parent_death import parent_death_preexec
child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    preexec_fn=parent_death_preexec(),
)
print(child.pid, flush=True)
time.sleep(60)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
        "OPENBROWSER_SETUP_LOGGING": "false",
    }
    parent = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        child_pid = int(parent.stdout.readline().strip())
        parent.kill()
        parent.wait(timeout=10)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _status_or_gone(child_pid) != "gone":
            if _status_or_gone(child_pid) == psutil.STATUS_ZOMBIE:
                break
            time.sleep(0.1)
        assert _status_or_gone(child_pid) in ("gone", psutil.STATUS_ZOMBIE)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=10)
        if "child_pid" in locals() and psutil.pid_exists(child_pid):
            with contextlib.suppress(psutil.Error):
                psutil.Process(child_pid).kill()
