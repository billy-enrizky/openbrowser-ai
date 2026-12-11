"""Warm the daemon without importing the Click command tree."""

from __future__ import annotations

import json
import sys
import time

from openbrowser.daemon.client import DaemonClient, DaemonResponse, execute_code_via_daemon
from openbrowser.daemon.config_match import status_matches_request

WARM_CODE = (
    "from openbrowser.browser.events import prebuild_warm_event_schemas; "
    "prebuild_warm_event_schemas(); "
    "summary = await browser.get_browser_state_summary(include_screenshot=False); print(summary.url)"
)


def print_daemon_error(resp: DaemonResponse) -> None:
    """Print one daemon failure with its stable code and recovery hint."""
    print(resp.output or resp.error, file=sys.stderr)
    if resp.error_code:
        print(f"Error code: {resp.error_code}", file=sys.stderr)
    if resp.hint:
        print(f"Hint: {resp.hint}", file=sys.stderr)


async def warm_daemon(*, force_restart: bool = False) -> None:
    """Start or reuse the daemon, warm the browser, and print one JSON record."""
    client = DaemonClient()
    status = await client.status()
    if status.success and (force_restart or not status_matches_request(status)):
        stop = await client.force_stop()
        if not stop.success:
            print_daemon_error(stop)
            raise SystemExit(1)
    started = time.monotonic()
    resp = await execute_code_via_daemon(WARM_CODE)
    elapsed_ms = (time.monotonic() - started) * 1000.0
    if not resp.success:
        print_daemon_error(resp)
        raise SystemExit(1)
    output = (resp.output or "").strip()
    url = output.splitlines()[-1].strip() if output else ""
    print(json.dumps({"ok": True, "elapsed_ms": round(elapsed_ms, 1), "url": url}, indent=2))
