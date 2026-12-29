"""Compare daemon status with the requested environment configuration."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

from openbrowser.daemon import get_socket_path


class DaemonStatusResponse(Protocol):
    success: bool
    output: str


def requested_headless() -> bool | None:
    raw = os.environ.get("OPENBROWSER_HEADLESS")
    if raw is None:
        return None
    return raw.lower() not in ("false", "0", "no")


def headed_daemon_notice(resp: DaemonStatusResponse) -> str | None:
    """Return a notice when the running daemon opens a visible browser window."""
    if not resp.success:
        return None
    try:
        payload = json.loads(resp.output)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    profile = payload.get("profile")
    if not isinstance(profile, dict) or profile.get("headless") is not False:
        return None
    return (
        "The daemon is running headed, so a visible browser window opens on first use. "
        "Set OPENBROWSER_HEADLESS=true and run `openbrowser-ai daemon restart` to hide it."
    )


def status_matches_request(resp: DaemonStatusResponse) -> bool:
    """Return True when a running daemon satisfies the requested environment."""
    if not resp.success:
        return False
    try:
        payload = json.loads(resp.output)
    except (TypeError, json.JSONDecodeError):
        return True
    if not isinstance(payload, dict):
        return True
    profile = payload.get("profile") or {}
    requested = requested_headless()
    if requested is not None and profile.get("headless") != requested:
        return False
    requested_profile = os.environ.get("OPENBROWSER_USER_DATA_DIR") or os.environ.get("OPENBROWSER_DAEMON_PROFILE_DIR")
    if requested_profile:
        current_profile = profile.get("user_data_dir")
        if not current_profile:
            return False
        try:
            if Path(current_profile).expanduser().resolve() != Path(requested_profile).expanduser().resolve():
                return False
        except OSError:
            return False
    custom_socket = os.environ.get("OPENBROWSER_SOCKET")
    isolate = os.environ.get("OPENBROWSER_DAEMON_PROFILE_ISOLATION", "").lower() in ("true", "1", "yes")
    if not requested_profile and custom_socket and isolate:
        current_profile = profile.get("user_data_dir")
        if not current_profile:
            return False
        expected_name = f"daemon-{hashlib.sha256(str(get_socket_path()).encode('utf-8')).hexdigest()[:12]}"
        if Path(current_profile).name != expected_name:
            return False
    return True
