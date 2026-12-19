"""Daemon status matching for ensure and warm fast paths."""

import json
from pathlib import Path

import pytest

from openbrowser.daemon.client import DaemonResponse
from openbrowser.daemon.config_match import headed_daemon_notice, requested_headless, status_matches_request


@pytest.fixture(autouse=True)
def clear_daemon_environment(monkeypatch):
    for key in (
        "OPENBROWSER_HEADLESS",
        "OPENBROWSER_USER_DATA_DIR",
        "OPENBROWSER_DAEMON_PROFILE_DIR",
        "OPENBROWSER_SOCKET",
        "OPENBROWSER_DAEMON_PROFILE_ISOLATION",
    ):
        monkeypatch.delenv(key, raising=False)


def _response(payload: dict | None = None, *, success: bool = True) -> DaemonResponse:
    return DaemonResponse(
        success=success,
        output=json.dumps(payload) if payload is not None else "",
        error=None,
    )


def test_status_requires_a_successful_response():
    assert status_matches_request(_response(success=False)) is False


def test_status_accepts_unparseable_output_as_legacy():
    response = DaemonResponse(success=True, output="not-json", error=None)
    assert status_matches_request(response) is True


def test_status_matches_requested_headless(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_HEADLESS", "true")
    assert requested_headless() is True
    assert status_matches_request(_response({"profile": {"headless": True}})) is True
    assert status_matches_request(_response({"profile": {"headless": False}})) is False


def test_status_matches_requested_profile(monkeypatch, tmp_path: Path):
    profile = tmp_path / "profile"
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    monkeypatch.setenv("OPENBROWSER_USER_DATA_DIR", str(profile))
    assert status_matches_request(_response({"profile": {"user_data_dir": str(profile)}})) is True
    assert status_matches_request(_response({"profile": {"user_data_dir": str(tmp_path / "other")}})) is False
    assert status_matches_request(_response({"profile": {}})) is False


def test_status_matches_isolated_custom_socket(monkeypatch):
    import hashlib

    from openbrowser.daemon import get_socket_path

    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    monkeypatch.delenv("OPENBROWSER_USER_DATA_DIR", raising=False)
    monkeypatch.delenv("OPENBROWSER_DAEMON_PROFILE_DIR", raising=False)
    monkeypatch.setenv("OPENBROWSER_SOCKET", "/tmp/ob-config-match.sock")
    monkeypatch.setenv("OPENBROWSER_DAEMON_PROFILE_ISOLATION", "true")
    expected = f"daemon-{hashlib.sha256(str(get_socket_path()).encode('utf-8')).hexdigest()[:12]}"
    assert status_matches_request(_response({"profile": {"user_data_dir": f"/tmp/{expected}"}})) is True
    assert status_matches_request(_response({"profile": {"user_data_dir": "/tmp/daemon-other"}})) is False


def test_headed_notice_only_for_a_headed_daemon():
    assert headed_daemon_notice(_response({"profile": {"headless": True}})) is None
    assert headed_daemon_notice(_response({"profile": {"headless": None}})) is None
    assert headed_daemon_notice(_response({"profile": {}})) is None
    notice = headed_daemon_notice(_response({"profile": {"headless": False}}))
    assert notice is not None
    assert "visible browser window" in notice
    assert "OPENBROWSER_HEADLESS=true" in notice


def test_headed_notice_ignores_failed_or_unparseable_status():
    assert headed_daemon_notice(_response({"profile": {"headless": False}}, success=False)) is None
    assert headed_daemon_notice(DaemonResponse(success=True, output="not-json", error=None)) is None
    assert headed_daemon_notice(DaemonResponse(success=True, output="[]", error=None)) is None
    assert headed_daemon_notice(_response({"profile": "headed"})) is None
