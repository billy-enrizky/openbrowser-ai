"""Behavior of lazy default-profile construction and the headless display probe."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from openbrowser.browser import profile as profile_module
from openbrowser.browser import session as session_module
from openbrowser.browser.profile import BrowserProfile, ViewportSize


def test_headless_profile_with_window_size_skips_display_probe(monkeypatch):
    calls = []

    def probe():
        calls.append(True)
        return ViewportSize(width=1728, height=1117)

    monkeypatch.setattr(profile_module, "get_display_size", probe)
    profile = BrowserProfile(headless=True, window_size=ViewportSize(width=1280, height=800))
    assert calls == []
    assert profile.headless is True
    assert profile.viewport == ViewportSize(width=1280, height=800)
    assert profile.screen == ViewportSize(width=1920, height=1080)


def test_headless_profile_with_viewport_skips_display_probe(monkeypatch):
    calls = []

    def probe():
        calls.append(True)
        return ViewportSize(width=1728, height=1117)

    monkeypatch.setattr(profile_module, "get_display_size", probe)
    profile = BrowserProfile(headless=True, viewport=ViewportSize(width=1024, height=768))
    assert calls == []
    assert profile.viewport == ViewportSize(width=1024, height=768)


def test_headless_profile_without_size_still_probes_display(monkeypatch):
    calls = []

    def probe():
        calls.append(True)
        return ViewportSize(width=1728, height=1117)

    monkeypatch.setattr(profile_module, "get_display_size", probe)
    profile = BrowserProfile(headless=True)
    assert calls == [True]
    assert profile.viewport == ViewportSize(width=1728, height=1117)
    assert profile.screen == ViewportSize(width=1728, height=1117)


def test_headful_profile_still_probes_display(monkeypatch):
    calls = []

    def probe():
        calls.append(True)
        return ViewportSize(width=1728, height=1117)

    monkeypatch.setattr(profile_module, "get_display_size", probe)
    profile = BrowserProfile(headless=False, window_size=ViewportSize(width=1280, height=800))
    assert calls == [True]
    assert profile.window_size == ViewportSize(width=1280, height=800)


def test_default_browser_profile_is_one_shared_object():
    first = session_module.get_default_browser_profile()
    second = session_module.get_default_browser_profile()
    assert first is second
    assert session_module.DEFAULT_BROWSER_PROFILE is first


def test_agent_uses_the_lazy_default_getter():
    from openbrowser.agent import service as agent_service

    assert agent_service.get_default_browser_profile is session_module.get_default_browser_profile


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit only exists on macOS")
def test_session_import_does_not_import_appkit(tmp_path):
    code = (
        "import sys\n"
        "import openbrowser.browser.session\n"
        "assert 'AppKit' not in sys.modules, 'AppKit imported at startup'\n"
        "print('ok')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
