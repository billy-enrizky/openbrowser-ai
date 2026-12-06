"""Tests for the opt-in one-process low-memory browser launch."""

from __future__ import annotations

from unittest.mock import patch

from openbrowser.browser.profile import BrowserProfile


def _profile(tmp_path, **kwargs) -> BrowserProfile:
    with patch("openbrowser.browser.profile.get_display_size", return_value=None):
        return BrowserProfile(user_data_dir=str(tmp_path / "data"), **kwargs)


def test_low_memory_adds_single_process(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOW_MEMORY", raising=False)
    args = _profile(
        tmp_path,
        headless=True,
        enable_default_extensions=False,
        low_memory=True,
    ).get_args()
    assert "--single-process" in args


def test_default_profile_keeps_multi_process(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOW_MEMORY", raising=False)
    args = _profile(tmp_path, headless=True, enable_default_extensions=False).get_args()
    assert "--single-process" not in args


def test_low_memory_needs_headless(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOW_MEMORY", raising=False)
    args = _profile(
        tmp_path,
        headless=False,
        enable_default_extensions=False,
        low_memory=True,
    ).get_args()
    assert "--single-process" not in args


def test_low_memory_skips_extension_bundle(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOW_MEMORY", raising=False)
    args = _profile(
        tmp_path,
        headless=True,
        enable_default_extensions=True,
        low_memory=True,
    ).get_args()
    assert "--single-process" not in args


def test_env_enables_low_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROWSER_LOW_MEMORY", "1")
    args = _profile(tmp_path, headless=True, enable_default_extensions=False).get_args()
    assert "--single-process" in args


def test_env_zero_overrides_profile_field(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROWSER_LOW_MEMORY", "0")
    args = _profile(
        tmp_path,
        headless=True,
        enable_default_extensions=False,
        low_memory=True,
    ).get_args()
    assert "--single-process" not in args


def test_env_shell_off_keeps_multi_process(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROWSER_LOW_MEMORY", "1")
    monkeypatch.setenv("OPENBROWSER_USE_HEADLESS_SHELL", "0")
    args = _profile(tmp_path, headless=True, enable_default_extensions=False).get_args()
    assert "--single-process" not in args


def test_explicit_executable_keeps_multi_process(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROWSER_LOW_MEMORY", "1")
    args = _profile(
        tmp_path,
        headless=True,
        enable_default_extensions=False,
        executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ).get_args()
    assert "--single-process" not in args
