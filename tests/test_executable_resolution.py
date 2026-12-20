"""Deterministic tests for the shared browser executable resolver."""

from __future__ import annotations

from pathlib import Path

from openbrowser.browser.executable_resolution import candidate_patterns, find_installed_browser_path


def _fake_binary(tmp_path: Path, *parts: str) -> Path:
    binary = tmp_path.joinpath(*parts)
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\n")
    return binary


def test_candidate_patterns_put_system_chrome_before_playwright_chromium():
    patterns = candidate_patterns(system="Darwin", playwright_browsers_path="/pw", prefer_headless_shell=False)
    assert patterns[0] == "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    assert patterns[1] == "/pw/chromium-*/chrome-mac/Chromium.app/Contents/MacOS/Chromium"


def test_candidate_patterns_prefer_headless_shell_when_requested():
    patterns = candidate_patterns(system="Linux", playwright_browsers_path="/pw", prefer_headless_shell=True)
    assert patterns[0].startswith("/pw/chromium_headless_shell-*")


def test_find_installed_browser_path_picks_sorted_highest_match(tmp_path):
    older = _fake_binary(tmp_path, "chromium-100", "chrome-mac", "Chromium.app", "Contents", "MacOS", "Chromium")
    newer = _fake_binary(tmp_path, "chromium-200", "chrome-mac", "Chromium.app", "Contents", "MacOS", "Chromium")
    allowed = {str(older), str(newer)}

    def globber(pattern: str) -> list[str]:
        return [str(older), str(newer)] if "chromium-*" in pattern else []

    result = find_installed_browser_path(
        system="Darwin",
        env={"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path)},
        globber=globber,
        exists=allowed.__contains__,
    )
    assert result == str(newer)


def test_find_installed_browser_path_prefers_headless_shell_first(tmp_path):
    shell = _fake_binary(
        tmp_path, "chromium_headless_shell-200", "chrome-headless-shell-mac-arm64", "chrome-headless-shell"
    )
    chromium = _fake_binary(tmp_path, "chromium-200", "chrome-mac", "Chromium.app", "Contents", "MacOS", "Chromium")
    allowed = {str(shell), str(chromium)}

    def globber(pattern: str) -> list[str]:
        if "chromium_headless_shell-*" in pattern:
            return [str(shell)]
        if "chromium-*" in pattern:
            return [str(chromium)]
        return []

    result = find_installed_browser_path(
        prefer_headless_shell=True,
        system="Darwin",
        env={"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path)},
        globber=globber,
        exists=allowed.__contains__,
    )
    assert result == str(shell)


def test_find_installed_browser_path_expands_windows_env_vars(tmp_path):
    binary = _fake_binary(tmp_path, "ms-playwright", "chromium-200", "chrome-win", "chrome.exe")
    seen: list[str] = []

    def globber(pattern: str) -> list[str]:
        seen.append(pattern)
        return [str(binary)]

    result = find_installed_browser_path(
        system="Windows",
        env={"LOCALAPPDATA": str(tmp_path)},
        globber=globber,
        exists=lambda value: value == str(binary),
    )
    assert result == str(binary)
    assert any(pattern.startswith(str(tmp_path)) for pattern in seen)


def test_find_installed_browser_path_returns_none_when_nothing_matches():
    assert (
        find_installed_browser_path(
            system="Linux",
            env={"PLAYWRIGHT_BROWSERS_PATH": "/nonexistent"},
            globber=lambda pattern: [],
            exists=lambda value: False,
        )
        is None
    )
