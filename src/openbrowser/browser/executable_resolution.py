"""Lightweight browser executable discovery shared by launch and prelaunch.

The cold daemon bootstrap forks Chrome before ``pydantic`` and the browser
session stack import, so this module stays stdlib-only. Both
``LocalBrowserWatchdog`` and ``openbrowser.browser.prelaunch`` resolve the
binary through this single implementation so a prelaunched process is always
the executable the normal launch path would have picked.
"""

from __future__ import annotations

import glob as glob_module
import os
import platform
from collections.abc import Callable, Mapping
from pathlib import Path

Globber = Callable[[str], list[str]]
Exists = Callable[[str], bool]


def candidate_patterns(
    *,
    system: str,
    playwright_browsers_path: str | None,
    prefer_headless_shell: bool,
) -> list[str]:
    """Return browser candidates in launch-preference order for one platform."""
    if system == "Darwin":
        path = playwright_browsers_path or "~/Library/Caches/ms-playwright"
        headless_shell_patterns = [
            f"{path}/chromium_headless_shell-*/chrome-headless-shell-mac-arm64/chrome-headless-shell",
            f"{path}/chromium_headless_shell-*/chrome-headless-shell-mac-x64/chrome-headless-shell",
        ]
        patterns = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            f"{path}/chromium-*/chrome-mac/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            *headless_shell_patterns,
        ]
    elif system == "Linux":
        path = playwright_browsers_path or "~/.cache/ms-playwright"
        headless_shell_patterns = [
            f"{path}/chromium_headless_shell-*/chrome-linux64/headless_shell",
            f"{path}/chromium_headless_shell-*/chrome-linux/headless_shell",
            f"{path}/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
        ]
        patterns = [
            "/usr/bin/google-chrome-stable",
            "/usr/bin/google-chrome",
            "/usr/local/bin/google-chrome",
            f"{path}/chromium-*/chrome-linux/chrome",
            f"{path}/chromium-*/chrome-linux64/chrome",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/usr/local/bin/chromium",
            "/snap/bin/chromium",
            "/usr/bin/google-chrome-beta",
            "/usr/bin/google-chrome-dev",
            "/usr/bin/brave-browser",
            *headless_shell_patterns,
        ]
    elif system == "Windows":
        path = playwright_browsers_path or r"%LOCALAPPDATA%\ms-playwright"
        headless_shell_patterns = [
            f"{path}\\chromium_headless_shell-*\\chrome-headless-shell-win64\\chrome-headless-shell.exe",
            f"{path}\\chromium_headless_shell-*\\chrome-win\\headless_shell.exe",
        ]
        patterns = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
            r"%PROGRAMFILES%\Google\Chrome\Application\chrome.exe",
            r"%PROGRAMFILES(X86)%\Google\Chrome\Application\chrome.exe",
            f"{path}\\chromium-*\\chrome-win\\chrome.exe",
            r"C:\Program Files\Chromium\Application\chrome.exe",
            r"C:\Program Files (x86)\Chromium\Application\chrome.exe",
            r"%LOCALAPPDATA%\Chromium\Application\chrome.exe",
            r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
            r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe",
            *headless_shell_patterns,
        ]
    else:
        return []
    return [*headless_shell_patterns, *patterns] if prefer_headless_shell else patterns


def _expand_windows_variables(pattern: str, env: Mapping[str, str]) -> str:
    """Expand the Windows install-location variables the launch path supports."""
    for env_var in ("%LOCALAPPDATA%", "%PROGRAMFILES%", "%PROGRAMFILES(X86)%"):
        if env_var in pattern:
            env_key = env_var.strip("%").replace("(X86)", " (x86)")
            env_value = env.get(env_key, "")
            if env_value:
                pattern = pattern.replace(env_var, env_value)
    return pattern


def find_installed_browser_path(
    *,
    prefer_headless_shell: bool = False,
    system: str | None = None,
    env: Mapping[str, str] | None = None,
    globber: Globber | None = None,
    exists: Exists | None = None,
) -> str | None:
    """Find the browser binary the local launch path would use.

    Ordering matches ``LocalBrowserWatchdog``: an explicitly preferred
    Playwright headless shell, then system Chrome Stable, then Playwright
    Chromium, then other native browsers, then the headless-shell fallback.
    Wildcard matches are sorted so the alphanumerically highest version wins.
    Returns ``None`` when nothing is installed.
    """
    active_env = os.environ if env is None else env
    active_system = platform.system() if system is None else system
    active_glob = glob_module.glob if globber is None else globber

    def default_exists(value: str) -> bool:
        candidate = Path(value)
        return candidate.exists() and candidate.is_file()

    active_exists = default_exists if exists is None else exists
    for pattern in candidate_patterns(
        system=active_system,
        playwright_browsers_path=active_env.get("PLAYWRIGHT_BROWSERS_PATH"),
        prefer_headless_shell=prefer_headless_shell,
    ):
        expanded = str(Path(pattern).expanduser())
        if active_system == "Windows":
            expanded = _expand_windows_variables(expanded, active_env)
        if "*" in expanded:
            matches = active_glob(expanded)
            if matches:
                matches.sort()
                browser_path = matches[-1]
                if active_exists(browser_path):
                    return browser_path
        elif active_exists(expanded):
            return expanded
    return None


__all__ = ["candidate_patterns", "find_installed_browser_path"]
