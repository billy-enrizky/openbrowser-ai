"""Own the ego lite desktop app for benchmark arms.

ego lite is a visible desktop app. These helpers terminate any existing
instance, launch the app binary as a child of the calling process, and stop
only the process this harness started. The app has no headless mode.
"""

from __future__ import annotations

import contextlib
import os
import plistlib
import subprocess
import time
from pathlib import Path

import psutil

APP_PATH = "/Applications/ego lite.app/Contents/MacOS/ego lite"
APP_BUNDLE = Path("/Applications/ego lite.app")
# Onboarding is completed once on the host. A fresh install can opt into the
# suppression flag with EGO_BROWSER_SKIP_ONBOARDING=1, but the normal
# onboarded launch is the faithful comparator default.
LAUNCH_ARGS = ("--skip-onboarding",) if os.environ.get("EGO_BROWSER_SKIP_ONBOARDING") == "1" else ()


def app_version() -> str:
    """Return the installed ego lite bundle version without launching it."""
    try:
        with (APP_BUNDLE / "Contents" / "Info.plist").open("rb") as handle:
            data = plistlib.load(handle)
    except (OSError, plistlib.InvalidFileException):
        return ""
    value = data.get("CFBundleShortVersionString") if isinstance(data, dict) else None
    return str(value) if value else ""


def app_pids() -> list[int]:
    pids: list[int] = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = " ".join(process.info.get("cmdline") or [])
        except psutil.Error:
            continue
        if APP_PATH in cmdline:
            pids.append(int(process.info["pid"]))
    return pids


def terminate_existing(timeout: float = 30.0) -> None:
    for pid in app_pids():
        with contextlib.suppress(psutil.Error, OSError):
            psutil.Process(pid).terminate()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not app_pids():
            return
        time.sleep(0.25)
    for pid in app_pids():
        with contextlib.suppress(psutil.Error, OSError):
            psutil.Process(pid).kill()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and app_pids():
        time.sleep(0.25)
    if app_pids():
        raise RuntimeError("existing ego lite app did not stop")


def launch(timeout: float = 30.0) -> subprocess.Popen[bytes]:
    if not Path(APP_PATH).is_file():
        raise FileNotFoundError(f"ego lite app is missing at {APP_PATH}")
    terminate_existing(timeout=timeout)
    return subprocess.Popen(
        [APP_PATH, *LAUNCH_ARGS],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def stop(process: subprocess.Popen[bytes] | None, timeout: float = 30.0) -> None:
    if process is None:
        return
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError, OSError):
            process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=timeout)
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError, OSError):
            process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)


def cli_pids(binary: str) -> list[int]:
    pids: list[int] = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = " ".join(process.info.get("cmdline") or [])
        except psutil.Error:
            continue
        if binary in cmdline and os.path.basename(binary) in cmdline:
            pids.append(int(process.info["pid"]))
    return pids


def terminate_cli(binary: str, timeout: float = 10.0) -> None:
    pids = cli_pids(binary)
    for pid in pids:
        with contextlib.suppress(psutil.Error, OSError):
            psutil.Process(pid).terminate()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        live = [pid for pid in cli_pids(binary) if pid in pids]
        if not live:
            return
        time.sleep(0.2)
    for pid in cli_pids(binary):
        with contextlib.suppress(psutil.Error, OSError):
            psutil.Process(pid).kill()
