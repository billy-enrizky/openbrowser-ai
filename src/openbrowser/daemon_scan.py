"""Locate OpenBrowser daemon processes without importing the daemon package."""

from __future__ import annotations

import os
import sys

DAEMON_MODULE = "openbrowser.daemon.server"


def _command_name(command: str) -> str:
    """Return the lowercased executable name matching ``pathlib.Path(command).name``."""
    if os.name == "nt":
        _, command = os.path.splitdrive(command)
        parts = command.replace("\\", "/").split("/")
    else:
        parts = command.split("/")
    while parts and parts[-1] in ("", "."):
        parts.pop()
    return parts[-1].lower() if parts else ""


def _parse_cmdline(raw: bytes) -> list[str]:
    """Return command line parts using the same rules as psutil."""
    if not raw:
        return []
    data = raw.decode("utf-8", "surrogateescape")
    separator = "\x00" if data.endswith("\x00") else " "
    if data.endswith(separator):
        data = data[:-1]
    parts = data.split(separator)
    # Some processes replace their cmdline with space-separated text while the
    # block still ends with a null byte, so mirror psutil's fallback.
    if separator == "\x00" and len(parts) == 1 and " " in data:
        parts = data.split(" ")
    return parts


def _proc_cmdline(pid: int, root: str = "/proc") -> list[str]:
    """Return one Linux command line using the same rules as psutil."""
    try:
        with open(f"{root}/{pid}/cmdline", "rb") as handle:
            raw = handle.read()
    except OSError:
        return []
    return _parse_cmdline(raw)


def is_daemon_cmdline(cmdline: object) -> bool:
    """Return True only when the interpreter itself runs the daemon module.

    Reject script paths, ``-c`` programs, and later ``-m`` arguments that are
    merely forwarded to another program.
    """
    if not isinstance(cmdline, (list, tuple)) or len(cmdline) < 3:
        return False
    arguments = [str(part) for part in cmdline]
    executable = _command_name(arguments[0])
    if not (executable.startswith("python") or executable.startswith("pypy")):
        return False
    for index in range(1, len(arguments) - 1):
        argument = arguments[index]
        if argument == "-c":
            return False
        if argument == "-m":
            return arguments[index + 1] == DAEMON_MODULE
        if not argument.startswith("-"):
            # A script path selects the program before any later -m option.
            return False
    return False


def linux_daemon_candidates(root: str = "/proc") -> list[int] | None:
    """Return Linux PIDs whose /proc command line runs the daemon module.

    Returns None when the /proc prefilter cannot answer, so the psutil scan
    still runs on every other platform and mount.
    """
    if not sys.platform.startswith("linux") or not os.path.isdir(root):
        return None
    try:
        names = os.listdir(root)
    except OSError:
        return None
    candidates: list[int] = []
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if is_daemon_cmdline(_proc_cmdline(pid, root)):
            candidates.append(pid)
    return candidates
