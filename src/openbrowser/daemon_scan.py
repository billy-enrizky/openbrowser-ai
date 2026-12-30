"""Locate OpenBrowser daemon processes without importing the daemon package."""

from __future__ import annotations

import os
import sys

DAEMON_MODULE = "openbrowser.daemon.server"
DARWIN_LIBPROC_PATH = "/usr/lib/libproc.dylib"
DARWIN_LIBSYSTEM_PATH = "/usr/lib/libSystem.B.dylib"
DARWIN_PROC_ALL_PIDS = 1
DARWIN_CTL_KERN = 1
DARWIN_KERN_PROCARGS2 = 49
DARWIN_PATH_MAX = 4096
DARWIN_MAX_PROCARGS2_BYTES = 1 << 20

_DARWIN_LIBPROC = None
_DARWIN_LIBSYSTEM = None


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


def _is_python_command_name(name: str) -> bool:
    """Return True for lowercased interpreter names that can run the daemon."""
    return name.startswith("python") or name.startswith("pypy")


def is_daemon_cmdline(cmdline: object) -> bool:
    """Return True only when the interpreter itself runs the daemon module.

    Reject script paths, ``-c`` programs, and later ``-m`` arguments that are
    merely forwarded to another program.
    """
    if not isinstance(cmdline, (list, tuple)) or len(cmdline) < 3:
        return False
    arguments = [str(part) for part in cmdline]
    executable = _command_name(arguments[0])
    if not _is_python_command_name(executable):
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


def _parse_procargs2(raw: bytes) -> list[str] | None:
    """Return argv from a macOS KERN_PROCARGS2 block, or None when malformed.

    The block starts with a native-endian ``argc``, then the NUL-terminated
    executable path, zero or more padding NUL bytes, and ``argc`` NUL-terminated
    arguments. This mirrors the argv layout psutil reads on macOS.
    """
    if len(raw) < 4:
        return None
    argc = int.from_bytes(raw[:4], "little", signed=True)
    if argc < 0:
        return None
    rest = raw[4:]
    end = rest.find(b"\0")
    if end < 0:
        return None
    index = end + 1
    while index < len(rest) and rest[index] == 0:
        index += 1
    arguments: list[str] = []
    for _ in range(argc):
        end = rest.find(b"\0", index)
        if end < 0:
            return None
        arguments.append(rest[index:end].decode("utf-8", "surrogateescape"))
        index = end + 1
    return arguments


def _darwin_libproc():
    """Return the cached libproc handle, or None when it cannot load."""
    global _DARWIN_LIBPROC
    if _DARWIN_LIBPROC is None:
        import ctypes

        try:
            _DARWIN_LIBPROC = ctypes.CDLL(DARWIN_LIBPROC_PATH)
        except OSError:
            return None
    return _DARWIN_LIBPROC


def _darwin_libsystem():
    """Return the cached libSystem handle, or None when it cannot load."""
    global _DARWIN_LIBSYSTEM
    if _DARWIN_LIBSYSTEM is None:
        import ctypes

        try:
            _DARWIN_LIBSYSTEM = ctypes.CDLL(DARWIN_LIBSYSTEM_PATH)
        except OSError:
            return None
    return _DARWIN_LIBSYSTEM


def _macos_pids() -> list[int] | None:
    """Return every macOS PID from libproc, or None when it cannot answer."""
    import ctypes

    libproc = _darwin_libproc()
    if libproc is None:
        return None
    try:
        byte_count = libproc.proc_listpids(DARWIN_PROC_ALL_PIDS, 0, None, 0)
        if byte_count <= 0:
            return None
        int_size = ctypes.sizeof(ctypes.c_int)
        buffer = (ctypes.c_int * (byte_count // int_size + 1))()
        written = libproc.proc_listpids(DARWIN_PROC_ALL_PIDS, 0, buffer, ctypes.sizeof(buffer))
        if written <= 0:
            return None
    except (OSError, AttributeError, TypeError, ValueError):
        return None
    return [buffer[index] for index in range(written // int_size) if buffer[index] > 0]


def _macos_command_name(pid: int) -> str | None:
    """Return the lowercased executable name of one macOS process."""
    import ctypes

    libproc = _darwin_libproc()
    if libproc is None:
        return None
    try:
        buffer = ctypes.create_string_buffer(DARWIN_PATH_MAX)
        length = libproc.proc_pidpath(pid, buffer, DARWIN_PATH_MAX)
    except (OSError, AttributeError, TypeError, ValueError):
        return None
    if length <= 0:
        return None
    return _command_name(buffer.value.decode("utf-8", "surrogateescape"))


def _macos_proc_cmdline(pid: int) -> list[str]:
    """Return one macOS command line from KERN_PROCARGS2 using psutil's layout."""
    import ctypes

    libsystem = _darwin_libsystem()
    if libsystem is None:
        return []
    try:
        mib = (ctypes.c_int * 3)(DARWIN_CTL_KERN, DARWIN_KERN_PROCARGS2, pid)
        size = ctypes.c_size_t(0)
        if libsystem.sysctl(mib, 3, None, ctypes.byref(size), None, 0) != 0:
            return []
        if size.value <= 0 or size.value > DARWIN_MAX_PROCARGS2_BYTES:
            return []
        buffer = ctypes.create_string_buffer(size.value)
        if libsystem.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
            return []
    except (OSError, AttributeError, TypeError, ValueError):
        return []
    return _parse_procargs2(buffer.raw[: size.value]) or []


def macos_daemon_candidates() -> list[int] | None:
    """Return macOS PIDs whose command line runs the daemon module.

    Returns None when the prefilter cannot answer, so the psutil scan still
    runs on every other platform and after any libproc failure. The executable
    name filter is a superset of the interpreter check in
    ``is_daemon_cmdline``, which is then applied to the real argv.
    """
    if sys.platform != "darwin":
        return None
    pids = _macos_pids()
    if pids is None:
        return None
    candidates: list[int] = []
    for pid in pids:
        name = _macos_command_name(pid)
        if name is None or not _is_python_command_name(name):
            continue
        if is_daemon_cmdline(_macos_proc_cmdline(pid)):
            candidates.append(pid)
    return candidates
