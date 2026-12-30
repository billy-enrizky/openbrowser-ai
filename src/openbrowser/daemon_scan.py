"""Locate OpenBrowser daemon processes without importing the daemon package."""

from __future__ import annotations

import os
import sys

DAEMON_MODULE = "openbrowser.daemon.server"
DARWIN_LIBSYSTEM_PATH = "/usr/lib/libSystem.B.dylib"
DARWIN_CTL_KERN = 1
DARWIN_KERN_PROC = 14
DARWIN_KERN_PROC_ALL = 0
DARWIN_KERN_PROCARGS2 = 49
DARWIN_KINFO_PROC_SIZE = 648
DARWIN_KINFO_PID_OFFSET = 40
DARWIN_KINFO_COMM_OFFSET = 243
DARWIN_KINFO_COMM_SIZE = 17
DARWIN_MAX_PROC_TABLE_BYTES = 64 << 20
DARWIN_MAX_PROCARGS2_BYTES = 1 << 20

_DARWIN_LIBSYSTEM = None
_DARWIN_RUNTIME = None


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


def _darwin_runtime():
    """Return the minimal ``_ctypes`` wrapper and C types used by sysctl, or None."""
    global _DARWIN_RUNTIME
    if _DARWIN_RUNTIME is None:
        try:
            import _ctypes
        except ImportError:
            return None

        class c_int(_ctypes._SimpleCData):
            _type_ = "i"

        class c_uint(_ctypes._SimpleCData):
            _type_ = "I"

        class c_ulong(_ctypes._SimpleCData):
            _type_ = "L"

        class c_ulonglong(_ctypes._SimpleCData):
            _type_ = "Q"

        class c_char(_ctypes._SimpleCData):
            _type_ = "c"

        pointer_size = 8 if sys.maxsize > 2**32 else 4
        for candidate in (c_uint, c_ulong, c_ulonglong):
            if _ctypes.sizeof(candidate) == pointer_size:
                c_size_t = candidate
                break
        else:
            return None
        _DARWIN_RUNTIME = (_ctypes, c_int, c_size_t, c_char)
    return _DARWIN_RUNTIME


class _DarwinSysctl:
    """Call libSystem ``sysctl`` through ``_ctypes`` without importing ``ctypes``."""

    __slots__ = ("_address", "_call")

    def __init__(self, call, address: int) -> None:
        self._call = call
        self._address = address

    def sysctl(self, mib, namelen, oldp, oldlenp, newp, newlen) -> int:
        return self._call(self._address, (mib, namelen, oldp, oldlenp, newp, newlen))


def _darwin_libsystem():
    """Return the cached libSystem sysctl caller, or None when it cannot load."""
    global _DARWIN_LIBSYSTEM
    if _DARWIN_LIBSYSTEM is None:
        runtime = _darwin_runtime()
        if runtime is None:
            return None
        _ctypes = runtime[0]
        try:
            handle = _ctypes.dlopen(DARWIN_LIBSYSTEM_PATH, _ctypes.RTLD_LOCAL)
            address = _ctypes.dlsym(handle, "sysctl")
            call = _ctypes.call_cdeclfunction
        except (OSError, AttributeError):
            return None
        _DARWIN_LIBSYSTEM = _DarwinSysctl(call, address)
    return _DARWIN_LIBSYSTEM


def _valid_proc_table_size(size: int) -> bool:
    """Return True for a complete KERN_PROC_ALL kinfo_proc table length."""
    return DARWIN_KINFO_PROC_SIZE <= size <= DARWIN_MAX_PROC_TABLE_BYTES and size % DARWIN_KINFO_PROC_SIZE == 0


def _macos_python_pids() -> list[int] | None:
    """Return macOS PIDs whose kernel comm starts with python or pypy.

    One ``KERN_PROC_ALL`` sysctl fetches the process table. A PID that exits
    before the fetch shortens the returned table; a growth between the size
    probe and the fetch is retried once. Malformed or unreadable tables return
    ``None`` so the psutil fallback still runs.
    """
    runtime = _darwin_runtime()
    libsystem = _darwin_libsystem()
    if runtime is None or libsystem is None:
        return None
    _ctypes, c_int, c_size_t, c_char = runtime
    try:
        mib = (c_int * 3)(DARWIN_CTL_KERN, DARWIN_KERN_PROC, DARWIN_KERN_PROC_ALL)
        size = c_size_t(0)
        if libsystem.sysctl(mib, 3, None, _ctypes.byref(size), None, 0) != 0:
            return None
        if not _valid_proc_table_size(size.value):
            return None
        raw: memoryview | None = None
        for _attempt in range(2):
            buffer = (c_char * size.value)()
            requested = c_size_t(size.value)
            status = libsystem.sysctl(mib, 3, buffer, _ctypes.byref(requested), None, 0)
            actual = requested.value
            if not _valid_proc_table_size(actual):
                return None
            if status == 0:
                if actual > size.value:
                    return None
                raw = memoryview(buffer).cast("B")[:actual]
                break
            if actual <= size.value:
                return None
            size = c_size_t(actual)
        if raw is None:
            return None
    except (OSError, AttributeError, TypeError, ValueError, OverflowError):
        return None

    pids: list[int] = []
    for offset in range(0, actual, DARWIN_KINFO_PROC_SIZE):
        comm_offset = offset + DARWIN_KINFO_COMM_OFFSET
        # python* and pypy* both start with p or P; skip the decode otherwise.
        if raw[comm_offset] not in (0x70, 0x50):
            continue
        comm = bytes(raw[comm_offset : comm_offset + DARWIN_KINFO_COMM_SIZE])
        nul = comm.find(b"\0")
        if nul >= 0:
            comm = comm[:nul]
        name = comm.decode("utf-8", "surrogateescape").lower()
        if not _is_python_command_name(name):
            continue
        pid_offset = offset + DARWIN_KINFO_PID_OFFSET
        pid = int.from_bytes(raw[pid_offset : pid_offset + 4], "little", signed=True)
        if pid > 0:
            pids.append(pid)
    return pids


def _macos_proc_cmdline(pid: int) -> list[str]:
    """Return one macOS command line from KERN_PROCARGS2 using psutil's layout."""
    runtime = _darwin_runtime()
    libsystem = _darwin_libsystem()
    if runtime is None or libsystem is None:
        return []
    _ctypes, c_int, c_size_t, c_char = runtime
    try:
        mib = (c_int * 3)(DARWIN_CTL_KERN, DARWIN_KERN_PROCARGS2, pid)
        size = c_size_t(0)
        if libsystem.sysctl(mib, 3, None, _ctypes.byref(size), None, 0) != 0:
            return []
        if size.value <= 0 or size.value > DARWIN_MAX_PROCARGS2_BYTES:
            return []
        buffer = (c_char * size.value)()
        if libsystem.sysctl(mib, 3, buffer, _ctypes.byref(size), None, 0) != 0:
            return []
    except (OSError, AttributeError, TypeError, ValueError):
        return []
    return _parse_procargs2(buffer.raw[: size.value]) or []


def macos_daemon_candidates() -> list[int] | None:
    """Return macOS PIDs whose command line runs the daemon module.

    Returns None when the prefilter cannot answer, so the psutil scan still
    runs on every other platform and after any KERN_PROC_ALL failure. The
    kernel ``p_comm`` name filter is a superset of the interpreter check in
    ``is_daemon_cmdline``, which is then applied to the real argv.
    """
    if sys.platform != "darwin":
        return None
    pids = _macos_python_pids()
    if pids is None:
        return None
    candidates: list[int] = []
    for pid in pids:
        if is_daemon_cmdline(_macos_proc_cmdline(pid)):
            candidates.append(pid)
    return candidates
