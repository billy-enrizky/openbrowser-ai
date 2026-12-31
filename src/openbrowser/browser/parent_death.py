"""Parent-death protection for locally launched Chromium processes.

The MCP server owns its Chrome tree. Catchable signals go through the normal
shutdown path, but SIGKILL cannot run Python cleanup. On Linux, set
PR_SET_PDEATHSIG in the child before exec so the kernel sends SIGKILL when the
launching thread exits. On every platform, also close the fork/exec race by
checking that the expected parent is still alive before exec.

``ctypes`` is imported lazily on Linux only, in the parent process when the
preexec function is built, so macOS and Windows launches never load ctypes and
the forked child never imports anything.
"""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Callable
from typing import Any

_PR_SET_PDEATHSIG = 1
_libc: Any | None = None
_libc_loaded = False


def _linux_libc() -> Any | None:
    """Load libc once on Linux, in the parent process before any fork."""
    global _libc, _libc_loaded
    if _libc_loaded:
        return _libc
    if sys.platform.startswith("linux"):
        import ctypes

        libc: Any | None = ctypes.CDLL(None, use_errno=True)
    else:
        libc = None
    _libc = libc
    _libc_loaded = True
    return libc


def parent_death_preexec(expected_parent_pid: int | None = None) -> Callable[[], None] | None:
    """Return a preexec function that ties the child lifetime to this process.

    The returned function runs in the forked child before exec. It only uses
    async-signal-safe operations: one prctl call, getppid, write, and _exit.
    """
    if os.name != "posix":
        return None
    parent_pid = os.getpid() if expected_parent_pid is None else expected_parent_pid
    libc = _linux_libc()

    def _preexec() -> None:
        if libc is not None:
            result = libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
            if result != 0:
                os.write(2, b"openbrowser: prctl(PR_SET_PDEATHSIG) failed\n")
                os._exit(127)
        if os.getppid() != parent_pid:
            os._exit(1)

    return _preexec
