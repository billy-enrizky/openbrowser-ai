"""Parent-death protection for locally launched Chromium processes.

The MCP server owns its Chrome tree. Catchable signals go through the normal
shutdown path, but SIGKILL cannot run Python cleanup. On Linux, set
PR_SET_PDEATHSIG in the child before exec so the kernel sends SIGKILL when the
launching thread exits. On every platform, also close the fork/exec race by
checking that the expected parent is still alive before exec.
"""

from __future__ import annotations

import ctypes
import os
import signal
import sys
from collections.abc import Callable

_PR_SET_PDEATHSIG = 1
_libc = ctypes.CDLL(None, use_errno=True) if sys.platform.startswith("linux") else None


def parent_death_preexec(expected_parent_pid: int | None = None) -> Callable[[], None] | None:
    """Return a preexec function that ties the child lifetime to this process.

    The returned function runs in the forked child before exec. It only uses
    async-signal-safe operations: one prctl call, getppid, write, and _exit.
    """
    if os.name != "posix":
        return None
    parent_pid = os.getpid() if expected_parent_pid is None else expected_parent_pid

    def _preexec() -> None:
        if _libc is not None:
            result = _libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
            if result != 0:
                os.write(2, b"openbrowser: prctl(PR_SET_PDEATHSIG) failed\n")
                os._exit(127)
        if os.getppid() != parent_pid:
            os._exit(1)

    return _preexec
