"""Route catchable termination signals into the MCP shutdown path."""

from __future__ import annotations

import asyncio
import contextlib
import signal
from collections.abc import Callable


def install_signal_shutdown(callback: Callable[[signal.Signals], object]) -> list[signal.Signals]:
    """Install SIGTERM, SIGHUP, and SIGINT handlers on the running loop.

    Returns the signals that were installed. Platforms without one of these
    signals, and non-main threads where add_signal_handler is unavailable, are
    skipped rather than failing startup.
    """
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            loop.add_signal_handler(signum, callback, signum)
        except (NotImplementedError, RuntimeError):
            continue
        installed.append(signum)
    return installed


def remove_signal_shutdown(signals: list[signal.Signals]) -> None:
    """Remove handlers installed by install_signal_shutdown."""
    loop = asyncio.get_running_loop()
    for signum in signals:
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.remove_signal_handler(signum)
