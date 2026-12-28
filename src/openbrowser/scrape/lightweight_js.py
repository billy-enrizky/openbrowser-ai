"""Native QuickJS DOM lane for JavaScript scrapes that wait for a selector.

The shipped native CLI carries a small QuickJS worker (``__scrape-worker``)
that runs same-page scripts against a compact DOM and answers a scrape request
as JSON. ``scrape_page`` tries this lane for ``wait_for`` scrapes when the
installed CLI provides it, and falls back to the browser session when the
worker is missing, disabled, or declines the page.

A worker is one long-lived child process with one request in flight at a time.
The lane never changes the result contract: any transport, protocol, or
interpreter failure returns ``None`` so the caller keeps the browser path.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Executable headers accepted for the native CLI: ELF and Mach-O (thin and fat).
_NATIVE_HEADERS = frozenset(
    {
        b"\x7fELF",
        b"\xcf\xfa\xed\xfe",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xca\xfe\xba\xbe",
    }
)

_START_TIMEOUT_SECONDS = 5.0
_SKIPPED_STDOUT_LIMIT = 200

_WORKER: _LightweightWorker | None = None
_WORKER_LOOP: asyncio.AbstractEventLoop | None = None
_DISCOVERY_DONE = False
_DISCOVERED: Path | None = None


def _is_native_executable(path: Path) -> bool:
    """Return True only for a compiled CLI binary, never a console script."""
    try:
        if not path.is_file() or not os.access(path, os.X_OK):
            return False
        with path.open("rb") as handle:
            header = handle.read(4)
    except OSError:
        return False
    return header in _NATIVE_HEADERS


def _native_binary() -> Path | None:
    """Locate the native CLI that owns the QuickJS DOM worker, if any."""
    global _DISCOVERY_DONE, _DISCOVERED
    if _DISCOVERY_DONE:
        return _DISCOVERED
    _DISCOVERY_DONE = True
    candidates: list[Path] = []
    override = os.environ.get("OPENBROWSER_NATIVE_BIN", "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    name = "openbrowser-ai.exe" if os.name == "nt" else "openbrowser-ai"
    if sys.executable:
        candidates.append(Path(sys.executable).with_name(name))
    for candidate in candidates:
        if _is_native_executable(candidate):
            _DISCOVERED = candidate
            break
    return _DISCOVERED


class _LightweightWorker:
    """One ``__scrape-worker`` child process bound to one event loop."""

    def __init__(self, binary: Path) -> None:
        self.binary = binary
        self.process: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()
        self.root: tempfile.TemporaryDirectory[str] | None = None
        self.disabled = False

    async def ensure_started(self) -> bool:
        if self.disabled:
            return False
        if self.process is not None and self.process.returncode is None:
            return True
        self.root = tempfile.TemporaryDirectory(prefix="openbrowser-lightweight-")
        root = Path(self.root.name)
        env = dict(os.environ)
        env.setdefault("OPENBROWSER_SETUP_LOGGING", "false")
        try:
            self.process = await asyncio.create_subprocess_exec(
                str(self.binary),
                "__scrape-worker",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=str(root),
                env=env,
            )
            response = await self.exchange(
                {
                    "op": "init",
                    "mode": "lightweight",
                    "engine": "auto",
                    "argv": [],
                    "profile_dir": str(root / "profile"),
                    "downloads_dir": str(root / "downloads"),
                    "config_dir": str(root),
                    "cwd": str(root),
                    "engine_pin": {},
                },
                timeout_seconds=_START_TIMEOUT_SECONDS,
            )
        except (OSError, ValueError, TimeoutError):
            await self.shutdown()
            self.disabled = True
            return False
        if not response.get("ok"):
            await self.shutdown()
            self.disabled = True
            return False
        return True

    async def exchange(self, payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
        process = self.process
        if process is None or process.stdin is None or process.stdout is None:
            raise ValueError("worker is not running")
        process.stdin.write((json.dumps(payload) + "\n").encode())
        await process.stdin.drain()
        skipped = 0
        while True:
            raw = await asyncio.wait_for(process.stdout.readline(), timeout_seconds)
            if not raw:
                raise ValueError("worker closed the pipe")
            text = raw.decode(errors="replace").strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except json.JSONDecodeError:
                skipped += 1
                if skipped > _SKIPPED_STDOUT_LIMIT:
                    raise ValueError("worker sent no protocol response") from None
                continue
            if isinstance(message, dict) and "ok" in message:
                return message

    async def shutdown(self) -> None:
        process = self.process
        self.process = None
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            with contextlib.suppress(OSError, TimeoutError):
                await process.wait()
        root = self.root
        self.root = None
        if root is not None:
            root.cleanup()

    def close_nowait(self) -> None:
        process = self.process
        self.process = None
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        root = self.root
        self.root = None
        if root is not None:
            root.cleanup()


async def lightweight_js_scrape(
    *,
    url: str,
    format: str,
    selector: str | None,
    wait_for: str,
    timeout_ms: int | None,
) -> dict[str, Any] | None:
    """Return a QuickJS DOM scrape result, or None to keep the browser path."""
    binary = _native_binary()
    if binary is None:
        return None
    global _WORKER, _WORKER_LOOP
    loop = asyncio.get_running_loop()
    if _WORKER is None or _WORKER_LOOP is not loop:
        if _WORKER is not None:
            _WORKER.close_nowait()
        _WORKER = _LightweightWorker(binary)
        _WORKER_LOOP = loop
    worker = _WORKER
    if worker.disabled:
        return None
    budget = ((timeout_ms or 30000) / 1000.0) + _START_TIMEOUT_SECONDS
    async with worker.lock:
        try:
            if not await worker.ensure_started():
                return None
            response = await worker.exchange(
                {
                    "op": "scrape",
                    "params": {
                        "url": url,
                        "format": format,
                        "selector": selector,
                        "wait_for": wait_for,
                        "timeout_ms": timeout_ms,
                        "engine": "auto",
                    },
                },
                timeout_seconds=budget,
            )
        except (OSError, ValueError, TimeoutError) as error:
            logger.debug("lightweight JS worker failed: %s", error)
            worker.disabled = True
            await worker.shutdown()
            return None
    if not response.get("ok"):
        logger.debug("lightweight JS worker declined the page: %s", response.get("error"))
        return None
    result = response.get("result")
    return result if isinstance(result, dict) else None


def reset_native_lightweight_worker() -> None:
    """Drop the cached worker and discovery result (tests and odd loops)."""
    global _WORKER, _WORKER_LOOP, _DISCOVERY_DONE, _DISCOVERED
    if _WORKER is not None:
        _WORKER.close_nowait()
    _WORKER = None
    _WORKER_LOOP = None
    _DISCOVERY_DONE = False
    _DISCOVERED = None
