"""Drive the ego lite desktop app through its ego-browser CLI.

ego lite has no headless mode, so the app runs visible. The arm owns the app
process between warmup and cleanup, which keeps its process tree inside the
benchmark worker boundary. Auth restarts the app through its normal launcher,
matching the product's own resume path.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from pathlib import Path

from benchmarks import ego_lite_app

from ..arms import KEYCHAIN_NOT_APPLICABLE
from . import ego_lite_tasks
from .base import ArmResult, RunContext

DEFAULT_BINARY = str(Path.home() / ".local" / "bin" / "ego-browser")


class EgoLiteArm:
    name = "ego-lite"

    def __init__(self, binary: str | None = None, *, auto_start: bool = True) -> None:
        self.binary = binary or os.environ.get("EGO_BROWSER_BIN") or DEFAULT_BINARY
        self._auto_start = auto_start
        self.browser_version = f"ego lite {ego_lite_app.app_version()}".strip()
        self.app: subprocess.Popen[bytes] | None = None
        self._result = ArmResult(ok=False)

    @property
    def app_pid(self) -> int | None:
        if self.app is not None and self.app.poll() is None:
            return self.app.pid
        return None

    def warmup(self, ctx: RunContext) -> tuple[dict, float]:
        started = time.monotonic()
        self.app = ego_lite_app.launch()
        ready_ms = ego_lite_tasks.wait_ready(self.binary)
        payload = {
            "surface": "ego-browser CLI to the visible ego lite app",
            "browser_version": self.browser_version,
            "headless": False,
            "headless_available": False,
            "app_pid": self.app.pid if self.app is not None else None,
            "ready_ms": ready_ms,
            "launch_args": list(ego_lite_app.LAUNCH_ARGS),
        }
        return payload, (time.monotonic() - started) * 1000.0

    def run(self, ctx: RunContext, *, cleanup: bool = True) -> ArmResult:
        self._result = ArmResult(ok=False)
        out = ctx.root / f"ego-lite-receipt-{ctx.task}-s{ctx.sample}.json"
        arguments = [
            "--task",
            ctx.task,
            "--base-url",
            ctx.base_url,
            "--downloads",
            str(ctx.downloads),
            "--sample",
            str(ctx.sample),
            "--out",
            str(out),
        ]
        if ctx.task == "auth":
            arguments.append("--restart-app")
        try:
            if self._auto_start and (self.app is None or self.app.poll() is not None):
                self.app = ego_lite_app.launch()
                ego_lite_tasks.wait_ready(self.binary)
            code = ego_lite_tasks.main(arguments)
            receipt = json.loads(out.read_text(encoding="utf-8"))
            self._result = ArmResult(
                ok=code == 0,
                stdout=json.dumps(receipt, ensure_ascii=False),
                reported={**(receipt.get("reported") or {}), "memory": receipt.get("memory") or {}},
                tool_calls=1,
                process_starts=1,
                error="" if code == 0 else "; ".join(receipt.get("failures") or []),
                browser_version=self.browser_version,
                keychain_status=KEYCHAIN_NOT_APPLICABLE,
            )
        except Exception as error:
            self._result = ArmResult(
                ok=False,
                error=f"{type(error).__name__}: {error}",
                browser_version=self.browser_version,
            )
        finally:
            if cleanup:
                self.cleanup(ctx)
        return self._result

    def cleanup(self, ctx: RunContext) -> None:
        app = self.app
        self.app = None
        ego_lite_app.stop(app)
        with contextlib.suppress(Exception):
            ego_lite_app.terminate_existing(timeout=10.0)
        with contextlib.suppress(Exception):
            ego_lite_app.terminate_cli(self.binary)
