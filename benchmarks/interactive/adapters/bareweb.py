"""bareweb 0.1.0 arm for the interactive benchmark.

bareweb runs one JSON-lines agent session per arm invocation over stdin/stdout
(``bareweb --headless --agent``). Cold lanes start one session per task; the
warm lane keeps one session open. bareweb ships its own engine and has no
Chrome or OS keychain involvement.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
from pathlib import Path

from ..arms import KEYCHAIN_NOT_APPLICABLE_NON_CHROMIUM
from ..fixtures.server import BENCH_PASSWORD, BENCH_USER
from .base import ArmResult, RunContext, terminate_matching

VERSION = "0.1.0"
DEFAULT_BINARY = (
    Path.home() / ".cache" / "openbrowser-interactive-bench" / "bareweb-e1a8ffee" / "target" / "release" / "bareweb"
)
BINARY = os.environ.get("BAREWEB_BIN", str(DEFAULT_BINARY))
KEYCHAIN_STATUS = KEYCHAIN_NOT_APPLICABLE_NON_CHROMIUM["bareweb"]

ESCAPE_EXPRESSION = (
    "var e = new Event('keydown'); Object.defineProperty(e, 'key', {value: 'Escape'}); "
    "document.dispatchEvent(e); 'sent'"
)
OPTION_EXPRESSION = (
    "var hit = Array.from(document.querySelectorAll('[role=option]')).find("
    "function (node) { return node.textContent.trim() === 'Project Atlas'; }); "
    "hit ? hit.id : ''"
)


class BarewebError(RuntimeError):
    def __init__(self, method: str, code: str, message: str) -> None:
        super().__init__(f"bareweb {method} failed: {code}: {message}")
        self.method = method
        self.code = code
        self.message = message


class BarewebSession:
    """Newline-delimited JSON-RPC client for one ``bareweb --agent`` process."""

    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.command = command
        self.timeout = timeout
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
            text=True,
            bufsize=1,
        )
        self._next_id = 0
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, dict]] = {}
        self._closed = False
        self.stderr_lines: list[str] = []
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_reader.start()

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            message_id = message.get("id")
            if message_id is None:
                continue
            with self._lock:
                entry = self._pending.get(int(message_id))
            if entry is not None:
                event, slot = entry
                slot["message"] = message
                event.set()

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.stderr_lines.append(line.rstrip("\n"))

    def request(self, method: str, params: dict | None = None, *, timeout: float | None = None) -> dict:
        if self._closed:
            raise BarewebError(method, "closed", "session is closed")
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            event = threading.Event()
            slot: dict = {}
            self._pending[request_id] = (event, slot)
        payload = {"id": request_id, "method": method, "params": params or {}}
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.process.stdin.flush()
        if not event.wait(timeout or self.timeout):
            with self._lock:
                self._pending.pop(request_id, None)
            raise BarewebError(method, "timeout", f"no response after {timeout or self.timeout}s")
        with self._lock:
            self._pending.pop(request_id, None)
        message = slot.get("message", {})
        if not message.get("ok"):
            error = message.get("error") or {}
            raise BarewebError(
                method,
                str(error.get("code", "unknown")),
                str(error.get("message", "unknown error")),
            )
        result = message.get("result")
        return result if isinstance(result, dict) else {}

    def close(self) -> None:
        self._closed = True
        with contextlib.suppress(OSError):
            if self.process.stdin:
                self.process.stdin.close()
        try:
            self.process.terminate()
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            with contextlib.suppress(OSError):
                self.process.kill()
        for thread in (self._reader, self._stderr_reader):
            thread.join(timeout=2)


class BarewebArm:
    name = "bareweb"

    def __init__(self, binary: str | None = None) -> None:
        self.binary = str(binary or os.environ.get("BAREWEB_BIN") or BINARY)
        self.browser_version = ""
        self._session: BarewebSession | None = None
        self._warm = False
        self._result = ArmResult(ok=False)

    # -- lifecycle --------------------------------------------------------
    def _command(self) -> list[str]:
        return [
            self.binary,
            "--headless",
            "--agent",
            "--profile",
            "compat",
            "--js",
            "--viewport",
            "1280x800",
        ]

    def _open(self, ctx: RunContext) -> BarewebSession:
        if self._session is None:
            self._session = BarewebSession(self._command(), env=ctx.env, cwd=str(ctx.root))
            self._result.process_starts += 1
        return self._session

    def _call(self, ctx: RunContext, method: str, **params) -> dict:
        session = self._open(ctx)
        self._result.tool_calls += 1
        return session.request(method, params)

    def _eval(self, ctx: RunContext, expression: str) -> str:
        result = self._call(ctx, "eval", code=expression)
        return str(result.get("result", ""))

    @staticmethod
    def _base(ctx: RunContext) -> str:
        return ctx.base_url.rstrip("/")

    def _version(self) -> str:
        if self.browser_version:
            return self.browser_version
        try:
            completed = subprocess.run(
                [self.binary, "--version"], capture_output=True, text=True, timeout=15, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        if completed.returncode == 0:
            self.browser_version = (completed.stdout.strip() or completed.stderr.strip()).splitlines()[0]
        return self.browser_version

    # -- tasks ------------------------------------------------------------
    def _task_wizard(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call(ctx, "navigate", url=f"{base}/wizard")
        self._call(ctx, "fill", selector="#name", value="Alice Bench")
        self._call(ctx, "fill", selector="#email", value="alice@example.com")
        self._call(ctx, "click", selector="#country-ca")
        self._call(ctx, "click", selector="#province-on")
        step = self._call(ctx, "click", selector="#step1-next")
        if not str(step.get("url", "")).endswith("/wizard/step1"):
            raise RuntimeError(
                "wizard step 1 did not submit: the page's submit guard stayed on "
                f"{step.get('url', '')!r} (bareweb does not implement the :checked selector)"
            )
        self._call(ctx, "click", selector="#plan-pro")
        self._call(ctx, "fill", selector="#seats", value="5")
        self._call(ctx, "click", selector="#step2-next")
        self._call(ctx, "click", selector="#terms")
        self._call(ctx, "click", selector="#submit")
        quote = self._eval(ctx, "document.querySelector('#quote').textContent")
        self._result.reported = {"quote": quote}

    def _task_modal(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call(ctx, "navigate", url=f"{base}/modal")
        self._call(ctx, "click", selector="#open-modal")
        self._call(ctx, "eval", code=ESCAPE_EXPRESSION)
        self._call(ctx, "click", selector="#open-modal")
        self._call(ctx, "fill", selector="#project-search", value="Atlas")
        self._call(ctx, "wait_timers", ms=300)
        option = self._eval(ctx, OPTION_EXPRESSION)
        if not option:
            raise RuntimeError("modal filter did not reveal the Project Atlas option")
        self._call(ctx, "click", selector=f"#{option}")
        selected = self._eval(ctx, "document.querySelector('#selected-value').textContent")
        self._result.reported = {"selected": selected}

    def _task_download(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call(ctx, "navigate", url=f"{base}/download")
        self._call(ctx, "click", selector="#download-report")
        status = self._eval(ctx, "document.querySelector('#download-status').textContent")
        self._result.reported = {"status": status}
        files = [path for path in ctx.downloads.rglob("*") if path.is_file()]
        if not files:
            raise RuntimeError(
                "bareweb has no download destination: the click set #download-status="
                f"{status!r} and no file was written (its agent session is in-memory only)"
            )

    def _task_tabs(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call(ctx, "navigate", url=f"{base}/tabs")
        result = self._call(ctx, "click", selector="#compare")
        raise RuntimeError(
            "bareweb has no tab control: clicking Compare plans replaced the current document with "
            f"{result.get('url', '')!r} instead of opening a second tab"
        )

    def _task_auth(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call(ctx, "navigate", url=f"{base}/login")
        self._call(ctx, "fill", selector="#username", value=BENCH_USER)
        self._call(ctx, "fill", selector="#password", value=BENCH_PASSWORD)
        self._call(ctx, "submit", selector="#login")
        phase1 = self._eval(
            ctx, "document.querySelector('#secret') ? document.querySelector('#secret').textContent : ''"
        )
        self._result.reported = {"phase1_secret": phase1}
        session = self._session
        self._session = None
        if session is not None:
            session.close()
        self._session = BarewebSession(self._command(), env=ctx.env, cwd=str(ctx.root))
        self._result.process_starts += 1
        self._result.tool_calls += 1
        account = self._session.request("navigate", {"url": f"{base}/account"})
        self._result.reported["account_status"] = account.get("status")
        scope = self._eval(
            ctx, "document.querySelector('#secret') ? document.querySelector('#secret').textContent : ''"
        )
        self._result.reported["secret"] = scope
        if str(scope) != str(phase1) or not scope:
            raise RuntimeError(
                "auth restart: the restarted bareweb session lost its in-memory cookie "
                f"(/account answered {account.get('status')}, secret={scope!r})"
            )

    # -- lifecycle --------------------------------------------------------
    def warmup(self, ctx: RunContext) -> tuple[dict, float]:
        import time

        started = time.monotonic()
        self._result = ArmResult(ok=False)
        self.browser_version = self._version()
        self._open(ctx)
        self._warm = True
        elapsed_ms = (time.monotonic() - started) * 1000.0
        payload = {
            "browser_version": self.browser_version,
            "transport": "jsonl-agent",
            "keychain_status": KEYCHAIN_STATUS,
        }
        self._result = ArmResult(ok=False)
        return payload, elapsed_ms

    def run(self, ctx: RunContext, *, cleanup: bool = True) -> ArmResult:
        self._result = ArmResult(ok=False, keychain_status=KEYCHAIN_STATUS)
        try:
            if not self.browser_version:
                self.browser_version = self._version()
            self._result.browser_version = self.browser_version
            if ctx.task == "wizard":
                self._task_wizard(ctx)
            elif ctx.task == "modal":
                self._task_modal(ctx)
            elif ctx.task == "download":
                self._task_download(ctx)
            elif ctx.task == "tabs":
                self._task_tabs(ctx)
            elif ctx.task == "auth":
                if self._warm:
                    raise RuntimeError("auth belongs to the cold lane because it restarts the browser")
                self._task_auth(ctx)
            else:
                raise ValueError(f"unknown task {ctx.task}")
            self._result.ok = True
        except Exception as exc:
            self._result.ok = False
            self._result.error = str(exc)
        finally:
            if cleanup:
                self.cleanup(ctx)
        return self._result

    def cleanup(self, ctx: RunContext) -> None:
        session = self._session
        self._session = None
        if session is not None:
            with contextlib.suppress(Exception):
                session.close()
        self._warm = False
        terminate_matching(str(ctx.root))
