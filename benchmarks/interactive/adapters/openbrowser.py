"""OpenBrowser CLI daemon adapter for the interactive benchmark."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..arms import KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT
from ..fixtures.server import BENCH_PASSWORD, BENCH_USER
from ..measurement import browser_launch_checkpoint
from ..native_provenance import (
    ENGINE_LIGHTWEIGHT,
    SCHEMA_V4,
    NativeProvenanceError,
    receipts_from_output,
    validate_receipt,
)
from .base import (
    ArmResult,
    RunContext,
    kill_pidfile,
    matched_chrome,
    processes_matching,
    run_process,
    terminate_matching,
    verify_mock_keychain,
)
from .launch_proof import LaunchProof, capture_launch_proof, proof_status, read_pid_file

HEADER = """
import asyncio
import json as _json

async def find(role=None, name=None, element_id=None, tag=None):
    summary = await browser.get_browser_state_summary(include_screenshot=False)
    for idx, node in summary.dom_state.selector_map.items():
        ax = node.ax_node
        if element_id and node.attributes.get('id') == element_id:
            return idx
        if role and ax and ax.role == role and (name is None or ax.name == name):
            return idx
        if tag and node.tag_name == tag and (name is None or (ax and ax.name == name)):
            return idx
    raise RuntimeError('element not found role=%s name=%s id=%s' % (role, name, element_id))

async def wait_js(expression, timeout=15.0, interval=0.025):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if await evaluate(expression):
            return True
        await asyncio.sleep(interval)
    raise RuntimeError('timeout waiting for: ' + expression)

async def current_tabs():
    return [(tab["target_id"], tab["url"], tab["title"]) for tab in await get_tabs()]
"""

LIGHTWEIGHT_ENV = "OPENBROWSER_LIGHTWEIGHT_INTERACTIVE"


def parse_last_json(text: str) -> dict:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return {}


def payload_lightweight(payload: object, *, surface: str) -> bool:
    """Return whether one reported payload carries a valid v4 lightweight receipt for this surface."""
    receipt = payload.get("_native_runtime") if isinstance(payload, dict) else None
    if not isinstance(receipt, dict):
        return False
    try:
        validated = validate_receipt(receipt, declared_native=False)
    except NativeProvenanceError:
        return False
    return bool(
        validated.get("schema") == SCHEMA_V4
        and validated.get("engine") == ENGINE_LIGHTWEIGHT
        and validated.get("surface") == surface
        and validated.get("native_executed") is True
    )


def text_lightweight(text: str, *, surface: str) -> bool:
    return payload_lightweight(parse_last_json(text), surface=surface)


def stdout_lightweight_receipts(stdout: str, *, surface: str, expected_count: int) -> bool:
    receipts = receipts_from_output(stdout)
    if expected_count <= 0 or len(receipts) != expected_count:
        return False
    return all(payload_lightweight({"_native_runtime": receipt}, surface=surface) for receipt in receipts)


def _wizard(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
await input_text(index=await find('textbox', 'Full name'), text='Alice Bench')
await input_text(index=await find('textbox', 'Email'), text='alice@example.com')
await click(index=await find('radio', 'Canada'))
await wait_js("!document.getElementById('province-group').hidden")
await click(index=await find('radio', 'Ontario'))
await click(index=await find('button', 'Next'))
await wait_js("!!document.getElementById('step2')")
await click(index=await find('radio', 'Pro'))
await input_text(index=await find(element_id='seats'), text='5')
await click(index=await find('button', 'Next'))
await wait_js("!!document.getElementById('step3')")
await click(index=await find('checkbox', 'I accept the terms'))
await click(index=await find('button', 'Submit'))
await wait_js("!!document.getElementById('quote')")
print(_json.dumps({{"quote": await evaluate("document.getElementById('quote').textContent")}}))
"""
    )


def _modal(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
await click(index=await find('button', 'Choose project'))
await wait_js("!document.getElementById('modal').hidden")
await send_keys(keys='Escape')
await wait_js("document.getElementById('modal').hidden")
await click(index=await find('button', 'Choose project'))
await wait_js("!document.getElementById('modal').hidden")
await input_text(index=await find(element_id='project-search'), text='Atlas')
await wait_js("[...document.querySelectorAll('#project-list [role=option]')].filter(o => !o.hidden).length === 1")
await click(index=await find('option', 'Project Atlas'))
await wait_js("document.getElementById('selected-value').textContent === 'Project Atlas'")
print(_json.dumps({{"selected": await evaluate("document.getElementById('selected-value').textContent")}}))
"""
    )


def _download(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
waiter = asyncio.create_task(wait_for_download(timeout=90))
await click(index=await find('button', 'Download report'))
outcome = await waiter
print(_json.dumps({{"download": outcome}}))
"""
    )


def _tabs(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
tabs = await get_tabs()
original = next((tab["target_id"] for tab in tabs if tab["active"]), tabs[0]["target_id"] if tabs else None)
await click(index=await find('link', 'Compare plans'))

async def open_detail():
    deadline = asyncio.get_event_loop().time() + 20
    last_error = None
    while asyncio.get_event_loop().time() < deadline:
        tabs = await current_tabs()
        detail_tabs = [tab for tab in reversed(tabs) if tab[0] != original and "/detail" in tab[1]]
        for tab in detail_tabs:
            try:
                await switch(tab_id=tab[0])
            except RuntimeError as error:
                last_error = error
                if 'closed' not in str(error).lower():
                    raise
                continue
            await asyncio.sleep(0.15)
            return tab[0]
        await asyncio.sleep(0.1)
    raise RuntimeError('detail tab did not open: %s' % last_error)

detail = await open_detail()
await wait_js("!!document.getElementById('approve')")
for attempt in range(3):
    try:
        await evaluate("document.getElementById('approve').click()")
        await wait_js("document.getElementById('approved').textContent === 'approved'", timeout=5)
        break
    except RuntimeError:
        if attempt == 2:
            raise
        detail = await open_detail()
        await wait_js("!!document.getElementById('approve')")
await switch(tab_id=original)
await wait_js("document.getElementById('status').textContent === 'approved:42'")
await close(tab_id=detail)
print(_json.dumps({{
    "status": await evaluate("document.getElementById('status').textContent"),
    "original_title": await evaluate("document.title"),
}}))
"""
    )


def _fast_wizard(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
await fill_selector('#name', 'Alice Bench')
await fill_selector('#email', 'alice@example.com')
await click_selector('#country-ca')
await wait_for_selector('#province-group:not([hidden])', timeout=15)
await click_selector('#province-on')
await click_selector('#step1-next')
await wait_for_selector('#step2', timeout=15)
await click_selector('#plan-pro')
await fill_selector('#seats', '5')
await click_selector('#step2-next')
await wait_for_selector('#step3', timeout=15)
await click_selector('#terms')
await click_selector('#submit')
await wait_for_selector('#quote', timeout=15)
print(_json.dumps({{"quote": await evaluate("document.getElementById('quote').textContent")}}))
"""
    )


def _fast_modal(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
await click_selector('#open-modal')
await wait_for_selector('#modal:not([hidden])')
await send_keys(keys='Escape')
await wait_for_selector('#modal[hidden]')
await click_selector('#open-modal')
await fill_selector('#project-search', 'Atlas')
await wait_js("[...document.querySelectorAll('#project-list [role=option]')].filter(o => !o.hidden).length === 1")
option_id = await evaluate(
    "Array.from(document.querySelectorAll('#project-list [role=option]'))"
    ".find(o => !o.hidden && o.textContent.trim() === 'Project Atlas')?.id"
)
if not option_id:
    raise RuntimeError('Project Atlas option has no stable fixture id')
await click_selector('#' + option_id)
await wait_js("document.getElementById('selected-value').textContent === 'Project Atlas'")
print(_json.dumps({{"selected": await evaluate("document.getElementById('selected-value').textContent")}}))
"""
    )


def _fast_download(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
waiter = asyncio.create_task(wait_for_download(timeout=90))
await click_selector('#download-report')
outcome = await waiter
print(_json.dumps({{"download": outcome}}))
"""
    )


def _fast_tabs(url: str) -> str:
    return (
        HEADER
        + f"""
_step_ms = {{}}

async def _time_step(name, operation):
    started = asyncio.get_running_loop().time()
    try:
        return await operation
    finally:
        _step_ms[name] = _step_ms.get(name, 0.0) + (asyncio.get_running_loop().time() - started) * 1000

await _time_step('navigate', navigate({url!r}))
tabs = await _time_step('enumerate_initial_tabs', get_tabs())
original = next((tab["target_id"] for tab in tabs if tab["active"]), tabs[0]["target_id"] if tabs else None)

async def open_detail():
    deadline = asyncio.get_event_loop().time() + 20
    last_error = None
    while asyncio.get_event_loop().time() < deadline:
        tabs = await current_tabs()
        detail_tabs = [tab for tab in reversed(tabs) if tab[0] != original and "/detail" in tab[1]]
        for tab in detail_tabs:
            try:
                await switch(tab_id=tab[0])
            except RuntimeError as error:
                last_error = error
                if 'closed' not in str(error).lower():
                    raise
                continue
            await asyncio.sleep(0.15)
            return tab[0]
        await asyncio.sleep(0.1)
    raise RuntimeError('detail tab did not open: %s' % last_error)

detail = await _time_step(
    'click_selector_and_wait_for_new_tab',
    click_selector_and_wait_for_new_tab('#compare'),
)
await _time_step('switch_to_detail', switch(tab_id=detail))
for attempt in range(3):
    try:
        # The click helper waits for the selector inside its own deadline, so
        # a separate wait_for_selector round trip is unnecessary.
        await _time_step('click_approve', click_selector('#approve', timeout=15))
        await _time_step(
            'wait_for_approval',
            wait_js("document.getElementById('approved').textContent === 'approved'", timeout=5),
        )
        break
    except RuntimeError:
        if attempt == 2:
            raise
        detail = await open_detail()
        await switch(tab_id=detail)
await _time_step('switch_to_original', switch(tab_id=original))
await _time_step(
    'wait_for_original_status',
    wait_js("document.getElementById('status').textContent === 'approved:42'"),
)
# Close the detail tab after focus returns to the original tab. The close
# action then skips focus repair because the closing target is in the
# background.
await _time_step('close_detail', close(tab_id=detail))
print(_json.dumps({{
    "status": await _time_step('read_status', evaluate("document.getElementById('status').textContent")),
    "original_title": await _time_step('read_original_title', evaluate("document.title")),
    "step_ms": {{name: round(value, 3) for name, value in _step_ms.items()}},
}}))
"""
    )


def _fast_login(url: str, state_path: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
await fill_selector('#username', {BENCH_USER!r})
await fill_selector('#password', {BENCH_PASSWORD!r})
await click_selector('#login-submit')
await wait_for_selector('#secret', timeout=15)
secret = await evaluate("document.getElementById('secret').textContent")
await browser.export_storage_state({state_path!r})
print(_json.dumps({{"secret": secret}}))
"""
    )


def _login(url: str, state_path: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
await input_text(index=await find('textbox', 'Username'), text={BENCH_USER!r})
await input_text(index=await find(element_id='password'), text={BENCH_PASSWORD!r})
await click(index=await find('button', 'Sign in'))
await wait_js("!!document.getElementById('secret')")
secret = await evaluate("document.getElementById('secret').textContent")
await browser.export_storage_state({state_path!r})
print(_json.dumps({{"secret": secret}}))
"""
    )


def _read_account(url: str) -> str:
    return (
        HEADER
        + f"""
await navigate({url!r})
await wait_js("!!document.getElementById('secret')")
print(_json.dumps({{"secret": await evaluate("document.getElementById('secret').textContent")}}))
"""
    )


def _write_config(ctx: RunContext, *, extensions: bool) -> None:
    config = {
        "browser_profile": {
            "bench": {
                "id": "bench",
                "default": True,
                "headless": True,
                "channel": "chrome",
                "window_size": {"width": 1280, "height": 800},
                "downloads_path": str(ctx.downloads),
                "wait_between_actions": 0.0,
                "args": ["--use-mock-keychain"],
                "enable_default_extensions": extensions,
            }
        },
        "llm": {"bench": {"id": "bench", "default": True}},
        "agent": {"bench": {"id": "bench", "default": True}},
    }
    if "CHROME_BIN" in os.environ:
        profile = config["browser_profile"]["bench"]
        profile["executable_path"] = matched_chrome()
        profile.pop("channel")
    if ctx.task == "auth":
        state_path = ctx.root / "storage_state.json"
        state_path.write_text('{"cookies": [], "origins": []}')
        config["browser_profile"]["bench"]["storage_state"] = str(state_path)
    ctx.config.mkdir(parents=True, exist_ok=True)
    (ctx.config / "config.json").write_text(json.dumps(config))


def _socket_path(ctx: RunContext) -> Path:
    return Path(ctx.env["OPENBROWSER_SOCKET"])


def _pid_path(ctx: RunContext) -> Path:
    socket_path = _socket_path(ctx)
    return socket_path.parent / (socket_path.stem + ".pid")


def _native_marker_path(ctx: RunContext) -> Path:
    socket_path = _socket_path(ctx)
    return socket_path.parent / (socket_path.stem + ".native.json")


def _env(ctx: RunContext) -> dict[str, str]:
    env = ctx.env
    env.update(
        {
            "OPENBROWSER_CONFIG_DIR": str(ctx.config),
            "OPENBROWSER_LOGGING_LEVEL": "result",
            "OPENBROWSER_SETUP_LOGGING": "false",
            "OPENBROWSER_HEADLESS": "true",
            "OPENBROWSER_IDLE_TIMEOUT": os.environ.get("OPENBROWSER_IDLE_TIMEOUT", "86400"),
        }
    )
    if ctx.arm in KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT:
        env[LIGHTWEIGHT_ENV] = "1"
    else:
        env.pop(LIGHTWEIGHT_ENV, None)
    return env


def lightweight_warmup_requested(ctx: RunContext, *, fast: bool) -> bool:
    """Return whether a fast arm should warm an idle native root without Chrome.

    A lightweight warmup is only valid for the in-process engine, for a fast arm, and when the caller has emitted a
    native launch spec that the warm resource lane can verify. Every other warmup path still starts Chrome and runs
    the full mock-keychain proof.
    """
    env = _env(ctx)
    return bool(
        fast
        and ctx.arm in KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT
        and env.get(LIGHTWEIGHT_ENV) == "1"
        and env.get("OPENBROWSER_NATIVE_SPEC")
    )


def _service_log_tail(path: Path, limit: int = 600) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:].strip()
    except OSError:
        return ""


def _wait_for_idle_native_service(
    ctx: RunContext,
    process: subprocess.Popen,
    log_path: Path,
    *,
    timeout: float = 10.0,
) -> None:
    """Wait until the idle native service owns its socket, PID file, and marker."""
    pid_path = _pid_path(ctx)
    socket_path = _socket_path(ctx)
    marker_path = _native_marker_path(ctx)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"openbrowser-ai __native-serve exited {process.returncode}: {_service_log_tail(log_path)}"
            )
        if pid_path.exists() and socket_path.exists() and marker_path.exists():
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                marker = None
            if read_pid_file(pid_path) == process.pid and isinstance(marker, dict) and marker.get("pid") == process.pid:
                return
        time.sleep(0.01)
    with contextlib.suppress(Exception):
        process.terminate()
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(Exception):
            process.kill()
        with contextlib.suppress(Exception):
            process.wait(timeout=2.0)
    raise RuntimeError(f"openbrowser-ai __native-serve was not ready: {_service_log_tail(log_path)}")


class OpenBrowserArm:
    name = "openbrowser"

    def __init__(
        self,
        binary: str | None = None,
        *,
        extensions: bool = False,
        fast_selectors: bool = False,
    ) -> None:
        self.binary = binary or os.environ.get("OPENBROWSER_BIN") or _default_binary()
        self.extensions = extensions
        self.fast_selectors = fast_selectors
        self.name = "openbrowser-fast" if fast_selectors else "openbrowser"
        self._result = ArmResult(ok=False)
        self._launch_proof: LaunchProof | None = None
        self._native_service_process: subprocess.Popen | None = None

    def _invoke(
        self,
        ctx: RunContext,
        code: str,
        timeout: float,
        *,
        reset_before: bool = False,
        role: str = "execute",
    ) -> tuple[int, str, str]:
        command = [self.binary, "-c", code]
        if reset_before:
            command.append("--reset-before")
        returncode, stdout, stderr, _elapsed = run_process(
            command,
            env=_env(ctx),
            timeout=timeout,
        )
        self._result.process_starts += 1
        self._result.tool_calls += 1
        self._result.invocation_roles.append(role)
        self._result.stdout += stdout
        self._result.stderr += stderr
        if returncode != 0:
            raise RuntimeError(
                f"openbrowser-ai exited {returncode}: {stderr.strip()[:2500]} stdout={stdout.strip()[:1500]}"
            )
        return returncode, stdout, stderr

    def _parse_last_json(self) -> dict:
        return parse_last_json(self._result.stdout)

    def _last_payload_lightweight(self) -> bool:
        return payload_lightweight(self._parse_last_json(), surface="cli")

    def _invocations_lightweight(self) -> bool:
        return stdout_lightweight_receipts(
            self._result.stdout,
            surface="cli",
            expected_count=len(self._result.invocation_roles),
        )

    def _keychain_profile(self, ctx: RunContext) -> str:
        return str(ctx.config / "profiles" / "daemon")

    def _server_pid(self, ctx: RunContext) -> int | None:
        return read_pid_file(_pid_path(ctx))

    def run(
        self,
        ctx: RunContext,
        *,
        cleanup: bool = True,
        restart_for_auth: bool = True,
    ) -> ArmResult:
        self._result = ArmResult(ok=False)
        _write_config(ctx, extensions=self.extensions)
        url = ctx.base_url
        proof = self._launch_proof
        if ctx.task == "auth":
            self._launch_proof = None
            proof = None
        try:
            if proof is not None:
                before = proof_status(
                    proof,
                    profile_marker=self._keychain_profile(ctx),
                    server_pid=self._server_pid(ctx),
                    context_id=None,
                )
                if before != "valid":
                    self._launch_proof = None
                    raise RuntimeError(f"launch proof invalid before task: {before}")
            if ctx.task == "wizard":
                program = _fast_wizard(url + "/wizard") if self.fast_selectors else _wizard(url + "/wizard")
                self._invoke(ctx, program, 120)
            elif ctx.task == "modal":
                program = _fast_modal(url + "/modal") if self.fast_selectors else _modal(url + "/modal")
                self._invoke(ctx, program, 120)
            elif ctx.task == "download":
                program = _fast_download(url + "/download") if self.fast_selectors else _download(url + "/download")
                self._invoke(ctx, program, 120)
            elif ctx.task == "tabs":
                program = _fast_tabs(url + "/tabs") if self.fast_selectors else _tabs(url + "/tabs")
                self._invoke(ctx, program, 120)
            elif ctx.task == "auth":
                login = _fast_login if self.fast_selectors else _login
                self._invoke(ctx, login(url + "/login", str(ctx.root / "storage_state.json")), 120, role="login")
                if restart_for_auth and not self._last_payload_lightweight():
                    browser_launch_checkpoint(self._keychain_profile(ctx))
                self._invoke(
                    ctx,
                    _read_account(url + "/account"),
                    120,
                    reset_before=restart_for_auth,
                    role="read",
                )
            else:
                raise ValueError(f"unknown task {ctx.task}")
            if proof is not None:
                after = proof_status(
                    proof,
                    profile_marker=self._keychain_profile(ctx),
                    server_pid=self._server_pid(ctx),
                    context_id=None,
                )
                if after != "valid":
                    self._launch_proof = None
                    raise RuntimeError(f"launch proof invalid after task: {after}")
                verified = True
            elif self._invocations_lightweight():
                verified = None
                self._result.keychain_status = KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT[self.name]
            else:
                verified = verify_mock_keychain(self._keychain_profile(ctx))
            self._result.keychain_verified = verified
            if verified is False:
                raise RuntimeError("OpenBrowser Chrome launched without --use-mock-keychain")
            self._result.reported = self._parse_last_json()
            self._result.ok = True
        except Exception as exc:
            self._result.ok = False
            self._result.error = str(exc)
        finally:
            if cleanup:
                self.cleanup(ctx)
        return self._result

    def warmup(self, ctx: RunContext) -> tuple[dict, float]:
        """Start the daemon and browser once and return its JSON plus wall time."""
        self._launch_proof = None
        _write_config(ctx, extensions=self.extensions)
        started = time.monotonic()
        if lightweight_warmup_requested(ctx, fast=self.fast_selectors):
            log_path = ctx.config / "native-service.log"
            env = _env(ctx)
            with log_path.open("ab") as log:
                process = subprocess.Popen(
                    [self.binary, "__native-serve"],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
            self._native_service_process = process
            _wait_for_idle_native_service(ctx, process, log_path)
            elapsed_ms = (time.monotonic() - started) * 1000.0
            return {
                "ok": True,
                "engine": "lightweight-interactive",
                "service": "native-idle",
                "keychain_verified": None,
                "keychain_status": KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT[self.name],
                "launch_proof_captured": False,
            }, elapsed_ms
        returncode, stdout, stderr, _elapsed = run_process(
            [self.binary, "warm"],
            env=_env(ctx),
            timeout=180,
        )
        elapsed_ms = (time.monotonic() - started) * 1000.0
        if returncode != 0:
            raise RuntimeError(f"openbrowser-ai warm exited {returncode}: {stderr.strip()[:600]}")
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"openbrowser-ai warm returned invalid JSON: {stdout[:600]}") from exc
        profile_marker = self._keychain_profile(ctx)
        verified = verify_mock_keychain(profile_marker)
        payload["keychain_verified"] = verified
        if verified is False:
            raise RuntimeError("OpenBrowser Chrome launched without --use-mock-keychain")
        self._launch_proof = capture_launch_proof(
            profile_marker,
            self._server_pid(ctx),
            context_id=None,
            keychain_verified=verified,
        )
        payload["launch_proof_captured"] = self._launch_proof is not None
        return payload, elapsed_ms

    def _reset_browser(self, ctx: RunContext) -> None:
        """Use the native reset command to close the browser and retain the daemon."""
        self._launch_proof = None
        returncode, stdout, stderr, _elapsed = run_process(
            [self.binary, "daemon", "reset", "--prewarm"], env=_env(ctx), timeout=60
        )
        self._result.process_starts += 1
        self._result.tool_calls += 1
        self._result.stdout += stdout
        self._result.stderr += stderr
        if returncode != 0:
            raise RuntimeError(f"openbrowser-ai daemon reset exited {returncode}: {stderr.strip()[:600]}")
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as error:
            raise RuntimeError("daemon reset returned invalid JSON") from error
        browser = payload.get("browser") if isinstance(payload, dict) else None
        if not isinstance(browser, dict) or browser.get("phase") != "stopped":
            raise RuntimeError("daemon reset did not confirm the stopped browser phase")

    def _stop_daemon(self, ctx: RunContext) -> None:
        self._launch_proof = None
        pid_file = _pid_path(ctx)
        socket_file = _socket_path(ctx)
        with contextlib.suppress(Exception):
            run_process([self.binary, "daemon", "stop"], env=_env(ctx), timeout=60)
        profile_marker = str(ctx.config / "profiles" / "daemon")
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            chrome_alive = processes_matching(profile_marker)
            if not pid_file.exists() and not socket_file.exists() and not chrome_alive:
                return
            time.sleep(0.2)
        with contextlib.suppress(Exception):
            run_process([self.binary, "daemon", "force-stop"], env=_env(ctx), timeout=30)
        kill_pidfile(pid_file)
        terminate_matching(profile_marker)
        time.sleep(0.5)

    def cleanup(self, ctx: RunContext) -> None:
        self._launch_proof = None
        with contextlib.suppress(Exception):
            run_process([self.binary, "daemon", "force-stop"], env=_env(ctx), timeout=30)
        kill_pidfile(_pid_path(ctx))
        process = self._native_service_process
        self._native_service_process = None
        if process is not None:
            if process.poll() is None:
                with contextlib.suppress(Exception):
                    process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    process.kill()
                with contextlib.suppress(Exception):
                    process.wait(timeout=2.0)
        terminate_matching(str(ctx.profile))
        terminate_matching(str(ctx.root))


def _default_binary() -> str:
    override = os.environ.get("OPENBROWSER_BIN")
    if override:
        return override
    interpreter_name = "openbrowser-ai.exe" if os.name == "nt" else "openbrowser-ai"
    interpreter_binary = Path(sys.executable).with_name(interpreter_name)
    if interpreter_binary.is_file() and os.access(interpreter_binary, os.X_OK):
        return str(interpreter_binary)
    candidates = [
        Path.home() / ".cache" / "openbrowser-interactive-bench" / "openbrowser-env" / "bin" / "openbrowser-ai",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which("openbrowser-ai")
    if found:
        return found
    raise FileNotFoundError("openbrowser-ai not found; set OPENBROWSER_BIN")
