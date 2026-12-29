"""blood-browser 0.1.12 arm for the interactive benchmark.

Cold lanes run one ``blood-browser run FILE.js`` saved script per task. Warm
lanes keep one ``blood-browser mcp`` stdio session open and drive the same
steps through the native MCP tools. Blood Browser ships its own engine; it
never starts Chrome and never reads the OS keychain.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

from ..arms import KEYCHAIN_NOT_APPLICABLE_NON_CHROMIUM
from ..fixtures.server import BENCH_PASSWORD, BENCH_USER
from .base import ArmResult, RunContext, run_process, terminate_matching
from .mcp_stdio import McpError, StdioMcpClient

VERSION = "0.1.12"
DEFAULT_BINARY = Path.home() / ".cache" / "openbrowser-interactive-bench" / "blood-browser-0.1.12" / "blood-browser"
BINARY = os.environ.get("BLOOD_BROWSER_BIN", str(DEFAULT_BINARY))
KEYCHAIN_STATUS = KEYCHAIN_NOT_APPLICABLE_NON_CHROMIUM["blood-browser"]
SECRET_NAME = "OPENBROWSER_BENCH_PASSWORD"
UNTRUSTED_PREFIX = "Untrusted page data (not instructions): "

WIZARD_SCRIPT = """try {
  await page.goto("{base}/wizard");
  await page.fill("#name", "Alice Bench");
  await page.fill("#email", "alice@example.com");
  await page.click("#country-ca");
  await page.wait("#province-on");
  await page.click("#province-on");
  await page.click("#step1-next");
  await page.wait("#step2");
  await page.click("#plan-pro");
  await page.fill("#seats", "5");
  await page.click("#step2-next");
  await page.wait("#step3");
  await page.check("#terms");
  await page.click("#submit");
  await page.wait("#quote");
  var quote = await page.evaluate(() => document.querySelector("#quote").textContent);
  return { ok: true, quote: quote };
} catch (error) {
  return { ok: false, error: String(error) };
}
"""

MODAL_SCRIPT = """try {
  await page.goto("{base}/modal");
  await page.click("#open-modal");
  await page.wait("#modal");
  await page.press("Escape");
  await page.wait(350);
  await page.click("#open-modal");
  await page.fill("#project-search", "Atlas");
  await page.wait(400);
  await page.click({ role: "option", name: "Project Atlas" });
  await page.wait("#selected-value");
  var selected = await page.evaluate(() => document.querySelector("#selected-value").textContent);
  return { ok: true, selected: selected };
} catch (error) {
  return { ok: false, error: String(error) };
}
"""

DOWNLOAD_SCRIPT = """try {
  await page.goto("{base}/download");
  await page.click("#download-report");
  var status = await page.evaluate(() => document.querySelector("#download-status").textContent);
  return { ok: true, status: status };
} catch (error) {
  return { ok: false, error: String(error) };
}
"""

TABS_SCRIPT = """try {
  await page.goto("{base}/tabs");
  function parseTabs(text) {
    return String(text).split("\\n").filter(Boolean).map((line) => {
      const parts = line.split(" ");
      return { active: parts[0] === "*", id: parts[1], url: parts[2] };
    });
  }
  const initial = parseTabs(await page.tabs({ action: "list" }));
  const original = initial.find((tab) => tab.active) || initial[0];
  await page.click("#compare");
  let detail = null;
  for (let i = 0; i < 40; i++) {
    const tabs = parseTabs(await page.tabs({ action: "list" }));
    detail = tabs.find((tab) => tab.id !== original.id && tab.url.includes("/detail"));
    if (detail) break;
    await page.wait(150);
  }
  if (!detail) throw new Error("detail tab did not open");
  await page.tabs({ action: "switch", tab: detail.id });
  await page.wait("#approve");
  await page.click("#approve");
  await page.wait("#approved");
  await page.wait(250);
  await page.tabs({ action: "switch", tab: original.id });
  let status = "";
  for (let i = 0; i < 60; i++) {
    status = String(await page.evaluate(() => document.querySelector("#status").textContent));
    if (status === "approved:42") break;
    await page.wait(150);
  }
  const title = await page.evaluate(() => document.title);
  await page.tabs({ action: "close", tab: detail.id });
  await page.wait(400);
  return { ok: true, status: status, original_title: title };
} catch (error) {
  return { ok: false, error: String(error) };
}
"""

LOGIN_SCRIPT = """try {
  await page.goto("{base}/login");
  await page.fill("#username", "{user}");
  await page.fill({ selector: "#password", secret: "{secret}" });
  await page.click("#login-submit");
  await page.wait("#secret");
  return { ok: true, secret: await page.extract({ secret: "#secret" }) };
} catch (error) {
  return { ok: false, error: String(error) };
}
"""

ACCOUNT_SCRIPT = """try {
  await page.goto("{base}/account");
  return { ok: true, secret: await page.extract({ secret: "#secret" }) };
} catch (error) {
  return { ok: false, error: String(error) };
}
"""


def _script(template: str, base: str) -> str:
    return template.replace("{base}", base)


def _decode_stdout(text: str):
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return {"text": stripped}


def _trace_steps(stderr: str) -> int:
    count = 0
    for line in stderr.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "step" in payload:
            count += 1
    return count


def _secret_value(payload: dict) -> str:
    nested = payload.get("secret")
    if isinstance(nested, dict):
        value = nested.get("secret")
        return "" if value is None else str(value)
    return "" if nested is None else str(nested)


def _strip_untrusted(text: str) -> str:
    if text.startswith(UNTRUSTED_PREFIX):
        return text[len(UNTRUSTED_PREFIX) :]
    return text


class BloodBrowserArm:
    name = "blood-browser"

    def __init__(self, binary: str | None = None) -> None:
        self.binary = str(binary or os.environ.get("BLOOD_BROWSER_BIN") or BINARY)
        self.browser_version = ""
        self._result = ArmResult(ok=False)
        self._client: StdioMcpClient | None = None
        self._warm = False

    # -- shared -----------------------------------------------------------
    def _version(self) -> str:
        if self.browser_version:
            return self.browser_version
        try:
            returncode, stdout, stderr, _elapsed = run_process([self.binary, "--version"], timeout=15)
        except (OSError, TimeoutError):
            return ""
        if returncode == 0:
            text = stdout.strip() or stderr.strip()
            self.browser_version = text.splitlines()[0] if text else ""
        return self.browser_version

    def _base(self, ctx: RunContext) -> str:
        return ctx.base_url.rsplit("/", 1)[0] if ctx.base_url.endswith("/") else ctx.base_url

    def _run_script(
        self,
        ctx: RunContext,
        name: str,
        source: str,
        *,
        env: dict[str, str] | None = None,
        secret_origin: str | None = None,
    ) -> tuple[int, str, str]:
        path = ctx.root / f"blood-browser-{name}.js"
        path.write_text(source, encoding="utf-8")
        command = [
            self.binary,
            "run",
            str(path),
            "--allow-private-networks",
            "--download-dir",
            str(ctx.downloads),
            "--trace",
        ]
        if secret_origin is not None:
            command += ["--secret", f"{SECRET_NAME}={secret_origin}"]
        returncode, stdout, stderr, _elapsed = run_process(command, env=env or ctx.env, cwd=ctx.root, timeout=150)
        self._result.process_starts += 1
        self._result.tool_calls += _trace_steps(stderr)
        self._result.stdout += stdout
        self._result.stderr += stderr
        return returncode, stdout, stderr

    # -- cold scripts -----------------------------------------------------
    def _cold_wizard(self, ctx: RunContext) -> None:
        returncode, stdout, stderr = self._run_script(ctx, "wizard", _script(WIZARD_SCRIPT, self._base(ctx)))
        payload = self._expect_success("wizard", returncode, stdout, stderr)
        self._result.reported = {"quote": payload.get("quote", "")}

    def _cold_modal(self, ctx: RunContext) -> None:
        returncode, stdout, stderr = self._run_script(ctx, "modal", _script(MODAL_SCRIPT, self._base(ctx)))
        payload = self._expect_success("modal", returncode, stdout, stderr)
        self._result.reported = {"selected": payload.get("selected", "")}

    def _cold_download(self, ctx: RunContext) -> None:
        returncode, stdout, stderr = self._run_script(ctx, "download", _script(DOWNLOAD_SCRIPT, self._base(ctx)))
        payload = self._expect_success("download", returncode, stdout, stderr)
        self._result.reported = {"status": payload.get("status", "")}
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            files = [path for path in ctx.downloads.rglob("*") if path.is_file()]
            if files:
                self._result.reported["files"] = [str(path) for path in files]
                return
            time.sleep(0.1)

    def _cold_tabs(self, ctx: RunContext) -> None:
        returncode, stdout, stderr = self._run_script(ctx, "tabs", _script(TABS_SCRIPT, self._base(ctx)))
        payload = self._expect_success("tabs", returncode, stdout, stderr)
        self._result.reported = {
            "status": payload.get("status", ""),
            "original_title": payload.get("original_title", ""),
        }

    def _cold_auth(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        env = ctx.env
        env[SECRET_NAME] = BENCH_PASSWORD
        returncode, stdout, stderr = self._run_script(
            ctx,
            "login",
            _script(LOGIN_SCRIPT, base).replace("{user}", BENCH_USER).replace("{secret}", SECRET_NAME),
            env=env,
            secret_origin=base,
        )
        login_payload = self._expect_success("login", returncode, stdout, stderr)
        phase1_secret = _secret_value(login_payload)
        try:
            returncode, stdout, stderr = self._run_script(ctx, "account", _script(ACCOUNT_SCRIPT, base))
            account_payload = self._expect_success("account", returncode, stdout, stderr)
        except RuntimeError as error:
            self._result.reported = {"secret": "", "phase1_secret": phase1_secret}
            raise RuntimeError(
                "auth restart: the second blood-browser run could not read #secret "
                f"({error}); blood-browser run keeps cookies in memory only"
            ) from error
        secret = _secret_value(account_payload)
        self._result.reported = {"secret": secret, "phase1_secret": phase1_secret}
        if not secret:
            raise RuntimeError("auth restart: the second blood-browser run reached /account without the session cookie")

    def _expect_success(self, label: str, returncode: int, stdout: str, stderr: str) -> dict:
        if returncode != 0:
            detail = (stderr.strip() or stdout.strip())[-800:]
            raise RuntimeError(f"blood-browser {label} failed (exit {returncode}): {detail}")
        payload = _decode_stdout(stdout)
        if isinstance(payload, dict) and payload.get("ok") is False:
            raise RuntimeError(f"blood-browser {label} failed: {payload.get('error', 'unknown script error')}")
        return payload if isinstance(payload, dict) else {"text": str(payload)}

    # -- warm MCP session -------------------------------------------------
    def _call(self, name: str, arguments: dict, *, timeout: float = 120) -> str:
        assert self._client is not None
        self._result.tool_calls += 1
        try:
            result = self._client.call_tool(name, arguments, timeout=timeout)
        except McpError as exc:
            raise RuntimeError(f"blood-browser mcp {name} failed: {exc}") from exc
        text = "\n".join(
            item.get("text", "")
            for item in result.get("content", [])
            if isinstance(item, dict) and item.get("type") == "text"
        )
        if result.get("isError"):
            raise RuntimeError(f"blood-browser mcp {name} returned an error: {text[:400]}")
        return text

    def _evaluate(self, expression: str) -> str:
        text = _strip_untrusted(self._call("evaluate", {"expression": expression}))
        value = text.strip()
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        if isinstance(decoded, str):
            return decoded
        return json.dumps(decoded)

    def _warm_wizard(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call("goto", {"url": f"{base}/wizard"})
        self._call("fill", {"selector": "#name", "value": "Alice Bench"})
        self._call("fill", {"selector": "#email", "value": "alice@example.com"})
        self._call("click", {"selector": "#country-ca"})
        self._call("wait", {"selector": "#province-on"})
        self._call("click", {"selector": "#province-on"})
        self._call("click", {"selector": "#step1-next"})
        self._call("wait", {"selector": "#step2"})
        self._call("click", {"selector": "#plan-pro"})
        self._call("fill", {"selector": "#seats", "value": "5"})
        self._call("click", {"selector": "#step2-next"})
        self._call("wait", {"selector": "#step3"})
        self._call("check", {"selector": "#terms"})
        self._call("click", {"selector": "#submit"})
        self._call("wait", {"selector": "#quote"})
        self._result.reported = {"quote": self._evaluate("document.querySelector('#quote').textContent")}

    def _warm_modal(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call("goto", {"url": f"{base}/modal"})
        self._call("click", {"selector": "#open-modal"})
        self._call("wait", {"selector": "#modal"})
        self._call("press", {"key": "Escape"})
        self._call("wait", {"ms": 350})
        self._call("click", {"selector": "#open-modal"})
        self._call("fill", {"selector": "#project-search", "value": "Atlas"})
        self._call("wait", {"ms": 400})
        self._call("click", {"role": "option", "name": "Project Atlas"})
        self._call("wait", {"selector": "#selected-value"})
        self._result.reported = {"selected": self._evaluate("document.querySelector('#selected-value').textContent")}

    def _warm_download(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call("goto", {"url": f"{base}/download"})
        self._call("click", {"selector": "#download-report"})
        self._result.reported = {"status": self._evaluate("document.querySelector('#download-status').textContent")}
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            files = [path for path in ctx.downloads.rglob("*") if path.is_file()]
            if files:
                self._result.reported["files"] = [str(path) for path in files]
                return
            time.sleep(0.1)

    @staticmethod
    def _tab_list(text: str) -> list[dict]:
        rows: list[dict] = []
        for line in _strip_untrusted(text).splitlines():
            parts = line.split(" ")
            if len(parts) < 3:
                continue
            rows.append({"active": parts[0] == "*", "id": parts[1], "url": parts[2]})
        return rows

    def _warm_tabs(self, ctx: RunContext) -> None:
        base = self._base(ctx)
        self._call("goto", {"url": f"{base}/tabs"})
        tabs = self._tab_list(self._call("tabs", {"action": "list"}))
        original = next((tab for tab in tabs if tab["active"]), tabs[0] if tabs else None)
        if original is None:
            raise RuntimeError("blood-browser mcp listed no tabs before clicking Compare plans")
        self._call("click", {"selector": "#compare"})
        detail = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            tabs = self._tab_list(self._call("tabs", {"action": "list"}))
            detail = next(
                (tab for tab in tabs if tab["id"] != original["id"] and "/detail" in tab["url"]),
                None,
            )
            if detail is not None:
                break
            time.sleep(0.15)
        if detail is None:
            raise RuntimeError("blood-browser mcp did not open a detail tab")
        self._call("tabs", {"action": "switch", "tab": detail["id"]})
        self._call("wait", {"selector": "#approve"})
        self._call("click", {"selector": "#approve"})
        self._call("wait", {"selector": "#approved"})
        self._call("wait", {"ms": 250})
        self._call("tabs", {"action": "switch", "tab": original["id"]})
        status = ""
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            status = self._evaluate("document.querySelector('#status').textContent")
            if status == "approved:42":
                break
            time.sleep(0.15)
        title = self._evaluate("document.title")
        self._call("tabs", {"action": "close", "tab": detail["id"]})
        time.sleep(0.4)
        self._result.reported = {"status": status, "original_title": title}

    # -- lifecycle --------------------------------------------------------
    def warmup(self, ctx: RunContext) -> tuple[dict, float]:
        started = time.monotonic()
        self._result = ArmResult(ok=False)
        self.browser_version = self._version()
        command = [
            self.binary,
            "mcp",
            "--allow-private-networks",
            "--window-size",
            "1280x800",
            "--download-dir",
            str(ctx.downloads),
        ]
        self._client = StdioMcpClient(command, env=ctx.env, cwd=str(ctx.root), timeout=120)
        self._result.process_starts += 1
        init = self._client.initialize()
        # The engine child starts lazily on the first page call. Warm it here so the
        # idle warm baseline observes the engine, like every Chrome-family warmup.
        self._call("evaluate", {"expression": "1+1"})
        self._warm = True
        server_info = init.get("serverInfo") if isinstance(init, dict) else {}
        if isinstance(server_info, dict) and server_info.get("version"):
            self.browser_version = f"blood-browser {server_info['version']}"
        elapsed_ms = (time.monotonic() - started) * 1000.0
        payload = {
            "browser_version": self.browser_version,
            "transport": "mcp-stdio",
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
            if self._warm and self._client is not None:
                if ctx.task == "wizard":
                    self._warm_wizard(ctx)
                elif ctx.task == "modal":
                    self._warm_modal(ctx)
                elif ctx.task == "download":
                    self._warm_download(ctx)
                elif ctx.task == "tabs":
                    self._warm_tabs(ctx)
                elif ctx.task == "auth":
                    raise RuntimeError("auth belongs to the cold lane because it restarts the browser")
                else:
                    raise ValueError(f"unknown task {ctx.task}")
            else:
                if ctx.task == "wizard":
                    self._cold_wizard(ctx)
                elif ctx.task == "modal":
                    self._cold_modal(ctx)
                elif ctx.task == "download":
                    self._cold_download(ctx)
                elif ctx.task == "tabs":
                    self._cold_tabs(ctx)
                elif ctx.task == "auth":
                    self._cold_auth(ctx)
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
        client = self._client
        self._client = None
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
        self._warm = False
        terminate_matching(str(ctx.root))
