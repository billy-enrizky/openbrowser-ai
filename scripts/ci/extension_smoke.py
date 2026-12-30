"""Prove that the real extension starts, controls and stops an agent on this system.

Chrome for Testing loads the built extension with a temporary profile and home folder.
The extension starts the broker through the native messaging host. A stand-in agent runs,
so no account, key or network service is needed. Nothing outside temporary folders is
changed on macOS and Linux. On Windows, native hosts are found through the registry, so
run it there on a throwaway machine.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
log = logging.getLogger("extension_smoke")

CHROME_VERSION = "158.0.8127.88"
CHROME = {
    "linux": ("linux64", "chrome-linux64/chrome"),
    "win32": ("win64", "chrome-win64/chrome.exe"),
    "darwin": (
        "mac-arm64",
        "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    ),
}
EXE = ".exe" if sys.platform == "win32" else ""
SEND = "[data-testid=send-message]"
STOP = "[data-testid=stop-run-composer]"
CHECKS = ("connected", "agent_started", "agent_stopped", "child_gone", "broker_survived_browser_close")


def download_chrome(folder: Path) -> Path:
    platform, program = CHROME[sys.platform]
    url = f"https://storage.googleapis.com/chrome-for-testing-public/{CHROME_VERSION}/{platform}/chrome-{platform}.zip"
    archive = folder / "chrome.zip"
    urllib.request.urlretrieve(url, archive)
    # Python's zipfile drops links and execute bits, which Chrome needs.
    unpack = ["unzip", "-q", str(archive), "-d", str(folder)]
    if sys.platform != "linux":
        unpack = ["tar", "-xf", str(archive), "-C", str(folder)]
    subprocess.run(unpack, check=True)
    return folder / program


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def running(pid: int) -> bool:
    if sys.platform == "win32":
        command = ["tasklist", "/NH", "/FI", f"PID eq {pid}"]
        return str(pid) in subprocess.run(command, capture_output=True, text=True).stdout.split()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def end(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    elif running(pid):
        os.kill(pid, 15)


def devtools_port_lines(port_file: Path) -> list[str] | None:
    """Read the two DevToolsActivePort lines while Chrome may still hold the file on Windows."""
    try:
        lines = port_file.read_text().split()
    except OSError:
        return None
    return lines if len(lines) == 2 else None


async def until(what: str, seconds: float, check):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if asyncio.iscoroutine(value):
            value = await value
        if value:
            return value
        await asyncio.sleep(0.1)
    raise TimeoutError(what)


class Target:
    """One Chrome DevTools connection."""

    def __init__(self, socket_):
        self.socket = socket_
        self.sequence = 0

    @classmethod
    async def open(cls, url: str) -> Target:
        return cls(await websockets.connect(url, max_size=None))

    async def call(self, method: str, **params):
        self.sequence += 1
        await self.socket.send(json.dumps({"id": self.sequence, "method": method, "params": params}))
        while True:
            message = json.loads(await asyncio.wait_for(self.socket.recv(), 30))
            if message.get("id") == self.sequence:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]

    async def run(self, script: str):
        result = await self.call("Runtime.evaluate", expression=script, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(json.dumps(result["exceptionDetails"])[:600])
        return result["result"].get("value")

    async def click(self, selector: str) -> None:
        script = f"""(() => {{
            const found = document.querySelector({json.dumps(selector)});
            if (!found || found.disabled) return false;
            found.click();
            return true;
        }})()"""
        await until(f"click {selector}", 20, lambda: self.run(script))

    async def fill(self, selector: str, text: str) -> None:
        script = f"""(() => {{
            const found = document.querySelector({json.dumps(selector)});
            if (!found || found.disabled) return false;
            const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
            setter?.call(found, {json.dumps(text)});
            found.dispatchEvent(new Event("input", {{bubbles: true}}));
            found.dispatchEvent(new Event("change", {{bubbles: true}}));
            return true;
        }})()"""
        await until(f"fill {selector}", 20, lambda: self.run(script))


def install_agent(agent: Path, home: Path) -> Path:
    """Installs the stand-in agent as `codex`. It records its pid and the pid of its child."""
    folder = home / ".local" / "bin"
    folder.mkdir(parents=True)
    shutil.copy2(agent, folder / f"agent{EXE}")
    if sys.platform == "win32":
        script = '@"%~dp0agent.exe" --pid-file "%~dp0pids.txt" -- %*\r\n'
        (folder / "codex.cmd").write_text(script)
    else:
        codex = folder / "codex"
        codex.write_text('#!/bin/sh\nhere=$(dirname "$0")\nexec "$here/agent" --pid-file "$here/pids.txt" -- "$@"\n')
        codex.chmod(0o755)
    return folder / "pids.txt"


def register_host(binaries: Path, profile: Path, extension_id: str) -> None:
    """Registers the native host against a copy that Chrome can start.

    On macOS the build folder can be under Documents, which Chrome may not read. The
    host and the broker run from the temporary check folder instead.
    """
    staged = profile.parent / "bin"
    staged.mkdir(parents=True, exist_ok=True)
    for name in ("openbrowser-native-host", "openbrowser-broker"):
        shutil.copy2(binaries / f"{name}{EXE}", staged / f"{name}{EXE}")
    command = [str(staged / f"openbrowser-native-host{EXE}"), "--extension-id", extension_id]
    if sys.platform == "win32":
        command.append("--install-user")
    else:
        command += ["--manifest-dir", str(profile / "NativeMessagingHosts")]
    subprocess.run(command, check=True, capture_output=True)


def agent_pids(pid_file: Path) -> list[int]:
    pids = [int(line) for line in pid_file.read_text().split()] if pid_file.exists() else []
    return pids if len(pids) == 2 else []


async def smoke(args: argparse.Namespace, work: Path, results: dict) -> None:
    home, profile, data = work / "home", work / "profile", work / "data"
    home.mkdir()
    pid_file = install_agent(args.agent, home)
    port = free_port()
    environment = os.environ | {
        "OPENBROWSER_BROKER_HOME": str(home),
        "OPENBROWSER_BROKER_DATA_DIR": str(data),
        "OPENBROWSER_BROKER_SECRET_BACKEND": "file",
        "OPENBROWSER_BROKER_AUTO_PREPARE": "0",
        "OPENBROWSER_BROKER_AUTO_IMPORT": "0",
        "OPENBROWSER_BROKER_SHELL_PROBE": "0",
        "OPENBROWSER_BROKER_NO_LOCAL_HARNESS_DISCOVERY": "1",
    }
    flags = ["--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}"]
    flags += ["--no-first-run", "--no-default-browser-check", "--password-store=basic", "--use-mock-keychain"]
    flags += ["--enable-unsafe-extension-debugging", "--window-size=1440,1000", "about:blank"]
    if sys.platform == "linux":
        flags.insert(0, "--no-sandbox")
    browser = await asyncio.to_thread(
        subprocess.Popen,
        [str(args.browser), *flags],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    page = None
    try:
        port_file = profile / "DevToolsActivePort"
        lines = await until("Chrome starts", 60, lambda: devtools_port_lines(port_file))
        address = f"127.0.0.1:{lines[0]}"
        root = await Target.open(f"ws://{address}{lines[1]}")
        extension_id = (await root.call("Extensions.loadUnpacked", path=str(args.extension)))["id"]
        if not args.without_native_host:
            register_host(args.binaries, profile, extension_id)

        async def open_page(path: str) -> Target:
            url = f"chrome-extension://{extension_id}/{path}"
            target = (await root.call("Target.createTarget", url=url))["targetId"]
            return await Target.open(f"ws://{address}/devtools/page/{target}")

        async def service_worker():
            for target in (await root.call("Target.getTargets"))["targetInfos"]:
                if target["type"] == "service_worker" and extension_id in target["url"]:
                    return target["targetId"]
            return None

        # The extension saves its default port when it is installed. Use a free one after that.
        worker_id = await until("the extension loads", 20, service_worker)
        worker = await Target.open(f"ws://{address}/devtools/page/{worker_id}")
        key = "openbrowser.broker.url"
        saved = f"globalThis.chrome?.storage?.local.get('{key}').then((all) => Boolean(all['{key}']))"
        await until("the extension saves its defaults", 20, lambda: worker.run(saved))
        url = f"ws://127.0.0.1:{port}"
        await worker.run(f"chrome.storage.local.set({{'{key}': '{url}'}}).then(() => true)")
        # This check is the returning person: the first setup already ran to the end.
        setup = "{started: true, later: false, finished: true, tourSeen: true}"
        await worker.run(f"chrome.storage.local.set({{'openbrowser.setup': {setup}}}).then(() => true)")
        page = await open_page("workspace.html")

        connected = "Boolean(document.querySelector('[data-testid=connection-status][data-status=connected]'))"
        await until("the extension connects", 40, lambda: page.run(connected))
        results["connected"] = True

        new_thread = """(() => {
            const button = [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "New thread");
            button?.click();
            return Boolean(button);
        })()"""
        await until("the New thread button appears", 20, lambda: page.run(new_thread))
        await until(
            "the New thread dialog opens",
            20,
            lambda: page.run("document.querySelector('[data-testid=new-thread-modal]') !== null"),
        )
        project_input = "[data-testid=new-thread-project-input]"
        await until(
            "the project form appears",
            20,
            lambda: page.run(f"Boolean(document.querySelector({json.dumps(project_input)}))"),
        )
        project_path = work / "smoke-project"
        await page.fill(project_input, str(project_path))
        create_project = "[data-testid=new-thread-create-project]"
        preview_ready = (
            f"(() => {{ const b = document.querySelector({json.dumps(create_project)}); "
            "return Boolean(b) && !b.disabled && "
            "document.querySelector('[data-testid=new-thread-project-preview]') !== null; })()"
        )
        await until("the project path is valid", 20, lambda: page.run(preview_ready))
        await page.click(create_project)
        start = "[data-testid=new-thread-start]"
        start_ready = (
            f"(() => {{ const b = document.querySelector({json.dumps(start)}); "
            "return Boolean(b) && !b.disabled && "
            "document.querySelector('[data-testid=new-thread-project-form]') === null; })()"
        )
        await until("the new project is ready", 20, lambda: page.run(start_ready))
        await page.click(start)
        await until(
            "the New thread dialog closes",
            20,
            lambda: page.run("document.querySelector('[data-testid=new-thread-modal]') === null"),
        )
        composer = "document.querySelector('#thread-composer')"
        await until("the message box appears", 20, lambda: page.run(f"Boolean({composer})"))
        await page.run(f"{composer}.focus()")
        await page.call("Input.insertText", text="Say hello")
        await page.click(SEND)
        pids = await until("the agent and its child start", 30, lambda: agent_pids(pid_file))
        results["agent_started"] = all(running(pid) for pid in pids)

        await page.click(STOP)
        await until("the agent stops", 20, lambda: not running(pids[0]))
        results["agent_stopped"] = True
        await until("the child of the agent stops", 10, lambda: not running(pids[1]))
        results["child_gone"] = True

        await root.call("Browser.close")
        await asyncio.to_thread(browser.wait, 30)
        await asyncio.sleep(1)
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            results["broker_survived_browser_close"] = True
    except Exception:
        if page is not None and browser.poll() is None:
            shot = await page.call("Page.captureScreenshot", format="png")
            args.artifacts.mkdir(parents=True, exist_ok=True)
            (args.artifacts / "page.png").write_bytes(base64.b64decode(shot["data"]))
            results["page_text"] = (await page.run("document.body.innerText"))[:3000]
        raise
    finally:
        if browser.poll() is None:
            browser.kill()
            browser.wait()
        runtime = data / "runtime.json"
        if runtime.exists():
            state = json.loads(runtime.read_text())
            pid = state.get("data", state).get("pid")
            if pid:
                end(pid)
        for pid in [int(line) for line in pid_file.read_text().split()] if pid_file.exists() else []:
            end(pid)
        broker_log = data / "broker-autostart.log"
        if broker_log.exists():
            results["broker_log"] = broker_log.read_text(errors="replace")[-2000:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=Path("extension/dist"))
    parser.add_argument("--binaries", type=Path, default=Path("rust/target/debug"))
    parser.add_argument("--agent", type=Path, default=Path(f"rust/target/debug/examples/stand_in_agent{EXE}"))
    parser.add_argument("--browser", type=Path, help="Chrome for Testing; downloaded when missing")
    parser.add_argument("--artifacts", type=Path, default=Path("extension-smoke"))
    parser.add_argument("--without-native-host", action="store_true", help="prove that a broken setup fails")
    args = parser.parse_args()
    for name in ("extension", "binaries", "agent", "artifacts"):
        setattr(args, name, getattr(args, name).resolve())

    results: dict = dict.fromkeys(CHECKS, False)
    work = Path(tempfile.mkdtemp(prefix="ob-smoke-")).resolve()
    started = time.monotonic()
    try:
        if args.browser is None:
            args.browser = download_chrome(work)
        asyncio.run(smoke(args, work, results))
    except Exception as error:
        results["error"] = f"{type(error).__name__}: {error}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    results["seconds"] = round(time.monotonic() - started, 1)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    (args.artifacts / "result.json").write_text(json.dumps(results, indent=2))
    log.info(json.dumps(results, indent=2))
    return 0 if all(results[name] for name in CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
