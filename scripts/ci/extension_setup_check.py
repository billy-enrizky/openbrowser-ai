"""Prove that the first setup leads a person from nothing to an answer that remembers.

Chrome for Testing loads the built extension with an empty home folder, so the first page is
the start step. The check then puts the native host in place the way an installer does, uses
a made-up installer that places a stand-in Codex, and clicks through the steps to the
workspace. It sends two messages in one thread: the second run must continue the session
the first run started.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from extension_smoke import (
    EXE,
    SEND,
    Target,
    devtools_port_lines,
    download_chrome,
    end,
    free_port,
    register_host,
    until,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("extension_setup_check")

CHECKS = (
    "start_step_shown",
    "install_step_shown",
    "install_step_names_the_installer",
    "install_step_lists_steps",
    "host_in_place_continues_setup",
    "made_up_installer_installed_agent",
    "project_created",
    "setup_finishes_to_workspace",
    "tour_shows_after_setup",
    "tour_ends_with_escape",
    "first_chat_opens_in_the_chosen_project",
    "first_answer_arrived",
    "first_message_starts_a_session",
    "second_answer_arrived",
    "second_message_continues_the_session",
)
SESSION_ID = "setup-session"
ANSWER = "I remember the colour."


def quote_sh(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def write_installer(installers: Path, agent: Path) -> None:
    """A made-up installer for Codex that only a broker with a made-up home folder runs."""
    if sys.platform == "win32":
        ps = r"""$ErrorActionPreference = "Stop"
$bin = Join-Path $env:USERPROFILE ".local\bin"
$real = Join-Path $bin "stand-in"
New-Item -ItemType Directory -Force -Path $real | Out-Null
Copy-Item -Force '__AGENT__' (Join-Path $real "codex.exe")
$wrapper = '@"%~dp0stand-in\codex.exe" --echo-args "%~dp0codex-args.json" --play "%~dp0codex-script.txt" -- %*'
Set-Content -Path (Join-Path $bin "codex.cmd") -Value $wrapper -Encoding ASCII
$script = @(
  '{"type":"thread.started","thread_id":"__SESSION__"}'
  '{"type":"item.completed","item":{"id":"m1","type":"agent_message","text":"__ANSWER__"}}'
  '{"type":"turn.completed"}'
)
Set-Content -Path (Join-Path $bin "codex-script.txt") -Value $script -Encoding ASCII
"""
        ps = ps.replace("__AGENT__", str(agent).replace("'", "''"))
        ps = ps.replace("__SESSION__", SESSION_ID).replace("__ANSWER__", ANSWER)
        (installers / "codex.ps1").write_text(ps)
        return
    sh = """#!/bin/sh
set -eu
bin="$HOME/.local/bin"
mkdir -p "$bin/stand-in"
cp __AGENT__ "$bin/stand-in/codex"
chmod +x "$bin/stand-in/codex"
# Chrome for Testing is a downloaded app, so a program it writes is marked as downloaded.
# macOS then holds it at the gatekeeper before it ever runs. The real installer downloads
# its files without that mark; this made-up one clears it before the first start.
if command -v xattr >/dev/null 2>&1; then
    xattr -d com.apple.quarantine "$bin/stand-in/codex" 2>/dev/null || true
fi
cat > "$bin/codex" <<'WRAPPER'
#!/bin/sh
here=$(dirname "$0")
exec "$here/stand-in/codex" --echo-args "$here/codex-args.json" --play "$here/codex-script.txt" -- "$@"
WRAPPER
chmod +x "$bin/codex"
cat > "$bin/codex-script.txt" <<'SCRIPT'
{"type":"thread.started","thread_id":"__SESSION__"}
{"type":"item.completed","item":{"id":"m1","type":"agent_message","text":"__ANSWER__"}}
{"type":"turn.completed"}
SCRIPT
"""
    sh = sh.replace("__AGENT__", quote_sh(str(agent)))
    sh = sh.replace("__SESSION__", SESSION_ID).replace("__ANSWER__", ANSWER)
    (installers / "codex.sh").write_text(sh)


async def set_input(page: Target, selector: str, text: str) -> None:
    script = f"""(() => {{
        const el = document.querySelector({json.dumps(selector)});
        if (!el) return false;
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
        setter.call(el, {json.dumps(text)});
        el.dispatchEvent(new Event('input', {{ bubbles: true }}));
        return true;
    }})()"""
    await until(f"set {selector}", 10, lambda: page.run(script))


async def check(args: argparse.Namespace, work: Path, results: dict) -> None:
    home, profile, data = work / "home", work / "profile", work / "data"
    home.mkdir()
    profile.mkdir()
    data.mkdir()
    installers = home / ".openbrowser" / "test-installers"
    installers.mkdir(parents=True)
    # On macOS the build folder can be under Documents, which the programs the broker runs
    # may not read. The made-up installer copies the agent from the temporary check folder.
    staged_agent = work / "agent" / f"stand_in_agent{EXE}"
    staged_agent.parent.mkdir()
    shutil.copy2(args.agent, staged_agent)
    write_installer(installers, staged_agent)

    port = free_port()
    environment = os.environ | {
        "OPENBROWSER_BROKER_HOME": str(home),
        "OPENBROWSER_BROKER_DATA_DIR": str(data),
        "OPENBROWSER_BROKER_SECRET_BACKEND": "file",
        "OPENBROWSER_BROKER_AUTO_PREPARE": "0",
        "OPENBROWSER_BROKER_AUTO_IMPORT": "0",
        "OPENBROWSER_BROKER_SHELL_PROBE": "0",
        "OPENBROWSER_BROKER_NO_LOCAL_HARNESS_DISCOVERY": "1",
        "OPENBROWSER_STAND_IN_SIGNED_IN_FILE": str(work / "signed-in.flag"),
    }
    # The made-up Codex answers `login status` as signed in, so the setup goes on to the project.
    (work / "signed-in.flag").write_text("1")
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

        async def open_page(path: str) -> Target:
            url = f"chrome-extension://{extension_id}/{path}"
            target = (await root.call("Target.createTarget", url=url))["targetId"]
            return await Target.open(f"ws://{address}/devtools/page/{target}")

        async def service_worker():
            for target in (await root.call("Target.getTargets"))["targetInfos"]:
                if target["type"] == "service_worker" and extension_id in target["url"]:
                    return target["targetId"]
            return None

        # Wait for the extension to save its defaults, then point it at a free broker port.
        worker_id = await until("the extension loads", 20, service_worker)
        worker = await Target.open(f"ws://{address}/devtools/page/{worker_id}")
        key = "openbrowser.broker.url"
        saved = f"globalThis.chrome?.storage?.local.get('{key}').then((all) => Boolean(all['{key}']))"
        await until("the extension saves its defaults", 20, lambda: worker.run(saved))
        url = f"ws://127.0.0.1:{port}"
        await worker.run(f"chrome.storage.local.set({{'{key}': '{url}'}}).then(() => true)")

        # Nothing is installed: the first page is the start step.
        page = await open_page("workspace.html")
        await until(
            "the start step shows",
            30,
            lambda: page.run(
                "document.querySelector('[data-testid=setup-page]')?.getAttribute('data-step') === 'start' "
                "&& document.querySelector('[data-testid=setup-step-start]') !== null"
            ),
        )
        results["start_step_shown"] = True

        await page.click("[data-testid=setup-get-started]")
        await until(
            "the install step shows",
            15,
            lambda: page.run("document.querySelector('[data-testid=setup-step-install]') !== null"),
        )
        results["install_step_shown"] = True
        names_installer = await page.run(
            "Boolean(document.querySelector('[data-testid=setup-copy-line], [data-testid=setup-download]'))"
        )
        results["install_step_names_the_installer"] = bool(names_installer)
        steps_shown = await page.run(
            "document.querySelectorAll('[data-testid=setup-install-steps] li').length === 3"
        )
        results["install_step_lists_steps"] = bool(steps_shown)

        # The host takes its place the way an installer puts it: then the page continues alone.
        register_host(args.binaries, profile, extension_id)
        await until(
            "the agents step shows",
            60,
            lambda: page.run("document.querySelector('[data-testid=setup-step-agents]') !== null"),
        )
        results["host_in_place_continues_setup"] = True

        await until(
            "the agents step lists Codex",
            15,
            lambda: page.run("document.querySelector('[data-testid=setup-agent-codex]') !== null"),
        )
        # Install only Codex, through the made-up installer in the made-up home folder.
        await page.run(
            """(() => {
                const codex = document.querySelector('[data-testid=setup-agent-codex]');
                const claude = document.querySelector('[data-testid=setup-agent-claude-code]');
                if (claude && claude.getAttribute('aria-pressed') === 'true') claude.click();
                if (codex && codex.getAttribute('aria-pressed') !== 'true') codex.click();
                return true;
            })()"""
        )
        await page.click("[data-testid=setup-agents-continue]")
        await until(
            "the project step shows",
            90,
            lambda: page.run("document.querySelector('[data-testid=setup-step-project]') !== null"),
        )
        codex_file = home / ".local" / "bin" / ("codex.cmd" if sys.platform == "win32" else "codex")
        results["made_up_installer_installed_agent"] = codex_file.is_file()

        await page.click("[data-testid=setup-project-new]")
        await until(
            "the project name box shows",
            10,
            lambda: page.run("document.querySelector('[data-testid=setup-project-name]') !== null"),
        )
        await set_input(page, "[data-testid=setup-project-name]", "First project")
        await page.click("[data-testid=setup-project-create]")
        await until(
            "the example step shows",
            30,
            lambda: page.run("document.querySelector('[data-testid=setup-step-example]') !== null"),
        )
        results["project_created"] = (home / "Projects" / "First project").is_dir()

        await page.click("[data-testid=setup-first-chat]")
        await until(
            "the workspace opens",
            20,
            lambda: page.run(
                "document.querySelector('[data-testid=setup-page]') === null "
                "&& document.querySelector('.ide-shell') !== null"
            ),
        )
        results["setup_finishes_to_workspace"] = True

        await until(
            "the tour shows",
            20,
            lambda: page.run("document.querySelector('[data-testid=tour]') !== null"),
        )
        results["tour_shows_after_setup"] = True
        await page.call(
            "Input.dispatchKeyEvent",
            type="keyDown",
            key="Escape",
            code="Escape",
            windowsVirtualKeyCode=27,
            nativeVirtualKeyCode=27,
        )
        await page.call(
            "Input.dispatchKeyEvent",
            type="keyUp",
            key="Escape",
            code="Escape",
            windowsVirtualKeyCode=27,
            nativeVirtualKeyCode=27,
        )
        await until(
            "the tour ends with Escape",
            20,
            lambda: page.run("document.querySelector('[data-testid=tour]') === null"),
        )
        results["tour_ends_with_escape"] = True

        await until(
            "the first chat opens in the chosen project",
            20,
            lambda: page.run(
                "(document.querySelector('.thread-breadcrumb')?.textContent || '').includes('First project') "
                "&& document.querySelector('#thread-composer') !== null"
            ),
        )
        results["first_chat_opens_in_the_chosen_project"] = True
        await until(
            "the harness list is ready",
            20,
            lambda: page.run(
                "[...document.querySelectorAll('[data-testid=thread-harness-select] option')]"
                ".some((o) => o.value === 'codex')"
            ),
        )

        composer = "document.querySelector('#thread-composer')"
        await page.run(f"{composer}.focus()")
        await page.call("Input.insertText", text="Remember the colour is cerulean.")
        await page.click(SEND)
        first_answer = (
            "[...document.querySelectorAll('.chat-turn.chat-assistant:not(.chat-live)')]"
            f".filter((el) => el.textContent.includes({json.dumps(ANSWER)})).length >= 1"
        )
        await until("the first answer arrives", 60, lambda: page.run(first_answer))
        results["first_answer_arrived"] = True

        args_file = home / ".local" / "bin" / "codex-args.json"
        first_args = json.loads(args_file.read_text())
        results["first_message_starts_a_session"] = "exec" in first_args and "resume" not in first_args
        results["first_args"] = first_args

        await page.run(f"{composer}.focus()")
        await page.call("Input.insertText", text="What colour did I say?")
        await page.click(SEND)
        second_answer = (
            "[...document.querySelectorAll('.chat-turn.chat-assistant:not(.chat-live)')]"
            ".filter((el) => el.textContent.includes(" + json.dumps(ANSWER) + ")).length >= 2"
        )
        await until("the second answer arrives", 60, lambda: page.run(second_answer))
        results["second_answer_arrived"] = True

        # A second message in the same thread continues the session the first message started.
        second_args = json.loads(args_file.read_text())
        resumed = any(a == "resume" and b == SESSION_ID for a, b in itertools.pairwise(second_args))
        results["second_message_continues_the_session"] = resumed
        results["second_args"] = second_args

        await root.call("Browser.close")
        await asyncio.to_thread(browser.wait, 30)
    except Exception:
        if page is not None and browser.poll() is None:
            shot = await page.call("Page.captureScreenshot", format="png")
            import base64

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
        broker_log = data / "broker-autostart.log"
        if broker_log.exists():
            results["broker_log"] = broker_log.read_text(errors="replace")[-2000:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=Path("extension/dist"))
    parser.add_argument("--binaries", type=Path, default=Path("rust/target/debug"))
    parser.add_argument("--agent", type=Path, default=Path(f"rust/target/debug/examples/stand_in_agent{EXE}"))
    parser.add_argument("--browser", type=Path, help="Chrome for Testing; downloaded when missing")
    parser.add_argument("--artifacts", type=Path, default=Path("extension-setup-check"))
    args = parser.parse_args()
    for name in ("extension", "binaries", "agent", "artifacts"):
        setattr(args, name, getattr(args, name).resolve())

    results: dict = dict.fromkeys(CHECKS, False)
    work = Path(tempfile.mkdtemp(prefix="ob-setup-check-")).resolve()
    started = time.monotonic()
    try:
        if args.browser is None:
            args.browser = download_chrome(work)
        asyncio.run(check(args, work, results))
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
