#!/usr/bin/env python3
"""Headless-safe CDP runtime verification of the Rust broker, Rust WASM MV3 core, and T3/Orca parity UI.

Loads the real unpacked MV3 extension (with `assets/openbrowser_core.wasm`) into
pinned Chrome for Testing via `Extensions.loadUnpacked`, starts the compiled Rust
`openbrowser-broker` binary, opens the workspace via `Extensions.triggerAction`,
verifies `data-wasm-engine="openbrowser-wasm-rust"` under MV3 CSP, connects to the
Rust broker, and drives SettingsModal (Voice/People/Usage/MCP redacted diff),
collapsed-sidebar zero geometry + EnvironmentPopover, Add Project SourceSheet,
and ParityWorkbench (WASM Board move, Notes/Snapshots, Workers, Artifacts,
Plugins, Vault, Ports).
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from extension_runtime import (
    BROWSER,
    CHROME_NO_SANDBOX,
    DIST,
    HEADFUL,
    ROOT,
    WORKTREE,
    Quartz,
    artifact_manifest,
    browser_provenance,
    code_provenance,
    connect_target,
    enforce_execution_mode,
    extension_provenance,
    file_sha256,
    free_port,
    host_fingerprint,
    keychain_dialog_windows,
    process_tree,
    script_provenance,
    stop_process,
    tree_sha256,
    wait_targets,
    window_snapshot,
)


def rust_source_manifest() -> dict[str, str]:
    manifest: dict[str, str] = {}
    for relative in ("rust/Cargo.toml", "rust/Cargo.lock"):
        path = WORKTREE / relative
        if path.is_file():
            manifest[relative] = file_sha256(path)
    for path in sorted((WORKTREE / "rust").rglob("*.rs")):
        if "target" in path.parts:
            continue
        manifest[path.relative_to(WORKTREE).as_posix()] = file_sha256(path)
    return manifest


async def click_hittable(page, selector: str, attempts: int = 40):
    last = None
    for _ in range(attempts):
        probe = await page.evaluate(f"""((async () => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) return {{ok: false, reason: 'missing'}};
          el.scrollIntoView({{block: 'center', inline: 'center'}});
          await Promise.race([new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))), new Promise((resolve) => setTimeout(resolve, 40))]);
          const r = el.getBoundingClientRect();
          const x = r.x + r.width / 2;
          const y = r.y + r.height / 2;
          const hit = document.elementFromPoint(x, y);
          return {{ok: hit === el || (hit !== null && el.contains(hit)), x, y, width: r.width, height: r.height, hit: hit ? hit.tagName + '.' + String(hit.className) : null}};
        }})())""")
        last = probe
        if probe and probe.get("ok"):
            x, y = probe["x"], probe["y"]
            await page.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
            await page.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
            await asyncio.sleep(0.02)
            await page.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
            return probe
        await asyncio.sleep(0.1)
    raise TimeoutError(f"click target not hittable: {selector}: {last}")


async def run() -> int:
    enforce_execution_mode()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "local_docs" / "verification" / "extension-rust-parity" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    rust_bin = WORKTREE / "rust" / "target" / "release" / "openbrowser-broker"
    if not rust_bin.is_file():
        raise SystemExit(f"Rust broker binary missing at {rust_bin}")
    wasm_path = DIST / "assets" / "openbrowser_core.wasm"
    if not wasm_path.is_file():
        raise SystemExit(f"Bundled Rust WASM core missing at {wasm_path}")

    checks: list[dict] = []

    def check(name: str, ok: bool, detail=None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(json.dumps({"check": name, "ok": bool(ok), "detail": detail}), flush=True)
        if not ok:
            raise AssertionError(f"check failed: {name}: {detail}")

    baseline_keychain = keychain_dialog_windows()
    work = Path(tempfile.mkdtemp(prefix="ob-rust-parity-", dir="/tmp"))
    profile_dir = work / "profile"
    profile_dir.mkdir()
    fake_home = work / "home"
    fake_home.mkdir()
    claude_config = fake_home / ".claude.json"
    claude_config.write_text(
        json.dumps(
            {
                "preservedUserOption": True,
                "mcpServers": {
                    "existing": {
                        "command": "node",
                        "env": {"API_KEY": "sk-canary1234567890abcdef"},
                    }
                },
            }
        )
    )
    claude_config_before = claude_config.read_bytes()

    chrome_proc = None
    broker_proc = None
    browser_cdp = None
    page = None
    sw = None
    ext_id = None
    fixture = None

    try:
        browser_env = os.environ.copy()
        browser_env.update(
            {
                "OPENBROWSER_HEADLESS": "true",
                "HOME": str(fake_home),
                "XDG_CONFIG_HOME": str(work / "xdg"),
            }
        )
        browser_args = [str(BROWSER)]
        if not HEADFUL:
            browser_args.append("--headless=new")
        if CHROME_NO_SANDBOX:
            browser_args.append("--no-sandbox")
        if sys.platform == "darwin":
            browser_args.append("--use-mock-keychain")
        browser_args += [
            "--password-store=basic",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-component-update",
            "--window-size=1440,900",
            "about:blank",
        ]
        chrome_proc = subprocess.Popen(
            browser_args,
            stdout=(out_dir / "browser.log").open("w"),
            stderr=subprocess.STDOUT,
            env=browser_env,
            start_new_session=True,
        )

        port_file = profile_dir / "DevToolsActivePort"
        deadline = time.monotonic() + 30
        lines: list[str] = []
        while time.monotonic() < deadline:
            if port_file.exists():
                lines = port_file.read_text().splitlines()
                if len(lines) >= 2 and lines[0].isdigit():
                    break
            if chrome_proc.poll() is not None:
                raise RuntimeError(f"browser exited {chrome_proc.returncode}")
            await asyncio.sleep(0.05)
        else:
            raise TimeoutError("DevToolsActivePort")

        cdp_port = int(lines[0])
        browser_cdp = await connect_target(f"ws://127.0.0.1:{cdp_port}{lines[1]}")
        loaded = await browser_cdp.call("Extensions.loadUnpacked", {"path": str(DIST)})
        ext_id = loaded["id"]
        check("unpacked_mv3_extension_loaded", bool(ext_id and len(ext_id) == 32), loaded)
        sw_target = await wait_targets(
            cdp_port,
            lambda targets: next(
                (
                    t
                    for t in targets
                    if t.get("type") == "service_worker"
                    and t.get("url") == f"chrome-extension://{ext_id}/background.js"
                ),
                None,
            ),
        )
        sw = await connect_target(sw_target["webSocketDebuggerUrl"])
        await sw.call("Runtime.enable")
        await sw.call("Log.enable")

        # Start compiled Rust openbrowser-broker binary against an isolated data dir.
        broker_port = free_port()
        broker_data = work / "broker-data"
        broker_data.mkdir(mode=0o700, parents=True)
        (broker_data / "boards.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "data": {
                        "default": {
                            "workspace_id": "default",
                            "columns": {
                                "backlog": ["task-1", "task-2"],
                                "in_progress": [],
                                "review": [],
                                "done": [],
                            },
                            "version": 1,
                        }
                    },
                }
            )
            + "\n"
        )
        ready_file = work / "rust-broker-ready.json"
        secret_file = work / "pairing-secret"
        pairing_secret = secrets.token_urlsafe(18)
        secret_file.write_text(pairing_secret + "\n")
        fake_bin = work / "fake-bin"
        fake_bin.mkdir()
        editor_log = work / "editor-argv.json"
        fake_code = fake_bin / "code"
        fake_code.write_text(
            f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\nPath({str(editor_log)!r}).write_text(json.dumps(sys.argv))\n"
        )
        fake_code.chmod(0o755)
        broker_env = dict(os.environ)
        broker_env["OPENBROWSER_BROKER_SECRET_BACKEND"] = "file"
        broker_env["PATH"] = f"{fake_bin}:{broker_env.get('PATH', '')}"
        broker_proc = subprocess.Popen(
            [
                str(rust_bin),
                "--host",
                "127.0.0.1",
                "--port",
                str(broker_port),
                "--data-dir",
                str(broker_data),
                "--extension-id",
                ext_id,
                "--pairing-secret-file",
                str(secret_file),
                "--harness-home",
                str(fake_home),
                "--no-local-harness-discovery",
                "--no-auto-import",
                "--ready-file",
                str(ready_file),
            ],
            cwd=str(WORKTREE),
            env=broker_env,
            stdout=(out_dir / "rust-broker.log").open("w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if ready_file.exists():
                break
            if broker_proc.poll() is not None:
                raise RuntimeError(f"Rust broker exited {broker_proc.returncode}")
            await asyncio.sleep(0.05)
        ready_info = json.loads(ready_file.read_text()) if ready_file.exists() else {}
        check("rust_broker_started", ready_info.get("engine") == "openbrowser-broker-rust", ready_info)

        # Trigger the extension action on a real HTTP fixture tab to open workspace.html.
        fixture = __import__("extension_runtime").FixtureServer()
        fixture.start()
        fixture_target = await browser_cdp.call(
            "Target.createTarget",
            {"url": f"http://127.0.0.1:{fixture.port}/fixture", "forTab": True},
        )
        await browser_cdp.call(
            "Extensions.triggerAction",
            {"id": ext_id, "targetId": fixture_target["targetId"]},
        )
        workspace_target = await wait_targets(
            cdp_port,
            lambda targets: next(
                (t for t in targets if t.get("url") == f"chrome-extension://{ext_id}/workspace.html"),
                None,
            ),
        )
        page = await connect_target(workspace_target["webSocketDebuggerUrl"])
        await page.call("Page.enable")
        await page.call("Runtime.enable")
        await page.call("Log.enable")
        await page.call("Accessibility.enable")
        await page.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
        )

        # 1. Prove compiled Rust WASM core loaded cleanly under Chrome MV3 CSP.
        await page.wait_for(
            "document.querySelector('.ide-shell')?.getAttribute('data-wasm-engine') === 'openbrowser-wasm-rust'",
            timeout=15,
            description="Rust WASM core loaded inside Chrome MV3",
        )
        wasm_engine = await page.evaluate("document.querySelector('.ide-shell')?.getAttribute('data-wasm-engine')")
        check("rust_wasm_core_loaded_in_chrome_mv3", wasm_engine == "openbrowser-wasm-rust", {"engine": wasm_engine})

        # 2. Pair and connect directly to the compiled Rust openbrowser-broker binary.
        await page.wait_for("document.querySelector('[data-testid=broker-url]') !== null", description="broker-url input")
        await page.set_input("[data-testid=broker-url]", f"ws://127.0.0.1:{broker_port}")
        await page.set_input("[data-testid=pairing-code]", pairing_secret)
        await page.wait_for(
            "document.querySelector('[data-testid=connect-button]')?.disabled === false",
            timeout=10,
            description="connect button ready",
        )
        await click_hittable(page, "[data-testid=connect-button]")
        await page.wait_for(
            "document.querySelector('[data-testid=connection-status]')?.getAttribute('data-status') === 'connected'",
            timeout=20,
            description="connected to Rust broker",
        )
        check("workspace_connected_to_rust_broker", True, {"port": broker_port})

        # 3. T3-GAP-01: Ctrl+, opens the settings modal, traps focus, restores focus on Escape.
        await page.evaluate("document.querySelector('[data-testid=topbar-settings-modal]')?.focus()")
        await page.call("Input.dispatchKeyEvent", {"type": "keyDown", "modifiers": 2, "key": ",", "code": "Comma"})
        await page.call("Input.dispatchKeyEvent", {"type": "keyUp", "modifiers": 2, "key": ",", "code": "Comma"})
        await page.wait_for("Boolean(document.querySelector('[data-testid=settings-modal]'))", timeout=10, description="settings modal via Ctrl+,")
        await page.wait_for(
            "document.activeElement?.getAttribute('data-testid') === 'settings-modal-search'",
            timeout=10,
            description="settings search focused on open",
        )
        focus_state = await page.evaluate("""(() => {
          const modal = document.querySelector('[data-testid=settings-modal]');
          if (!modal) return {count: 0};
          const focusables = [...modal.querySelectorAll('button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])')];
          if (focusables.length > 1) focusables[focusables.length - 1].focus();
          return {count: focusables.length};
        })()""")
        await page.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Tab", "code": "Tab"})
        await page.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Tab", "code": "Tab"})
        await page.wait_for(
            "document.activeElement?.getAttribute('data-testid') === 'settings-modal-search'",
            timeout=5,
            description="focus trap wraps forward",
        )
        await page.call("Input.dispatchKeyEvent", {"type": "keyDown", "modifiers": 8, "key": "Tab", "code": "Tab"})
        await page.call("Input.dispatchKeyEvent", {"type": "keyUp", "modifiers": 8, "key": "Tab", "code": "Tab"})
        backwards_ok = await page.wait_for("""(() => {
          const modal = document.querySelector('[data-testid=settings-modal]');
          if (!modal) return false;
          const focusables = [...modal.querySelectorAll('button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])')];
          return focusables.length > 1 && document.activeElement === focusables[focusables.length - 1];
        })()""", timeout=5, description="focus trap wraps backward")
        check("settings_modal_cmd_comma_focus_trap", focus_state["count"] > 1 and bool(backwards_ok), focus_state)
        await page.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Escape", "code": "Escape"})
        await page.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Escape", "code": "Escape"})
        await page.wait_for("!document.querySelector('[data-testid=settings-modal]')", timeout=10, description="settings modal closed via Escape")
        await page.wait_for(
            "document.activeElement?.getAttribute('data-testid') === 'topbar-settings-modal'",
            timeout=5,
            description="settings focus restored to trigger",
        )
        check("settings_modal_focus_restored", True)

        # 3b. SettingsModal: Voice/People/Usage honest NA, and EX37 MCP redacted diff.
        await click_hittable(page, "[data-testid=topbar-settings-modal]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=settings-modal]'))", description="settings modal open")
        check("settings_modal_open", True)

        await click_hittable(page, "[data-testid=settings-section-voice]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=settings-voice-na]'))", description="voice pane")
        voice_txt = await page.evaluate("document.querySelector('[data-testid=settings-voice-na]')?.textContent || ''")
        check("settings_modal_voice_honest_na", "no microphone permission" in voice_txt.lower(), voice_txt[:140])

        await click_hittable(page, "[data-testid=settings-section-people]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=settings-people-na]'))", description="people pane")
        people_txt = await page.evaluate("document.querySelector('[data-testid=settings-people-na]')?.textContent || ''")
        check("settings_modal_people_honest_na", "single-user local broker" in people_txt.lower(), people_txt[:140])

        await click_hittable(page, "[data-testid=settings-section-usage]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=settings-usage-pane]'))", description="usage pane")
        usage_txt = await page.evaluate("document.querySelector('[data-testid=settings-usage-pane]')?.textContent || ''")
        check(
            "settings_modal_usage_no_invented_numbers",
            "provider billing and credit balances are unavailable" in usage_txt.lower(),
            usage_txt[:160],
        )

        await click_hittable(page, "[data-testid=settings-section-mcp]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=settings-mcp-pane]'))", description="mcp pane")
        await click_hittable(page, "[data-testid=mcp-preview-diff]")
        await page.wait_for(
            "document.querySelector('[data-testid=mcp-diff-output]')?.textContent?.includes('base_sha256') === true",
            timeout=15,
            description="mcp diff output",
        )
        mcp_txt = await page.evaluate("document.querySelector('[data-testid=mcp-diff-output]')?.textContent || ''")
        check(
            "settings_modal_mcp_redacted_diff_preserves_unknown",
            "base_sha256" in mcp_txt
            and "preservedUserOption" in mcp_txt
            and "sk-canary1234567890abcdef" not in mcp_txt,
            {
                "has_unknown_key": "preservedUserOption" in mcp_txt,
                "secret_redacted": "sk-canary1234567890abcdef" not in mcp_txt,
                "bytes": len(mcp_txt),
            },
        )
        check("mcp_preview_does_not_mutate_config", claude_config.read_bytes() == claude_config_before)
        await page.screenshot(out_dir / "settings-modal-mcp-1440.png")
        await click_hittable(page, "[data-testid=settings-modal-close]")
        await page.wait_for("!document.querySelector('[data-testid=settings-modal]')", description="settings modal closed")

        # 4. Collapse sidebar -> zero geometry + EnvironmentPopover (T3-GAP-03).
        sidebar_open_w = await page.evaluate("document.querySelector('#workspace-thread-list')?.getBoundingClientRect().width ?? -1")
        check("sidebar_open_geometry", sidebar_open_w > 0, {"width": sidebar_open_w})
        await click_hittable(page, "[data-testid=toggle-thread-list]")
        await page.wait_for(
            "document.querySelector('.ide-body')?.getAttribute('data-thread-list') === 'closed'",
            description="sidebar collapsed",
        )
        sidebar_w = await page.evaluate("document.querySelector('#workspace-thread-list')?.getBoundingClientRect().width ?? -1")
        check("collapsed_sidebar_zero_geometry", sidebar_w == 0, {"width": sidebar_w})

        await click_hittable(page, "[data-testid=collapsed-environment-trigger]")
        await page.wait_for(
            "Boolean(document.querySelector('[data-testid=collapsed-environment-popover]'))",
            description="env popover open",
        )
        await page.wait_for(
            "(() => { const t = document.querySelector('[data-testid=collapsed-environment-popover]')?.textContent?.toLowerCase() || ''; return t.includes('worktrees') && t.includes('host:'); })()",
            timeout=15,
            description="env popover loaded",
        )
        env_txt = await page.evaluate("document.querySelector('[data-testid=collapsed-environment-popover]')?.textContent || ''")
        check(
            "collapsed_environment_popover_loaded",
            "worktrees" in env_txt.lower() and "host:" in env_txt.lower(),
            env_txt[:200],
        )
        open_editor_visible = await page.evaluate("Boolean(document.querySelector('[data-testid=env-open-editor-code]'))")
        check("collapsed_environment_popover_open_editor_action", open_editor_visible, env_txt[:200])
        await page.screenshot(out_dir / "collapsed-env-popover-1440.png")
        await click_hittable(page, "[data-testid=env-open-editor-code]")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not editor_log.exists():
            await asyncio.sleep(0.1)
        editor_argv = json.loads(editor_log.read_text()) if editor_log.exists() else []
        check(
            "open_editor_spawns_allowlisted_editor_with_project_root",
            any(str(WORKTREE) in arg for arg in editor_argv),
            editor_argv,
        )
        await page.wait_for(
            "!document.querySelector('[data-testid=collapsed-environment-popover]')",
            timeout=10,
            description="env popover closed after opening editor",
        )
        await click_hittable(page, "[data-testid=collapsed-environment-trigger]")
        await page.wait_for(
            "Boolean(document.querySelector('[data-testid=collapsed-environment-popover]'))",
            timeout=10,
            description="env popover reopened",
        )
        await page.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Escape", "code": "Escape"})
        await page.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Escape", "code": "Escape"})
        await page.wait_for(
            "!document.querySelector('[data-testid=collapsed-environment-popover]')",
            timeout=10,
            description="env popover closed via Escape",
        )
        check("collapsed_environment_popover_escape_closes", True)

        # 5. Add Project Source Sheet (T3-GAP-04).
        await click_hittable(page, "[data-testid=topbar-add-project]")
        await page.wait_for(
            "Boolean(document.querySelector('[data-testid=project-source-sheet]'))",
            description="project source sheet open",
        )
        sheet_txt = await page.evaluate("document.querySelector('[data-testid=project-source-sheet]')?.textContent || ''")
        check(
            "add_project_source_sheet_complete",
            all(
                key in sheet_txt
                for key in (
                    "New project",
                    "Local folder",
                    "Git URL",
                    "GitHub repository",
                    "Setup Required",
                )
            ),
            sheet_txt[:220],
        )
        await page.screenshot(out_dir / "project-source-sheet-1440.png")
        # T3-GAP-04: validation error, success preview, confirmed commit, and Backspace back navigation.
        await click_hittable(page, "[data-testid=project-source-local_folder]")
        await page.wait_for(
            "document.activeElement?.getAttribute('data-testid') === 'project-source-target'",
            timeout=10,
            description="source target input focused",
        )
        await page.set_input("[data-testid=project-source-target]", "/tmp/openbrowser-missing-project-source")
        await click_hittable(page, "[data-testid=project-source-validate]")
        await page.wait_for(
            "Boolean(document.querySelector('[data-testid=project-source-sheet] [role=alert]'))",
            timeout=15,
            description="source validation error shown",
        )
        source_error = await page.evaluate("document.querySelector('[data-testid=project-source-sheet] [role=alert]')?.textContent || ''")
        check(
            "add_project_source_validation_error",
            bool(source_error.strip())
            and any(token in source_error.lower() for token in ("invalid", "rejected", "does not exist", "target")),
            source_error[:160],
        )
        await page.set_input("[data-testid=project-source-target]", str(WORKTREE))
        await click_hittable(page, "[data-testid=project-source-validate]")
        await page.wait_for(
            "Boolean(document.querySelector('[data-testid=project-source-preview]'))",
            timeout=15,
            description="source preview shown",
        )
        preview_txt = await page.evaluate("document.querySelector('[data-testid=project-source-preview]')?.textContent || ''")
        check(
            "add_project_source_local_preview_valid",
            str(WORKTREE) in preview_txt and '"valid": true' in preview_txt,
            preview_txt[:200],
        )
        await page.wait_for(
            "Boolean(document.querySelector('[data-testid=project-source-commit]'))",
            timeout=10,
            description="commit button visible",
        )
        await click_hittable(page, "[data-testid=project-source-commit]")
        await page.wait_for(
            "!document.querySelector('[data-testid=project-source-sheet]')",
            timeout=15,
            description="source sheet closed after commit",
        )
        check("add_project_source_local_commit_succeeds", True)

        await click_hittable(page, "[data-testid=topbar-add-project]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=project-source-sheet]'))", description="source sheet reopened")
        await click_hittable(page, "[data-testid=project-source-git_url]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=project-source-target]'))", description="git url source selected")
        await page.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Backspace", "code": "Backspace"})
        await page.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Backspace", "code": "Backspace"})
        await page.wait_for(
            "Boolean(document.querySelector('[data-testid=project-source-search]')) && !document.querySelector('[data-testid=project-source-target]')",
            timeout=10,
            description="Backspace returns to source list",
        )
        check("add_project_source_backspace_returns", True)
        await page.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Escape", "code": "Escape"})
        await page.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Escape", "code": "Escape"})
        await page.wait_for(
            "!document.querySelector('[data-testid=project-source-sheet]')",
            timeout=10,
            description="project source sheet closed via Escape",
        )

        # 6. Parity Workbench (WASM board move + server persistence + all panes).
        await click_hittable(page, "[data-testid=topbar-workbench]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=parity-workbench]'))", description="parity workbench open")
        await click_hittable(page, "[data-testid=parity-tab-board]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=parity-board-grid]'))", description="board grid")
        board_before = await page.evaluate("document.querySelector('[data-testid=parity-board-grid]')?.textContent || ''")
        check(
            "parity_board_seeded_state_loaded",
            "backlog (2)" in board_before and "in_progress (0)" in board_before,
            board_before[:220],
        )
        await click_hittable(page, "[aria-label=\"Move task-1 to in_progress\"]")
        await page.wait_for(
            "(() => { const t = document.querySelector('[data-testid=parity-board-grid]')?.textContent || ''; return t.includes('backlog (1)') && t.includes('in_progress (1)'); })()",
            timeout=15,
            description="board card moved optimistically",
        )
        await asyncio.sleep(0.3)
        await click_hittable(page, "[data-testid=parity-tab-orchestrator]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=parity-orchestrator-pane]'))", description="orchestrator pane")
        orchestrator_txt = await page.evaluate("document.querySelector('[data-testid=parity-orchestrator-pane]')?.textContent || ''")
        check("parity_orchestrator_pane_rendered", bool(orchestrator_txt.strip()), orchestrator_txt[:160])
        await click_hittable(page, "[data-testid=parity-tab-board]")
        await page.wait_for(
            "(() => { const t = document.querySelector('[data-testid=parity-board-grid]')?.textContent || ''; return t.includes('backlog (1)') && t.includes('in_progress (1)'); })()",
            timeout=15,
            description="board move persisted after refetch",
        )
        check("parity_board_move_persisted_to_rust_broker", True)

        for tab_id, pane_id in (
            ("artifacts", "parity-artifacts-pane"),
            ("plugins", "parity-plugins-pane"),
            ("vault", "parity-vault-pane"),
            ("ports", "parity-ports-pane"),
        ):
            await click_hittable(page, f"[data-testid=parity-tab-{tab_id}]")
            await page.wait_for(f"Boolean(document.querySelector('[data-testid={pane_id}]'))", description=f"{tab_id} pane")
            pane_txt = await page.evaluate(f"document.querySelector('[data-testid={pane_id}]')?.textContent || ''")
            check(f"parity_{tab_id}_pane_rendered", bool(pane_txt.strip()), pane_txt[:160])

        await click_hittable(page, "[data-testid=parity-tab-notes]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=parity-notes-pane]'))", description="notes pane")
        await page.set_input('input[placeholder="Note title"]', "Runtime parity note")
        await page.set_input(
            'input[placeholder="Note body (kept in broker notes store)"]',
            "Saved through the Rust broker from a real Chrome run.",
        )
        await page.evaluate(
            "(() => { const b = [...document.querySelectorAll('[data-testid=parity-notes-pane] button')].find((el) => el.textContent?.includes('Save note')); if (!b) throw new Error('missing save note'); b.click(); return true; })()"
        )
        await page.wait_for(
            "document.querySelector('[data-testid=parity-notes-pane]')?.textContent?.includes('Notes (1)') === true",
            timeout=15,
            description="note saved",
        )
        await page.evaluate(
            "(() => { const b = [...document.querySelectorAll('[data-testid=parity-notes-pane] button')].find((el) => el.textContent?.includes('Create snapshot')); if (!b) throw new Error('missing create snapshot'); b.click(); return true; })()"
        )
        await page.wait_for(
            "document.querySelector('[data-testid=parity-notes-pane]')?.textContent?.includes('Verified snapshots (1)') === true",
            timeout=20,
            description="snapshot created",
        )
        notes_txt = await page.evaluate("document.querySelector('[data-testid=parity-notes-pane]')?.textContent || ''")
        check(
            "parity_notes_and_snapshot_saved",
            "Runtime parity note" in notes_txt and "Verified snapshots (1)" in notes_txt,
            notes_txt[:220],
        )

        await click_hittable(page, "[data-testid=parity-tab-board]")
        await page.wait_for("Boolean(document.querySelector('[data-testid=parity-board-grid]'))", description="board for screenshot")
        alerts = await page.evaluate(
            "(() => [...document.querySelectorAll('[data-testid=parity-workbench] [role=alert]')].map((el) => el.textContent))()"
        )
        check("parity_workbench_no_errors", len(alerts) == 0, alerts)
        await page.screenshot(out_dir / "parity-workbench-1440.png")

        # 7. Console/CSP, non-interference, process cleanup, and provenance.
        await page.evaluate("1")
        await sw.evaluate("1")
        console_events = [
            event
            for event in page.events + sw.events
            if event.get("method") in ("Runtime.consoleAPICalled", "Log.entryAdded", "Runtime.exceptionThrown")
        ]
        exceptions = [event for event in console_events if event.get("method") == "Runtime.exceptionThrown"]
        csp_violations = [
            event
            for event in console_events
            if event.get("method") == "Log.entryAdded"
            and (
                "content security policy" in json.dumps(event).lower()
                or "refused to" in json.dumps(event).lower()
            )
        ]
        (out_dir / "console.json").write_text(json.dumps(console_events, indent=1))
        check(
            "no_uncaught_browser_exceptions",
            len(exceptions) == 0,
            {"exceptions": len(exceptions), "console_events": len(console_events)},
        )
        check("no_mv3_csp_violations", len(csp_violations) == 0, {"csp_violations": len(csp_violations)})

        owned_pids = {row["pid"] for row in process_tree(chrome_proc.pid)}
        visible = [w for w in window_snapshot(owned_pids) if w.get("onscreen") and w.get("layer") == 0]
        if HEADFUL:
            check(
                "headful_mode",
                True,
                {"platform": sys.platform, "quartz": Quartz is not None, "owned_pids": len(owned_pids)},
            )
            if Quartz is not None:
                check("headful_browser_window_visible", len(visible) >= 1, visible)
        else:
            check("no_visible_owned_browser_windows", len(visible) == 0, {"visible": visible})
        if Quartz is not None:
            current_dialogs = keychain_dialog_windows()
            new_dialogs = [dialog for dialog in current_dialogs if dialog not in baseline_keychain]
            check("no_keychain_dialog", len(new_dialogs) == 0, {"baseline": baseline_keychain, "current": current_dialogs})

        browser_info = await browser_provenance(browser_cdp)
        try:
            await browser_cdp.call("Browser.close")
            chrome_proc.wait(timeout=5)
        except Exception:
            stop_process(chrome_proc)
        await asyncio.sleep(0.5)
        check("browser_process_tree_exited", not process_tree(chrome_proc.pid), chrome_proc.poll())
        stop_process(broker_proc)
        broker_proc = None
        check("broker_process_stopped", True)

        artifacts = artifact_manifest(out_dir)
        receipt = {
            "schema_version": 1,
            "ok": True,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "headful" if HEADFUL else "headless",
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            "loadavg": list(os.getloadavg()),
            "broker_engine": "openbrowser-broker-rust",
            "wasm_engine": "openbrowser-wasm-rust",
            "state_machine_version": "EX01-EX38",
            "host": host_fingerprint(),
            "browser": browser_info,
            "extension": extension_provenance(ext_id),
            "rust": {
                "broker_binary": {
                    "path": str(rust_bin),
                    "bytes": rust_bin.stat().st_size,
                    "sha256": file_sha256(rust_bin),
                },
                "wasm": {
                    "path": str(wasm_path),
                    "bytes": wasm_path.stat().st_size,
                    "sha256": file_sha256(wasm_path),
                },
                "sources": rust_source_manifest(),
            },
            "code": code_provenance(),
            "scripts": script_provenance(),
            "command": {"argv": sys.argv, "cwd": os.getcwd()},
            "checks_count": len(checks),
            "checks": checks,
            "artifacts": artifacts,
            "out_dir": str(out_dir),
        }
        (out_dir / "runtime-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"ok": True, "checks": len(checks), "out_dir": str(out_dir)}, indent=1))
        return 0
    except Exception as error:
        failure_provenance = None
        try:
            failure_provenance = {
                "schema_version": 1,
                "mode": "headful" if HEADFUL else "headless",
                "host": host_fingerprint(),
                "extension": extension_provenance(ext_id) if ext_id else None,
                "rust": {
                    "broker_binary_sha256": file_sha256(rust_bin),
                    "wasm_sha256": file_sha256(wasm_path),
                    "sources": rust_source_manifest(),
                },
                "code": code_provenance(),
                "scripts": script_provenance(),
                "command": {"argv": sys.argv, "cwd": os.getcwd()},
            }
        except Exception:
            failure_provenance = None
        failure = {
            "schema_version": 1,
            "ok": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "headful" if HEADFUL else "headless",
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            "loadavg": list(os.getloadavg()),
            "error": f"{type(error).__name__}: {error}",
            "checks": checks,
            "provenance": failure_provenance,
        }
        try:
            if page is not None:
                (out_dir / "failure-events.json").write_text(
                    json.dumps(page.events + (sw.events if sw is not None else []), indent=1)
                )
                await page.screenshot(out_dir / "failure.png")
                failure_state = await page.evaluate(
                    "({width: innerWidth, height: innerHeight, text: document.body.innerText.slice(0, 4000)})"
                )
                (out_dir / "failure-state.json").write_text(json.dumps(failure_state, indent=1))
        except Exception:
            pass
        (out_dir / "runtime-receipt.json").write_text(json.dumps(failure, indent=2) + "\n")
        print(json.dumps(failure, indent=1), flush=True)
        raise
    finally:
        if fixture is not None:
            fixture.stop()
        if broker_proc is not None:
            stop_process(broker_proc)
        if chrome_proc is not None and chrome_proc.poll() is None:
            stop_process(chrome_proc)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
