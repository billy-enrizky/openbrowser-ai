---
name: verify-openbrowser-extension
description: Verify the OpenBrowser agent workspace extension, Python and Rust brokers, and MV3 WASM core with pinned Chrome for Testing on a macOS headless profile or a headful Daytona Linux desktop, using real CDP input, isolated profiles, local harness runs, and non-interference oracles. Use when changing the extension, broker, WASM core, onboarding, auth, browser grants, terminal approvals, local harness execution, streaming runs, worktrees, skills, imports, parity workbench, or reconnect behavior.
---

# Verify the OpenBrowser agent workspace extension

<!-- toc:start -->
## Contents

- [1. What this proves](#1-what-this-proves)
- [2. Launch](#2-launch)
  - [2.1. Headful Daytona desktop](#21-headful-daytona-desktop)
- [3. Doctor](#3-doctor)
- [4. Drive](#4-drive)
- [5. Evidence](#5-evidence)
- [6. Cleanup](#6-cleanup)
- [7. Helpers](#7-helpers)
- [8. Maintenance](#8-maintenance)

<!-- toc:end -->

## 1. What this proves

The real unpacked MV3 extension is loaded into pinned Chrome for Testing. The harness opens the full-tab workspace through `Extensions.triggerAction`, pairs with the real broker, drives real DOM and input events over CDP, and checks the exact task oracles. It also proves the run did not disturb the operator: zero owned visible windows, zero new keychain dialogs, and every owned process reaped.

Playwright is not used. The product runtime path is Chrome for Testing over CDP. Set `OPENBROWSER_CHROME_FOR_TESTING` to override the pinned browser executable, `OPENBROWSER_EXTENSION_WORK` to select the working copy, and `OPENBROWSER_EVIDENCE_ROOT` to select the evidence root.

## 2. Launch

Build the extension and start the broker only through the harness. The harness creates a unique temporary profile, an ephemeral CDP port, an isolated HOME, and a broker data directory. It starts the broker with `OPENBROWSER_BROKER_SECRET_BACKEND=file` so the operator keychain is never used.

```sh
repo=$(git rev-parse --show-toplevel)
cd "$repo/extension"
bun install --frozen-lockfile
bun run lint
bun run test
bun run build
cd "$repo/.cursor/skills/verify-openbrowser-extension/scripts"
uv run --with pyobjc-framework-Quartz --project "$repo" python extension_runtime.py
uv run --with pyobjc-framework-Quartz --project "$repo" python extension_workspace_runtime.py
uv run --with pyobjc-framework-Quartz --project "$repo" python extension_rust_parity_runtime.py
```

`extension_runtime.py` covers the first vertical slice and writes to `local_docs/verification/extension/<timestamp>/`. `extension_workspace_runtime.py` covers the workspace, auth (including the interactive `chrome.identity.launchWebAuthFlow` PKCE flow against a fixture authorization endpoint), local harness discovery and model switching, streaming agent runs, stop and process-group receipts, browser RPC, inspector, worktrees, automations, connectors, skills, local harness imports from Codex, Claude Code, Antigravity, Cursor, and OpenCode, search, settings, responsive running-thread layouts, side-panel entry, approval-restart cancellation, tab action audit with durable pending replay and idempotent broker receipts, and reconnect, and writes to `local_docs/verification/extension-workspace/<timestamp>/`. `extension_rust_parity_runtime.py` starts the compiled Rust `openbrowser-broker`, proves the Rust WASM core loads under MV3 CSP (`data-wasm-engine="openbrowser-wasm-rust"`), pairs the real unpacked extension to the Rust broker, and drives the `Cmd/Ctrl+,` settings shortcut with focus trap and focus restore, SettingsModal Voice/People/Usage plus the redacted MCP diff, collapsed-sidebar zero geometry and EnvironmentPopover (loaded metadata, open-in-editor allowlist spawn, Escape close), Add Project SourceSheet (validation error, Local folder preview, confirmed commit, Backspace and Escape back), and ParityWorkbench (persisted board move, Notes and Snapshots, Workers, Artifacts, Plugins, Vault, Ports). It writes to `local_docs/verification/extension-rust-parity/<timestamp>/` with Rust binary, WASM, source, extension, browser, and script hashes.

Each script prints one JSON line per check and a final `ok: true` summary. A run is ready only when the receipt exists and `ok` is true.

### 2.1. Headful Daytona desktop

Headless is not the only proof. Run the same harness headful on a Daytona Linux desktop with the pinned Chrome for Testing Linux build:

```sh
cd "$repo/.cursor/skills/verify-openbrowser-extension/scripts"
OPENBROWSER_EXTENSION_WORK="$repo" uv run --with 'daytona[v0-sdk]==2.18.0' --no-project python daytona_headful_runtime.py --mode all
```

`--mode all` runs the vertical, workspace, and Rust parity harnesses; `--mode both` keeps the first two, and `--mode rust-parity` runs only the Rust parity harness. The script reads `DAYTONA_API_KEY` from the main repository `.env` (never printed), uploads `extension/dist`, the Python broker package, the Rust broker source, `plugin/`, and all three harness scripts, compiles `openbrowser-broker` in the Linux sandbox with Cargo, starts Chrome on `DISPLAY=:0` with `OPENBROWSER_HEADFUL=1` and `OPENBROWSER_CHROME_NO_SANDBOX=1`, captures desktop frames during the run, downloads the evidence archive, and deletes the sandbox in `finally`. In headful mode the harness replaces the macOS-only `no_visible_owned_browser_windows` and `no_keychain_dialog` checks with an explicit `headful_mode` check and never claims a vacuous non-interference oracle. The receipt records `provenance.mode` as `headful` or `headless`.

Local execution is headless only. All three harnesses fail closed before creating a profile or launching Chrome when `OPENBROWSER_HEADFUL=1` is set outside a Daytona Linux sandbox (`OPENBROWSER_DAYTONA_SANDBOX=1` and `sys.platform == 'linux'`). Never run or open Chrome for Testing headful on the operator host.

Environment overrides for headless local runs: `OPENBROWSER_CHROME_FOR_TESTING`, `OPENBROWSER_BROKER_PYTHON` (for example `/usr/local/bin/python3` with `PYTHONPATH` pointing at a broker-only package), and `OPENBROWSER_EVIDENCE_ROOT`. `OPENBROWSER_CHROME_NO_SANDBOX=1` is for the Daytona container only. `OPENBROWSER_HEADFUL=1` is reserved for `daytona_headful_runtime.py`, which also sets `OPENBROWSER_DAYTONA_SANDBOX=1` inside the sandbox; the harnesses refuse it everywhere else.

## 3. Doctor

Run these read-only checks before driving an existing instance:

```sh
cd "$(git rev-parse --show-toplevel)"
printf 'extension version: '; uv run python -c "import json; print(json.load(open('extension/manifest.json'))['version'])"
printf 'dist present: '; test -f extension/dist/manifest.json && echo yes || echo no
printf 'browser: '; test -x "${OPENBROWSER_CHROME_FOR_TESTING:-/Users/billy/.cache/puppeteer/chrome/mac_arm-158.0.8127.88/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing}" && echo pinned-cft-present || echo missing
printf 'working copy changes: '; git status --short | wc -l
printf 'broker processes: '; pgrep -f 'openbrowser.broker.cli' | wc -l
```

Do not drive an instance you did not start. The harness refuses shared profiles by creating a new temporary directory for every run.

## 4. Drive

Stable handles used by the harness:

- Workspace: `[data-testid=broker-url]`, `[data-testid=pairing-code]`, `[data-testid=connect-button]`, `[data-testid=harness-select]`, `[data-testid=model-select]`, `[data-testid=effort-select]`, `[data-testid=permission-select]`.
- Auth: `[data-testid=auth-oauth]`, `[data-testid=oauth-signin]`, `[data-testid=auth-api-key]`, `[data-testid=api-key-input]`, `[data-testid=validate-api-key]`, `[data-testid=clear-api-key]`, `[data-testid=revoke-oauth]`.
- Onboarding: `[data-testid=onboarding]`, `[data-testid=install-skills]`, `[aria-label="Dismiss setup checklist"]`.
- Terminal: `[data-testid=request-terminal]`, `[data-testid=approve-terminal]`, `[data-testid=terminal-output]`, `[data-testid=stop-terminal]`.
- Browser: `[data-testid=create-tab]`, `.tab-row`, `[data-testid=scope-<tab>]`, `[data-testid=read-<tab>]`, `[data-testid=capture-<tab>]`, `[data-testid=close-<tab>]`, `[data-testid=tab-read-result]`, `[data-testid=tab-audit-pending]`, `.screenshot img`.
- Inspector: `[aria-label="Show inspector"]`, `.inspector-tabs button`, `[data-testid=inspector-read-<tab>]`, `[data-testid=inspector-capture-<tab>]`, `[data-testid=inspector-read-result]`, `.inspector-screenshot`.
- Threads and projects: `[aria-label="Threads and Tasks"]`, `[aria-label="Workspaces and Projects"]`, `.thread-row`, `[data-testid=thread-workspace]`, `#thread-composer`, `[data-testid=thread-harness-select]`, `[data-testid=thread-model-select]`, `[data-testid=thread-effort-select]`, `[data-testid=thread-permission-select]`, `[data-testid=send-message]`, `[data-testid=stop-run]`, `[data-testid=run-state]`, `#worktree-root`, `#worktree-name`, `#worktree-branch`, `[data-testid=create-worktree]`, `[data-testid=cleanup-<name>]`.
- Automations, connectors, skills, search, settings: `#automation-name`, `#automation-prompt`, `#automation-cwd`, `#automation-argv`, `#automation-interval`, `#connector-id`, `#webhook-url`, `#connector-secret`, `[aria-label="Skills, Extensions, Plugins"]`, `[aria-label="Global search"]`, `[aria-label="Settings"]`.
- Imports: `[aria-label=Imports]`, `[data-testid=import-now]`, `.toggle-row input`, `.search-result`.
- Shell: `[aria-label="Show inspector"]`, `[aria-label="Hide inspector"]`, `.statusbar`, `.inspector-tabs button`, `[data-testid=connection-status]`, `[data-testid=open-side-panel]`, `[data-testid=refresh-tabs]`, `[data-testid=tab-list-total]`.
- Thread sidebar: `[data-testid=toggle-thread-list]`, `[data-testid=thread-list]`, `[data-testid=thread-list-resize]`.

The harness uses real `Input.dispatchMouseEvent` clicks and native value setters with bubbling `input` and `change` events. It does not call product internals. Screenshot capture uses a 60-second CDP timeout with one retry so a loaded shared CI host does not turn a slow frame capture into a false product failure.

## 5. Evidence

A passing run contains:

- `runtime-receipt.json` with every check and `ok: true`.
- `console.json` with console, log, and exception events.
- `trace.json` for the vertical slice.
- `workspace-<width>-<theme>.png` at 375, 768, 1024, and 1440 in dark and light, captured on the running thread workspace with the composer, streamed conversation, collapsible sidebar, and inspector at supported widths.
- `receipt.json` for the vertical slice, including terminal, browser actions, and data-flow decision.
- `star-prompt.png` for the dismissible repository prompt.
- Rust parity runs also include `settings-modal-mcp-1440.png`, `collapsed-env-popover-1440.png`, `project-source-sheet-1440.png`, and `parity-workbench-1440.png`.

The non-interference checks are mandatory in headless mode: `no_visible_owned_browser_windows`, `no_keychain_dialog`, `browser_process_tree_exited`, and `broker_process_stopped`. A failure in any of them fails the run. Headful runs record `headful_mode` instead of the two macOS-only window or keychain checks, and still require `browser_process_tree_exited` and `broker_process_stopped`.

## 6. Cleanup

Each harness stops its own broker, browser process group, fixture server, and temporary directory in `finally`. It never kills by process name. Evidence remains under `local_docs/verification/` after cleanup. If a run is interrupted, inspect `ps -eo pid,pgid,command` for the exact temporary profile path and terminate only that process group.

## 7. Helpers

- `scripts/extension_runtime.py`: first vertical slice, 27 checks headless / 26 checks headful, including harness-switch model/effort/permission resolution.
- `scripts/extension_workspace_runtime.py`: full workspace, 194 checks headless / 193 checks headful, including compiled Rust WASM core load (`openbrowser-wasm-rust`), parity SettingsModal and ProjectSourceSheet checks, real local harness discovery, atomic model switching, streamed runs, timeout and truncation UI with a bounded 16,000-character long-reply preview and `Show more` 8,000-character window, stop proof, Escape-to-stop with hint and toast overlap oracle, parallel worker activity, inspector cards, and live worker screenshots, tab action audit rows for create, group, close, declined close, and duplicate replay, explorer back, filter empty state, refresh against disk changes, read error and retry, automation deletion so the scheduler stops, exact bulk import counts with non-import thread diagnostics, import coverage for five local harnesses, computed inspector collapse, interactive OAuth UI (chrome.identity launch, PKCE S256 challenge, exact chromiumapp.org redirect, token exchange without client_secret, broker state, no token in DOM or URL, revoke), least-privilege Chrome permissions, accurate data-flow notice copy, concurrent single-tab debugger exclusivity, reconnect send hit-testing, uncaught-exception checks, running-thread screenshots, keyboard resize, collapse, mounted-state preservation, bundled Geist font load, Orca-style dark and light surface tokens, the `Worked for` turn status line, compact composer layout and context copy, status-bar fit at every width, and narrow overlay sidebar fit at 375 px.
- `scripts/extension_rust_parity_runtime.py`: Rust broker, MV3 WASM core, and parity workbench runtime, 29 checks headless (including the macOS keychain dialog check when Quartz is available) and 28 checks headful on Linux, covering pair/connect, SettingsModal Voice/People/Usage/MCP redaction, collapsed sidebar and EnvironmentPopover, ProjectSourceSheet, persisted board move, Notes/Snapshots, all parity panes, MV3 CSP, provenance hashes, and process cleanup.
- `scripts/daytona_headful_runtime.py`: host-side Daytona Linux desktop runner for the vertical, workspace, and Rust parity harnesses, with Cargo build in the sandbox, desktop frames, evidence download, and sandbox deletion.

All four are executable and self-contained. The harnesses import only the Python standard library plus `psutil`, `Quartz` (optional on Linux), and `websockets`; the Daytona runner uses the `daytona[v0-sdk]==2.18.0` client.

## 8. Maintenance

Use `/maintain-verification-skill` after UI or broker changes. The feature map is the coverage contract; a new user-facing surface needs a feature file and a live check before the skill is considered current. Runtime receipts declare `EX01-EX38` across the full extension, Rust broker, WASM core, and parity state-machine suite.
