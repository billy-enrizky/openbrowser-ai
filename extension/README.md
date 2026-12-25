# OpenBrowser Agent Workspace extension

Version: 0.2.0

A full-tab agent IDE and optional side panel for OpenBrowser. The extension is a client of a local loopback OpenBrowser broker in this build. It is not a popup with a WebSocket, and it does not run shell commands inside Chrome.

## What it does

- Opens a full-tab workspace from the extension action. The workspace topbar and command palette open the optional side panel.
- Pairs with the local broker using a pairing code and first-message authentication. No bearer token is placed in a WebSocket URL.
- Shows connection, host, harness, model, effort, permission mode, run state, and memory.
- Runs one explicitly approved terminal command through a broker-owned PTY and proves the owned process group is gone on stop, with observed escaped-descendant reporting.
- Lists tabs and windows, lets the user choose scope, and performs focus, read, create, close, group, and screenshot only within that scope.
- Provides threads, projects, worktrees, automations, connectors, skills, search, settings, a command palette, and a right inspector.
- Keeps the thread sidebar and inspector collapsible and mounted while hidden, with keyboard resize, persisted width, and a topbar environment popover when collapsed. Switching harness replaces the model catalog, selected model, effort, provider, and permission mode together via the locally bundled Rust WebAssembly policy core (`assets/openbrowser_core.wasm`).
- Provides a searchable Settings sheet (including redacted MCP configuration diff/apply and honest Voice/People/Usage disclosures), an Add Project source sheet, and a Parity Workbench for Boards, Workers, Artifacts, Plugins, Notes and Snapshots, Session Vault, and Ports.
- Discovers installed Codex, Claude Code, OpenCode, and Cursor CLIs as execution harnesses, renders capability-driven model and effort pickers, and runs broker-owned streaming agent processes with stop and process-group receipts.
- Renders a running-thread workspace with streamed assistant output, tool activity, usage when reported by the harness, and a compact harness/model/effort/permission composer.
- Installs the canonical OpenBrowser CLI and MCP skills into isolated or user-selected Codex, Claude, and agent skill directories with a receipt.
- Discovers local Codex, Claude Code, Antigravity, Cursor, and OpenCode configuration, MCP servers, skills, and settings. Imports Codex, Claude Code, Antigravity, Cursor, and OpenCode session history automatically by default, with incremental cursors and redaction.

## Architecture

```mermaid
flowchart LR
  U[User] --> E[Extension workspace or side panel]
  E -->|authenticated RPC| B[Local OpenBrowser broker]
  E -->|scoped grants| C[Chrome tabs, windows, and CDP]
  B --> H[Harness and provider adapters]
  B --> T[PTY and process groups]
  B --> W[Git worktrees]
  B --> S[Secrets and audit]
```

The extension owns browser grants, page context, and the workspace. Extension-side policy validation, atomic harness switching, tab audit origin sanitization, board layout reduction, MCP diff preview, and secret redaction execute locally inside the compiled Rust WebAssembly module (`assets/openbrowser_core.wasm`, built from `rust/crates/openbrowser-wasm`) under MV3 CSP (`script-src 'self' 'wasm-unsafe-eval'; object-src 'none';`) with no `'unsafe-eval'` and no remote executable code. The broker (implemented in Rust at `rust/crates/openbrowser-broker`, alongside the legacy Python broker migration input in `src/openbrowser/broker/` and the Rust Chrome Native Messaging host at `rust/crates/openbrowser-native-host`) owns terminal PTYs, worktrees, harness adapters, model routing, durable run state, and secrets. The MV3 service worker only opens the workspace and handles short browser-capability requests.

## Install

1. Build the extension:

   ```sh
   cd extension
   bun install --frozen-lockfile
   bun run build
   ```

2. Open `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select `extension/dist`. Copy the 32-character extension ID shown on the card.
3. Start the local broker from the repository root with that ID (either the Rust broker binary or the Python broker CLI):

   ```sh
   # Rust broker (target stack; build via `cargo build --release -p openbrowser-broker` in `rust/`)
   ./rust/target/release/openbrowser-broker --extension-id <chrome-extension-id> --print-pairing-code

   # Python broker (migration input)
   uv run python -m openbrowser.broker.cli --extension-id <chrome-extension-id> --print-pairing-code
   ```

   The command prints the loopback URL, host ID, and pairing code. The default data directory is `~/.openbrowser/broker`. The ID binds the broker to this installation's `chrome-extension://` Origin.
4. Click the OpenBrowser action, enter the broker URL and pairing code, and connect.

The bootstrap code is valid for 15 minutes. To pair a new surface after that window, or after revoking a session, run this local command and enter the new code before its printed expiry:

```sh
uv run python -m openbrowser.broker.cli --data-dir ~/.openbrowser/broker --renew-pairing-code
```

The command writes a mode-0600 renewal file for the running broker and exits. It does not restart the broker or restore a revoked session.

For a packaged build:

```sh
cd extension
bun run package
```

The deterministic archive and hash manifest are written to `extension/build/`.

## Local harness execution and imports

The broker reads local harness state from the user's home directory. Automatic import is on by default and can be turned off in the Imports view or with `OPENBROWSER_BROKER_AUTO_IMPORT=0`. Codex, Claude Code, Antigravity, and Cursor JSONL sessions are streamed from byte cursors, so large rollouts are not loaded into memory. Antigravity reads `brain/<id>/.system_generated/logs/transcript_full.jsonl` or `transcript.jsonl`; Cursor reads `projects/*/agent-transcripts/**/*.jsonl` and joins optional chat metadata. OpenCode sessions are read from its local SQLite database with row cursors and the same deterministic, redacted projection. Projection-only sessions currently expose user prompts when the local assistant rows have empty content; no assistant text is fabricated.

Installed local Codex, Claude Code, OpenCode, and Cursor CLIs appear as execution harnesses when the broker discovers them. The broker owns one active run per thread, the process, PTY, environment allowlist, model and effort launch mapping, permission flags, streamed event parsing, stop, process-group proof, and per-run receipts. Harness-native sign-in stays in the CLI; OpenBrowser does not copy those tokens. Codex has a fixture-run-verified adapter; Claude Code, OpenCode, and Cursor are marked experimental until authenticated end-to-end runs are verified.

Session files with credential-like names and known token stores are skipped. MCP environment and header values are stored as key names only. Imported history stays in the broker journal on this machine and counts against the journal quota. The importer stops before the quota reserve and reports the remaining work instead of failing the journal. Automatic import can be disabled globally or per harness. Remove imported history removes the imported threads with tombstones; the append-only journal retains prior bytes until the broker data directory is deleted.

## Permissions

The extension requests the narrowest permissions that work. Required permissions are `tabs`, `storage`, `sidePanel`, and `debugger`. Optional permissions are `identity` and `tabGroups`. No host permissions are declared, and page-text extraction is not implemented. Chrome does not allow `debugger` as an optional permission, so attachment remains gated by explicit per-tab HTTP(S) scope inclusion, a visible indicator, 30-second expiry, and automatic detach.

See [permission-justifications.md](permission-justifications.md) for the per-permission rationale and [privacy.html](privacy.html) for the privacy policy.

## Security and data flow

- Pairing uses a 144-bit bootstrap code with a 15-minute TTL, attempt throttling, and first-message authentication. Resume tokens live in `chrome.storage.session`, not `chrome.storage.local`. Local re-pairing uses a short-lived mode-0600 file.
- The broker journal is hash-chained and strictly validated. A one-time migration marker protects legacy state. The default hard write quota is 1 GiB via `OPENBROWSER_BROKER_MAX_JOURNAL_BYTES`; the broker does not silently truncate audit history.
- Pending approvals do not survive a broker restart. The broker appends `approval.cancelled`, and the workspace clears stale approval UI.
- Provider OAuth uses Authorization Code with PKCE and a broker-side token exchange. No client secret is shipped.
- API keys are sent only to the broker for validation and OS-backed storage. The input is cleared immediately.
- Page text stays in the browser and is not sent to a model or local harness run. Screenshots are raw local captures that cross the authenticated loopback broker only for the active workspace and are not saved in broker records or sent to models. Attachments are thread notes only. A data-flow notice is shown before any model sharing.
- `chrome.debugger` is attached only after explicit in-product consent, accepts only `Page.captureScreenshot`, serializes attach and detach, attaches to one HTTP(S) tab at a time, expires after 30 seconds, and detaches after capture, scope exclusion, cross-origin navigation, reload, tab removal, disconnect, or suspend.
- Codex and Claude runs pass verified no-persistence flags; OpenCode and Cursor native session stores remain harness-controlled and outside OpenBrowser retention and purge.
- Harness permission flags govern built-in CLI tools. Same-user hooks, MCP servers, plugins, custom agents, and harness-internal subagents are trusted out-of-band code. Codex non-full-access runs pass `--no-subagents`; OpenBrowser does not create wider subagents.
- Page text is untrusted. Direct terminal commands derived from page content require provenance and explicit approval for destructive actions.

## Verification

The project-local runtime skill is `.cursor/skills/verify-openbrowser-extension/`. It loads the real unpacked extension into pinned Chrome for Testing, drives it over CDP, and checks headless non-interference, no keychain dialog, and process cleanup.

```sh
cd extension
bun run lint
bun run test
bun run build
cd ../.cursor/skills/verify-openbrowser-extension/scripts
uv run --project ../../../.. --with pyobjc-framework-Quartz python extension_runtime.py
uv run --project ../../../.. --with pyobjc-framework-Quartz python extension_workspace_runtime.py
uv run --project ../../../.. --with pyobjc-framework-Quartz python extension_rust_parity_runtime.py
```

Formal models and mutant checks live in `local_docs/skills/formal-verify-openbrowser-extension/`.

## Current limits

- Local Codex, Claude Code, OpenCode, and Cursor harness execution streams through the broker when the CLI is installed. Codex is fixture-run verified; the other adapters are help-and-parser verified and marked experimental until an authenticated end-to-end run is completed. The managed OpenBrowser provider adapter supports capability and credential flows, but direct provider agent execution for that adapter is not enabled in this build.
- Antigravity chunk-only transcripts are not merged when no monolithic transcript exists. Cursor ACP `store.db` conversations are not imported; Cursor agent-transcript JSONL sessions are. OpenCode sessions are imported from `~/.local/share/opencode/opencode.db`; the `account`, `credential`, `control_account`, and `session_share` tables are never queried.
- Interactive `chrome.identity.launchWebAuthFlow` requires a headful browser and is covered in Daytona, not in the local headless lane.
- Remote multi-host control-plane scheduling is not implemented. This build accepts loopback broker URLs only and rejects non-loopback binds.
- Token usage appears when the harness reports it and is shown as unavailable otherwise; OpenBrowser never estimates it.

## Store and public surfaces

- [Store listing](store-listing.md)
- [Public-surface manifest](public-surface.json)
- [Privacy policy](privacy.html)
- [Permission justifications](permission-justifications.md)
