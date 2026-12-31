# OpenBrowser Agent Workspace extension

<!-- toc:start -->
## Contents

- [1. What it does](#1-what-it-does)
- [2. Architecture](#2-architecture)
- [3. Install](#3-install)
  - [3.1. First setup](#31-first-setup)
- [4. Local harness execution and imports](#4-local-harness-execution-and-imports)
- [5. Permissions](#5-permissions)
- [6. Security and data flow](#6-security-and-data-flow)
- [7. Verification](#7-verification)
- [8. Current limits](#8-current-limits)
- [9. Store and public surfaces](#9-store-and-public-surfaces)

<!-- toc:end -->

Version: 0.2.0

A full-tab agent IDE for OpenBrowser. The extension is a client of a local loopback OpenBrowser broker in this build. It is not a popup with a WebSocket, and it does not run shell commands inside Chrome.

## 1. What it does

- Opens a full-tab workspace from the extension action and connects automatically to the local runtime via the origin-pinned Chrome Native Messaging host (`com.openbrowser.broker`), starting the local broker on demand when needed. Manual loopback pairing remains available at any time. The workspace views menu in the topbar lists the primary Threads and Projects views plus optional views.
- Opens the setup on a new install as a single focused column: a Start step, install OpenBrowser on this computer (macOS and Linux: copy the `curl -fsSL https://openbrowser.me/install.sh | bash` line; Windows: Download OpenBrowser, then Open), install Codex, Claude Code, Cursor or OpenCode with each maker's own installer, sign in with each agent's own command or save an API key or company account, create or choose a project, then watch the example. "Finish later" leaves one card and one button. "Start my first chat" creates the first thread in the chosen project and opens the four-stop tour; Settings, General has "Show the tour again".
- Recognizes user shell and OS configuration variables across macOS (`~/.zshrc`, `~/.zprofile`, `~/.zshenv`, `~/.bashrc`, `~/.profile`), Linux (`/etc/environment`, `~/.config/environment.d/*.conf`, `~/.bashrc`, `~/.zshrc`, `~/.config/fish/config.fish`), and Windows (`HKLM`/`HKCU` Environment registry keys and PowerShell profiles) for `PATH` discovery, provider API key detection, and local harness execution while redacting all secret values.
- Pairs with the local broker using a pairing code and first-message authentication. No bearer token is placed in a WebSocket URL.
- Shows connection, host, harness, model, effort, permission mode, run state, and memory.
- Runs one explicitly approved terminal command through a broker-owned PTY and proves the owned process group is gone on stop, with observed escaped-descendant reporting.
- Lists every tab and window in the current browser profile and supports focus, metadata read, workspace-label rename, navigate, pin, mute, reload, discard, duplicate, move, create, close, and confirmed bulk close of other tabs without a scope grant. A bounded page read for a mentioned tab uses the mention as per-message consent; screenshots, persistent debugger attachment, and agent browser RPC remain gated by an explicit per-tab scope grant.
- Supports `@tab:<id>` mentions from the message box, with keyboard selection, removable chips, and per-message reads of every mentioned existing tab while agent browser access is on. Provenance stays limited to tab id, sanitized origin, and read scope state; mentioning a tab never changes workspace tab scope.
- Provides threads, projects, worktrees, automations, connectors, skills, search, settings, a command palette, and a collapsible right inspector that is icon-only by default with a toggle that expands every tab label. The Files panel views, creates, edits, and deletes project files through explicit approval.
- Keeps the thread sidebar and inspector collapsible and mounted while hidden, with keyboard resize, persisted width, and a topbar environment popover when collapsed. Switching harness replaces the model catalog, selected model, effort, provider, and permission mode together via the locally bundled Rust WebAssembly policy core (`assets/openbrowser_core.wasm`).
- Provides a searchable Settings sheet (including redacted MCP configuration diff/apply and honest Voice/People/Usage disclosures), an Add Project source sheet, optional workspace views for Boards, Artifacts, Plugins, Session Vault, and Imports, and a Workers inspector for subagents and parallel workers.
- Discovers installed Codex, Claude Code, OpenCode, and Cursor CLIs as execution harnesses, renders capability-driven model and effort pickers, and runs broker-owned streaming agent processes with stop and process-group receipts.
- Renders a running-thread workspace with streamed assistant output, tool activity, explicit input, output, or total token labels when reported, and a compact harness/model/effort/permission composer. Agent runs have no automatic timeout by default.
- Renders streamed assistant replies with headings, emphasis, highlight marks, safe links, nested bullets, hierarchical numbering, task lists, aligned tables, fenced code with syntax colors and copy, charts, interactive blocks, every Mermaid diagram type, draw.io files (also compressed and with several pages), and Excalidraw files drawn locally as SVG, with a message that names the line of a mistake, and locally bundled KaTeX inline or display math. Invalid or oversized LaTeX falls back to source text, and math trust stays disabled so model-authored commands cannot create links or raw HTML.
- Installs the canonical OpenBrowser CLI and MCP skills into isolated or user-selected Codex, Claude, and agent skill directories with a receipt.
- Discovers local Codex, Claude Code, Antigravity, Cursor, and OpenCode installations with the names of their MCP servers and skills. Lists their sessions automatically by default and opens the newest messages of a session, with keys removed.

## 2. Architecture

```mermaid
flowchart LR
  U[User] --> E[Extension workspace]
  E -->|authenticated RPC| B[Local OpenBrowser broker]
  E -->|scoped grants| C[Chrome tabs, windows, and CDP]
  B --> H[Harness and provider adapters]
  B --> T[PTY and process groups]
  B --> W[Git worktrees]
  B --> S[Secrets and audit]
```

The extension owns browser grants, page context, and the workspace. Extension-side policy validation, atomic harness switching, tab audit origin sanitization, board layout reduction, MCP diff preview, and secret redaction execute locally inside the compiled Rust WebAssembly module (`assets/openbrowser_core.wasm`, built from `rust/crates/openbrowser-wasm`) under MV3 CSP (`script-src 'self' 'wasm-unsafe-eval'; object-src 'none';`) with no `'unsafe-eval'` and no remote executable code. The broker (`rust/crates/openbrowser-broker`, started by the Chrome Native Messaging host in `rust/crates/openbrowser-native-host`) owns terminal PTYs, worktrees, harness adapters, model routing, durable run state, and secrets. The MV3 service worker only opens the workspace and handles short browser-capability requests.

## 3. Install

The setup page installs the local program with one download per system:

- macOS and Linux: `curl -fsSL https://openbrowser.me/install.sh | bash`.
- Windows: `https://openbrowser.me/download/windows` (`OpenBrowser-Setup.exe`).

`installer/install.sh` downloads the matching `openbrowser-installer-*` asset and `SHA256SUMS` from the latest GitHub release, checks the SHA-256, and runs the installer. The installer (`rust/crates/openbrowser-installer`) embeds `openbrowser-broker` and `openbrowser-native-host`, places them in `~/.openbrowser/bin` (`%LOCALAPPDATA%\OpenBrowser\bin` on Windows), and writes the native messaging manifest through `openbrowser-native-host --install-user` for the extension ids it finds in the browser profiles (name `OpenBrowser Agent Workspace`) and any `--extension-id`. `.github/workflows/runtime-release.yml` builds the assets on a release.

The manual path builds the same programs from source:

1. Install [Bun](https://bun.sh) and [Rust](https://rustup.rs) 1.89 or newer. Build the policy module, the broker, the native host, and the extension from the repository root. The extension build copies the policy module, so build that first:

   ```sh
   rustup target add wasm32-unknown-unknown
   cd rust
   cargo build --locked --release --target wasm32-unknown-unknown -p openbrowser-wasm
   cargo build --locked --release -p openbrowser-native-host -p openbrowser-broker
   cd ../extension
   bun install --frozen-lockfile
   bun run build
   cd ..
   ```

2. Open `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select `extension/dist`. Copy the 32-character extension ID shown on the card.
3. Register the origin-pinned native messaging host once for zero-click auto-connect when clicking the extension icon (supports macOS, Linux, and Windows):

   ```sh
   ./rust/target/release/openbrowser-native-host --install-user --extension-id <chrome-extension-id>
   ```

   On Windows the two programs end in `.exe`. Keep them in the same folder, because the native host starts the broker that sits beside it.

   Clicking the OpenBrowser extension action now connects automatically and starts the local broker with your shell/OS environment if it is stopped. You can also launch the broker manually with `--print-pairing-code`:

   ```sh
   ./rust/target/release/openbrowser-broker --extension-id <chrome-extension-id> --print-pairing-code
   ```

   The command prints the loopback URL, host ID, and pairing code. The default data directory is `~/.openbrowser/broker`. The ID binds the broker to this installation's `chrome-extension://` Origin.
4. Click the OpenBrowser action. When `com.openbrowser.broker` is registered, the workspace connects automatically; for manual pairing, enter the broker URL and pairing code and connect.

The bootstrap code is valid for 15 minutes. To pair a new surface after that window, or after revoking a session, run this local command and enter the new code before its printed expiry:

```sh
./rust/target/release/openbrowser-broker --renew-pairing-code
```

The command writes a mode-0600 renewal file for the running broker and exits. It does not restart the broker or restore a revoked session.

### 3.1. First setup

The first page of a new install is the setup. It replaces the thread list, the conversation and the inspector. The sidebar shows Projects and Threads by default, and More views reveals the other 12 destinations, so all 14 stay one click away. The state comes from the computer each time, so a closed tab or a restart continues at the right step.

1. **Start.** One heading, one sentence, one button, "Get started".
2. **Install OpenBrowser on this computer.** macOS and Linux show `curl -fsSL https://openbrowser.me/install.sh | bash` with a Copy button and three numbered steps; paste it into Terminal and the page continues by itself. Windows shows Download OpenBrowser, then Open, also with three numbered steps; the `downloads` and `downloads.open` permissions are requested at that click, and a refusal shows a normal download link. No administrator password is asked.
3. **Which agents do you want to use?** Codex and Claude Code are selected at first; Cursor and OpenCode are offered. The broker downloads and runs each maker's own installer on its own machine (HTTPS only, the maker's hosts only) and finds the new agent without a restart. No Node or administrator password is needed.
4. **Sign in to your agents.** "Sign in" runs the agent's own command (`codex login`, `claude auth login`, `cursor-agent login`) and waits for its own status command; OpenBrowser never reads, copies or stores those sign-in tokens. Or fill in one account form: API key, Amazon Bedrock, Google Vertex AI (Codex only when the Google Cloud program is found), Microsoft Azure or LiteLLM. "Save and test" sends one small request ("Reply with OK.") and reports each agent separately. Secrets go to the broker secret store under `agent-account:<agent>`; non-secret fields (region, project, model, base URL) go to the broker's `accounts.json`. Codex company accounts use the generated profile `openbrowser`, which holds no key; the person's own `config.toml` is left alone.
5. **Where should your agents work?** "Create a new project" makes a folder in `~/Projects`, with a first empty version when Git is usable; "Choose a folder I already have" opens the system folder window and leaves the folder unchanged.
6. **One message, several agents.** An example that uses none of the person's plan and sends no request to the broker. "Start my first chat" creates the first thread in the chosen project and starts the four-stop tour: write what you want, `@` to show a tab, Several agents, and New thread. Escape, "Skip the tour" or "Done" ends it; it runs once; Settings, General, "Show the tour again" opens it again.

"Finish later" appears in steps 2 to 4 and leaves one card ("Setup is not finished") with one button ("Finish setup"). New thread, Send and Choose a folder open the first unfinished step. The runtime address and pairing code are in Settings, section Connection.

For a packaged build:

```sh
cd extension
bun run package
```

The deterministic archive and hash manifest are written to `extension/build/`.

## 4. Local harness execution and imports

The broker reads local agent state from the user's home directory. It lists the newest 5,000 sessions of each agent and copies no messages. Opening a session reads its newest messages from the agent's own file, so a very large session opens as fast as a small one. The list is refreshed every 15 minutes. Automatic import is on by default and can be turned off in the Imports view or with `OPENBROWSER_BROKER_AUTO_IMPORT=0`. Codex and Claude Code sessions are JSONL files. Antigravity uses `brain/<id>/.system_generated/logs/transcript_full.jsonl` or `transcript.jsonl` and its cached titles. Cursor uses `projects/*/agent-transcripts/**/*.jsonl` and optional chat metadata. OpenCode sessions come from its local SQLite database, which is opened for reading only. Antigravity chunk-only transcripts and Cursor ACP `store.db` conversations are not listed.

Installed local Codex, Claude Code, OpenCode, and Cursor CLIs appear as execution harnesses when the broker discovers them. The broker owns one active run per thread, the process, PTY, environment allowlist, model and effort launch mapping, permission flags, streamed event parsing, stop, process-group proof, and per-run receipts. Harness-native sign-in stays in the CLI; OpenBrowser does not copy those tokens. Codex has a fixture-run-verified adapter; Claude Code, OpenCode, and Cursor are marked experimental until authenticated end-to-end runs are verified.

Links and session files with credential-like names are skipped. Titles and messages are redacted before they are saved or shown. Of the agent settings, only the names of MCP servers and skills are read. Automatic import can be disabled globally or per agent. Remove imported sessions empties the list and keeps it empty until the user imports again; the files of the agents are never changed.

## 5. Permissions

The extension requests the narrowest permissions that work. Required permissions are `tabs`, `storage`, `debugger`, and `nativeMessaging`. Optional permissions are `identity`, `tabGroups`, `downloads`, and `downloads.open`. No host permissions are declared. A `@tab:<id>` mention is per-message read consent for every existing mentioned tab while agent browser access is on. HTTP and HTTPS tabs return a bounded snapshot of at most 300 title characters, the sanitized origin, and 4,000 visible text characters through a short-lived debugger grant that detaches in `finally`; non-web tabs return title and origin metadata only, and missing tabs or mentions while access is off send status only. Mention reads never change workspace tab scope, and screenshots or agent browser actions still require an explicit per-tab grant. URL paths, queries, fragments, and credentials are never attached. The broker redacts known secret patterns and never stores the snapshot in run records. Chrome does not allow `debugger` as an optional permission, so capture attachment remains gated by explicit per-tab HTTP(S) scope inclusion, a visible indicator, 30-second expiry, and automatic detach.

See [permission-justifications.md](permission-justifications.md) for the per-permission rationale and [privacy.html](privacy.html) for the privacy policy.

## 6. Security and data flow

- Pairing uses a 144-bit bootstrap code with a 15-minute TTL, attempt throttling, and first-message authentication. Resume tokens live in `chrome.storage.session`, not `chrome.storage.local`. Local re-pairing uses a short-lived mode-0600 file.
- The broker journal is hash-chained and strictly validated. A one-time migration marker protects legacy state. The default hard write quota is 1 GiB via `OPENBROWSER_BROKER_MAX_JOURNAL_BYTES`; the broker does not silently truncate audit history.
- Pending approvals do not survive a broker restart. The broker appends `approval.cancelled`, and the workspace clears stale approval UI.
- Provider OAuth uses Authorization Code with PKCE and a broker-side token exchange. No client secret is shipped.
- API keys are sent only to the broker for validation and storage in the macOS Keychain, in a file encrypted for your Windows account, or on Linux in a file only your account can read. The input is cleared immediately.
- Page text stays in the browser unless the user sends a message that mentions an existing tab with `@tab:` while agent browser access is on. A `@tab:<id>` mention is per-message read consent for every existing mentioned tab while agent browser access is on. HTTP and HTTPS tabs return a bounded snapshot of at most 300 title characters, the sanitized origin, and 4,000 visible text characters through a short-lived debugger grant that detaches in `finally`; non-web tabs return title and origin metadata only, and missing tabs or mentions while access is off send status only. Mention reads never change workspace tab scope, and screenshots or agent browser actions still require an explicit per-tab grant. URL paths, queries, fragments, and credentials are never attached. The broker redacts known secret patterns and never stores the snapshot in run records. Screenshots are raw local captures that cross the authenticated loopback broker only for the active workspace and are not saved in broker records or sent to models. Attachments are thread notes only. A data-flow notice is shown before any model sharing.
- `chrome.debugger` is attached only after explicit in-product consent, accepts only `Page.captureScreenshot` through `debugger.send` and a fixed, read-only page snapshot expression through `debugger.page_snapshot`, serializes attach and detach, attaches to one HTTP(S) tab at a time, expires after 30 seconds, and detaches after capture or snapshot, scope exclusion, cross-origin navigation, reload, tab removal, disconnect, or suspend.
- Tab rename is a local workspace alias stored in `chrome.storage.local` (`openbrowser.tabAliases`), bound to tab id, window id, and a SHA-256 URL fingerprint. It never changes the native Chrome tab title and clears on navigation or close.
- Codex and Claude runs pass verified no-persistence flags; OpenCode and Cursor native session stores remain harness-controlled and outside OpenBrowser retention and purge.
- Harness permission flags govern built-in CLI tools. Same-user hooks, MCP servers, plugins, custom agents, and harness-internal subagents are trusted out-of-band code. Codex non-full-access runs pass `--no-subagents`; OpenBrowser does not create wider subagents.
- Page text is untrusted. Direct terminal commands derived from page content require provenance and explicit approval for destructive actions.

## 7. Verification

Run the extension unit/lint/build checks, Rust workspace tests, and the checks that keep the manifest, package, and docs in agreement from the repository root:

```sh
cd extension
bun run lint
bun run test
bun run build
bun run package
cd ../rust
cargo test --locked --workspace
cd ..
uv run --locked pytest -q tests/test_extension_*.py
```

## 8. Current limits

- Local Codex, Claude Code, OpenCode, and Cursor harness execution streams through the broker when the CLI is installed. Codex is fixture-run verified; the other adapters are help-and-parser verified and marked experimental until an authenticated end-to-end run is completed. The managed OpenBrowser provider adapter supports capability and credential flows, but direct provider agent execution for that adapter is not enabled in this build.
- Antigravity chunk-only transcripts are not merged when no monolithic transcript exists. Cursor ACP `store.db` conversations are not imported; Cursor agent-transcript JSONL sessions are. OpenCode sessions are imported from `~/.local/share/opencode/opencode.db`; the `account`, `credential`, `control_account`, and `session_share` tables are never queried.
- Interactive `chrome.identity.launchWebAuthFlow` requires a headful browser and is covered in Daytona, not in the local headless lane.
- Remote multi-host control-plane scheduling is not implemented. This build accepts loopback broker URLs only and rejects non-loopback binds.
- Agent runs have no automatic timeout by default. An explicit positive run timeout is clamped to 0.1 to 3600 seconds, and Stop still proves the owned process tree is gone. Timed-out runs finalize as stopped with `timed_out: true` and no synthetic exit code; a missing exit code is displayed as "process terminated without an exit code".
- Token usage is labeled as input, output, or total when the harness reports it, with an explicit missing-split disclosure when only a total is available. OpenBrowser never estimates it.

## 9. Store and public surfaces

- [Store listing](store-listing.md)
- [Public-surface manifest](public-surface.json)
- [Privacy policy](privacy.html)
- [Permission justifications](permission-justifications.md)
