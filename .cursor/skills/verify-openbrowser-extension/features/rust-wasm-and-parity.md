# Rust broker, Rust WASM core, and T3/Orca parity surfaces

<!-- toc:start -->
## Contents

- [1. What is verified](#1-what-is-verified)

<!-- toc:end -->

Primary harness: `scripts/extension_rust_parity_runtime.py` (29 checks headless), plus `rust_wasm_core_loaded_in_chrome_mv3`, `parity_settings_modal_voice_na`, and `parity_project_source_sheet_complete` inside `scripts/extension_workspace_runtime.py` (both local headless and Daytona Linux headful).

## 1. What is verified

1. **Compiled Rust WASM MV3 core (`assets/openbrowser_core.wasm`)**:
   - Loaded and instantiated inside real Chrome 158 MV3 under CSP `script-src 'self' 'wasm-unsafe-eval'; object-src 'none';` with zero CSP violations and zero `'unsafe-eval'`.
   - Sets `data-wasm-engine="openbrowser-wasm-rust"` on `.ide-shell`.
   - Delegates broker URL validation, broker error guidance, tab audit origin sanitization, atomic harness switching, and board move reduction synchronously to Rust WASM (`extension/src/lib/wasm-core.ts`, `wasm-core.test.ts`).

2. **Compiled Rust broker (`rust/target/release/openbrowser-broker`)**:
   - Starts with `engine: "openbrowser-broker-rust"`, `flock` lock, mode-0700/0600 atomic versioned JSON, hash-chained `events.jsonl`, and strict `Origin` validation.
   - Pairs and connects directly to the Chrome MV3 workspace over authenticated WebSocket.

3. **Settings Modal (`T3-GAP-01`, `T3-GAP-09`, `ORCA-GAP-11`, `ORCA-GAP-12`, `EX37`)**:
   - Searchable section rail, keyboard Escape close, focus handling.
   - Honest `Not applicable` disclosures for Voice (no microphone permission / no voice adapter) and People (single-user local broker with device-ready schemas).
   - Usage shows measured broker runs and explicit unavailable state for provider billing (zero invented numbers).
   - MCP diff preview (`mcp.diff`) preserves unknown user keys (`preservedUserOption`), redacts secret values (`sk-canary...`), and does not mutate disk config prior to explicit apply confirmation.

4. **Collapsed Sidebar Environment Popover (`T3-GAP-03`)**:
   - Collapsing `#workspace-thread-list` renders zero width (`width === 0`).
   - Topbar environment trigger fetches `project.environment` from the Rust broker and renders project path, branch, worktree count, host, editor availability, and Add Project Script button.

5. **Add Project Source Sheet (`T3-GAP-04`)**:
   - Lists `New project`, `Local folder`, `Git URL`, and `GitHub repository` with `Setup Required` badge and Escape back/close navigation.

6. **Parity Workbench (`ORCA-GAP-01/02/03/06/07/08/09`, `EX32-EX36`)**:
   - Boards tab renders canonical workflow column order (`backlog`, `in_progress`, `review`, `done`), runs the shared Rust WASM reducer (`wasmApplyBoardMove`), persists via `boards.layout.set`, and survives tab switch refetch.
   - Workers (`orchestrator`), Artifacts, Plugins, Session Vault, Ports, and Notes & Snapshots (`notes.save` + `snapshots.create`) render and persist cleanly against the Rust broker with zero errors or console exceptions.
