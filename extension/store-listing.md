# Chrome Web Store listing source

<!-- toc:start -->
## Contents

- [1. Name](#1-name)
- [2. Summary](#2-summary)
- [3. Category](#3-category)
- [4. Language](#4-language)
- [5. Detailed description](#5-detailed-description)
- [6. Privacy policy](#6-privacy-policy)
- [7. Permission justifications](#7-permission-justifications)
- [8. Screenshots](#8-screenshots)
- [9. Promo images](#9-promo-images)
- [10. Support](#10-support)

<!-- toc:end -->

## 1. Name

OpenBrowser Agent Workspace

## 2. Summary

Agent IDE for OpenBrowser: local harness runs, streaming threads, agent tab tools, approvals in the chat, worktrees, and skills.

## 3. Category

Developer Tools

## 4. Language

English

## 5. Detailed description

OpenBrowser Agent Workspace turns the browser into a supervised agent IDE. Open a full-tab workspace, pair with your local OpenBrowser broker, and run agents with explicit control over browser tabs, commands that run in the chat, worktrees, and provider credentials.

The extension is a client. The broker owns terminal PTYs, worktrees, harness adapters, model routing, durable run state, and secrets. The extension owns browser capability grants, tab and window control, page context, and the workspace experience.

Key capabilities:

- Threads, projects, worktrees, automations, History, search, command palette, a Settings sheet with eleven sections (including redacted MCP config diff preview/apply), Add Project source sheet, collapsed-sidebar environment popover, icon-based right inspector with Workers, Files view, create and edit with one click on Save, and delete after a confirmation, drawings for every Mermaid diagram type and for draw.io and Excalidraw files, and keyboard navigation.
- Locally bundled Rust WebAssembly policy core (`assets/openbrowser_core.wasm`) compiled from the Rust workspace and verified under MV3 CSP (`'wasm-unsafe-eval'`), with no `'unsafe-eval'` and no remote executable code.
- Capability-driven harness, model, effort, and permission-mode pickers. Switching harness replaces the model catalog and resets the selected model, effort, and permission mode together.
- Broker-owned local Codex, Claude Code, OpenCode, and Cursor runs with streamed assistant output, tool activity, usage when reported, stop, and process-group proof.
- Codex is fixture-run verified. Claude Code, OpenCode, and Cursor are experimental: their CLI help and stream parser are verified, an authenticated end-to-end run is not yet verified, and the workspace shows that disclosure before you start a run.
- Sign-in through the agent's own command, or an API key or company account that OpenBrowser passes to the agent only when it starts one. No token in a WebSocket URL.
- Full tab and window management for the current browser profile: list, focus, read metadata, rename a local workspace label, navigate, pin, mute, reload, discard, duplicate, move, create, close, and confirmed bulk close of other tabs. Page snapshots, screenshots, debugger attachment, and agent browser RPC require an explicit per-tab scope grant.
- `@tab:<id>` mention picker in the composer with keyboard navigation, removable chips, and per-message reads of every mentioned existing tab while agent browser access is on. Provenance is limited to tab id, sanitized origin, and read scope state; mentions never change workspace tab scope.
- Collapsible right inspector with ten tabs; inactive tabs show icons only and the active tab expands to icon plus label.
- Broker-owned terminal execution with exact command, working directory, environment summary, provenance, approval, timeout, and owned process-group proof with escaped-process reporting.
- Agent runs have no automatic timeout by default. An explicit positive run timeout clamps to 0.1 to 3600 seconds, and stopped or timed-out runs prove the owned process group is gone. Token usage is labeled as input, output, or total when reported, with no estimated split.
- Worktree creation, diff, cleanup with dirty-work archive, and pull-request inspection.
- One-click OpenBrowser CLI and MCP skill installation with a source, version, hash, and symlink receipt.
- Local harness discovery for Codex, Claude Code, Antigravity, Cursor, and OpenCode, with automatic incremental import of Codex, Claude Code, Antigravity, Cursor, and OpenCode session history. Credentials, account tables, and token stores are excluded. Antigravity chunk-only transcripts and Cursor ACP store databases are not imported. Projection-only OpenCode sessions import user prompts when local assistant rows are empty.
- Local audit log and a clear data-flow notice before any model sharing. Local harness runs reject page and attachment provenance fields separately from the bounded mention context. An existing tab mentioned with `@tab:` while agent browser access is on attaches at most 300 title characters, the sanitized origin, and 4,000 visible text characters for web tabs through a short-lived debugger grant that detaches in finally; non-web tabs send metadata only. The broker redacts known secret patterns, never saves the snapshot in run records, and mentions never change workspace tab scope. URL paths, queries, fragments, and credentials are never attached. Codex and Claude runs pass no-persistence flags; OpenCode and Cursor native session stores remain harness-controlled.

The extension does not sell data, run advertising, or include third-party analytics. It does not ship remote executable code.

## 6. Privacy policy

https://openbrowser.me/privacy (source: `extension/privacy.html`)

## 7. Permission justifications

`extension/permission-justifications.md`

## 8. Screenshots

- `extension/store/screenshot-1280x800-dark.png`: threaded workspace with project groups, rich answer rendering, and the files inspector.
- `extension/store/screenshot-1280x800-light.png`: the same workspace in the light theme.
- `extension/store/screenshot-1280x800-intelligent-ui-dark.png`: numbered lists, nested bullets, a formatting table, and KaTeX math.
- `extension/store/screenshot-1280x800-charts-dark.png`: an interactive multi-series chart with legend toggles and a data table.
- `extension/store/screenshot-1280x800-workers-dark.png`: parallel worker cards in the Subagents inspector and live browser tab activity in the chat.

## 9. Promo images

- `extension/store/promo-440x280.png`

## 10. Support

`https://github.com/billy-enrizky/openbrowser-ai/issues`
