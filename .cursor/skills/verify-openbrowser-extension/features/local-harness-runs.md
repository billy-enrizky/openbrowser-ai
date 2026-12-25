# Local harness runs and thread workspace

<!-- toc:start -->
## Contents

- [1. Sub-features](#1-sub-features)
- [2. How to get to it (user POV)](#2-how-to-get-to-it-user-pov)
- [3. Driving it with CDP](#3-driving-it-with-cdp)
- [4. Gotchas](#4-gotchas)

<!-- toc:end -->

## 1. Sub-features

Installed Codex, Claude Code, OpenCode, and Cursor discovery, capability-driven model and effort catalogs, atomic harness switching, native harness authentication disclosure, one active run per thread, broker-owned process groups, normalized streaming events, tool activity, normalized usage, stop with process-group proof, partial reply persistence, split per-run storage with bounded checkpoints, and reconnect-safe thread state. Codex is fixture-run verified; the other adapters are marked experimental until authenticated runs are verified.

## 2. How to get to it (user POV)

Open Threads and Tasks, create or select a thread, choose a harness, model, effort, and permission mode in the composer, send a task, watch the reply stream, and stop a running task. Switching harness replaces the model catalog, selected model, effort, and permission mode together.

## 3. Driving it with CDP

`extension_workspace_runtime.py` installs deterministic Codex and Claude executables in an isolated home, starts the real broker with that home, confirms Codex is the default harness, switches to Claude Code and checks that the previous Codex model is gone, switches back, selects `gpt-5.6-luna`, `max`, and `auto-accept-edits`, sends a prompt through the real composer, and waits for the streamed fixture reply. It compares the fixture argv against the selected policy, checks `run.requested`, `run.started`, `run.session`, `run.delta`, `run.tool`, `run.usage`, `run.completed`, normalized usage, and the process-group receipt, then starts a second run and stops it. The stop check proves both `process_group_alive: false` and `leader_alive: false`, verifies `run.stopped`, fetches `run.get`, and confirms the partial assistant text, message metadata, and DOM agree. A separate thread verifies a 0.5-second timeout run reaches `stopped` with `timed_out: true`, a dead process group, and the visible `Timed out` label, then verifies a 140,000-character fixture reply caps at 131,072 code points, sets `output_truncated: true`, and shows `Reply truncated`. The rendered message is bounded to the first 16,000 characters with a `Show more` control; each click reveals the next 8,000-character window. The harness confirms the 16,000-character preview, clicks `Show more`, and confirms the rendered window grows to 24,000 characters with `aria-expanded` true. The reconnect check starts a live run, restarts the broker in place, proves the UI reconciles to a terminal state, proves the durable thread survives, and asserts zero uncaught browser exceptions.

## 4. Gotchas

The fixture executable is the only harness invoked, so no provider request or provider credential is used. Prompts cross the process boundary as one argv element after `--`, never through a shell. Terminal events and records use display argv with `<prompt>` so the prompt is not broadcast or persisted there; the user message remains in thread history, and same-user process inspection can still see live child argv. The broker passes only non-secret environment keys to the harness. A stopped run must not be marked failed when its process exits during stop. `run.delta` offsets prevent duplicate text after reconnect replay. Page and attachment provenance are rejected for harness runs in this slice.
