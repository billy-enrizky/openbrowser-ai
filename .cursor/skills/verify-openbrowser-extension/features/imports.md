# Local harness imports

<!-- toc:start -->
## Contents

- [1. Surface](#1-surface)
- [2. Checks](#2-checks)
- [3. Oracles](#3-oracles)
- [4. Limits](#4-limits)

<!-- toc:end -->

## 1. Surface

The Imports view discovers local Codex, Claude Code, Antigravity, Cursor, and OpenCode state through the broker. Automatic import is on by default and can be disabled in the view. Codex, Claude Code, Antigravity, and Cursor JSONL session history and OpenCode SQLite session history are imported incrementally. Antigravity reads `brain/<id>/.system_generated/logs/transcript_full.jsonl` or `transcript.jsonl`, plus its conversation metadata cache. Cursor reads `projects/*/agent-transcripts/**/*.jsonl` and joins optional `chats/*/*/meta.json` title and cwd metadata.

## 2. Checks

- `imports_discover_local_harnesses`: the broker reports installed Codex, Claude Code, Antigravity, Cursor, and OpenCode roots from the isolated import home.
- `imports_antigravity_transcript_discovered` and `imports_cursor_transcript_discovered`: one supported transcript file is found for each harness.
- `imports_opencode_sessions_discovered`: the OpenCode database is reported as a supported session store with two sessions and a schema fingerprint.
- `imports_antigravity_session_cache`: the Antigravity `last_conversations.json` workspace mapping is read without reading `mcp_oauth_tokens.json`.
- `imports_discovery_redacts_secrets`: MCP environment values, API keys, and URL query strings are absent from the discovery payload.
- `imports_run_creates_sessions`: one manual run creates six threads from Codex, Claude Code, Antigravity, Cursor, and OpenCode with eleven messages.
- `imports_antigravity_transcript_imported` and `imports_cursor_transcript_imported`: both new transcript sources import their user and assistant messages, cached title, and project path.
- `imports_opencode_session_imported`: the OpenCode thread contains the fixture question and answer read from `message` and `part` rows.
- `imports_opencode_credentials_not_read`: OpenCode `account` and `credential` table values are absent from discovery, the imported thread, and the journal.
- `imports_opencode_projection_user_only`: a projection-only session with an empty assistant content array imports the user prompt without inventing an assistant message.
- `imports_sessions_listed`: `imports.sessions` returns all six imported fixture sessions with thread ids.
- `imports_session_titles_redacted`: derived session titles contain no source secret in state, RPC, or the UI.
- `imports_messages_redacted_in_journal`: the imported Codex message contains `[REDACTED_API_KEY]` and not the source secret.
- `imports_view_renders_harnesses`: the Imports view shows Codex, Claude Code, and Imported sessions.
- `imports_view_hides_secrets`: the rendered DOM does not contain the source secret.
- `imports_open_thread`: clicking an imported session opens its durable thread.
- `imports_auto_toggle_persisted`: the automatic-import checkbox updates `imports.status`.
- `imports_state_reported`: `imports.status` exposes the EX23 state and per-harness enablement.
- `imports_harness_disabled` and `imports_harness_state_readable`: `imports.harness.set` disables a harness and the state is readable.
- `imports_purge_removes_projection`, `imports_purge_scoped_to_harness`, and `imports_reimport_after_purge`: purge appends tombstones, removes only the selected harness, suppresses automatic reimport, and an explicit `reimport: true` run restores the session.
- `imports_bulk_sessions_created`, `imports_pagination_first_page`, `imports_pagination_second_page`, and `imports_ui_loads_beyond_100`: the Imports view loads past the first 100 sessions through server cursors.
- `imports_screenshot`: the Imports view screenshot is captured.
- `imports_archive_alias_dedupes`: an identical archived Codex rollout aliases to the active session key and adds no thread, message, or part.
- `imports_divergent_archive_keeps_full_threads`: a divergent archive remains a separate thread with its complete message history, while an identical archive aliases to the active thread.
- Broker edge coverage includes redaction-stable identity across restart, id-less cross-file collision prevention, full-fingerprint archive checks, complete state-shape validation, pending and abandoned file reporting, zero-cap continuation, completion-budget accounting, durable purge suppression after state loss, purge with corrupt state, and cancellation-safe checkpoints.
- Active-set status tests prove that cap-evicted JSONL and OpenCode records do not create phantom pending, abandoned, or retry state. An error-bearing child of an abandoned OpenCode database is excluded while the abandoned database record remains visible. A successful scan or explicit reimport clears the exclusions.
- OpenCode part metadata is paged under a 10,000-row cap in addition to the 8 MiB aggregate read cap. Claude project MCP truncation is exact at 15 servers and reports only an actually omitted server or project.
- OpenCode failed and deferred batch saves preserve the prior source identity and message cap, so retry still observes a cap increase or source shrink. Pre-append and partial cap-scan checkpoints reset source-scoped scan and import ordinals on a cap or source change. Broker regressions cover cap-increase batch failure, delete-plus-shrink batch failure, malformed-row replacement after a pre-append crash, cap-zero accounting after a pre-append crash, and a partial cap scan after source shrink. `HarnessImportFailure` rejects all six named broken variants.
- `test_opencode_cap_scan_2001_rows_skips_2000_under_default_and_byte_budgets` proves exact skipped accounting and forward progress under both the default budget and a 1-byte budget.
- `test_first_import_archive_pair_defers_before_metadata` proves an archive-first discovery defers an identical pair before either full file is parsed. Alias metadata uses the bounded resumable block fingerprint, and canonical active-relative identity makes the dedupe order-independent.
- `test_fingerprint_cache_bypassed_when_change_time_unavailable` covers resumable archive fingerprints as well as the complete-file path. Windows must supply a changed-time token or the importer re-reads the content instead of trusting a stale digest.
- `test_opencode_mixed_cap_counts_over_cap_legacy_fingerprints` and `test_opencode_mixed_cap_over_cap_legacy_survives_batch_boundaries` prove that over-cap legacy rows count toward the active cap, projection copies of those rows are skipped for the current scan, and no durable suppression is written for a legacy row that was never imported. If the legacy source disappears, its projection copy can still be imported.
- The current runtime receipts are recorded in `local_docs/verification/extension/` and `local_docs/verification/extension-workspace/`; the latest workspace receipt has 151 checks and covers all five local session sources, including in-place run reconnect, computed inspector hiding, timeout and truncation UI, and debugger single-tab exclusivity.
- `test_archive_first_then_active_dedupes` now forces the archive to sort first and asserts the exact session id and thread id. A later active copy reuses the archive identity without rekeying. `test_active_first_then_archive_reuses_active_identity` proves the symmetric direction. `test_first_import_archive_pair_defers_before_metadata` now forces archive-first discovery and asserts the canonical active-relative session key for a both-new pair. `HarnessImportSource` rejects `alias_rekeys_existing_identity`.
- `test_fingerprint_cache_uses_windows_change_token_when_available` supplies deterministic NTFS change-token values, proves a cache hit reads zero bytes, and proves a token change re-reads a same-size, same-mtime file. The dead complete-file fingerprint helper was removed so the cache tests exercise the production path only. `test_windows_complete_file_skip_verifies_boundary_fingerprint` drives the run-level Windows branch, proves the boundary fingerprint is checked, proves the changed complete file is re-imported, and proves an unchanged complete file with a matching fingerprint is skipped.

## 3. Oracles

The runtime uses an isolated import home passed through `OPENBROWSER_BROKER_IMPORT_HOME`. The broker starts with `OPENBROWSER_BROKER_AUTO_IMPORT=0` so the test controls the first run. The test writes a secret into a Codex message and an MCP environment value, then proves the secret is absent from discovery, the journal, and the DOM. It never reads the operator's real harness history.

## 4. Limits

Antigravity chunk-only transcripts are not merged when no monolithic transcript exists. Cursor ACP `store.db` conversations are not imported; Cursor agent-transcript JSONL sessions are. OpenCode import uses the verified local `session`, `message`, `part`, and `session_message` tables and never queries `account`, `credential`, `control_account`, or `session_share`.
