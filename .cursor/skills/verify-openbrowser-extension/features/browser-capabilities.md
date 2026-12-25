# Browser capabilities

<!-- toc:start -->
## Contents

- [1. Sub-features](#1-sub-features)
- [2. How to get to it (user POV)](#2-how-to-get-to-it-user-pov)
- [3. Driving it with CDP](#3-driving-it-with-cdp)
- [4. Gotchas](#4-gotchas)

<!-- toc:end -->

## 1. Sub-features

List tabs/windows, scope include/exclude, create/close/group with broker action audit, focus, read title/URL, screenshot through broker RPC, inspector Browser tab.

## 2. How to get to it (user POV)

Open the Browser inspector or Home browser card. Include a tab, then Focus, Read, or Capture. Broker-initiated browser RPC is answered by the extension's scoped handler.

## 3. Driving it with CDP

The workspace harness creates a tab, includes it, closes it, then creates tabs in two windows and proves each window receives its own group. It then uses inspector Read and Capture. Capture attaches the debugger only after an HTTP(S) tab is explicitly included in scope, accepts only `Page.captureScreenshot`, enforces one active tab globally, revalidates after attach, shows the attached indicator from the background grant map, and detaches afterward. Chrome does not allow `debugger` in `optional_permissions`, so the harness verifies the required install permission and the per-tab runtime gate. Manual scope exclusion sends a detach request. The runtime attaches two scoped tabs concurrently and proves only one target and one grant remain; the unit suite also proves serialization, the 30-second abandoned-capture expiry, and single-tab exclusivity.

The harness also covers EX28 tab action audit. Create, group, and close write `browser.tab.record` rows after a local pending intent. A declined close keeps the tab open and produces an `approval: declined` / `outcome: declined` / `error_code: user_declined` row. A direct duplicate `browser.tab.record` replay returns `duplicate: true` and leaves one journal row. Oracles: `tab_close_declined_keeps_tab`, `tab_action_broker_audit_rows`, and `tab_action_duplicate_replay_single_row`. The pending count is shown in the Browser card as `[data-testid=tab-audit-pending]` and can be flushed from the inspector or command palette. Move, pin, mute, reload, discard, and duplicate have unit-tested Chrome primitives and audited helpers, but no UI entry point in this slice.

## 4. Gotchas

Hidden Home tab rows are not clickable while another view is active. Use the visible inspector controls. A tab outside scope must be denied. Cross-origin navigation, same-origin document replacement, tab removal, manual scope exclusion, and debugger disconnect must detach. There is no persistent debugger session outside a capture.
