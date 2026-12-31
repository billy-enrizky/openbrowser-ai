# Chrome permission justifications

<!-- toc:start -->
## Contents

- [1. Required permissions](#1-required-permissions)
- [2. Optional permissions](#2-optional-permissions)
- [3. Host permissions](#3-host-permissions)
- [4. Permissions intentionally not requested](#4-permissions-intentionally-not-requested)
- [5. Content Security Policy](#5-content-security-policy)
- [6. Data-flow notice](#6-data-flow-notice)

<!-- toc:end -->

Version: 0.2.0

## 1. Required permissions

| Permission | Why it is required | User control |
| --- | --- | --- |
| `tabs` | List all tab and window metadata so the user can manage every tab in the current browser profile and choose scope for agent access. | All tabs are listed. Direct user actions (focus, metadata read, workspace-label rename, navigate, pin, mute, reload, discard, duplicate, move, create, close, bulk close) need no page scope. A `@tab:<id>` mention is per-message read consent for that tab while agent browser access is on; screenshots, capture attachment, and agent browser RPC still require an included tab. |
| `storage` | Store non-secret preferences: broker URL, theme, panel state, star-prompt dismissal, setup progress (`openbrowser.setup`), and local tab label aliases. | No provider token or API key is stored here. Tab aliases bind to tab id, window id, and a SHA-256 URL fingerprint and never change the native Chrome title. |
| `debugger` | Capture a screenshot and read a bounded page snapshot through CDP after explicit consent. Chrome does not allow `debugger` in `optional_permissions`, so it is declared as a required install-time permission while each attachment remains time-boxed and justified. `debugger.send` allows only `Page.captureScreenshot`; `debugger.page_snapshot` runs one fixed read-only `Runtime.evaluate` expression. | The user includes an HTTP or HTTPS tab in scope and starts a capture, or sends a prompt that mentions an HTTP or HTTPS tab with `@tab:` while agent browser access is on. A visible indicator is shown while attached, only one tab is attached at a time, attach and detach serialize, grants expire after 30 seconds, page output is bounded to 300 title characters and 4,000 visible text characters with NUL removed, and the debugger detaches after capture or snapshot, scope exclusion, cross-origin navigation, reload, tab removal, disconnect, or suspend. A mention read never changes workspace tab scope. |
| `nativeMessaging` | Automatically discover or start the local OpenBrowser runtime (`com.openbrowser.broker`) and establish an authenticated loopback WebSocket session when the user clicks the extension. | Chrome pins the native host manifest strictly to this exact extension ID via `allowed_origins`. No remote host is contacted, no token is written to `chrome.storage.local`, and manual pairing remains available when no native host is registered. |

## 2. Optional permissions

| Permission | Why it is optional | User control |
| --- | --- | --- |
| `identity` | Run OAuth 2.0 Authorization Code with PKCE through `chrome.identity.launchWebAuthFlow`. | Requested only when the user chooses OAuth sign-in. |
| `tabGroups` | Group agent-created tabs when the browser supports it. | Requested only when grouping is used. |
| `downloads` | Download the OpenBrowser installer on Windows during setup. | Requested only on the first click of Download OpenBrowser. A refused request shows a normal download link instead. |
| `downloads.open` | Open the downloaded OpenBrowser installer after the person clicks Open. | Requested together with `downloads`; the installer only runs when the person opens it. |

## 3. Host permissions

No host permissions are declared or requested in this build. Page text is read only through the fixed, read-only `debugger.page_snapshot` expression for a tab the user mentions with `@tab:` (while agent browser access is on) or an included tab the user captures. Arbitrary page scripts, host permissions, and content-script access are not requested.

## 4. Permissions intentionally not requested

- `cookies`: browser sessions stay in Chrome and are never exported by the extension.
- `history`: browsing history is not needed for the workspace.
- `webRequest` and `webRequestBlocking`: the extension does not intercept or modify network traffic.

## 5. Content Security Policy

`manifest.json` declares `script-src 'self' 'wasm-unsafe-eval'; object-src 'none';` solely to instantiate the locally bundled Rust WebAssembly policy module (`assets/openbrowser_core.wasm`). JavaScript `'unsafe-eval'`, `'unsafe-inline'`, and remote executable scripts are disallowed.
- `clipboardRead`: clipboard content is never read.
- `clipboardWrite`: not requested; the Mac setup Copy button calls `navigator.clipboard.writeText` inside the click, so the browser's own transient activation covers the one copied install line. Nothing else is written to the clipboard.
- `management`: other extensions are not inspected or modified.
- `privacy`: browser privacy settings are not changed.

## 6. Data-flow notice

Local harness imports are read by the broker from the user's home directory, not through Chrome permissions. Credential files and token stores are excluded. OpenCode account, credential, and share tables are never queried, and MCP environment and header values are stored as key names only. Imported history stays in the broker journal on this machine.

Direct user tab actions and metadata reads rely on `tabs` metadata only. A `@tab:<id>` mention is per-message read consent for every existing mentioned tab while agent browser access is on. HTTP and HTTPS tabs return a bounded snapshot of at most 300 title characters, the sanitized origin, and 4,000 visible text characters through a short-lived debugger grant that detaches in `finally`; non-web tabs return title and origin metadata only, and missing tabs or mentions while access is off send status only. Mention reads never change workspace tab scope, and screenshots or agent browser actions still require an explicit per-tab grant. URL paths, queries, fragments, and credentials are never attached. The broker redacts known secret patterns and never stores the snapshot in run records.

Page text stays in the browser unless the user sends a message that mentions an existing tab with `@tab:` while agent browser access is on. A `@tab:<id>` mention is per-message read consent for every existing mentioned tab while agent browser access is on. HTTP and HTTPS tabs return a bounded snapshot of at most 300 title characters, the sanitized origin, and 4,000 visible text characters through a short-lived debugger grant that detaches in `finally`; non-web tabs return title and origin metadata only, and missing tabs or mentions while access is off send status only. Mention reads never change workspace tab scope, and screenshots or agent browser actions still require an explicit per-tab grant. URL paths, queries, fragments, and credentials are never attached. The broker redacts known secret patterns and never stores the snapshot in run records. Screenshots are captured locally through the debugger, cross the authenticated loopback broker only for the active workspace, and are not persisted in broker records or sent to models. Attachments are thread notes and are not sent to local harness runs. Local harness runs reject page and attachment provenance fields separately from the bounded mention context. The workspace shows a data-flow notice before any model sharing action. Direct terminal commands derived from page content require provenance and explicit approval.

The setup uses the same permissions: `nativeMessaging` reaches the broker, `downloads` and `downloads.open` fetch and open the Windows installer after a click, and the Copy button on macOS and Linux writes the single install line with the browser's transient activation. Agent installers run on the broker's machine and download from the maker's own hosts; the extension names an agent and never a download address. Saved agent accounts stay in the broker secret store and `accounts.json`; the extension never receives a saved key back.
