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
| `tabs` | List all tab and window metadata so the user can manage every tab in the current browser profile and choose scope for agent access. | All tabs are listed. Direct user actions (focus, metadata read, workspace-label rename, navigate, pin, mute, reload, discard, duplicate, move, create, close, bulk close) need no page scope. Page text, screenshots, debugger attachment, and agent browser RPC require an included tab. |
| `storage` | Store non-secret preferences: broker URL, theme, panel state, star-prompt dismissal, setup progress (`openbrowser.setup`), and local tab label aliases. | No provider token or API key is stored here. Tab aliases bind to tab id, window id, and a SHA-256 URL fingerprint and never change the native Chrome title. |
| `sidePanel` | Offer the optional side-panel surface beside the current page. | The user opens it explicitly. |
| `debugger` | Capture a screenshot through CDP after explicit per-tab consent. Chrome does not allow `debugger` in `optional_permissions`, so it is declared as a required install-time permission while attachment remains gated per tab and only `Page.captureScreenshot` is allowed. | The user includes an HTTP or HTTPS tab in scope and starts a capture. A visible indicator is shown while attached, only one tab is attached at a time, attach and detach serialize, grants expire after 30 seconds, and the debugger detaches after capture, scope exclusion, cross-origin navigation, reload, tab removal, disconnect, or suspend. |
| `nativeMessaging` | Automatically discover or start the local OpenBrowser runtime (`com.openbrowser.broker`) and establish an authenticated loopback WebSocket session when the user clicks the extension. | Chrome pins the native host manifest strictly to this exact extension ID via `allowed_origins`. No remote host is contacted, no token is written to `chrome.storage.local`, and manual pairing remains available when no native host is registered. |

## 2. Optional permissions

| Permission | Why it is optional | User control |
| --- | --- | --- |
| `identity` | Run OAuth 2.0 Authorization Code with PKCE through `chrome.identity.launchWebAuthFlow`. | Requested only when the user chooses OAuth sign-in. |
| `tabGroups` | Group agent-created tabs when the browser supports it. | Requested only when grouping is used. |
| `downloads` | Download the OpenBrowser installer on Windows and Linux during setup. | Requested only on the first click of Download OpenBrowser. A refused request shows a normal download link instead. |
| `downloads.open` | Open the downloaded OpenBrowser installer after the person clicks Open. | Requested together with `downloads`; the installer only runs when the person opens it. |

## 3. Host permissions

No host permissions are declared or requested in this build. The extension does not read page text. A future page-text feature would require explicit optional host access and a separate permission review.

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

Direct user tab actions and metadata reads rely on `tabs` metadata only. Page text, screenshots, debugger attachment, and agent browser RPC require an included tab. `@tab:` mentions send only tab id, sanitized origin, and scope state as provenance, never page text, URL path, query, fragment, or tab title.

Page text stays in the browser and is not sent to a model or local harness run. Screenshots are captured locally through the debugger, cross the authenticated loopback broker only for the active workspace, and are not persisted in broker records or sent to models. Attachments are thread notes and are not sent to local harness runs. Local harness runs accept user prompts only and reject page and attachment provenance. The workspace shows a data-flow notice before any model sharing action. Direct terminal commands derived from page content require provenance and explicit approval.

The setup uses the same permissions: `nativeMessaging` reaches the broker, `downloads` and `downloads.open` fetch and open the Windows or Linux installer after a click, and the macOS Copy button writes the single install line with the browser's transient activation. Agent installers run on the broker's machine and download from the maker's own hosts; the extension names an agent and never a download address. Saved agent accounts stay in the broker secret store and `accounts.json`; the extension never receives a saved key back.
