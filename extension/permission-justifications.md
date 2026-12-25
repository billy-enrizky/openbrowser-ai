# Chrome permission justifications

Version: 0.2.0

## Required permissions

| Permission | Why it is required | User control |
| --- | --- | --- |
| `tabs` | List tab and window metadata so the user can see what is open and choose scope. | Listing is visible. Focus, read, close, and screenshot require an included tab. |
| `storage` | Store non-secret preferences: broker URL, theme, panel state, and star-prompt dismissal. | No provider token or API key is stored here. |
| `sidePanel` | Offer the optional side-panel surface beside the current page. | The user opens it explicitly. |
| `debugger` | Capture a screenshot through CDP after explicit per-tab consent. Chrome does not allow `debugger` in `optional_permissions`, so it is declared as a required install-time permission while attachment remains gated per tab and only `Page.captureScreenshot` is allowed. | The user includes an HTTP or HTTPS tab in scope and starts a capture. A visible indicator is shown while attached, only one tab is attached at a time, attach and detach serialize, grants expire after 30 seconds, and the debugger detaches after capture, scope exclusion, cross-origin navigation, reload, tab removal, disconnect, or suspend. |

## Optional permissions

| Permission | Why it is optional | User control |
| --- | --- | --- |
| `identity` | Run OAuth 2.0 Authorization Code with PKCE through `chrome.identity.launchWebAuthFlow`. | Requested only when the user chooses OAuth sign-in. |
| `tabGroups` | Group agent-created tabs when the browser supports it. | Requested only when grouping is used. |

## Host permissions

No host permissions are declared or requested in this build. The extension does not read page text. A future page-text feature would require explicit optional host access and a separate permission review.

## Permissions intentionally not requested

- `cookies`: browser sessions stay in Chrome and are never exported by the extension.
- `history`: browsing history is not needed for the workspace.
- `webRequest` and `webRequestBlocking`: the extension does not intercept or modify network traffic.
- `nativeMessaging`: the current Chrome Web Store manifest uses authenticated loopback WebSocket by default and does not request `nativeMessaging`. A standalone Rust native messaging host (`rust/crates/openbrowser-native-host`, host name `com.openbrowser.broker`) with origin-pinned manifests is available for local opt-in stdio bridging.

## Content Security Policy

`manifest.json` declares `script-src 'self' 'wasm-unsafe-eval'; object-src 'none';` solely to instantiate the locally bundled Rust WebAssembly policy module (`assets/openbrowser_core.wasm`). JavaScript `'unsafe-eval'`, `'unsafe-inline'`, and remote executable scripts are disallowed.
- `downloads`: the extension does not manage downloads.
- `clipboardRead`: clipboard content is never read.
- `clipboardWrite`: clipboard content is never written.
- `management`: other extensions are not inspected or modified.
- `privacy`: browser privacy settings are not changed.

## Data-flow notice

Local harness imports are read by the broker from the user's home directory, not through Chrome permissions. Credential files and token stores are excluded. OpenCode account, credential, and share tables are never queried, and MCP environment and header values are stored as key names only. Imported history stays in the broker journal on this machine.

Page text stays in the browser and is not sent to a model or local harness run. Screenshots are captured locally through the debugger, cross the authenticated loopback broker only for the active workspace, and are not persisted in broker records or sent to models. Attachments are thread notes and are not sent to local harness runs. Local harness runs accept user prompts only and reject page and attachment provenance. The workspace shows a data-flow notice before any model sharing action. Direct terminal commands derived from page content require provenance and explicit approval.
