# Auth and provider selection

<!-- toc:start -->
## Contents

- [1. Sub-features](#1-sub-features)
- [2. How to get to it (user POV)](#2-how-to-get-to-it-user-pov)
- [3. Driving it with CDP](#3-driving-it-with-cdp)
- [4. Gotchas](#4-gotchas)

<!-- toc:end -->

## 1. Sub-features

Harness, model, effort, permission mode, harness-native auth disclosure, API-key validate/store/clear, OAuth PKCE start/complete/refresh/revoke, state replay rejection, and the interactive extension UI OAuth flow (chrome.identity.launchWebAuthFlow against a fixture authorization endpoint).

## 2. How to get to it (user POV)

Connect the broker, open Home, choose a harness/model/effort/mode, then use OAuth subscription or API key.

## 3. Driving it with CDP

`extension_workspace_runtime.py` confirms Codex is the default local harness and shows the CLI-native sign-in notice, switches to the managed OpenBrowser adapter, validates a fake key against the local fixture provider, clears it, then clicks the workspace OAuth button (`[data-testid=oauth-signin]`). The fixture `/authorize` endpoint returns a 302 to the extension's `https://<id>.chromiumapp.org/oauth/callback` with the original state and a code, so `chrome.identity.launchWebAuthFlow` completes for real: S256 challenge, exact redirect, token exchange with no `client_secret`, broker OAuth state, no token in DOM or URL, revoke, and the optional `identity` permission added to the least-privilege set. It then drives broker OAuth RPC directly: authorization URL has S256 challenge and state, callback exchanges, replay fails, refresh works, revoke clears.

## 4. Gotchas

`chrome.identity.launchWebAuthFlow` runs in headless Chrome for Testing through the fixture `/authorize` redirect to the `.chromiumapp.org` callback, so the interactive extension UI path is covered in both headless and headful modes. Only the live-provider sign-in remains blocked. Provider config must point validation and token endpoints at the fixture. Local harness tokens stay in the harness CLI; OpenBrowser never copies them into Chrome storage.
