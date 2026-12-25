# First vertical slice

## Sub-features

Extension action opens a full-tab workspace, broker pairing, capability-driven harness/model/effort/permission selection, API-key path, one approved harmless terminal command, tab list/focus/read/screenshot, stop with process-tree proof, receipt, star prompt. Harness switching must replace the previous harness's model, effort, provider, and permission mode.

## How to get to it (user POV)

Click the extension action. Pair with the local broker. Choose execution policy. Request approval, approve, watch output, stop, build receipt.

## Driving it with CDP

Run `scripts/extension_runtime.py`. It loads `extension/dist`, triggers the action, pairs, switches between OpenBrowser Code and Local Terminal to prove model/effort/permission resolution, selects policy, approves the fixed argv, reads and captures an authorized fixture tab through the required debugger permission, stops the PTY, builds the receipt, and checks 375/768/1024/1440 dark and light screenshots.

## Gotchas

The fixture tab must be included in scope before read or capture. The terminal command is a fixed argv array, not page-provided shell text. The receipt must show `sent_to_model: false`.
