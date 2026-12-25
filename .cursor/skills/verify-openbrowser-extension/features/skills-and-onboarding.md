# Skills and onboarding

## Sub-features

First-run checklist, one-click CLI/MCP skill install into isolated Codex/agent/Claude roots, canonical source/version/hash, symlink targets, duplicate prevention.

## How to get to it (user POV)

Open Home on first run or Skills, Extensions, Plugins. Click Install or refresh and review the receipt.

## Driving it with CDP

The workspace harness passes three temporary `--skill-target-root` values to the broker, installs, and asserts all three resolve to the same canonical source with no duplicate stale version.

## Gotchas

Never install into the operator's real skill directories during verification. The broker must be started with isolated target roots.
