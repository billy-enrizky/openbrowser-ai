# Skills and onboarding

<!-- toc:start -->
## Contents

- [1. Sub-features](#1-sub-features)
- [2. How to get to it (user POV)](#2-how-to-get-to-it-user-pov)
- [3. Driving it with CDP](#3-driving-it-with-cdp)
- [4. Gotchas](#4-gotchas)

<!-- toc:end -->

## 1. Sub-features

First-run checklist, one-click CLI/MCP skill install into isolated Codex/agent/Claude roots, canonical source/version/hash, symlink targets, duplicate prevention.

## 2. How to get to it (user POV)

Open Home on first run or Skills, Extensions, Plugins. Click Install or refresh and review the receipt.

## 3. Driving it with CDP

The workspace harness passes three temporary `--skill-target-root` values to the broker, installs, and asserts all three resolve to the same canonical source with no duplicate stale version.

## 4. Gotchas

Never install into the operator's real skill directories during verification. The broker must be started with isolated target roots.
