# Terminal and approvals

<!-- toc:start -->
## Contents

- [1. Sub-features](#1-sub-features)
- [2. How to get to it (user POV)](#2-how-to-get-to-it-user-pov)
- [3. Driving it with CDP](#3-driving-it-with-cdp)
- [4. Gotchas](#4-gotchas)

<!-- toc:end -->

## 1. Sub-features

Typed argv request, approval hash, approve/decline, output streaming, stop, process-group and leader proof, approvals inspector, automation-created approvals, restart cancellation.

## 2. How to get to it (user POV)

Request approval from Home, approve, watch output, stop. Automations create approvals when due.

## 3. Driving it with CDP

`extension_runtime.py` checks `openbrowser-broker-ok`, stops, and asserts process group and leader are gone. `extension_workspace_runtime.py` creates an automation and checks its approval appears, deletes the automation through its card so the 5-second scheduler cannot create threads during later checks, then restarts the broker with a pending approval and verifies durable cancellation and stale UI cleanup.

## 4. Gotchas

The command is `/bin/sh -c` with a fixed product-owned string. Page-derived commands must show provenance and explicit approval. Stop proof requires both `process_group_alive: false` and `leader_alive: false`. Pending approvals are memory-only and are cancelled on broker restart.
