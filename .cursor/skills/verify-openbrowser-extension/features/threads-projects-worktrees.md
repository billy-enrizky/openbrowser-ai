# Threads, projects, and worktrees

<!-- toc:start -->
## Contents

- [1. Sub-features](#1-sub-features)
- [2. How to get to it (user POV)](#2-how-to-get-to-it-user-pov)
- [3. Driving it with CDP](#3-driving-it-with-cdp)
- [4. Gotchas](#4-gotchas)

<!-- toc:end -->

## 1. Sub-features

Thread create, search, pin, grouping, running conversation, composer, project list/files/read/diff, worktree create and cleanup, timeline, side chat.

## 2. How to get to it (user POV)

Use Threads and Tasks, Workspaces and Projects, and the right inspector Files/Diff/Side Chat tabs.

## 3. Driving it with CDP

The workspace harness creates a thread, runs the deterministic Codex fixture through the composer, stops a second run with the Stop button and a third with Escape while the `Esc to stop` hint is visible, pins the thread, proves a pinned thread appears only in Pinned, lists a fixture Git repo, reads README, walks the Files explorer (back to the list, filter empty state, filter clear, refresh picking up and dropping a disk file, read error with Try again, recovery), loads diff, creates a worktree under `.worktrees`, cleans it, and verifies removal. It selects the running thread before the responsive screenshot pass, then verifies the bundled Geist face, monochrome dark and light tokens, the `Worked for` turn status line, and the compact composer copy and context before capturing the four widths.

## 4. Gotchas

The fixture repo must have a local Git identity. Cleanup is explicit and archives dirty unique work. Search matches thread title/branch/project and message content, but the result card shows the thread title. Pinned threads are excluded from Active, Working, Settled, and Snoozed groups.
