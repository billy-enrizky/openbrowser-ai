# Reconnect, settings, and responsive shell

<!-- toc:start -->
## Contents

- [1. Sub-features](#1-sub-features)
- [2. How to get to it (user POV)](#2-how-to-get-to-it-user-pov)
- [3. Driving it with CDP](#3-driving-it-with-cdp)
- [4. Gotchas](#4-gotchas)

<!-- toc:end -->

## 1. Sub-features

Broker restart and resume, durable thread and run restoration, pending approval cancellation, audit log, real side-panel entry and document, 375/768/1024/1440 running-thread layouts, dark/light, reduced motion, accessible button names, collapsible thread and inspector sidebars, keyboard-resizable widths, mounted-state preservation, bundled Geist font application, Orca-style monochrome surface tokens, compact composer layout, status-bar fit at every width, and narrow overlay sidebar fit.

## 2. How to get to it (user POV)

Use Settings to load audit, open the side panel from the topbar, resize the workspace, toggle theme, and stop/restart the broker.

## 3. Driving it with CDP

The workspace harness clicks the visible side-panel entry, verifies the separate side-panel target and document, stops the broker, waits for reconnecting/disconnected, restarts it, and verifies the running thread survives and the stale approval is cancelled. It selects the running thread, waits for fonts, asserts the bundled Geist face and computed body family, reads the dark and light token values and resolved thread and composer backgrounds, checks the 40 px topbar and 14 px composer radius, verifies the compact composer copy and context line, and checks that the status bar scroll width fits at 375, 768, 1024, and 1440 px. It opens the thread sidebar at 375 px to prove the overlay stays inside the viewport, closes it, then captures all four widths in both themes with settled transitions, reduced motion, and the accessibility tree. It focuses the thread-sidebar and inspector separators, resizes with arrow keys, verifies persisted widths and grid columns, collapses and reopens the thread sidebar, and proves the same mounted thread-list node survives. It also hides the inspector and proves computed `display: none`, zero bounding width and height, the same DOM node after restore, and positive restored dimensions. The reconnect path requires zero uncaught browser exceptions.

## 4. Gotchas

The side panel is a separate extension document and session namespace, opened from a real user-gesture entry. Reconnect must restore durable state, not just the socket. Pending approvals are cancelled with a durable event on restart. The status bar must not overflow at 375 px. Optional harness, model, effort, mode, and memory fields hide at 1200 px; host and run fields hide at 600 px so connection state, token disclosure, Stop, and Reconnect still fit. Visible UI copy must not contain ` · ` and must not use uppercase text transforms.
