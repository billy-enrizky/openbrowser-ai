# OpenBrowser Agent Workspace design system

<!-- toc:start -->
## Contents

- [1. Design read](#1-design-read)
- [2. Theme and color](#2-theme-and-color)
- [3. Typography](#3-typography)
- [4. Shape and spacing](#4-shape-and-spacing)
- [5. Layout](#5-layout)
- [6. Motion](#6-motion)
- [7. Orca-informed workspace refresh](#7-orca-informed-workspace-refresh)
- [8. Running-thread refresh and Daytona headful evidence (2026-12-24)](#8-running-thread-refresh-and-daytona-headful-evidence-2026-12-24)
- [9. Accessibility](#9-accessibility)
- [10. Libraries](#10-libraries)

<!-- toc:end -->

## 1. Design read

Reading this as: an agent IDE for professional developers and technical operators, with a calm, precise, dense operational language, leaning toward owned CSS tokens and accessible unstyled primitives.

Dials: `DESIGN_VARIANCE: 4`, `MOTION_INTENSITY: 2`, `VISUAL_DENSITY: 7`.

## 2. Theme and color

One theme system uses `data-theme="dark"` and `data-theme="light"`. `prefers-color-scheme` selects the initial theme only when no saved choice exists.

| Role | Dark | Light |
| --- | --- | --- |
| Canvas | `#0B1220` | `#F8FAFC` |
| Surface | `#111827` | `#FFFFFF` |
| Raised surface | `#182235` | `#F1F5F9` |
| Text | `#F8FAFC` | `#0F172A` |
| Muted text | `#A7B4C8` | `#475569` |
| Border | `#334155` | `#CBD5E1` |
| Accent | `#4ADE80` | `#15803D` |
| On accent | `#052E16` | `#FFFFFF` |
| Danger | `#F87171` | `#B91C1C` |
| Warning | `#FBBF24` | `#A16207` |
| Focus ring | `#93C5FD` | `#1D4ED8` |

One green accent is used consistently. Status always has text or an icon in addition to color.

## 3. Typography

- UI body: `system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`.
- Code, terminal, IDs, and telemetry: `"JetBrains Mono", "SFMono-Regular", Consolas, monospace`.
- No remote font fetch. Body is 14 px on desktop and 16 px on narrow layouts. Code is 13 px on desktop and 14 px on narrow layouts.
- Numeric columns use tabular figures.

## 4. Shape and spacing

- Radius: 6 px controls, 10 px panels and dialogs, full radius only for status pills.
- Spacing uses a 4 px base: 4, 8, 12, 16, 20, 24, 32, 40, 48.
- Borders separate operational regions. Shadows are reserved for popovers, menus, dialogs, and drag previews.
- Desktop controls are at least 32 px high. Dense composer chips, inspector tabs, and explorer icon buttons are 28 px, and the explorer breadcrumb control is 24 px. Every interactive target stays at or above 24 px. Coarse-pointer targets are at least 44 px.

## 5. Layout

- Left activity rail: Home, Threads and Tasks, Workspaces and Projects, Automations and Bots, Connectors, Skills, Search, Settings. The rail is 48 px wide with 32 px icon tiles, `sr-only` labels, a 2 px active indicator, and a bottom-pinned Settings control.
- Thread list: Pinned, Active, Working, Settled, Snoozed, Archived, with search, filters, and keyboard navigation.
- Center: Chat and composer, Terminal, Editor, Browser preview, Diff, Pull request, and Task timeline.
- Right inspector: Browser, Terminal, Files, Diff, Pull Request, Subagents, Approvals, Logs, Devices and Hosts, Side Chat.
- Status bar: host, connection, harness, model, effort, permission mode, run state, token and memory usage, Stop, Reconnect.
- At 375 px use one surface at a time. At 768 px keep the rail and a collapsible thread list. At 1024 px show three regions with the inspector collapsed. At 1440 px show all regions.
- The thread sidebar stays mounted as a persistent layout region. Collapse hides it with the `hidden` attribute so search, group folds, scroll position, and list limits survive. The topbar toggle exposes `aria-expanded` and `aria-controls`.
- Thread sidebar width is user-resizable from 220 to 500 px and inspector width from 300 to 720 px, with pointer or keyboard, persisted as non-secret metadata, and restored after reload. Each resize separator exposes `role="separator"`, orientation, bounds, and current value.
- A running thread is a full-pane workspace: a compact topline (project / title, optional branch and PR link, run state, pin, terminal), the message stream with an inline activity disclosure at its end, and a composer card. The composer footer holds ghost policy chips (harness, model, effort, permission), a compact run limit, usage, Stop, and Send; the page-text data-flow notice lives in the inspector Browser panel and the home surface while the composer keeps a single compact note. An active run shows "Esc to stop" and the Escape key stops it.
- The right inspector is a single scrollable tab row with a fixed close control. The Files tab is an explorer: breadcrumb navigation, icon-only filter and refresh, folder navigation, read-only file preview, and explicit empty, filtered-empty, loading, and error states.
- Thread rows keep title, project, elapsed time, status, and pin. Approval uses a warning dot plus text.

## 6. Motion

- Command palette and keyboard-initiated actions have no open/close animation.
- Buttons use a 100 to 160 ms `scale(0.98)` press state and exact-property transitions.
- Popovers and menus use `transform-origin: var(--transform-origin)`, 140 to 180 ms enter, and 100 to 140 ms exit. Modals stay centered.
- Hover styles apply only inside `@media (hover: hover) and (pointer: fine)`.
- Reduced motion removes translation, scale, and smooth scrolling while preserving opacity and color changes that aid comprehension.
- Progressive View Transitions may animate thread-group folds for 180 ms with the shared ease-out curve. The fallback is an immediate state change, and reduced motion disables the transition pseudo-elements.

## 7. Orca-informed workspace refresh

The 2026-12-24 refresh adapts Orca's state ownership and interaction mechanics while preserving OpenBrowser's own brand and visual identity. The reference analysis is the local `~/Documents/orca` checkout at `9865b738a5`, with implementation notes recorded in the program evidence. The retained patterns are: a saved sidebar-open preference separate from rendered visibility, stable mounted panes, compact full-row thread targets, direct-width drag with keyboard separators, scoped live-width CSS variables, and progressive view transitions. OpenBrowser keeps its own green accent, slate surfaces, spacing scale, Lucide icons, `Activity` mark, and `ob-`/`openbrowser.` naming.

Design-skill evidence for this refresh:

- `$ui-ux-pro-max`: `local_docs/design/orca-refresh/searches/design-system.txt`, plus focused searches for resizable sidebars, reduced motion, and compact thread density.
- `$design-taste-frontend`: preserve the existing design read and dials, `4 / 2 / 7`.
- `$emil-design-eng`: keyboard actions stay instant, folds stay under 200 ms, press states remain 100 to 160 ms, and reduced motion is explicit.
- `$pick-ui-library`: no new dependency. React, Zustand, Base UI, `cmdk`, Sonner, `cva`, and Lucide remain the extension stack.
- `$impeccable`: `local_docs/program/design/receipts/20261224-extension-impeccable-audit.md`, 19/20, with detector receipt `20261224-extension-impeccable-detect.json` and zero findings.

The rendered Orca animation inventory is `local_docs/program/orca-reference/orca-dev-animations.json`, with full-page capture `orca-dev.png` and a summarized adaptation table in `local_docs/program/orca-reference/README.md`. The capture recorded 24 live animations, 438 computed animation/transition rows, and 33 animation-related CSS rules. OpenBrowser adopts only generic mechanics: a 1 s linear spinner, 1.2 s status pulse, 2 s skeleton shimmer, short opacity feedback, and 180 ms progressive folds. Orca's character blink, marquee, illustrations, and brand motion are not adopted.

The `WorkspaceLayout` TLA+ model checks that collapse preserves the mounted thread list, resize starts only for an open sidebar, and both widths stay within bounds. Its three broken variants are `collapsed_sidebar_unmounted`, `resize_closed_sidebar`, and `width_out_of_bounds`.

## 8. Running-thread refresh and Daytona headful evidence (2026-12-24)

The 2026-12-24 refresh keeps the OpenBrowser palette, tokens, icons, and copy. It removes duplicated chrome and adopts the information density of the Orca desktop reference: the duplicate context strip is gone, the composer is one row of ghost policy chips plus one row of actions and a single fact-only note, the selector for run limit is compact, thread activity moved into the conversation, hover styling is gated to `(hover: hover) and (pointer: fine)`, and all keyboard actions remain instant.

- Orca reference checkout: `/Users/billy/Documents/orca` at `32b1f520ca` (fast-forwarded 2026-12-24, 385 commits ahead of `e9a0f9eab6`). The source paths for the app rail, file explorer toolbar and tree status, and harness switch model catalog were re-checked at that commit.
- Screenshots at 375, 768, 1024, and 1440 in dark and light: `local_docs/verification/extension-workspace/20261224T182737Z/` (macOS headless) and the `20261224T185305Z-extension-headful` Daytona archive.
- Headful runtime on a Daytona Linux desktop with pinned Chrome for Testing 158.0.8127.88: vertical 26 of 26 and workspace 150 of 150 checks (`local_docs/verification/daytona/20261224T185305Z-extension-headful/receipt.json`). Headful mode replaces the macOS non-interference oracle with an explicit `headful_mode` check and never claims a vacuous keychain oracle.

## 9. Accessibility

- WCAG AA contrast is 4.5:1 for normal text and 3:1 for large text and essential graphical state.
- Every icon-only control has an accessible name. Every form control has a visible label.
- Focus is visible, follows DOM order, and is not obscured by sticky surfaces.
- Status changes use bounded live regions and do not steal focus.
- Empty, loading, error, offline, permission-denied, and approval-needed states are designed.
- Primary CTAs never wrap. Both sidebars collapse and remain collapsed across reloads.

## 10. Libraries

React and TypeScript, Base UI primitives, `cmdk` command palette, Sonner toasts, Zustand state, `cva` variants, and Lucide icons. No remote imports or CDN assets. Bundle and lock every dependency.
