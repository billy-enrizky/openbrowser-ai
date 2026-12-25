# OpenBrowser Agent Workspace

<!-- toc:start -->
## Contents

- [1. Product truth](#1-product-truth)
- [2. Users and job](#2-users-and-job)
- [3. Architecture truth](#3-architecture-truth)
- [4. Brand and experience](#4-brand-and-experience)
- [5. Non-negotiable constraints](#5-non-negotiable-constraints)

<!-- toc:end -->

## 1. Product truth

OpenBrowser Agent Workspace is a full-tab Chrome extension and optional side panel for supervising local coding agents. It is an agent IDE client, and the local loopback OpenBrowser broker owns execution in this build; remote control-plane support remains a reserved protocol seam for future releases.

## 2. Users and job

Developers and technical operators use it to run threads, terminals, browser tasks, worktrees, approvals, and pull requests across one or more hosts. The user stays in control of what each agent can read, run, and change.

## 3. Architecture truth

- The extension owns browser capability grants, tab and window control, page context, and the workspace experience.
- A local OpenBrowser broker owns terminal PTYs, worktrees, harness adapters, model routing, durable run state, and secrets. Remote multi-host control-plane transport is not implemented.
- The MV3 service worker only opens the workspace and handles short browser-capability requests. It never owns long-running work.
- Page text is untrusted. Terminal commands are typed argv intents, never raw shell strings copied from page content.
- No remote executable code ships in the extension. Assets are bundled and MV3 CSP is enforced.

## 4. Brand and experience

OpenBrowser should feel calm, precise, and operational. The workspace is dense but readable, keyboard-first, and explicit about connection, permission, and data flow. It must not copy T3 Code or Orca branding, assets, or proprietary visual identity.

## 5. Non-negotiable constraints

- Tokens never appear in WebSocket URLs, logs, screenshots, model prompts, or page DOM.
- Browser access is scoped to explicit per-tab grants. No silent attach-all behavior.
- Terminal commands show exact argv, working directory, environment summary, provenance, and approval mode before execution.
- A subagent can never exceed its parent permission mode.
- Verification runs headless with isolated profiles and proves no visible window, no keychain dialog, and complete process cleanup.
- No release without runtime, formal, security, accessibility, public-surface, package, EGM, and exact-commit CI gates.
