# Security Policy

<!-- toc:start -->
## Contents

- [1. Supported versions](#1-supported-versions)
- [2. Reporting a vulnerability](#2-reporting-a-vulnerability)
- [3. Scope](#3-scope)
- [4. Security defaults](#4-security-defaults)
- [5. Disclosure](#5-disclosure)

<!-- toc:end -->

## 1. Supported versions

The latest published `openbrowser-ai` release and the current production backend receive security fixes. Older releases may not receive backports.

## 2. Reporting a vulnerability

Use GitHub private vulnerability reporting: open the Security tab of this repository and choose "Report a vulnerability". Do not open a public issue for an unfixed vulnerability. If private reporting is unavailable, contact the maintainer through the repository profile.

Include the affected surface (CLI, MCP, Python package, scraper, deep research, CodeAgent, or backend), the version or commit, a minimal reproduction, and the impact. We will acknowledge the report, reproduce it, coordinate a fix and disclosure, and credit the reporter when requested.

## 3. Scope

- The published Python package and native wheels.
- The CLI and MCP server.
- The `backend/` snapshot in this repository.
- The production backend is maintained in a separate repository. The `backend/` directory in this repository is a stale public snapshot and is not the deployed service.

## 4. Security defaults

- Backend `AUTH_ENABLED` defaults to true. Auth-off requires a loopback bind or the explicit `ALLOW_INSECURE_LOCAL` override.
- Local Docker composition publishes backend and VNC ports on `127.0.0.1`.
- `OPENBROWSER_BLOCK_PRIVATE_NETWORKS` blocks private, loopback, link-local, metadata, reserved, multicast, and unspecified destinations for top-level navigation and the native launch-spec client.
- `OPENBROWSER_BLOCK_PRIVATE_NETWORK_REQUESTS` optionally extends the policy to documents and subresources through CDP Fetch. It is off by default because of a measured per-request cost.
- `OPENBROWSER_ALLOW_PRIVATE_SCRAPE` is off by default.
- An egress firewall is recommended for multi-tenant or remote deployments. DNS rebinding between a policy check and the connection remains outside the in-process policy.

## 5. Disclosure

Please allow a reasonable remediation window before public disclosure. We will publish a fix and release notes, and we will credit reporters who want credit.
