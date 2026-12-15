# Security Policy

<!-- toc:start -->
## Contents

- [1. Supported versions](#1-supported-versions)
- [2. Reporting a vulnerability](#2-reporting-a-vulnerability)
- [3. Scope](#3-scope)
- [4. Security defaults](#4-security-defaults)
- [5. Container image policy](#5-container-image-policy)
- [6. Disclosure](#6-disclosure)

<!-- toc:end -->

## 1. Supported versions

The latest published `openbrowser-ai` release and the current production backend receive security fixes. Older releases may not receive backports.

## 2. Reporting a vulnerability

Use GitHub private vulnerability reporting: open the Security tab of this repository and choose "Report a vulnerability". Do not open a public issue for an unfixed vulnerability. If private reporting is unavailable, contact the maintainer through the repository profile.

Include the affected surface (CLI, MCP, Python package, scraper, deep research, CodeAgent, or backend), the version or commit, a minimal reproduction, and the impact. We will acknowledge the report, reproduce it, coordinate a fix and disclosure, and credit the reporter when requested.

## 3. Scope

- The published Python package and native wheels.
- The CLI and MCP server.
- The `backend/` application in this repository, including its Dockerfile and compose files.
- The production deployment is maintained in a separate repository. The public backend receives the same security fixes, but a running deployment must be rebuilt and redeployed to pick them up.

## 4. Security defaults

- Backend `AUTH_ENABLED` defaults to true. Auth-off requires a loopback bind or the explicit `ALLOW_INSECURE_LOCAL` override.
- Local Docker composition publishes backend and VNC ports on `127.0.0.1`.
- `OPENBROWSER_BLOCK_PRIVATE_NETWORKS` blocks private, loopback, link-local, metadata, reserved, multicast, and unspecified destinations for top-level navigation and the native launch-spec client.
- The backend passes that policy to every hosted agent browser profile and defaults to blocking through `AGENT_ALLOW_PRIVATE_NETWORKS=false`. Private, loopback, link-local, and metadata destinations stay blocked on redirects and new tabs. Set it true only for a deployment that intentionally reaches internal targets.
- The Chrome extension CDP bridge requires authentication when auth is enabled, and extension connections and task attachment are scoped to the authenticated owner.
- `OPENBROWSER_BLOCK_PRIVATE_NETWORK_REQUESTS` optionally extends the policy to documents and subresources through CDP Fetch. It is off by default because of a measured per-request cost.
- `OPENBROWSER_ALLOW_PRIVATE_SCRAPE` is off by default.
- An egress firewall is recommended for multi-tenant or remote deployments. DNS rebinding between a policy check and the connection remains outside the in-process policy.

## 5. Container image policy

- `backend/Dockerfile` builds two targets. `base` keeps the OS package metadata, pip metadata, and package manager so a scanner can measure the real surface. `runtime`, the default build target, removes the OS package database, apt, dpkg, pip, and bash, and runs as the non-root `appuser`.
- `.github/workflows/container-security.yml` builds `base` on backend changes, on every push to main, and on a weekly schedule. The blocking gate is any fixable HIGH or CRITICAL vulnerability; the full report lists unfixed findings. A full SARIF report and an SPDX SBOM are attached to every run, so unfixed findings stay visible.
- `scripts/security/scan-container.sh` runs the same gate locally with Docker, Trivy, and optionally Syft.
- The runtime image has no OS package database for a scanner to read. Chromium, Python, and their dependencies are still present and are intentionally listed in the SBOM. Binary catalogers can still identify them.
- The public worker runs headless. Xvfb, x11vnc, openbox, noVNC, websockify, and xdg-utils are not installed; VNC belongs to a separate deployment.
- The worker gate blocks every fixable HIGH or CRITICAL finding and publishes the unfixed findings in the full report. The static API image has no OS packages, so its gate can remain strict. `CVE-2023-45853` is narrowly VEX'd for `zlib1g`: Debian `zlib1g` ships only `libz.so` and no minizip files, which is the vulnerable component.
- The static `backend/Dockerfile.api` image contains only the Rust edge binary, with no Python or OS package surface. The worker image still contains Python and Chromium, is scanned separately, and binary catalogers can identify Chromium even without an OS package database.
- The project does not claim permanent CVE-free status. The claim is zero known fixable HIGH or CRITICAL findings at build time, a headless worker with no X11/VNC packages, a full report and SBOM for the unfixed Debian findings, and a rebuild at least weekly so the exposure window stays bounded.

## 6. Disclosure

Please allow a reasonable remediation window before public disclosure. We will publish a fix and release notes, and we will credit reporters who want credit.
