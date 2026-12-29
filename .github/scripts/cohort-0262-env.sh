#!/usr/bin/env bash
# Environment for the nine-arm candidate cohort on a Linux runner.
# OPENBROWSER_BIN points at the venv provisioned from the checked-out commit.
# Mirrors the documented cache layout under ~/.cache/openbrowser-interactive-bench so
# the adapter default binary paths resolve without per-arm overrides.
export COHORT_ROOT="${COHORT_ROOT:-$HOME/.cache/openbrowser-interactive-bench}"
export CHROME_BIN="$COHORT_ROOT/chrome-159.0.8154.112/chrome-linux64/chrome"
export CHROME_DEVEL_SANDBOX="$COHORT_ROOT/chrome-159.0.8154.112/chrome-linux64/chrome_sandbox"
export HEADLESS_SHELL="$COHORT_ROOT/chrome-headless-shell-159.0.8154.112/chrome-headless-shell-linux64/chrome-headless-shell"
export OPENBROWSER_BIN="$COHORT_ROOT/candidate-venv/bin/openbrowser-ai"
export OPENBROWSER_NATIVE_BIN="$COHORT_ROOT/candidate-venv/bin/openbrowser-ai"
export BROWSER_USE_BIN="$COHORT_ROOT/browser-use-venv/bin/browser-use"
export AGENT_BROWSER_BIN="$COHORT_ROOT/npm/node_modules/.bin/agent-browser"
export CHROME_DEVTOOLS_MCP_BIN="$COHORT_ROOT/npm/node_modules/.bin/chrome-devtools-mcp"
export PLAYWRIGHT_CLI_BIN="$COHORT_ROOT/playwright-native-0.0.88-0.1.27/node_modules/.bin/playwright-cli"
export PLAYWRIGHT_MCP_BIN="$COHORT_ROOT/playwright-native-0.0.88-0.1.27/node_modules/.bin/playwright-mcp"
export LIGHTPANDA_BIN="$COHORT_ROOT/lightpanda-1.0.11/lightpanda"
export BLOOD_BROWSER_BIN="$COHORT_ROOT/blood-browser-0.1.12/blood-browser"
export BAREWEB_BIN="$COHORT_ROOT/bareweb-e1a8ffee/target/release/bareweb"
export FIRECRAWL_LOCAL_BIN="$COHORT_ROOT/firecrawl-tools/bin/firecrawl-local"
export BENCH_PYTHON="$COHORT_ROOT/openbrowser-env/bin/python"
export PATH="$COHORT_ROOT/node-22.24.0/bin:$COHORT_ROOT/uv:$PATH"
export PYTHONPATH="${GITHUB_WORKSPACE:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="Google Chrome for Testing 159.0.8154.112"
export OPENBROWSER_SOURCE_COMMIT="$(git -C "${GITHUB_WORKSPACE:-$PWD}" rev-parse HEAD 2>/dev/null || echo unknown)"
