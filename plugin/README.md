# OpenBrowser - Claude Code Plugin

<!-- toc:start -->
## Contents

- [1. Prerequisites](#1-prerequisites)
- [2. Installation](#2-installation)
  - [2.1. From GitHub marketplace](#21-from-github-marketplace)
  - [2.2. Local development](#22-local-development)
  - [2.3. OpenClaw](#23-openclaw)
  - [2.4. skills.sh](#24-skillssh)
  - [2.5. Standalone MCP server (without plugin)](#25-standalone-mcp-server-without-plugin)
  - [2.6. Native CLI frontend](#26-native-cli-frontend)
- [3. Available Tools](#3-available-tools)
- [4. Benchmark: Native Local Lanes](#4-benchmark-native-local-lanes)
  - [4.1. Scraping lanes](#41-scraping-lanes)
  - [4.2. Interactive lanes](#42-interactive-lanes)
  - [4.3. Startup modes and deep research](#43-startup-modes-and-deep-research)
- [5. Native web search](#5-native-web-search)
- [6. CLI Execute Mode](#6-cli-execute-mode)
  - [6.1. Large responses and Python CLI](#61-large-responses-and-python-cli)
- [7. Configuration](#7-configuration)
- [8. Skills](#8-skills)
- [9. Testing and Benchmarks](#9-testing-and-benchmarks)
- [10. Troubleshooting](#10-troubleshooting)
- [11. License](#11-license)

<!-- toc:end -->

AI-powered browser automation for Claude Code. Control real web browsers directly from Claude -- navigate websites, fill forms, extract data, inspect accessibility trees, and automate multi-step workflows.

Local CLI daemon sessions persist cookies and login state in Chrome's user-data directory at `~/.config/openbrowser/profiles/daemon` by default. No `storage_state.json` file is written unless you configure one explicitly. Each modern MCP context uses an isolated `~/.config/openbrowser/profiles/mcp-<owner-id>` profile. It seeds its state once from `profiles/default/storage_state.json`.

This prevents concurrent contexts from terminating or corrupting one another's browser. The legacy no-handle owner uses `mcp-<server-instance-id>`. The owner ID is internal. Read the resolved path from `get_status.profile.user_data_dir`.

The `context_id` handle is separate. After a confirmed `close_context`, OpenBrowser merges the managed login state into `profiles/default/storage_state.json` and removes the managed profile. A failed close keeps the profile for retry. Set `OPENBROWSER_MCP_PROFILE_PERSISTENCE=true`, or configure `OPENBROWSER_USER_DATA_DIR` or `OPENBROWSER_STORAGE_STATE`, to keep it. `OPENBROWSER_PROFILES_DIR` changes the managed-profile root and does not disable the stale sweep. Use `OPENBROWSER_MCP_PROFILE_PERSISTENCE=true` to keep the current owner's profile. The sweep removes old orphan profiles without merging their stale login state. It removes orphan `mcp-*` profiles older than seven days, capped at 32 profiles and 512 MiB, and skips persistent profiles. A new server process cannot resume the old context handle.

`OPENBROWSER_STORAGE_STATE` is a one-time seed for managed profiles. Later changes are saved to the active profile copy. Managed profiles also auto-clean disposable Chromium caches so they do not grow like normal long-lived Chrome profiles. Explicitly configured shared profiles are protected by a lease and reject concurrent owners.

## 1. Prerequisites

- **Chrome or Chromium** installed on your system
- **Python 3.12+** with [uv](https://docs.astral.sh/uv/) package manager
- **Claude Code** CLI

Local MCP and `openbrowser-ai -c` need no separate OpenAI, OpenBrowser, or MCP API key.

## 2. Installation

### 2.1. From GitHub marketplace

```bash
# Add the OpenBrowser marketplace (one-time)
claude plugin marketplace add billy-enrizky/openbrowser-ai

# Install the plugin
claude plugin install openbrowser@openbrowser-ai
```

This installs the MCP server, 8 skills, and auto-enables the plugin. Restart Claude Code to activate.

### 2.2. Local development

```bash
# Test from a local clone without installing
claude --plugin-dir /path/to/openbrowser-ai/plugin
```

### 2.3. OpenClaw

[OpenClaw](https://openclaw.ai) supports OpenBrowser via the CLI daemon. Install OpenBrowser,
then use `openbrowser-ai -c` from the Bash tool:

```bash
openbrowser-ai -c "await navigate('https://example.com')"
openbrowser-ai -c "print(await evaluate('document.title'))"
```

The daemon starts automatically on first use and persists variables across calls.

For OpenClaw plugin documentation, see [docs.openclaw.ai/tools/plugin](https://docs.openclaw.ai/tools/plugin).

### 2.4. skills.sh

Install the same skill pack with the skills.sh CLI:

```bash
npx skills add billy-enrizky/openbrowser-ai
```

Install only the setup skill:

```bash
npx skills add billy-enrizky/openbrowser-ai --skill setup -a codex
```

This command installs the setup skill file. It does not run the setup workflow. Invoke the `setup` skill after installation.

### 2.5. Standalone MCP server (without plugin)

Add to your project's `.mcp.json`:

```json
{
  "mcpServers": {
    "openbrowser": {
      "command": "uvx",
      "args": ["openbrowser-ai", "--mcp"]
    }
  }
}
```

The default stdio transport is the lean JSON-RPC loop. Set `OPENBROWSER_MCP_TRANSPORT=sdk` to use the MCP SDK transport instead. Invalid values exit with code 2. MCP runs through the Python CLI. On a native wheel, `openbrowser-ai --mcp` delegates to `openbrowser-ai-py --mcp`. Local MCP needs no separate OpenAI, OpenBrowser, or MCP API key.

### 2.6. Native CLI frontend

On macOS and Linux, the platform wheel installs a native `openbrowser-ai` launcher and the Python `openbrowser-ai-py` CLI. The pure wheel installs both commands as Python scripts. See [Native CLI frontend](https://docs.openbrowser.me/customize/integrations/native-cli) for the public reference.

The native launcher handles the exact command `openbrowser-ai -c CODE`, `-c CODE --reset-before`, and `daemon stop`, `daemon force-stop`, and `daemon reset`. It sends one JSON request to the daemon. Other command forms use the Python CLI. Examples include:

- `--mcp`
- `--version` and `--help`
- `scrape`, `web-search`, and prompt runs
- daemon start, ensure, status, list, doctor, and warm
- `-c -`
- an option before `-c`

Keep `openbrowser-ai-py` beside `openbrowser-ai`. The native launcher uses it for every delegated command. If the Python CLI is missing, delegated commands fail with a reinstall message.

Native platform wheels cover these platforms:

| Platform | Wheel tag |
| --- | --- |
| macOS arm64, minimum 11.0 | `py3-none-macosx_11_0_arm64` |
| macOS x86_64, minimum 10.13 | `py3-none-macosx_10_13_x86_64` |
| Linux x86_64 | `py3-none-manylinux_2_17_x86_64` |
| Linux aarch64 | `py3-none-manylinux_2_17_aarch64` |

Windows uses the pure Python wheel. The Linux wheels contain static musl binaries and use the manylinux_2_17 tag. A source checkout, a `uv sync` environment, an editable install, and a git URL install use the Python CLI by default. To build a native wheel from source, set `OPENBROWSER_BUILD_NATIVE=1`, select a supported target, and use the Rust toolchain. Editable native builds fail.

## 3. Available Tools

A `2026-07-28` MCP client sees seven tools. The stateful tools are `create_context`, `execute_code`, `get_status`, `reset_browser`, and `close_context`. The stateless tools are `web_search` and `scrape_web`.

The legacy handshakes are `2024-11-05`, `2025-03-26`, `2025-06-18`, and `2025-11-25`. Those clients see `execute_code`, `get_status`, `reset_browser`, and `web_search`. Both catalogs include stateless `web_search`, which uses the package-native DDGS client with a relevance-checked, deadline-bounded provider fallback and a headless Bing fallback when keyless providers miss.

The modern catalog also includes `scrape_web`, which requests one HTTP(S) page in OpenBrowser no-browser mode. It starts no Chrome, Blink, or V8 process and stays on the HTTP path.

JavaScript, screenshots, and browser cookies are unavailable on this path. Neither stateless tool needs a `context_id` or starts a browser. Search snippets are discovery previews. Scrape and read source pages before you cite them.

For stateful calls, call `create_context` first and keep the returned `context_id`. Pass that handle to `execute_code`, `get_status`, and `reset_browser`, then call `close_context` when finished. `execute_code` runs Python code in a persistent per-context namespace with browser automation functions. `get_status` is a read-only lifecycle and tab snapshot.

`reset_browser` closes a stuck browser while preserving scalar and scalar-only container variables by default. Inspect `namespace_transfer.dropped` for names that could not be carried. `close_context` releases the context and its browser profile.

A context is process-local. The handle lives until `close_context` or server exit, and a new MCP server process cannot resume it. The browser session inside a context auto-closes after 10 minutes without an `execute_code` call. `get_status` does not refresh that timer.

`execute_code` runs Python in the MCP server process with the permissions of the user that starts the server. It can read and write files, read environment variables, and open network connections. The MCP client's Bash permission rules do not apply to this path, and the client's tool log sees only the outer tool call. Set `OPENBROWSER_MCP_DISABLE_EXECUTE_CODE=true` to remove the tool, and run the server under a least-privilege account when the client is not fully trusted.

The context handle and scalar variables remain available, and the next `execute_code` call starts a fresh browser. A successful `close_context` invalidates the handle. If cleanup fails, the result is `close_failed` with a retryable flag. Retry `close_context` to finish cleanup. The handle remains unavailable for `execute_code`, `get_status`, and `reset_browser`.

New calls while closing fail with `context_closing`, and non-close calls after a failed close fail with `context_close_failed`.

Older clients that negotiate `2024-11-05`, `2025-03-26`, `2025-06-18`, or `2025-11-25` see four tools: `execute_code`, `get_status`, `reset_browser`, and `web_search`. Stateful calls use a legacy no-handle context. OpenBrowser rejects other protocol versions with MCP error `-32602`. It does not downgrade them.

`get_status` also adds `browser.health` for an existing session. It reports the latest page crash, focus-recovery outcome, and local process binding. Treat it as a status snapshot. A page read shows the current page state.

Hydration and target readiness can differ. `process_present` is `null` when the current root is not bound to the recorded local owner or when process identity is inconclusive. Wait while recovery is pending. Reset only when no usable target exists.

Authenticated browser state persists within one context, so later calls in that context keep using the same cookies and localStorage. A different context, or a new context after close, receives a separate managed profile seeded from the default profile. Use an explicit shared `OPENBROWSER_USER_DATA_DIR` when state must cross contexts. The lease rejects concurrent owners of that profile.

**Functions** (use `await` unless noted):

| Category | Functions |
|----------|-----------|
| **Navigation** | `navigate(url, new_tab)`, `go_back()`, `wait(seconds)` |
| **Interaction** | `click(index)`, `input_text(index, text, clear)`, `scroll(down, pages, index)`, `send_keys(keys)`, `upload_file(index, path)` |
| **Coordinate interaction** | `click_xy(x, y, button, click_count)`, `hover_xy(x, y)`, `scroll_xy(x, y, delta_x, delta_y)` for no-index canvas, PDF, embedded, and native-rendered targets |
| **Dropdowns** | `select_dropdown(index, text)`, `dropdown_options(index)` |
| **Tabs** | `switch(tab_id)`, `close(tab_id)` |
| **Page context** | `page_title()` returns `document.title`. `page_text()` returns the visible body text |
| **JavaScript** | `evaluate(code)` -- run JS in page context, returns Python objects |
| **Downloads** | `download_file(url, filename)` downloads a file with browser cookies. `wait_for_download(timeout, url, lookback, download_ref)` waits for a terminal download phase. `download_outcomes()` and `download_failures()` show synchronous history. `list_downloads()` lists downloaded files |
| **State** | `browser.get_browser_state_summary()` -- page metadata and interactive elements |
| **CSS** | `get_selector_from_index(index)` -- CSS selector for an element |
| **Web search and scraping** | `web_search(query, max_results, backend, region, safe_search, timelimit)`, `web_search_and_scrape(query, max_results, concurrency, format, ...)`, `scrape_page(url, format, selector, wait_for, engine)`, `scrape_pages(urls, concurrency, format, selector, engine)` |
| **CSS fast paths** | `click_selector(selector, timeout)`, `fill_selector(selector, text)`, `wait_for_selector(selector, timeout)`, `click_selector_and_wait_for_new_tab(selector)` |
| **Completion** | `done(text, success)` -- signal task completion |

Prefer indexed actions whenever an element index exists. Coordinate actions use CSS viewport pixels. If a screenshot uses a `devicePixelRatio` other than 1, divide its coordinates by `window.devicePixelRatio` before calling an `*_xy` function.

**Bundled libraries**: `json`, `csv`, `re`, `datetime`, `asyncio`, `Path`, `requests`, `numpy`/`np`, `pandas`/`pd`

**Available only if installed**: `matplotlib`, `BeautifulSoup`, `PdfReader` (requires `pip install openbrowser-ai[pdf]`), `tabulate`

## 4. Benchmark: Native Local Lanes

Last updated: January 2, 2027.

The benchmark reports OpenBrowser `0.1.273`, the cohort release. This cohort measured the source candidate and its native benchmark binary (`6c9aaf1b`), so it has no published wheel hash. Raw artifacts preserve the measured version strings, measured source commit `5b605746`, and release source commit `5b605746`. Lane load peaks were `0.45` to `3.31` against the `4.0` threshold. The interactive lanes ran on `x86_64`, `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`, Python `3.12.3`. The scraping lanes ran on `x86_64`, `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`, Python `3.12.3`.

Scraping lanes use OpenBrowser `0.1.273` from the same measured source. The latency lane runs the Python `scrape_page` source path at measured source commit `5b605746`; its artifact records the source manifest string `0.1.273`. The resource lane runs the native candidate binary (SHA-256 `6c9aaf1b`). Comparators are Firecrawl Local `0.1.1`, Lightpanda `1.0.11`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, and ego lite `0.6.5.36`. Blood Browser `0.1.12` and bareweb `0.1.0` are own-engine reference bars. The render path uses QuickJS `0.15.0`.

Every Chromium-based latency arm uses Chrome for Testing `159.0.8154.112`. The OpenBrowser resource fallback uses the Playwright headless shell at the same version.

Interactive lanes use OpenBrowser `0.1.273`. Comparators are agent-browser CLI `0.45.1`, browser-use CLI `1.0.12`, Chrome DevTools MCP `1.17.0`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, and ego lite `0.6.5.36`. Every Chromium harness arm measured in this cohort uses Chrome for Testing `159.0.8154.112`. The cohort runs ten arms: those six comparators, the two OpenBrowser surfaces, and the own-engine reference bars Blood Browser and bareweb.

### 4.1. Scraping lanes

The scraping latency and resource lanes run ten arms: OpenBrowser no-render, OpenBrowser full, OpenBrowser lightweight, Firecrawl Local, Lightpanda, Playwright CLI, Playwright MCP, ego lite, Blood Browser, and bareweb.

The OpenBrowser resource rows run in the native scrape worker. Static HTTP work stays in that process. Supported JavaScript pages run in the embedded QuickJS `0.15.0` DOM. Pages outside that API surface use the browser fallback to one pinned Playwright headless shell `159.0.8154.112`.

Scraping latency uses N=5 after one warmup, interleaved, with exact oracles. All 225 measured samples passed. Each OpenBrowser mode wins 20 of 20 p50 groups and 20 of 20 p95 groups over the four paired scraping comparators, and 25 of 25 pairs against each of those four comparators. Against the own-engine reference bars, OpenBrowser full wins 25 of 25 pairs against Blood Browser and 24 of 25 against bareweb; OpenBrowser lightweight wins 25 of 25 and 23 of 25; OpenBrowser no-render wins 23 of 25 and 23 of 25. The all-arm p50 count is 35 of 35 for each mode; p95 is 34 of 35 for full and lightweight and 33 of 35 for no-render.

The `asset_heavy` oracle checks 20 JavaScript-rendered headlines. The render modes load different subresources. The task measures configured render policy. It makes no claim of equal asset transfer.

Scraping resources use N=5 per arm and task after one warmup. The all-arm scoreboard has 420 cells: 413 wins, 7 losses, 0 ties, 0 unknowns, and 0 validation errors. The paired scoreboard has 240 cells: 240 wins, 0 losses, and 0 ties.

OpenBrowser service-tree RSS has a `3.551 MiB` lowest task median and a `3.836 MiB` sample maximum. OpenBrowser service-tree CPU is `0.821` to `5.466 ms` median and `7.035 ms` sample maximum. Firecrawl Local service-tree RSS spans a `27.102 MiB` task median to a `3,020.602 MiB` task median. Playwright MCP service-tree RSS spans `1,238.121` to `1,331.973 MiB`; Playwright CLI spans `1,234.988` to `1,327.711 MiB`. Lightpanda publishes `122.379 MiB` RSS across tasks. ego lite spans `1,673.234` to `1,942.109 MiB` RSS and `562.673` to `1,114.961 ms` CPU.

This Linux cohort reads service CPU from schedstat in nanoseconds, so sub-millisecond OpenBrowser values are not rounded to `0.00 ms`. CPU is a sampled lower bound. The QuickJS lane extracts text. Image, CSS, font, and media loading stay outside it. The Playwright fallback remains available for pages outside the QuickJS API surface.

Scraping evidence is in the [scraping benchmark guide](../benchmarks/scraping/README.md). Both cohorts are on the [Benchmark Comparison](https://docs.openbrowser.me/comparison).

### 4.2. Interactive lanes

The interactive lanes compare ten interfaces: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, Playwright MCP, Blood Browser, bareweb, and ego lite.

All 225 cold rows and 180 warm rows are in the manifest. Every matrix arm passed its task oracle and keychain checks; 25 cold and 15 warm own-engine reference task failures are recorded as `n/a`. The cold lane collects one warmup and five scored samples per cell. The warm lane collects one warmup and five scored samples per cell.

All lanes use pinned Chrome for Testing `159.0.8154.112`.

Native fast-path surface: the measured OpenBrowser CLI and MCP rows use the native fast path enabled by the harness native configuration. The path implements five MCP tools with one context. It does not persist `-c` variables across calls and does not honor `reset_browser` `clear_variables`.

The full Python server remains outside the measured fast path. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior.

**Cold interactive.** Both OpenBrowser surfaces win 25 of 25 cold p50 groups and 25 of 25 cold p95 groups over the five paired comparators, with 125 scored pairs, and 25 of 25 pairs against each of the five matrix comparators. The all-arm count is 34 of 35 for each surface and statistic. OpenBrowser CLI wins the 25-pair head-to-head 18 to 7.

**Warm interactive.** Both surfaces win 20 of 20 warm p50 groups and 20 of 20 warm p95 groups over the five paired comparators, with 100 scored pairs, and 20 of 20 pairs against each of the five matrix comparators. The all-arm count is 26 of 29 p50 and 27 of 29 p95 for OpenBrowser CLI and 28 of 29 for both statistics for OpenBrowser MCP. OpenBrowser MCP wins the 20-pair head-to-head 19 to 1.

**Warm resources.** The valid lane covers 180 of 180 observations. Both surfaces win 20 of 20 median groups and 20 of 20 maximum groups for RSS and CPU over the five paired comparators, and 20 of 20 pairs against each paired comparator on both metrics. OpenBrowser CLI uses `3.6` to `8.6 MiB` warm RSS task medians and `0.00` to `0.01 s` CPU task medians; MCP uses `4.2` to `5.3 MiB` and `0.00` to `0.01 s`. ego lite spans `1,406.5` to `1,493.0 MiB` warm RSS and `1.33` to `1.93 s` warm CPU.

**Cold resources.** The valid lane covers 225 of 225 observations plus 45 warmup observations. Both surfaces win 25 of 25 median groups and 25 of 25 maximum groups for RSS and CPU over the five paired comparators and 25 of 25 pairs against each paired comparator on both metrics. OpenBrowser CLI uses `67.9` to `70.1 MiB` cold RSS task medians and `0.36` to `0.38 s` CPU task medians; MCP uses `49.3` to `58.7 MiB` and `0.32` to `0.34 s`. ego lite spans `1,818.9` to `1,943.5 MiB` cold RSS and `5.48` to `5.95 s` cold CPU.

OpenBrowser reuses its daemon and MCP context between warm tasks. Code execution batches browser actions and returns text or structured values. These lanes do not ablate session reuse or request granularity.

Every interactive claim refers to the measured native fast-path arms. The default full Python surface is outside these lanes.

**Typing budget.** A paired interleaved N=10 A/B on the Python CLI to daemon `send_keys` path, against a 23-character email and an exact value oracle, measured baseline p50/p95/p99 `532.01` / `627.78` / `944.26 ms` and candidate `69.74` / `94.12` / `124.25 ms`. Candidate won 10 of 10 pairs; median paired saving `462.27 ms` with bootstrap 95% CI `451.27` to `510.27 ms`. All 20 values matched exactly.

[Benchmark Comparison](https://docs.openbrowser.me/comparison) includes the full interactive and scraping benchmark lanes.

### 4.3. Startup modes and deep research

Interactive CLI and MCP sessions use full Chrome by default. The Playwright headless shell is an explicit opt-in for scraping, headless text work, and memory-constrained runs. Full Chrome used `639.4` to `645.3 MiB` warm process-tree RSS on the four interactive tasks; the shell used `356.3` to `359.8 MiB` and was `123` to `372 ms` faster cold, but failed five of six public anti-bot detectors. Set `OPENBROWSER_USE_HEADLESS_SHELL=1` to opt in, or `0` to force full Chrome. A separate 2026-12-13 external sweep passed all six detector pages on the 0.1.154 native wheel at 390x844, 768x1024, and 1280x800 with Chrome for Testing. An earlier 0.1.152 sweep also passed at 1280x800 with the system Chrome default. The 0.1.182 published wheel passed all eight pages, including BrowserLeaks, on attempt 1 at 390x844, 768x1024, and 1280x800 on 2026-12-14. The 0.1.183 published wheel passed the same eight pages on attempt 1 on 2026-12-15. The 0.1.183 behavioral login probe reported isBot false with zero failed signals, and the Pixelscan behavior page scored 100/100 with zero robotic patterns. This is dated detector evidence scoped to these pages.

The opt-in single-process low-memory mode remains available. It is opt-in because single-process Chromium removes site isolation.

Retained checks record the deep-research fallback at `164.0 MiB` at rest, `194.4 MiB` after three tabs, and `43.9 MiB` scrape peak.

The fast search chain has a `2.02 s` median and zero zero-result runs in the controlled A/B. The legacy route has a `17.81 s` median and two zero-result runs.

## 5. Native web search

Use `openbrowser-ai web-search "your query"` to search with the package-native DDGS client and a relevance-checked, deadline-bounded provider fallback plus a headless Bing fallback when keyless providers miss, honoring region and safe search. The fast path is browserless. The command runs the package DDGS client in process. Use `--json` for a JSON array or `--urls-only` for one URL per line. Search snippets are discovery previews. Scrape and read source pages before you cite them.

OpenBrowser `0.1.273` provides `openbrowser-ai web-search`. To make it available in your shell, run `uv tool install --upgrade openbrowser-ai`. For a one-off run, use `uvx openbrowser-ai web-search "OpenBrowser MCP docs"`.

```bash
openbrowser-ai web-search "OpenBrowser MCP docs" --json --output web-search-results.json
openbrowser-ai web-search "OpenBrowser MCP docs" --urls-only --output web-search-urls.txt
openbrowser-ai scrape --urls-file web-search-urls.txt --no-browser --output scraped-pages.jsonl --output-format jsonl
```

`--format markdown` (the default) or `--format json` selects page content, and `--output-format json|jsonl` selects batch serialization. `--urls` is an alias for `--url`.

`--no-browser` uses OpenBrowser no-browser mode. It starts no Chrome, Blink, or V8 process and cannot run JavaScript, take screenshots, or use browser cookies. Use the default `auto` engine when a page needs JavaScript.

## 6. CLI Execute Mode

Run browser automation directly from Bash without the MCP server:

```bash
# Execute code via persistent daemon
openbrowser-ai -c "await navigate('https://example.com')"
openbrowser-ai -c "print(await evaluate('document.title'))"

# Daemon management
openbrowser-ai daemon start|ensure|stop|force-stop|status|reset|restart|list|reap|doctor
```

Variables persist across `-c` calls while the daemon is running when `OPENBROWSER_NATIVE_SPEC` is unset. The measured fast path executes one cell per request and does not persist variables. The daemon starts automatically on first use and shuts down after 10 minutes of inactivity. On a native wheel, an exact `openbrowser-ai -c CODE` call uses the native launcher to send one JSON request to the daemon.

On a pure Python install, the Python thin client sends the same request. Both paths keep variables in the daemon. A cold call starts the daemon and browser.

### 6.1. Large responses and Python CLI

The native launcher accepts a JSON response frame up to 8 MiB (8,388,608 bytes). The limit includes the JSON envelope. The limit excludes the terminating newline. A larger frame exits with code 1 and `daemon_response_too_large`.

The code may have run. Inspect the page before you retry. Run the same code with `openbrowser-ai-py -c CODE` for the Python CLI. The Python CLI uses the same daemon and variables.

`OPENBROWSER_MAX_OUTPUT` still applies.

For static pages, `openbrowser-ai scrape URL1 URL2 --no-browser --jsonl` uses OpenBrowser no-browser mode. It uses a light console entry and starts no Chrome, Blink, or V8 process. It does not import the browser or configuration stack and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable. Use this path for batch HTML extraction. Use the default `auto` or explicit `browser` engine when a page needs JavaScript.

`openbrowser-ai scrape URL --only-main-content` drops navigation, headers, footers, cookie banners, and ad blocks before extraction. `--include-tag` keeps the first matching selector and `--exclude-tag` removes matches.

`openbrowser-ai map URL` lists the URLs a site exposes from the page and its sitemap. `openbrowser-ai crawl URL` follows same-origin links with `--max-pages` and `--max-depth` limits. Neither starts a browser.

Use `--text-only` on `scrape` to block external CSS, images, fonts, media, and text tracks. It keeps scripts and screenshots.

For browser-fallback control, use `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, or `--render-mode`. `--no-scripts` applies to the one-shot prompt interface. `scrape` uses the asset flags. The scrape browser fallback uses the Playwright headless shell by default. Interactive CLI and MCP sessions use full Chrome. Set `OPENBROWSER_USE_HEADLESS_SHELL=1` to opt into the shell outside scrape, or `0` to force full Chrome.

The CLI daemon uses `~/.config/openbrowser/profiles/daemon` as its default browser profile. Saved logins survive daemon restarts through Chrome's user-data directory.

The storage-state watchdog reads and writes an explicit `storage_state` path at the configured path. That is separate from the MCP one-time seed behavior. Downloads default to `~/Downloads/openbrowser-daemon` and survive `daemon stop`.

Daemon timeout, socket, and profile variables are listed in the CLI daemon guide. Custom sockets share the default profile unless `OPENBROWSER_DAEMON_PROFILE_ISOLATION=true` or `OPENBROWSER_DAEMON_PROFILE_DIR` is set. `OPENBROWSER_USER_DATA_DIR` takes precedence over both and always selects that explicit profile.

## 7. Configuration

Optional environment variables:

| Variable | Description |
|----------|-------------|
| `OPENBROWSER_MCP_TRANSPORT` | Stdio implementation: `lean` or `sdk` (default: `lean`) |
| `OPENBROWSER_HEADLESS` | Set to `true` to run browser without GUI |
| `OPENBROWSER_ALLOWED_DOMAINS` | Comma-separated domain whitelist |
| `OPENBROWSER_ALLOW_PRIVATE_SCRAPE` | Set to `true` to let `scrape_web` fetch loopback, private, link-local, multicast, or reserved addresses. Off by default |
| `OPENBROWSER_BLOCK_PRIVATE_NETWORKS` | Set to `true` to resolve navigation hostnames and block private, loopback, link-local, metadata, reserved, multicast, and unspecified destinations before any browser connection. Rechecked on redirects and new tabs. Off by default for local automation |
| `OPENBROWSER_BLOCK_PRIVATE_NETWORK_REQUESTS` | Set to `true` to intercept every document and subresource request and block private, loopback, link-local, metadata, reserved, multicast, and unspecified destinations before the network. Requires `OPENBROWSER_BLOCK_PRIVATE_NETWORKS=true`. Measured at 38 ms and 15.4 percent p50 on a 20-image synthetic page, so it is off by default | `false` |
| `OPENBROWSER_USER_DATA_DIR` | Optional explicit Chrome profile directory. Omit it for one managed profile per context. The lease rejects concurrent owners |
| `OPENBROWSER_STORAGE_STATE` | Optional JSON file used as a one-time seed for cookies plus localStorage in managed MCP profiles |
| `OPENBROWSER_COMPACT_DESCRIPTION` | Set to `0` to keep the full tool descriptions. Compact descriptions are the default |
| `OPENBROWSER_FULL_DESCRIPTION` | Set to `true` for the full tool descriptions. Takes precedence when both description flags are set |
| `OPENBROWSER_MCP_DISABLE_EXECUTE_CODE` | Set to `true` to remove `execute_code` from both catalogs and reject direct calls |
| `OPENBROWSER_MCP_PROFILE_PERSISTENCE` | Set to `true` to keep managed profiles after a confirmed close |
| `OPENBROWSER_ALLOW_NO_SANDBOX` | Set to `true` to start Chromium without its sandbox in a detected container. `IN_DOCKER=true` is a legacy alias, and `chromium_sandbox=False` is the profile-level opt-in |
| `OPENBROWSER_MAX_OUTPUT` | Maximum output characters per execution (default: 10,000) |
| `OPENBROWSER_MCP_MAX_CONTEXTS` | Maximum open contexts total, including the legacy no-handle context (default: 16) |
| `OPENBROWSER_MCP_WORKSPACE_DIR` | Base directory for per-context workspaces (default: `~/Downloads/openbrowser-mcp/workspace`) |
| `OPENBROWSER_MCP_START_TIMEOUT` | Browser startup bound in seconds (default: 30) |
| `OPENBROWSER_MCP_EXEC_TIMEOUT` | Seconds before a tool call returns a timeout result (default: 110) |
| `OPENBROWSER_SHUTDOWN_TIMEOUT` | Browser and context cleanup bound in seconds (default: 20) |
| `MCP_TELEMETRY` | Set to `true` to enable MCP usage events. Events also require `ANONYMIZED_TELEMETRY=true` (default: `false`) |
| `ANONYMIZED_TELEMETRY` | Global telemetry switch. Set to `true` to opt in. The default sends no events (default: `false`) |

Set these in your `.mcp.json`:

```json
{
  "mcpServers": {
    "openbrowser": {
      "command": "uvx",
      "args": ["openbrowser-ai", "--mcp"],
      "env": {
        "OPENBROWSER_HEADLESS": "true"
      }
    }
  }
}
```

## 8. Skills

The plugin includes 8 built-in skills that provide guided workflows for common browser automation tasks. Each skill chooses the fastest route that preserves correctness. Static search and scraping use MCP `web_search` and `scrape_web`, or CLI `web-search` and `scrape --engine http`. Multi-step browser work uses one MCP `create_context` plus one batched `execute_code`, or `openbrowser-ai warm` plus `-c` when MCP is unavailable. Each skill is triggered automatically when the user's request matches its description.

| Skill | Directory | Description |
|-------|-----------|-------------|
| `setup` | `skills/setup/` | Install the CLI and Chromium, configure MCP and profiles, install skills, and check a real browser session |
| `deep-research` | `skills/deep-research/` | Conduct deep, cited web research across multiple sources and produce markdown and JSON reports |
| `web-scraping` | `skills/web-scraping/` | Extract structured data from websites, handle pagination, and multi-tab scraping |
| `form-filling` | `skills/form-filling/` | Fill out web forms, handle login/registration flows, and multi-step wizards |
| `e2e-testing` | `skills/e2e-testing/` | Test web applications end-to-end by simulating user interactions and checking outcomes |
| `page-analysis` | `skills/page-analysis/` | Analyze page content, structure, metadata, and interactive elements |
| `accessibility-audit` | `skills/accessibility-audit/` | Audit pages for WCAG compliance, heading structure, labels, alt text, ARIA, and landmarks |
| `file-download` | `skills/file-download/` | Download files (PDFs, CSVs, images) using the browser's authenticated session and read content |

Each skill file (`SKILL.md`) contains YAML frontmatter with trigger conditions, namespaced MCP tool permissions, and a step-by-step workflow. The skills use CSS selector and visible text helpers before indexed browser-state reads, and they batch related actions into one code call.

## 9. Testing and Benchmarks

Run the current native harnesses from the package repository:

```bash
uv run --locked python -m benchmarks.interactive.run_benchmark --help
uv run --locked python -m benchmarks.scraping.scrape_compare --help
```

See the [interactive](../benchmarks/interactive/README.md) and [scraping](../benchmarks/scraping/README.md) benchmark guides.

## 10. Troubleshooting

**Browser does not start**: Ensure Chrome or Chromium is installed and accessible from PATH.

**MCP server not found**: Check that `uvx` is installed (`pip install uv`) and the MCP server starts (`uvx openbrowser-ai --mcp`).

**Native launcher reports a missing Python fallback**: Reinstall `openbrowser-ai`. Keep `openbrowser-ai-py` in the same directory as the native launcher.

**`daemon_response_too_large`**: Run the same code with `openbrowser-ai-py -c` or reduce the output. The code may have run. Inspect the page before you retry.

**Native frontend setup**: Check that the platform wheel is installed and run the exact form `openbrowser-ai -c CODE`. Source checkouts and editable installs use the Python CLI by default.

**Session timeout**: Browser sessions auto-close after 10 minutes without an `execute_code` call. `get_status` does not refresh the timer. The context remains open and the next `execute_code` call starts a fresh browser.

## 11. License

MIT
