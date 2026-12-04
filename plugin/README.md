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

Local CLI daemon sessions persist cookies and login state in Chrome's user-data directory at `~/.config/openbrowser/profiles/daemon` by default. No `storage_state.json` file is written unless you configure one explicitly. Each modern MCP context uses an isolated `~/.config/openbrowser/profiles/mcp-<owner-id>` profile. It seeds its state once from `profiles/default/storage_state.json`. This prevents concurrent contexts from terminating or corrupting one another's browser. The legacy no-handle owner uses `mcp-<server-instance-id>`. The owner ID is internal. Read the resolved path from `get_status.profile.user_data_dir`. The `context_id` handle is separate. MCP profiles are retained on disk after `close_context`. A new server process cannot resume the old context handle. Configure `OPENBROWSER_USER_DATA_DIR` for a profile that survives restarts. `OPENBROWSER_STORAGE_STATE` is a one-time seed for managed profiles. Later changes are saved to the active profile copy. Managed profiles also auto-clean disposable Chromium caches so they do not grow like normal long-lived Chrome profiles. Explicitly configured shared profiles are protected by a lease and reject concurrent owners.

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

A `2026-07-28` MCP client sees seven tools: `create_context`, `execute_code`, `get_status`, `reset_browser`, `close_context`, `web_search`, and `scrape_web`. The legacy handshakes `2024-11-05`, `2025-03-26`, `2025-06-18`, and `2025-11-25` see four tools: `execute_code`, `get_status`, `reset_browser`, and `web_search`. Both catalogs include stateless `web_search`, which uses the package-native DDGS client. The modern catalog also includes `scrape_web`, which fetches one HTTP(S) page in OpenBrowser no-browser mode: it starts no Chrome, Blink, or V8 process and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable on this path. Neither stateless tool needs a `context_id` or starts a browser. Search snippets are discovery previews. Scrape and read source pages before you cite them.

For stateful calls, call `create_context` first and keep the returned `context_id`. Pass that handle to `execute_code`, `get_status`, and `reset_browser`, then call `close_context` when finished. `execute_code` runs Python code in a persistent per-context namespace with browser automation functions. `get_status` is a read-only lifecycle and tab snapshot. `reset_browser` closes a stuck browser while preserving scalar and scalar-only container variables by default. Inspect `namespace_transfer.dropped` for names that could not be carried. `close_context` releases the context and its browser profile.

A context is process-local. The handle lives until `close_context` or server exit, and a new MCP server process cannot resume it. The browser session inside a context auto-closes after 10 minutes without an `execute_code` call. `get_status` does not refresh that timer. The context handle and scalar variables remain available, and the next `execute_code` call starts a fresh browser. A successful `close_context` invalidates the handle. If cleanup fails, the result is `close_failed` with a retryable flag. Retry `close_context` to finish cleanup; the handle remains unavailable for `execute_code`, `get_status`, and `reset_browser`. New calls while closing fail with `context_closing`, and non-close calls after a failed close fail with `context_close_failed`.

Older clients that negotiate `2024-11-05`, `2025-03-26`, `2025-06-18`, or `2025-11-25` see four tools: `execute_code`, `get_status`, `reset_browser`, and `web_search`. Stateful calls use a legacy no-handle context. OpenBrowser rejects other protocol versions with MCP error `-32602`. It does not downgrade them.

`get_status` also adds `browser.health` for an existing session. It reports the latest page crash, focus-recovery outcome, and local process binding. Treat it as a status snapshot. A page read shows the current page state. Hydration and target readiness can differ. `process_present` is `null` when the current root is not bound to the recorded local owner or when process identity is inconclusive. Wait while recovery is pending. Reset only when no usable target exists.

Authenticated browser state persists within one context, so later calls in that context keep using the same cookies and localStorage. A different context, or a new context after close, gets a separate managed profile seeded from the default profile. Use an explicit shared `OPENBROWSER_USER_DATA_DIR` when state must cross contexts; concurrent owners of that profile are rejected by the lease.

**Functions** (use `await` unless noted):

| Category | Functions |
|----------|-----------|
| **Navigation** | `navigate(url, new_tab)`, `go_back()`, `wait(seconds)` |
| **Interaction** | `click(index)`, `input_text(index, text, clear)`, `scroll(down, pages, index)`, `send_keys(keys)`, `upload_file(index, path)` |
| **Coordinate interaction** | `click_xy(x, y, button, click_count)`, `hover_xy(x, y)`, `scroll_xy(x, y, delta_x, delta_y)` for no-index canvas, PDF, embedded, and native-rendered targets |
| **Dropdowns** | `select_dropdown(index, text)`, `dropdown_options(index)` |
| **Tabs** | `switch(tab_id)`, `close(tab_id)` |
| **JavaScript** | `evaluate(code)` -- run JS in page context, returns Python objects |
| **Downloads** | `download_file(url, filename)` -- download a file using browser cookies; `wait_for_download(timeout, url, lookback, download_ref)` -- wait for a terminal download phase; `download_outcomes()` and `download_failures()` (sync); `list_downloads()` (sync) -- list downloaded files |
| **State** | `browser.get_browser_state_summary()` -- page metadata and interactive elements |
| **CSS** | `get_selector_from_index(index)` -- CSS selector for an element |
| **Web search and scraping** | `web_search(query, max_results, backend, region, safe_search, timelimit)`, `web_search_and_scrape(query, max_results, concurrency, format, ...)`, `scrape_page(url, format, selector, wait_for, engine)`, `scrape_pages(urls, concurrency, format, selector, engine)` |
| **CSS fast paths** | `click_selector(selector, timeout)`, `fill_selector(selector, text)`, `wait_for_selector(selector, timeout)`, `click_selector_and_wait_for_new_tab(selector)` |
| **Completion** | `done(text, success)` -- signal task completion |

Prefer indexed actions whenever an element index exists. Coordinate actions use CSS viewport pixels. If a screenshot uses a `devicePixelRatio` other than 1, divide its coordinates by `window.devicePixelRatio` before calling an `*_xy` function.

**Bundled libraries**: `json`, `csv`, `re`, `datetime`, `asyncio`, `Path`, `requests`, `numpy`/`np`, `pandas`/`pd`

**Available only if installed**: `matplotlib`, `BeautifulSoup`, `PdfReader` (requires `pip install openbrowser-ai[pdf]`), `tabulate`

## 4. Benchmark: Native Local Lanes

Last updated: December 3, 2026.

Versions compared: interactive lanes use OpenBrowser `0.1.64`, agent-browser CLI `0.45.0`, browser-use CLI `1.0.9`, Chrome DevTools MCP `1.15.0`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, and Chrome for Testing `159.0.8154.6` (revision 1255). Scraping lanes use OpenBrowser `0.1.64`, the measured native wheel built from the same source that release `0.1.64` ships, Firecrawl Local `0.1.1`, Lightpanda `1.0.6`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, QuickJS `0.15.0`, and Chrome for Testing `159.0.8154.6` (revision 1255).

The interactive lanes compare seven interfaces: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, and Playwright MCP. All 630 scored observations passed their task oracles and keychain checks, with six collected samples per cell, sample 0 discarded, and five scored. The resource lanes add terminal cleanup and provenance checks; the latency lanes report task time and correctness. All four lanes were recorded sequentially in one frozen cohort on OpenBrowser `0.1.64` using pinned Chrome for Testing `159.0.8154.6` (revision 1255).

Native fast-path surface: the measured interactive OpenBrowser CLI and MCP rows use the native fast path enabled by the harness launch spec. The scraping latency rows use the Python `scrape_page` paths; the scraping resource rows use the native scrape worker with the QuickJS DOM and Playwright fallback described in the scraping benchmark README. The interactive native fast path implements the four measured MCP tools (`create_context`, `execute_code`, `reset_browser`, `close_context`) with one context, does not persist `-c` variables across calls, and does not honor `reset_browser` `clear_variables`. The full Python server (seven tools, up to sixteen contexts, variable persistence) remains outside the measured fast path. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior. The native fast path serves as an opt-in benchmark surface; the default product surface uses the full Python path.

The table reports each interface's median range across the five cold tasks and four warm tasks. Lower time and memory values are better ↓.

| Interface | Cold median time (ms) | Warm median time (ms) | Cold median RSS (MiB) | Warm median RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| OpenBrowser CLI | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">516.5 to 952.5</strong> | 87.6 to 365.4 | 545.6 to 586.7 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">541.8 to 545.8</strong> |
| OpenBrowser MCP | 549.4 to 998.3 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">49.1 to 336.8</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">543.1 to 556.7</strong> | 542.7 to 548.1 |
| Playwright MCP | 693.7 to 1091.1 | 141.4 to 391.5 | 776.1 to 804.4 | 748.5 to 752.8 |
| browser-use CLI | 775.3 to 2441.6 | 189.5 to 806.9 | 1046.6 to 1278.9 | 1163.8 to 1266.4 |
| agent-browser CLI | 1418.1 to 2529.3 | 375.0 to 1154.4 | 1270.5 to 1296.1 | 982.3 to 987.4 |
| Chrome DevTools MCP | 1441.9 to 4181.2 | 785.1 to 3501.6 | 818.7 to 901.9 | 890.4 to 896.5 |
| Playwright CLI | 1517.4 to 3177.3 | 337.0 to 582.2 | 874.1 to 921.0 | 749.1 to 755.8 |

Cold RSS is native child-tree RSS with the worker excluded; warm RSS is process-tree RSS including the worker.

Both OpenBrowser interfaces win every available interactive comparison. Cold: 50 of 50 median groups, 50 of 50 p95 groups, and 250 of 250 pairs. Warm: 40 of 40 median groups, 40 of 40 p95 groups, and 200 of 200 pairs. Cold resource: 50 of 50 median groups, 50 of 50 maximum groups, and 250 of 250 pairs per metric. Warm resource: 40 of 40 median groups, 40 of 40 maximum groups, and 188 of 200 available pairs per metric. No comparison group is a loss. Twelve warm resource pairs are unavailable because a resource read missed a short-lived process. Cold head-to-head time pairs split 20 to 5 in favor of CLI; warm splits 20 to 0 in favor of MCP. CPU remains a sampled lower bound. Cold memory is native child-tree RSS; warm memory is process-tree RSS including the worker.

**Scraping lanes, release `0.1.64`.** The scraping latency and resource lanes run seven arms: OpenBrowser no-render, OpenBrowser full, OpenBrowser lightweight, Firecrawl Local, Lightpanda, Playwright CLI, and Playwright MCP. The OpenBrowser resource rows run in the native scrape worker that ships in `0.1.64`. Static HTTP work stays in that process. Simple JavaScript pages run in the embedded QuickJS `0.15.0` DOM. Pages outside that API surface fall back to one pinned Playwright headless shell `159.0.8154.6` (revision 1255).

Scraping latency, N=10 after two warmups, interleaved, exact oracles. Cells show **p50 / p95 milliseconds**, lower is better. All 350 measured samples passed. OpenBrowser wins **60 of 60 p50 cells and 60 of 60 p95 cells**, and **600 of 600 paired samples**. Each OpenBrowser mode wins 50 of 50 pairs against Firecrawl Local, 50 of 50 pairs against Playwright MCP, 50 of 50 pairs against Lightpanda, and 50 of 50 pairs against Playwright CLI. The lane started at host load `4.397/6.826/7.805` and ended at `4.552/6.430/7.589` as 1/5/15-minute averages. The one-minute load stayed below 5.0 at both readings, and every pair won.

| Task | OpenBrowser lightweight | OpenBrowser full | OpenBrowser no-render | Firecrawl Local | Playwright MCP | Lightpanda | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.892 / 0.981</strong> | 0.914 / 1.137 | 1.070 / 1.256 | 1.847 / 2.290 | 11.430 / 14.485 | 162.809 / 230.576 | 195.262 / 200.199 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">3.118 / 4.544</strong> | 3.238 / 3.618 | 3.606 / 4.391 | 5.733 / 7.955 | 233.787 / 236.516 | 835.776 / 927.755 | 416.509 / 421.386 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.223 / 1.304</strong> | 1.242 / 1.309 | 1.430 / 1.747 | 3.478 / 4.085 | 22.132 / 27.366 | 159.004 / 233.242 | 207.000 / 219.404 |
| `js_list` | 13.350 / 14.791 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">12.815 / 16.769</strong> | 14.899 / 18.012 | 548.132 / 551.649 | 26.906 / 29.518 | 168.439 / 228.638 | 211.192 / 231.816 |
| `asset_heavy` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">16.533 / 20.506</strong> | 19.399 / 23.953 | 17.316 / 21.527 | 563.935 / 580.900 | 31.386 / 34.853 | 175.234 / 225.083 | 218.309 / 261.477 |

Scraping resources, N=5 per arm and task. OpenBrowser wins **180 of 180 published cells** against Firecrawl Local, Lightpanda, Playwright MCP, and Playwright CLI, with 0 losses, 0 unknowns, and 0 validation errors. The scoreboard contains 60 of 60 RSS median cells, 60 of 60 RSS maximum cells, and 60 of 60 CPU median cells. Every one of the 175 raw rows passed its exact oracle, every group is 5/5, and cleanup completed. The three OpenBrowser resource columns execute the same native HTTP/QuickJS path on these five fixtures. Collapsing those labels gives **60 of 60 unique-path cells**. The OpenBrowser QuickJS service tree measured `5.734` to `6.141 MiB` median RSS, `5.844` to `6.172 MiB` maximum RSS, and `1.433` to `2.130 ms` median CPU on the two JavaScript tasks.

**Strict Lightpanda boundary.** Lightpanda declares no service root, so its published RSS is a cumulative `RUSAGE_CHILDREN` high-water mark and its published CPU uses the live-tree fallback. A separate same-fixture audit samples each Lightpanda child process tree every 1 ms. It measured median RSS `24.844` to `27.062 MiB`, maximum RSS `24.969` to `27.125 MiB`, and median CPU `16.930` to `90.405 ms`. The strict scoreboard substitutes only the 45 Lightpanda-comparison cells with that 1 ms child audit. It keeps the other 135 cells and every OpenBrowser value from the main run. Under that strict substitution OpenBrowser wins **180 of 180 cells**. CPU is a sampled lower bound. The QuickJS lane extracts text. Image, CSS, font, and media loading stay outside it. The Playwright fallback remains available for pages outside the QuickJS API surface. Every all-interface resource cell contains a measured value.

Scraping evidence is in the [scraping benchmark guide](../benchmarks/scraping/README.md). Both cohorts are on the [Benchmark Comparison](https://docs.openbrowser.me/comparison).

Out-of-lane profiling on the benchmark macOS host records one sample per command: `openbrowser-ai --version` at 23,953,408 peak RSS bytes (22.84 MiB) and 0.03 s user CPU; `web-search --json` at 52,641,792 bytes (50.20 MiB), 0.18 s user CPU, and 3.70 s wall; and `scrape --no-browser` at 55,787,520 bytes (53.20 MiB), 0.11 s user CPU, and 0.22 s wall, with no browser process. The raw commands and measurements are in [results-cli-profile-20261203.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cli-profile-20261203.json). The retained single-product `scrape_web` memory lane used OpenBrowser `0.1.61`; it was not rerun on the current build. The deep-research workflow starts no Chrome on its no-browser path; the first browser fallback starts the dedicated daemon and Chrome lazily. The same artifact records a descriptive fallback sample: 526.438 MiB for the warm dedicated daemon and Chrome, and 805.750 MiB with four additional tabs held open, one sample per state. These profile observations are separate from the timed benchmark lanes in this document.

OpenBrowser reuses its daemon and MCP context between warm tasks. Code execution batches browser actions and returns text or structured values. These lanes do not ablate session reuse or request granularity, so they describe the configured interfaces. Every interactive claim refers to the measured native fast-path arms; the default full Python surface is outside these lanes.

Read the [per-task scoreboard](../benchmarks/interactive/results/results-seven-arm-n5.scoreboard.md) for the measured values.
[Benchmark Comparison](https://docs.openbrowser.me/comparison) includes the full interactive and scraping benchmark lanes.

## 5. Native web search

Use `openbrowser-ai web-search "your query"` to search with the package-native DDGS client without starting a browser. The command runs the package DDGS client in process. Use `--json` for a JSON array or `--urls-only` for one URL per line. Search snippets are discovery previews. Scrape and read source pages before you cite them.

OpenBrowser `0.1.64` provides `openbrowser-ai web-search`. To make it available in your shell, run `uv tool install --upgrade openbrowser-ai`. For a one-off run, use `uvx openbrowser-ai web-search "OpenBrowser MCP docs"`.

```bash
openbrowser-ai web-search "OpenBrowser MCP docs" --json --output web-search-results.json
openbrowser-ai web-search "OpenBrowser MCP docs" --urls-only --output web-search-urls.txt
openbrowser-ai scrape --urls-file web-search-urls.txt --no-browser --output scraped-pages.jsonl --output-format jsonl
```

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

Variables persist across `-c` calls while the daemon is running when `OPENBROWSER_NATIVE_SPEC` is unset. The measured fast path executes one cell per request and does not persist variables. The daemon starts automatically on first use and shuts down after 10 minutes of inactivity. On a native wheel, an exact `openbrowser-ai -c CODE` call uses the native launcher to send one JSON request to the daemon. On a pure Python install, the Python thin client sends the same request. Both paths keep variables in the daemon. A cold call starts the daemon and browser.

### 6.1. Large responses and Python CLI

The native launcher accepts a JSON response frame up to 8 MiB (8,388,608 bytes). The limit includes the JSON envelope. The limit excludes the terminating newline. A larger frame exits with code 1 and `daemon_response_too_large`. The code may have run. Inspect the page before you retry. Run the same code with `openbrowser-ai-py -c CODE` for the Python CLI. The Python CLI uses the same daemon and variables. `OPENBROWSER_MAX_OUTPUT` still applies.

For static pages, `openbrowser-ai scrape URL1 URL2 --no-browser --jsonl` uses OpenBrowser no-browser mode. It uses a light console entry, does not import the browser or configuration stack, and starts no Chrome, Blink, or V8 process. It stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable. Use this path for batch HTML extraction; use the default `auto` or explicit `browser` engine when a page needs JavaScript.

`openbrowser-ai scrape URL --only-main-content` drops navigation, headers, footers, cookie banners, and ad blocks before extraction. `--include-tag` keeps the first matching selector and `--exclude-tag` removes matches.

`openbrowser-ai map URL` lists the URLs a site exposes from the page and its sitemap. `openbrowser-ai crawl URL` follows same-origin links with `--max-pages` and `--max-depth` limits. Neither starts a browser.

Use `--text-only` on `scrape` to block external CSS, images, fonts, media, and text tracks while keeping scripts and screenshots, or `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, and `--render-mode` for browser-fallback control. `--no-scripts` applies to the one-shot prompt interface; `scrape` uses the asset flags. The scrape browser fallback uses the Playwright headless shell by default; set `OPENBROWSER_USE_HEADLESS_SHELL=0` to force full Chrome.

The CLI daemon uses `~/.config/openbrowser/profiles/daemon` as its default browser profile, so saved logins survive daemon restarts through Chrome's user-data directory. An explicit `storage_state` path is read and written by the storage-state watchdog at the configured path; that is separate from the MCP one-time seed behavior. Downloads default to `~/Downloads/openbrowser-daemon` and survive `daemon stop`. Daemon timeout, socket, and profile variables are listed in the CLI daemon guide. Custom sockets share the default profile unless `OPENBROWSER_DAEMON_PROFILE_ISOLATION=true` or `OPENBROWSER_DAEMON_PROFILE_DIR` is set. `OPENBROWSER_USER_DATA_DIR` takes precedence over both and always selects that explicit profile.

## 7. Configuration

Optional environment variables:

| Variable | Description |
|----------|-------------|
| `OPENBROWSER_MCP_TRANSPORT` | Stdio implementation: `lean` or `sdk` (default: `lean`) |
| `OPENBROWSER_HEADLESS` | Set to `true` to run browser without GUI |
| `OPENBROWSER_ALLOWED_DOMAINS` | Comma-separated domain whitelist |
| `OPENBROWSER_USER_DATA_DIR` | Optional explicit Chrome profile directory. Omit it for one managed profile per context; concurrent owners are rejected |
| `OPENBROWSER_STORAGE_STATE` | Optional JSON file used as a one-time seed for cookies plus localStorage in managed MCP profiles |
| `OPENBROWSER_COMPACT_DESCRIPTION` | Set to `true` for minimal tool description (~500 tokens) |
| `OPENBROWSER_MAX_OUTPUT` | Maximum output characters per execution (default: 10,000) |
| `OPENBROWSER_MCP_MAX_CONTEXTS` | Maximum open contexts total, including the legacy no-handle context (default: 16) |
| `OPENBROWSER_MCP_WORKSPACE_DIR` | Base directory for per-context workspaces (default: `~/Downloads/openbrowser-mcp/workspace`) |
| `OPENBROWSER_MCP_START_TIMEOUT` | Browser startup bound in seconds (default: 30) |
| `OPENBROWSER_MCP_EXEC_TIMEOUT` | Seconds before a tool call returns a timeout result (default: 110) |
| `OPENBROWSER_SHUTDOWN_TIMEOUT` | Browser and context cleanup bound in seconds (default: 20) |
| `ANONYMIZED_TELEMETRY` | Set to `false` to disable anonymized usage telemetry (default: `true`) |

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
| `setup` | `skills/setup/` | Install the CLI and Chromium, configure MCP and profiles, install skills, and verify a real browser session |
| `deep-research` | `skills/deep-research/` | Conduct deep, cited web research across multiple sources and produce markdown and JSON reports |
| `web-scraping` | `skills/web-scraping/` | Extract structured data from websites, handle pagination, and multi-tab scraping |
| `form-filling` | `skills/form-filling/` | Fill out web forms, handle login/registration flows, and multi-step wizards |
| `e2e-testing` | `skills/e2e-testing/` | Test web applications end-to-end by simulating user interactions and verifying outcomes |
| `page-analysis` | `skills/page-analysis/` | Analyze page content, structure, metadata, and interactive elements |
| `accessibility-audit` | `skills/accessibility-audit/` | Audit pages for WCAG compliance, heading structure, labels, alt text, ARIA, and landmarks |
| `file-download` | `skills/file-download/` | Download files (PDFs, CSVs, images) using the browser's authenticated session and read content |

Each skill file (`SKILL.md`) contains YAML frontmatter with trigger conditions, namespaced MCP tool permissions, and a step-by-step workflow. The skills use CSS selector and visible text helpers before indexed browser-state reads, and they batch related actions into one code call.

## 9. Testing and Benchmarks

Run the current native harnesses from the package repository:

```bash
uv run --locked python -m benchmarks.interactive.run_benchmark --help
uv run --locked python benchmarks/scraping/scrape_compare.py --help
```

See the [interactive](../benchmarks/interactive/README.md) and [scraping](../benchmarks/scraping/README.md) benchmark guides.

## 10. Troubleshooting

**Browser does not launch**: Ensure Chrome or Chromium is installed and accessible from PATH.

**MCP server not found**: Verify `uvx` is installed (`pip install uv`) and the MCP server starts (`uvx openbrowser-ai --mcp`).

**Native launcher reports a missing Python fallback**: Reinstall `openbrowser-ai`. Keep `openbrowser-ai-py` in the same directory as the native launcher.

**`daemon_response_too_large`**: Run the same code with `openbrowser-ai-py -c` or reduce the output. The code may have run. Inspect the page before you retry.

**Native frontend setup**: Verify the platform wheel is installed and run the exact form `openbrowser-ai -c CODE`. Source checkouts and editable installs use the Python CLI by default.

**Session timeout**: Browser sessions auto-close after 10 minutes without an `execute_code` call. `get_status` does not refresh the timer. The context remains open and the next `execute_code` call starts a fresh browser.

## 11. License

MIT
