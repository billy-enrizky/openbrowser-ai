# Interactive browser benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results, rotated, five scored samples](#2-current-results-rotated-five-scored-samples)
  - [2.1. Cold interactive](#21-cold-interactive)
  - [2.2. Warm interactive](#22-warm-interactive)
  - [2.3. Timer and cleanup boundary](#23-timer-and-cleanup-boundary)
- [3. Interactive resource lane](#3-interactive-resource-lane)
  - [3.1. WebMCP capability lane](#31-webmcp-capability-lane)
- [4. Arms](#4-arms)
- [5. Tasks](#5-tasks)
- [6. Fair-run procedure](#6-fair-run-procedure)
- [7. Metrics](#7-metrics)
- [8. OpenBrowser lean profile](#8-openbrowser-lean-profile)
- [9. Limitations](#9-limitations)
- [10. Setup](#10-setup)
- [11. Run](#11-run)
- [12. Files](#12-files)
- [13. Safety and cleanup](#13-safety-and-cleanup)

<!-- toc:end -->

Deterministic local benchmark for scripted interactive browser tasks. No LLM,
no cloud browser, no AWS, and no external network. Every task is scored by a
server-side oracle.

Last updated: December 3, 2026.

Versions compared: OpenBrowser `0.1.64`, agent-browser CLI `0.45.0`, browser-use CLI `1.0.9`, Chrome DevTools MCP `1.15.0`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, Firecrawl Local `0.1.1`, Lightpanda `1.0.6`, and Chrome for Testing `159.0.8154.6` (revision 1255).

OpenBrowser release `0.1.64` ships the native scraping worker measured in the [scraping benchmark](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/README.md). These interactive rows were rerun on OpenBrowser `0.1.64`.

## 1. How to read these numbers

- Cold means a fresh process tree, daemon or server, and browser for every task. It includes startup cost.
- Warm means each arm starts once and the browser stays open. Each task still runs against a fresh fixture server. The `auth` task is cold only because it restarts the browser.
- Latency is lower is better ↓. Memory is lower is better ↓. A speedup value is higher is better ↑.
- The current cold and warm lanes use N=5 per arm and task. Arm order was rotated.
- `OpenBrowser MCP` means the package MCP stdio arm. `OpenBrowser CLI` means the one-cell CLI arm. The Arms table lists the supported native variants.
- Each sample used an isolated HOME.
- The host Playwright cache was exposed to every arm.
- Lean MCP transport was the default.
- No AWS or cloud browser was used.
- Cold-lane host load was 4.662, 5.105, 5.005 before and 9.584, 7.855, 6.399 after on 18 logical CPUs. Warm-lane host load was 9.480, 7.924, 6.449 before and 7.346, 7.212, 6.397 after.
- Cold latency is time to result. The timer measures task completion and any in-task restart. Final adapter cleanup runs once after the timed interval for every arm. The task timer excludes that cleanup.
- A paired win means one arm was faster on an individual sample matched against the same task and fixture. Treat it as a sample comparison; run a significance test for statistical claims.

## 2. Current results, rotated, five scored samples

Seven interfaces run in both lanes: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, and Playwright MCP. Table columns are ordered by median result across tasks, and the best value in each task row is bold green. Every lane collects six samples per cell and scores five after discarding sample 0; the arm order rotates between samples. One machine and one pinned browser serve every arm: Chrome for Testing `159.0.8154.6`, revision 1255.

All four lanes were recorded sequentially in one frozen cohort on OpenBrowser `0.1.64`.

### 2.1. Cold interactive

Cold means a fresh process tree, daemon or server, and browser for every task. All 210 collected rows passed the exact oracle and the mock-keychain check; the table scores the 175 rows in samples 1 through 5. Transport was lean. The host Playwright cache was exposed to every arm.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95. N=5, so p95 equals the slowest observation.

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | browser-use CLI | agent-browser CLI | Playwright CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">516.548 / 545.184</strong> | 549.353 / 902.425 | 918.382 / 1156.913 | 1122.911 / 1178.730 | 1526.310 / 3795.611 | 1750.394 / 2252.661 | 4181.198 / 4201.178 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">643.857 / 665.063</strong> | 704.389 / 713.288 | 842.860 / 879.588 | 1707.265 / 2004.967 | 2177.066 / 2225.165 | 1701.161 / 1736.001 | 3421.856 / 3455.344 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">788.013 / 830.962</strong> | 814.777 / 841.195 | 951.955 / 994.977 | 1122.300 / 1133.738 | 1418.082 / 1473.633 | 1795.446 / 1900.442 | 1441.912 / 1454.276 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">544.619 / 564.077</strong> | 553.889 / 593.452 | 693.737 / 702.630 | 775.252 / 829.532 | 1431.595 / 3213.605 | 1517.356 / 1590.892 | 2135.985 / 2178.783 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">952.473 / 1004.623</strong> | 998.333 / 999.835 | 1091.135 / 1209.761 | 2441.597 / 2460.099 | 2529.285 / 2557.633 | 3177.288 / 3325.254 | 3505.615 / 3556.924 |

Across all five other interfaces, both OpenBrowser surfaces win 50 of 50 cold median groups, 50 of 50 cold p95 groups, and 250 of 250 cold pairs (125 of 125 for each surface). OpenBrowser CLI holds the lowest cold p50 and p95 on all five tasks. The two surfaces are first and second on every task. The head-to-head pairs split 20 to 5 in favor of CLI. Full breakdown is in [the comparison page](https://docs.openbrowser.me/comparison) and [the cold summary](benchmarks/interactive/results/results-cold-seven-arm-n5-win.summary.json).

Raw evidence:

- [results-cold-seven-arm-n5.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.jsonl)
- [results-cold-seven-arm-n5.meta.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.meta.json)
- [results-cold-seven-arm-n5.summary.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.summary.json)
- [results-cold-seven-arm-n5.provenance.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.provenance.json)

### 2.2. Warm interactive

Warm-session readiness uses the native session workflow with OpenBrowser `0.1.64`. Each arm starts once and every task gets a fresh fixture page. All 168 collected rows passed; the table scores the 140 rows in samples 1 through 5.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Playwright CLI | browser-use CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">49.095 / 55.411</strong> | 87.615 / 100.578 | 358.432 / 360.432 | 485.490 / 548.981 | 555.850 / 612.002 | 555.193 / 618.100 | 3501.632 / 3538.423 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">198.290 / 207.969</strong> | 246.575 / 249.918 | 306.746 / 320.339 | 1154.367 / 1189.930 | 479.394 / 486.643 | 806.930 / 1472.984 | 2772.262 / 2774.448 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">336.799 / 343.242</strong> | 365.447 / 378.502 | 391.456 / 402.270 | 423.708 / 425.768 | 582.159 / 598.929 | 577.362 / 657.078 | 785.076 / 788.270 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">71.575 / 89.120</strong> | 106.804 / 125.286 | 141.384 / 146.582 | 374.966 / 417.529 | 337.047 / 353.352 | 189.546 / 236.053 | 1489.135 / 1495.554 |

OpenBrowser MCP has the lowest warm p50 and p95 on all four tasks among all seven interfaces. OpenBrowser CLI is second by p50. Across all five other interfaces, both OpenBrowser surfaces win 40 of 40 median groups and 40 of 40 p95 groups, with each surface winning 100 of 100 pairs. The two OpenBrowser interfaces split their head-to-head pairs 20 to 0 in favor of MCP.

Raw data and method provenance:

- [results-warm-seven-arm-n5.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.jsonl)
- [results-warm-seven-arm-n5.summary.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.summary.json)
- [results-warm-seven-arm-n5.provenance.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.provenance.json)

### 2.3. Timer and cleanup boundary

The timer runs from the start of `arm.run` to its return. Cleanup runs once after that interval in `run_one` for every arm. An earlier harness version also ran cleanup inside `arm.run`, so every arm paid teardown twice and the timed interval included that teardown. The current lane removes the duplicate and runs cleanup once outside the timer for every arm; the resource lane terminals record the cleanup verification.

This is a harness change. The cold table above is the current measurement. An earlier harness version included teardown in the timed interval; the current lane excludes it.

## 3. Interactive resource lane

Memory and CPU: **Lower is better** ↓.

The cold lane collects 210 rows, five tasks by seven interfaces by six samples, and scores 175 after discarding sample 0. The warm lane collects 168 and scores 140. Every collected resource row passed the exact oracle, keychain check, resource gate, and cleanup. Latency rows passed the oracle and keychain checks. The launcher binding and application bytes were unchanged before and after each lane. No row needed a lower-bound exception; CPU remains a sampled lower bound.

The cold lane collects 210 rows and scores 175 after discarding sample 0. The warm lane collects 168 and scores 140. Every scored latency row passed the exact oracle and keychain check. The cold resource lane has 175 scored rows with resource data. Six discarded cold sample-0 reads and nine warm sample-1 reads missed a short-lived process under host load. Those reads are excluded. The launcher binding and application bytes were unchanged before and after each lane. CPU remains a sampled lower bound.

Cold resource, samples 1 through 5: each OpenBrowser surface wins **50 of 50 median groups, 50 of 50 maximum groups, and 250 of 250 pairs** for native child footprint, native child-tree RSS, and sampled child CPU. Warm resource: each OpenBrowser surface wins **40 of 40 median groups, 40 of 40 maximum groups, and 188 of 200 available pairs** for native child footprint, warm process-tree RSS, and observed task CPU. No comparison group is a loss. Twelve warm pairs are unavailable because a resource read missed a short-lived process.

The [comparison page](https://docs.openbrowser.me/comparison) shows the per-task values in its resource tabs. Raw data: [cold resource JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5-final.jsonl), [cold summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5-final.summary.json), and [warm resource JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5-final2.jsonl).

### 3.1. WebMCP capability lane

Pinned Chrome `159.0.8154.6` exposes `document.modelContext` only with `--enable-features=WebMCP`. The capability runner tests two tasks on OpenBrowser CLI `-c`, OpenBrowser MCP, Playwright CLI, and Playwright MCP. All eight task oracles pass for exact catalog discovery and invocation with 17 and 25 returning `{"content":[{"type":"text","text":"42"}]}`. This is a page-API bridge and makes no timing or memory claim. Run [webmcp_capability.py](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/webmcp_capability.py) without arguments to print the inert plan.

## 4. Arms

These interactive figures describe the configured native workflows. The harness was configured with pinned Chrome for Testing `159.0.8154.6`, revision 1255. Per-row browser identity is recorded where the adapter exposes it: the native OpenBrowser receipts and Playwright rows record the pinned browser, while the agent-browser, browser-use, and Chrome DevTools adapter rows leave a browser version blank or report their package version.

Native fast-path surface: the measured interactive OpenBrowser CLI and MCP rows use the native fast path enabled by the harness launch spec. The scraping OpenBrowser rows use the `scrape_page` paths described in the scraping benchmark README. It implements the four measured MCP tools (`create_context`, `execute_code`, `reset_browser`, `close_context`) with one context, does not persist `-c` variables across calls, and does not honor `reset_browser` `clear_variables`. The full Python server (seven tools, up to sixteen contexts, variable persistence) remains outside the measured fast path. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior. The native fast path serves as an opt-in benchmark surface; the default product surface uses the full Python path.

The harness registers seven interfaces. Native frontend selection and the explicit Python command are described in the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli). The frozen provenance sidecar records OpenBrowser `0.1.64`, entry hash, and app payload. Cold rows record `binary_version`; warm rows rely on the provenance sidecar and adapter receipts. Browser version is recorded where the adapter exposes it.

| Arm | Native scripted surface | Browser |
| --- | --- | --- |
| `agent-browser` | CLI commands, one process per command | Pinned Chrome for Testing `159.0.8154.6`; adapter does not report a version |
| `browser-use` | Piped Python in one CLI process | Pinned Chrome for Testing `159.0.8154.6`; adapter does not report a version |
| `chrome-devtools-mcp` | MCP stdio, `pageId` routing | Pinned Chrome for Testing `159.0.8154.6`; adapter does not report a version |
| `openbrowser-fast` | One `openbrowser-ai -c` Python cell with CSS helpers for fixture ids | Automatic local engine with `channel=chrome` |
| `openbrowser-mcp-fast` | MCP stdio `2026-07-28`: `create_context`, `execute_code`, `reset_browser`, `close_context`, with CSS helpers for fixture ids | Automatic local engine with `channel=chrome` |
| `playwright-cli` | Pinned Playwright CLI `run-code` | Chrome for Testing `159.0.8154.6` |
| `playwright-mcp` | Pinned Playwright MCP native code tool | Chrome for Testing `159.0.8154.6` |

The version block at the top of this file lists the packages used. Each result artifact records the exact package versions observed for that run and the browser version where the adapter exposes it. Cold runs use a fresh profile per run. Warm runs start each arm once and keep the browser open. All current lanes use a 1280x800 viewport and local fixtures only. Every Chrome launch includes `--use-mock-keychain`, and the harness checks the actual browser command line.

## 5. Tasks

| Task | Route | Exact oracle |
| --- | --- | --- |
| `wizard` | `/wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Exactly one submission with `Alice Bench`, `alice@example.com`, `CA`, `ON`, `pro`, 5 seats, terms accepted, quote `Q-1`, and one post for each of the three steps</strong> |
| `modal` | `/modal` | At least two modal opens, at least one Escape close, then `Project Atlas` selected through the ARIA combobox |
| `download` | `/download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">One request and one completion for `report.csv`, file size 2229 bytes, SHA-256 `293ce662323595edec422dd7b0abebc9884971c8d7928de483fb23620c0cf2e3`</strong> |
| `tabs` | `/tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Detail tab loaded with `window.opener`, approve clicked once, original tab received `approved:42`, detail tab close observed, original title `Tabs Bench`</strong> |
| `auth` | `/login` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Exactly one login POST, at least two account views across a browser restart, account secret `ACCOUNT-SECRET-42` read in phase 2, password absent from output</strong> |

The modal scripts wait for the page's filter result before selecting the option. The `auth` fast script fills the login form through CSS ids.

Per-run reset: each run starts a new `ThreadingHTTPServer` on an ephemeral
loopback port with new state, a new profile, a new download directory, and a
new `HOME`, `TMPDIR`, and `OPENBROWSER_SOCKET`. The OpenBrowser daemon is
stopped and removed before every run. `agent-browser` sessions are closed with
`close --all`.
`chrome-devtools-mcp` servers are terminated and their Chrome processes are
killed by profile path. The OpenBrowser MCP arm speaks the stateless
`2026-07-28` protocol with `server/discover` and no handshake, so it measures
the same per-request path a coding agent uses. `browser-use` daemons and dedicated Chrome processes
are killed after every run.

## 6. Fair-run procedure

1. Pin every version, the canonical browser executable, and its SHA-256.
   Verify the actual browser process for every arm. A `channel=chrome` setting
   alone leaves executable selection to the package.
2. Use the same viewport, 1280x800, for all arms: OpenBrowser `window_size`,
   chrome-devtools-mcp `--viewport 1280x800`, agent-browser
   `set viewport 1280 800`, browser-use `--window-size=1280,800`.
3. Cold runs use a fresh profile and a fresh fixture server per run. Warm runs
   reuse the arm's browser but still use a fresh fixture server per task. No
   external requests.
4. Cold runs use a fresh process tree for each task. Warm runs start each arm
   once. Latency is wall clock from the first adapter call to the adapter
   return. Cold latency includes daemon and browser start. The oracle check runs
   after the timer stops, so verification is not charged to the adapter.
5. Score correctness first. A failed oracle scores zero regardless of latency.
   p50 and p95 are computed over successful runs only. A failure-inclusive
   latency is recorded in the raw JSONL.
6. Keep the raw JSONL. The README table summarizes the raw JSONL evidence.

## 7. Metrics

- `p50`: arithmetic median over successful runs. `p95`: nearest rank over successful runs. The current cold and
  warm lanes use five samples per arm and task. These are descriptive values,
  not a significance test. Some sections state their own sample count.
- `tool calls`: MCP `tools/call` count for chrome-devtools-mcp, CLI command
  count for agent-browser, helper count for browser-use, and `-c` cell count
  for OpenBrowser. OpenBrowser batches many browser actions inside one cell,
  so this number is not directly comparable across architectures.
- `process starts`: adapter process count for the task. Agent-browser starts
  one process per command. OpenBrowser, chrome-devtools-mcp, and browser-use
  use one long-lived server or daemon per phase.
- `output bytes`: UTF-8 bytes written to stdout by the adapter. Agent-browser
  emits a JSON envelope with lifecycle metadata on every command, so its
  output is larger by design.
- `requests` and `request bytes`: fixture request count and response bytes.

## 8. OpenBrowser lean profile

The OpenBrowser arm uses the lean automation profile:

- `enable_default_extensions: false`
- index lookup uses `get_browser_state_summary(include_screenshot=False)`
- `OPENBROWSER_SOCKET` is pinned to the run home so a global daemon cannot
  intercept a run

The one-shot `openbrowser-ai scrape` command already disables default
extensions. The local fixtures cannot use ad blocking, cookie handling, or URL
cleaning, so loading those extensions measures setup cost without task value.
Screenshots are not needed to resolve interactive indexes. The
`--openbrowser-extensions` flag reruns the arm with the default extension
bundle for comparison.

Validating this isolation exposed a daemon diagnostics bug. When another
daemon's environment was unreadable, the diagnostics layer attributed the
caller's default socket to that process. It now treats an empty or unreadable
environment as unknown. When the environment is readable and has no explicit
`OPENBROWSER_SOCKET`, it derives the default socket from that daemon's own
`HOME`. The caller's default socket is never reused for another process.

## 9. Limitations

- The current cold and warm lanes use five samples per arm and task. The p95
  values are indicative. Run a significance test for statistical claims. Older
  sections state their own sample count.
- Custom widget fidelity differs. chrome-devtools-mcp does not expose the
  ARIA listbox options in its accessibility snapshot, so the adapter uses its
  native `evaluate_script` fallback to click the option. The task still passes
  through the page's own selection handler.
- Auth mechanisms differ by product. OpenBrowser exports and reloads a
  storage state file; the other arms rely on a persistent Chrome profile.
  This measures each product's native session reuse path.
- Tool-call counts reflect architecture. OpenBrowser batches actions in one
  cell, agent-browser uses one process per command, chrome-devtools-mcp uses
  one MCP call per action, and browser-use uses one piped Python process.
- The fixtures are deterministic and local. They do not include anti-bot
  challenges, real credentials, live websites, network latency, or CAPTCHA.
- Output bytes are not context tokens. Agent-browser returns a lifecycle
  envelope per command, which is useful diagnostic data but inflates bytes.
- The harness runs on macOS. Linux results can differ because browser launch
  and filesystem costs differ.

## 10. Setup

Tools live outside the repository:

```sh
mkdir -p ~/.cache/openbrowser-interactive-bench/npm
npm install --prefix ~/.cache/openbrowser-interactive-bench/npm \
  chrome-devtools-mcp@1.15.0 agent-browser@0.45.0

npm install --prefix \
  ~/.cache/openbrowser-interactive-bench/playwright-native-0.0.86-0.1.25 \
  @playwright/mcp@0.0.86 @playwright/cli@0.1.25

uv venv ~/.cache/openbrowser-interactive-bench/browser-use-venv --python 3.12
uv pip install --python ~/.cache/openbrowser-interactive-bench/browser-use-venv/bin/python \
  browser-use==1.0.9

UV_PROJECT_ENVIRONMENT=~/.cache/openbrowser-interactive-bench/openbrowser-env \
  uv sync --locked --all-extras
```

The local `chrome-devtools-mcp` binary is the same 1.15.0 package that
`npx -y chrome-devtools-mcp@1.15.0` would download. The harness uses the local
install to remove network and npx startup jitter from the measurement.

The Playwright adapters use these pinned local binaries. Override their paths
with `PLAYWRIGHT_MCP_BIN` and `PLAYWRIGHT_CLI_BIN` when needed. Both adapters
use the same pinned Chrome for Testing executable, 1280x800 viewport, and mock-keychain flag.
The shared configuration sets `timeouts.settle` to zero. Each task waits for
its exact readiness condition.

This setup uses a source installation. To measure the native frontend, set
`OPENBROWSER_BIN` to a verified platform-wheel installation. Keep that
installation and every other input fixed across all four lanes.

## 11. Run

Select the Python environment from the setup step. Read the Chrome version
before any observation so fresh resource workers reuse the same metadata.

```sh
BENCH_PYTHON="$HOME/.cache/openbrowser-interactive-bench/openbrowser-env/bin/python"
# The harness runs from BENCH_PYTHON; the measured binary is the verified native wheel.
export OPENBROWSER_BIN="$HOME/.cache/openbrowser-interactive-bench/native-venv/bin/openbrowser-ai"
export CHROME_BIN="$HOME/Library/Caches/ms-playwright/chromium-1255/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="$("$CHROME_BIN" --version)"
```

Run the four lanes in sequence across all seven interfaces. Cold lanes include all five tasks. Warm lanes include the four tasks that preserve the browser session.

```sh
uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.run_benchmark \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs auth --samples 6 --rotate-arms \
  --workdir /tmp/ob-cold --output /tmp/ob-cold-latency.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_benchmark \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs --samples 6 --rotate-arms \
  --workdir /tmp/ob-warm --output /tmp/ob-warm-latency.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.resource_compare \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs auth --samples 6 \
  --workdir /tmp/ob-resource --output /tmp/ob-cold-resource.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_resource_compare \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs --samples 6 \
  --run-workdir /tmp/ob-wr --output /tmp/ob-warm-resource.jsonl
```

Require complete task grids, exact oracles, verified cleanup, and unchanged
source and installation identities before publishing. Resource records include
sampler provenance. Resource-instrumented wall time stays in the resource lane.

A focused task:

```sh
uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.run_benchmark \
  --tasks tabs --arms agent-browser openbrowser-fast --samples 1
```

Useful flags:

- `--arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast openbrowser-mcp-fast playwright-cli playwright-mcp`
- `--tasks wizard modal download tabs auth`
- `--samples N`
- `--warmups N`
- `--keep-runs` to keep temp profiles under `/tmp/obib-runs`
- `--openbrowser-extensions` to measure the default OpenBrowser extension bundle
- `--output PATH`

The default temp root is `/tmp/obib-runs`. It is outside the repository so the
OpenBrowser daemon socket path stays below the macOS `AF_UNIX` limit.

## 12. Files

| Path | Purpose |
| --- | --- |
| `fixtures/server.py` | Deterministic HTTP server, fixture state, and task oracles' server data |
| `tasks.py` | Task metadata and exact success oracles |
| `adapters/openbrowser.py` | OpenBrowser daemon adapter |
| `adapters/chrome_devtools.py` | chrome-devtools-mcp stdio adapter |
| `adapters/agent_browser.py` | agent-browser CLI adapter |
| `adapters/browser_use.py` | browser-use piped Python adapter |
| `adapters/playwright_mcp.py` | Pinned Playwright MCP adapter and persistent session |
| `adapters/playwright_cli.py` | Pinned Playwright CLI adapter and persistent session |
| `adapters/playwright_common.py` | Shared Chrome configuration, secrets, and download checks |
| `adapters/playwright_tasks.py` | Interactive and scraping programs for both Playwright interfaces |
| `adapters/playwright_scrape_bridge.py` | Five-task scraping bridge with exact output oracles |
| `adapters/mcp_stdio.py` | Minimal newline-delimited JSON-RPC MCP client |
| `adapters/base.py` | Run context, process hygiene, dedicated Chrome, keychain verification |
| `run_benchmark.py` | Cold latency runner, JSONL writer, summary table |
| `warm_benchmark.py` | Warm latency runner with a persistent session |
| `resource_compare.py` | Cold resource runner with identity-fenced process attribution |
| `warm_resource_compare.py` | Warm resource runner with task CPU deltas and persistent workers |
| [results](https://github.com/billy-enrizky/openbrowser-ai/tree/main/benchmarks/interactive/results) | Raw JSONL and summary JSON |

## 13. Safety and cleanup

- Every browser launch includes `--use-mock-keychain`. The harness reads the
  actual Chrome command line and records `keychain_verified`.
- No Keychain entries are created, reset, or modified.
- Every adapter stops its daemon and kills its browser processes in a
  `finally` block. The runner also terminates any process whose command line
  contains the run's unique temp path.
- No AWS, cloud browser, paid API, or model provider is called.
