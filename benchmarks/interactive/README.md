# Interactive browser benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results, rotated, six collected samples](#2-current-results-rotated-six-collected-samples)
  - [2.1. Cold interactive](#21-cold-interactive)
  - [2.2. Warm interactive](#22-warm-interactive)
  - [2.3. Pair results](#23-pair-results)
  - [2.4. Timer and cleanup boundary](#24-timer-and-cleanup-boundary)
- [3. Interactive resource lane](#3-interactive-resource-lane)
  - [3.1. Cold resource results](#31-cold-resource-results)
  - [3.2. Warm resource results](#32-warm-resource-results)
  - [3.3. WebMCP capability lane](#33-webmcp-capability-lane)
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

Deterministic local benchmark for scripted interactive browser tasks. No LLM, no cloud browser, no AWS, and no external network. Every task is scored by a server-side oracle.

Last updated: December 6, 2026.

Versions compared: measured candidate OpenBrowser `0.1.65.dev12+gdd02d6ef7.d20261206`, agent-browser CLI `0.45.0`, browser-use CLI `1.0.9`, and Chrome DevTools MCP `1.15.0`. The Playwright arms use CLI `0.1.25` and MCP `0.0.86`. Every Chromium arm uses Chrome for Testing `159.0.8154.6`, revision 1255.

The measured candidate is base commit `dd02d6ef758c8e8a802d253a1b1e13ea14cd3817` plus `36a4af65c`, `7bb96ee9e`, `07065c51e`, and `802e2ba16`. The final commit is the run source. Treat the build as an unreleased candidate.

## 1. How to read these numbers

- Cold means a fresh process tree, daemon or server, and browser for every task. It includes startup cost.
- Warm means each arm starts once and the browser stays open. Each task still runs against a fresh fixture server. The `auth` task is cold only because it restarts the browser.
- Lower latency is better. Lower memory is better. A higher speedup is better.
- The current cold and warm latency lanes collect six samples per arm and task. Samples 1 through 5 are scored after discarding sample 0. Arm order rotates.
- `OpenBrowser MCP` means the package MCP stdio arm. `OpenBrowser CLI` means the one-cell CLI arm.
- Each sample uses an isolated HOME. The host Playwright cache is exposed to every arm. Lean MCP transport is the default.
- No AWS or cloud browser is used.

Cold-lane load was 5.702, 6.875, and 6.855 at 1, 5, and 15 minutes before the lane. It was 5.161, 6.192, and 6.594 after. Warm-lane load was 4.827, 6.106, and 6.561 before. It was 4.819, 5.428, and 6.180 after. The host has 18 logical CPUs.

The linked cold and warm latency summary files report all six collected samples. The latency tables and latency explorer views use samples 1 through 5. The resource tables score every collected sample. The raw JSONL keeps all six.

## 2. Current results, rotated, six collected samples

Seven interfaces run in both lanes: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, and Playwright MCP. Every arm uses one pinned browser: Chrome for Testing `159.0.8154.6`, revision 1255.

The table lists each interface by name. The best p50 in each task row is bold. The p95 inside the same cell is listed for completeness.

### 2.1. Cold interactive

Cold means a fresh process tree, daemon or server, and browser for every task.

All 210 collected rows passed the exact oracle and the mock-keychain check. The table scores the 175 rows in samples 1 through 5.

Latency (ms), median / p95. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1453.9 / 1533.8 | 1094.9 / 1138.0 | 4167.8 / 4192.9 | **502.4 / 510.9** | 532.4 / 552.7 | 1607.4 / 1753.6 | 906.0 / 911.8 |
| `modal` | 2098.7 / 2474.6 | 1818.8 / 1944.5 | 3390.0 / 3456.1 | **625.0 / 643.4** | 682.6 / 709.5 | 1604.7 / 1738.2 | 823.1 / 853.7 |
| `download` | 1328.5 / 1461.6 | 1112.9 / 1157.0 | 1431.6 / 1504.8 | **785.5 / 803.6** | 789.7 / 820.7 | 1657.4 / 1832.6 | 932.3 / 940.9 |
| `tabs` | 1259.4 / 1406.7 | 762.1 / 774.9 | 2131.9 / 2147.9 | **502.6 / 540.1** | 555.9 / 582.6 | 1448.6 / 1502.0 | 676.2 / 698.4 |
| `auth` | 2268.3 / 2415.6 | 2383.9 / 2400.1 | 3486.0 / 3543.9 | **907.7 / 935.2** | 968.8 / 987.6 | 2822.3 / 2862.8 | 1039.2 / 1044.3 |

Both OpenBrowser surfaces win 50 of 50 cold median groups, 50 of 50 cold p95 groups, and 250 of 250 cold pairs. OpenBrowser CLI holds the lowest cold p50 and p95 on all five tasks. OpenBrowser MCP is second on every task.

Raw evidence:

- [results-cold-seven-arm-2026-12-06-n6.jsonl](results/results-cold-seven-arm-2026-12-06-n6.jsonl)
- [results-cold-seven-arm-2026-12-06-n6.summary.json](results/results-cold-seven-arm-2026-12-06-n6.summary.json)
- [results-cold-seven-arm-2026-12-06-n6.meta.json](results/results-cold-seven-arm-2026-12-06-n6.meta.json)

### 2.2. Warm interactive

Warm-session readiness means each arm starts once. Every task gets a fresh fixture page and reuses the browser. The `auth` task is cold only because it restarts the browser.

All 168 collected rows passed. The table scores the 140 rows in samples 1 through 5.

Latency (ms), median / p95. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 472.4 / 635.6 | 528.3 / 616.8 | 3471.1 / 3482.2 | 87.1 / 97.5 | **52.1 / 54.6** | 568.1 / 579.8 | 358.0 / 377.2 |
| `modal` | 1180.6 / 1202.1 | 807.8 / 1422.4 | 2735.5 / 2753.7 | 226.3 / 233.8 | **189.2 / 191.8** | 489.1 / 517.3 | 291.4 / 321.5 |
| `download` | 440.8 / 485.7 | 651.2 / 667.0 | 780.6 / 796.9 | 356.5 / 361.6 | **332.5 / 337.4** | 626.8 / 639.8 | 395.6 / 400.3 |
| `tabs` | 368.7 / 396.8 | 190.3 / 200.5 | 1488.2 / 1521.4 | 117.5 / 124.7 | **80.1 / 83.1** | 306.2 / 341.9 | 143.5 / 147.1 |

OpenBrowser MCP has the lowest warm p50 and p95 on all four tasks. OpenBrowser CLI is second by p50 on all four tasks.

Both OpenBrowser surfaces win 40 of 40 median groups and 40 of 40 p95 groups. The pair count is 199 of 200.

The single pair loss is OpenBrowser CLI `tabs` sample 1 at `124.7 ms` against Playwright MCP at `111.0 ms`. The `tabs` medians remain `117.5 ms` against `143.5 ms`.

Raw data:

- [results-warm-seven-arm-2026-12-06-n6.jsonl](results/results-warm-seven-arm-2026-12-06-n6.jsonl)
- [results-warm-seven-arm-2026-12-06-n6.summary.json](results/results-warm-seven-arm-2026-12-06-n6.summary.json)

### 2.3. Pair results

A pair is one OpenBrowser sample and one comparator sample on the same task and sample index.

Cold: each OpenBrowser surface won 25 of 25 pairs against each of the five other interfaces. The head-to-head split was 23 of 25 for CLI and 2 of 25 for MCP.

Warm: each surface won 20 of 20 pairs against four of the five other interfaces. The one exception is the `tabs` sample above. MCP won all 20 head-to-head pairs.

The raw artifacts keep the per-sample ledger.

### 2.4. Timer and cleanup boundary

The timer runs from the start of `arm.run` to its return. Cleanup runs once after that interval in `run_one` for every arm.

An earlier harness version also ran cleanup inside `arm.run`, so every arm paid teardown twice. The current lane removes the duplicate and runs cleanup once outside the timer for every arm.

The timer excludes final adapter cleanup. It includes any restart inside the task, such as the `auth` restart.

## 3. Interactive resource lane

Lower memory, footprint, and CPU are better.

Both resource lanes are valid. The cold lane has 175 of 175 observations at N=5. The warm lane has 168 of 168 observations at six samples per cell. Both resource lanes score every collected sample.

The cold lane uses `peak_child_tree_rss_bytes`, `peak_child_footprint_bytes`, and `observed_child_cpu_seconds`. The worker is outside the child tree. The warm lane uses `warm_peak_tree_rss_bytes`, `warm_peak_child_footprint_bytes`, and `warm_task_tree_cpu_delta_seconds`. The worker is inside the warm tree.

### 3.1. Cold resource results

Cold child-tree RSS (MiB), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1283.1 | 1278.1 | 837.5 | 554.5 | **552.4** | 919.1 | 801.4 |
| `modal` | 1289.8 | 1274.7 | 899.6 | **552.2** | 553.2 | 901.1 | 788.0 |
| `download` | 1270.2 | 1055.9 | 817.3 | **542.6** | 543.8 | 875.6 | 771.2 |
| `tabs` | 1284.7 | 1044.9 | 832.7 | 551.2 | **547.0** | 896.7 | 780.4 |
| `auth` | 1274.7 | 1272.4 | 827.0 | 557.8 | **543.5** | 915.1 | 775.8 |

Cold child footprint (MiB), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 546.0 | 602.8 | 477.9 | 159.0 | **157.9** | 546.4 | 458.9 |
| `modal` | 534.7 | 603.0 | 482.4 | 156.8 | **156.5** | 526.9 | 441.9 |
| `download` | 524.5 | 478.8 | 456.8 | **149.5** | **149.5** | 513.3 | 432.0 |
| `tabs` | 544.6 | 506.9 | 474.9 | 152.1 | **150.8** | 529.7 | 450.3 |
| `auth` | 531.4 | 601.3 | 465.2 | 158.3 | **152.2** | 526.8 | 436.1 |

The `download` footprint values tie at the table's one-decimal precision. The raw medians are `149.539 MiB` for OpenBrowser CLI and `149.476 MiB` for OpenBrowser MCP.

Cold child CPU delta (seconds), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1.593 | 1.664 | 1.789 | 0.812 | **0.799** | 1.977 | 1.222 |
| `modal` | 1.498 | 1.574 | 1.592 | **0.774** | 0.775 | 1.783 | 1.073 |
| `download` | 1.456 | 1.334 | 1.414 | **0.774** | 0.780 | 1.740 | 1.001 |
| `tabs` | 1.534 | 1.319 | 1.526 | **0.771** | 0.803 | 1.901 | 1.119 |
| `auth` | 2.731 | 2.613 | 2.588 | 1.368 | **1.336** | 3.412 | 1.680 |

Both OpenBrowser surfaces win 50 of 50 median groups, 50 of 50 maximum groups, and 250 of 250 pairs for each metric. Across the three metrics that is 150 of 150 medians, 150 of 150 maxima, and 750 of 750 pairs.

No comparison group is a loss. CPU remains a sampled lower bound. Summed RSS can count shared pages more than once.

OpenBrowser task medians are `542.6` to `557.8 MiB` RSS and `149.5` to `159.0 MiB` footprint. Playwright MCP task medians are `771.2` to `801.4 MiB` RSS and `432.0` to `458.9 MiB` footprint. OpenBrowser CPU task medians are `0.771` to `1.368 s`. Playwright MCP CPU task medians are `1.001` to `1.680 s`.

Raw data:

- [results-cold-resources-seven-arm-2026-12-06-n5.jsonl](results/results-cold-resources-seven-arm-2026-12-06-n5.jsonl)
- [results-cold-resources-seven-arm-2026-12-06-n5.summary.json](results/results-cold-resources-seven-arm-2026-12-06-n5.summary.json)

### 3.2. Warm resource results

Warm process-tree RSS (MiB), median. This is the memory score. The worker is inside the warm tree.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1130.9 | 1301.8 | 868.2 | **558.2** | 560.0 | 907.7 | 797.0 |
| `modal` | 1139.7 | 1270.7 | 883.3 | **561.4** | 563.6 | 913.0 | 801.2 |
| `download` | 1139.9 | 1287.1 | 886.6 | **562.4** | 564.8 | 906.9 | 806.3 |
| `tabs` | 1069.6 | 1201.3 | 894.9 | **569.5** | 572.5 | 891.8 | 777.2 |

Warm child footprint (MiB), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 500.6 | 576.4 | 501.6 | 169.9 | **169.3** | 548.1 | 469.0 |
| `modal` | 489.7 | 554.6 | 498.6 | 163.8 | **163.6** | 543.3 | 456.9 |
| `download` | 482.5 | 553.8 | 494.1 | 162.9 | **161.3** | 525.7 | 457.3 |
| `tabs` | 506.4 | 572.2 | 502.8 | 163.8 | **162.9** | 523.6 | 468.1 |

Warm task CPU delta (seconds), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.237 | 0.415 | 0.397 | 0.122 | **0.106** | 0.482 | 0.264 |
| `modal` | 0.120 | 0.245 | 0.198 | **0.061** | 0.061 | 0.286 | 0.127 |

The `modal` CPU values both round to `0.061 s`. The raw medians are `0.060660 s` for OpenBrowser CLI and `0.061137 s` for OpenBrowser MCP.
| `download` | 0.070 | 0.207 | 0.098 | **0.051** | 0.053 | 0.256 | 0.082 |
| `tabs` | 0.205 | 0.290 | 0.223 | 0.112 | **0.105** | 0.359 | 0.179 |

Both OpenBrowser surfaces win 40 of 40 median groups, 40 of 40 maximum groups, and 240 of 240 pairs for each metric. Across the three metrics that is 120 of 120 medians, 120 of 120 maxima, and 720 of 720 pairs.

OpenBrowser uses `558.2` to `572.5 MiB` RSS and `161.3` to `169.9 MiB` footprint. Playwright MCP uses `777.2` to `806.3 MiB` RSS and `456.9` to `469.0 MiB` footprint.

No comparison group is a loss. CPU remains a sampled lower bound. Summed RSS can count shared pages more than once.

Raw data:

- [results-warm-resources-seven-arm-2026-12-06-n6.jsonl](results/results-warm-resources-seven-arm-2026-12-06-n6.jsonl)
- [results-warm-resources-seven-arm-2026-12-06-n6.summary.json](results/results-warm-resources-seven-arm-2026-12-06-n6.summary.json)

### 3.3. WebMCP capability lane

Pinned Chrome `159.0.8154.6` exposes `document.modelContext` only with `--enable-features=WebMCP`.

The capability runner tests two tasks on OpenBrowser CLI `-c`, OpenBrowser MCP, Playwright CLI, and Playwright MCP. All eight task oracles pass for exact catalog discovery and invocation. The invocation calls `openbrowser_sum` with `left=17` and `right=25`. The tool returns `{"content":[{"type":"text","text":"42"}]}`.

Raw evidence: [summary](results/results-webmcp-capability-2026-12-06.json) and [rows](results/results-webmcp-capability-2026-12-06.rows.json).

This is a page-API bridge and makes no timing or memory claim. Run `webmcp_capability.py` without arguments to print the inert plan.

## 4. Arms

These figures describe the configured native workflows. The harness was configured with pinned Chrome for Testing `159.0.8154.6`, revision 1255.

Per-row browser identity is recorded where the adapter exposes it. Native OpenBrowser receipts and Playwright rows record the pinned browser. The agent-browser, browser-use, and Chrome DevTools rows leave a browser version blank or report their package version.

Native fast-path surface: the measured interactive OpenBrowser CLI and MCP rows use the native fast path enabled by the harness native configuration. The path implements the four measured MCP tools with one context. It does not persist `-c` variables across calls and does not honor `reset_browser` `clear_variables`.

The full Python server remains outside the measured fast path. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior.

The native CLI frontend and explicit Python command are described in the [CLI frontend reference](/customize/integrations/native-cli).

| Arm | Native scripted surface | Browser |
| --- | --- | --- |
| `agent-browser` | CLI commands, one process per command | Pinned Chrome for Testing `159.0.8154.6` |
| `browser-use` | Piped Python in one CLI process | Pinned Chrome for Testing `159.0.8154.6` |
| `chrome-devtools-mcp` | MCP stdio, `pageId` routing | Pinned Chrome for Testing `159.0.8154.6` |
| `openbrowser-fast` | One `openbrowser-ai -c` Python cell with CSS helpers | Automatic local engine with `channel=chrome` |
| `openbrowser-mcp-fast` | MCP stdio `2026-07-28`: `create_context`, `execute_code`, `reset_browser`, `close_context` | Automatic local engine with `channel=chrome` |
| `playwright-cli` | Pinned Playwright CLI `run-code` | Chrome for Testing `159.0.8154.6` |
| `playwright-mcp` | Pinned Playwright MCP native code tool | Chrome for Testing `159.0.8154.6` |

Cold runs use a fresh profile per run. Warm runs start each arm once and keep the browser open. All current lanes use a 1280x800 viewport and local fixtures only. Every Chrome start includes `--use-mock-keychain`, and the harness checks the actual browser command line.

## 5. Tasks

| Task | Route | Exact oracle |
| --- | --- | --- |
| `wizard` | `/wizard` | Exactly one submission with `Alice Bench`, `alice@example.com`, `CA`, `ON`, `pro`, 5 seats, terms accepted, quote `Q-1`, and one post for each of the three steps |
| `modal` | `/modal` | At least two modal opens, at least one Escape close, then `Project Atlas` selected through the ARIA combobox |
| `download` | `/download` | One request and one completion for `report.csv`, file size 2229 bytes, SHA-256 `293ce662323595edec422dd7b0abebc9884971c8d7928de483fb23620c0cf2e3` |
| `tabs` | `/tabs` | Detail tab loaded with `window.opener`, approve clicked once, original tab received `approved:42`, detail tab close observed, original title `Tabs Bench` |
| `auth` | `/login` | Exactly one login POST, at least two account views across a browser restart, account secret `ACCOUNT-SECRET-42` read in phase 2, password absent from output |

The modal scripts wait for the page filter result before selecting the option. The `auth` fast script fills the login form through CSS ids.

Per-run reset: each run starts a new `ThreadingHTTPServer` on an ephemeral loopback port. Each run also uses new state, a new profile, a new download directory, and a new HOME, TMPDIR, and `OPENBROWSER_SOCKET`.

The OpenBrowser daemon is stopped and removed before every cold run. `agent-browser` sessions are closed with `close --all`. `chrome-devtools-mcp` servers are stopped and their Chrome processes are killed by profile path. The OpenBrowser MCP arm speaks the stateless `2026-07-28` protocol. `browser-use` daemons and dedicated Chrome processes are killed after every run.

## 6. Fair-run procedure

1. Pin every version, the canonical browser executable, and its SHA-256. Check the actual browser process for every arm.
2. Use the same 1280x800 viewport for all arms.
3. Cold runs use a fresh profile and a fresh fixture server per run. Warm runs reuse the arm's browser but use a fresh fixture server per task. No external requests.
4. Cold runs use a fresh process tree for each task. Warm runs start each arm once.
5. Score correctness first. A failed oracle scores zero regardless of latency. p50 and p95 use successful runs only. A failure-inclusive latency stays in the raw JSONL.
6. Keep the raw JSONL. The README table summarizes the raw JSONL evidence.

## 7. Metrics

- p50: arithmetic median over successful runs. p95: nearest rank over successful runs.
- The current cold and warm latency lanes use five scored samples per arm and task. These descriptive values make no significance claim.
- `tool calls`, `process starts`, and `output bytes` describe the adapter. They are not directly comparable across architectures.
- `requests` and `request bytes` describe the fixture server.

## 8. OpenBrowser lean profile

The OpenBrowser arm uses the lean automation profile:

- `enable_default_extensions: false`
- index lookup uses `get_browser_state_summary(include_screenshot=False)`
- `OPENBROWSER_SOCKET` is pinned to the run home
- `OPENBROWSER_IDLE_TIMEOUT` is `86400` for the long rotated lane

The one-shot `openbrowser-ai scrape` command already disables default extensions. The local fixtures cannot use ad blocking, cookie handling, or URL cleaning.

Screenshots are not needed to resolve interactive indexes. The `--openbrowser-extensions` flag reruns the arm with the default extension bundle for comparison.

## 9. Limitations

- The current latency lanes use five scored samples per arm and task. Run a significance test for statistical claims.
- Custom widget fidelity differs. `chrome-devtools-mcp` does not expose the ARIA listbox options in its accessibility snapshot, so the adapter uses its native `evaluate_script` fallback.
- Auth mechanisms differ by product. OpenBrowser exports and reloads a storage state file. The other arms rely on a persistent Chrome profile.
- Tool-call counts reflect architecture.
- The fixtures are deterministic and local. They do not include anti-bot challenges, real credentials, live websites, network latency, or CAPTCHA.
- The harness runs on macOS. Linux results can differ.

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

The local `chrome-devtools-mcp` binary is the same 1.15.0 package that `npx -y chrome-devtools-mcp@1.15.0` downloads. The harness uses the local install to remove network and npx startup jitter.

The Playwright adapters use pinned local binaries. Override their paths with `PLAYWRIGHT_MCP_BIN` and `PLAYWRIGHT_CLI_BIN` when needed. Both adapters use the same pinned Chrome for Testing executable, 1280x800 viewport, and mock-keychain flag.

## 11. Run

Select the Python environment from the setup step. Read the Chrome version before any observation.

```sh
BENCH_PYTHON="$HOME/.cache/openbrowser-interactive-bench/openbrowser-env/bin/python"
export OPENBROWSER_BIN="$HOME/.cache/openbrowser-interactive-bench/native-venv-20261206/bin/openbrowser-ai"
export CHROME_BIN="$HOME/Library/Caches/ms-playwright/chromium-1255/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="$("$CHROME_BIN" --version)"
```

Run the cold and warm lanes:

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
```

Run the warm resource lane:

```sh
uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_resource_compare \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs --samples 6 \
  --run-workdir /tmp/ob-wr --output /tmp/ob-warm-resource.jsonl
```

Require complete task grids, exact oracles, verified cleanup, and unchanged source and installation identities before publishing.

Useful flags:

- `--arms ...`
- `--tasks ...`
- `--samples N`
- `--warmups N`
- `--keep-runs`
- `--openbrowser-extensions`
- `--output PATH`

The default temp root is `/tmp/obib-runs`. It is outside the repository so the OpenBrowser daemon socket path stays below the macOS `AF_UNIX` limit.

## 12. Files

| Path | Purpose |
| --- | --- |
| `fixtures/server.py` | Deterministic HTTP server, fixture state, and task oracles |
| `tasks.py` | Task metadata and exact success oracles |
| `adapters/openbrowser.py` | OpenBrowser daemon adapter |
| `adapters/chrome_devtools.py` | chrome-devtools-mcp stdio adapter |
| `adapters/agent_browser.py` | agent-browser CLI adapter |
| `adapters/browser_use.py` | browser-use piped Python adapter |
| `adapters/playwright_mcp.py` | Pinned Playwright MCP adapter |
| `adapters/playwright_cli.py` | Pinned Playwright CLI adapter |
| `adapters/playwright_common.py` | Shared Chrome configuration and download checks |
| `adapters/playwright_tasks.py` | Interactive and scraping programs for both Playwright interfaces |
| `adapters/mcp_stdio.py` | Minimal newline-delimited JSON-RPC MCP client |
| `adapters/base.py` | Run context, process hygiene, and keychain verification |
| `run_benchmark.py` | Cold latency runner and JSONL writer |
| `warm_benchmark.py` | Warm latency runner |
| `warm_resource_compare.py` | Warm process-tree resource runner |

## 13. Safety and cleanup

Every run uses a dedicated socket, profile, HOME, and fixture port. The harness never uses the default daemon socket.

The OpenBrowser adapter force-stops its daemon after each cold run. The warm adapter reuses one dedicated daemon for the lane and force-stops it at the end.

The harness scans for leftover processes and records cleanup. A leftover process or socket is a failure.

Never reuse a profile from a previous run. Never run two arms against the same profile path.
