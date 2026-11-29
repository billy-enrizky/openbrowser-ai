# Interactive browser benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results, 2026-11-29, rotated N=5](#2-current-results-2026-11-29-rotated-n5)
  - [2.1. Cold interactive](#21-cold-interactive)
  - [2.2. Warm interactive](#22-warm-interactive)
  - [2.3. Timer and cleanup boundary](#23-timer-and-cleanup-boundary)
- [3. Interactive resource lane, 2026-11-29](#3-interactive-resource-lane-2026-11-29)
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
- Cold-lane host load was 4.082, 4.409, 4.002 before and 3.808, 3.759, 3.809 after on 18 logical CPUs. Warm-lane host load was 4.705, 4.282, 4.488 before and 2.818, 3.580, 4.160 after.
- Cold latency is time to result. The timer measures task completion and any in-task restart. Final adapter cleanup runs once after the timed interval for every arm. The task timer excludes that cleanup.
- A paired win means one arm was faster on an individual sample matched against the same task and fixture. Treat it as a sample comparison; run a significance test for statistical claims.

## 2. Current results, 2026-11-29, rotated N=5

Seven interfaces run in both lanes: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, and Playwright MCP. Every cell records five samples; the one browser-use auth resource cell uses four and is marked inline. The arm order rotates between samples. One machine and one pinned browser serve every arm: Chrome for Testing `159.0.8154.6`, revision 1255. Measured OpenBrowser source `2d6205f76` composed with `456a4b109`, wheel `dev253+g2d6205f76`; the release wheel `dev254+g00c31f26b` has a byte-identical package payload.

### 2.1. Cold interactive

Cold means a fresh process tree, daemon or server, and browser for every task. All 175 of 175 runs passed the exact oracle and the mock-keychain check. Transport was lean. The host Playwright cache was exposed to every arm.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95. N=5, so p95 equals the slowest observation.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 1639.251 / 2039.583 | 1182.062 / 1245.820 | 4213.994 / 4313.442 | 525.295 / 566.177 | 595.684 / 885.808 | 1726.639 / 1882.981 | 926.295 / 989.761 |
| modal | 2107.155 / 2153.447 | 1259.555 / 1967.284 | 3459.483 / 3588.904 | 666.454 / 710.031 | 728.180 / 823.843 | 1717.658 / 1895.406 | 882.554 / 982.057 |
| download | 1544.959 / 1582.098 | 1134.150 / 1175.177 | 1512.914 / 1582.754 | 785.109 / 792.435 | 855.480 / 944.426 | 1739.751 / 1829.191 | 961.228 / 968.458 |
| tabs | 1563.359 / 2240.913 | 780.808 / 819.711 | 2140.269 / 2192.668 | 530.000 / 571.589 | 649.379 / 703.303 | 1476.017 / 2074.028 | 689.139 / 737.950 |
| auth | 2449.823 / 2699.763 | 2436.275 / 2482.159 | 3535.779 / 3587.283 | 998.869 / 1082.564 | 1021.856 / 1173.228 | 3104.848 / 3910.062 | 1104.571 / 1238.088 |

Across the five non-OpenBrowser interfaces, OpenBrowser wins 90 of 90 median groups and 90 of 90 p95 groups, and 448 of 450 time pairs. The single retained cold time pair loss is cold `auth`: OpenBrowser MCP 1173.228 ms against Playwright MCP 1148.434 ms (+24.794 ms) on one of five samples.

Raw evidence:

- [results-cold-seven-arm-2026-11-29-n5.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-2026-11-29-n5.jsonl)
- [results-cold-seven-arm-2026-11-29-n5.meta.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-2026-11-29-n5.meta.json)
- [results-cold-seven-arm-2026-11-29-n5.summary.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-2026-11-29-n5.summary.json)
- [results-cold-seven-arm-2026-11-29-n5.provenance.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-2026-11-29-n5.provenance.json)

### 2.2. Warm interactive

Warm-session readiness keeps each arm started once and gives every task a fresh fixture page. All 140 observations passed the adapter, exact oracle, keychain, and cleanup checks.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 444.669 / 467.754 | 567.025 / 843.629 | 3492.562 / 3514.500 | 93.219 / 95.133 | 53.542 / 68.288 | 563.321 / 574.075 | 360.921 / 379.363 |
| modal | 1157.847 / 1190.892 | 840.946 / 1387.289 | 2742.065 / 2766.026 | 238.073 / 250.181 | 203.294 / 211.520 | 495.212 / 524.908 | 287.018 / 295.072 |
| download | 411.919 / 414.084 | 591.114 / 687.789 | 779.124 / 780.099 | 366.278 / 375.950 | 336.445 / 350.184 | 566.558 / 568.131 | 371.001 / 385.410 |
| tabs | 372.067 / 391.086 | 233.882 / 308.265 | 1484.343 / 1488.166 | 116.921 / 124.744 | 80.502 / 90.793 | 314.533 / 362.937 | 126.747 / 131.695 |

The single retained warm time pair loss is warm `download`: OpenBrowser CLI 375.950 ms against Playwright MCP 368.017 ms (+7.933 ms) on one of five samples, inside Chrome's shared click-to-download initiation window. Warm time medians and p95s are lower for both OpenBrowser interfaces in all 40 warm groups.

Raw data and method provenance:

- [results-warm-seven-arm-2026-11-29-n5.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-2026-11-29-n5.jsonl)
- [results-warm-seven-arm-2026-11-29-n5.summary.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-2026-11-29-n5.summary.json)
- [results-warm-seven-arm-2026-11-29-n5.provenance.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-2026-11-29-n5.provenance.json)

### 2.3. Timer and cleanup boundary

The timer runs from the start of `arm.run` to its return. Cleanup runs once after that interval in `run_one` for every arm. An earlier harness version also ran cleanup inside `arm.run`, so every arm paid teardown twice and the timed interval included that teardown. The current lane removes the duplicate and keeps one verified cleanup outside the timer.

## 3. Interactive resource lane, 2026-11-29

Memory and CPU: **Lower is better** ↓.

The cold lane records 175 observations, five tasks by seven interfaces by five samples. The warm lane records 140 observations, four tasks by seven interfaces by five samples. Every OpenBrowser resource row is eligible in both lanes. One browser-use auth cold sample is an environmental unknown: its own child process denied memory reads at capture time, so that cell uses N=4 and is marked inline. The launcher binding and application bytes were unchanged before and after each lane.

Declared cold-resource selection rule: publish the first attempt with all 175 rows eligible. No attempt met that rule. Attempts 1 and 2 aborted with environmental unknowns; attempt 3 recorded 175 rows with 174 eligible and one browser-use auth unknown, so it is published as a non-conforming complete lane with the unmet rule and both rejected attempts retained. The continuation controller raised a finalization FileExistsError on its host-after file after the three lanes finished; it does not alter lane outputs and stays in provenance.

Cold browser child physical footprint (MiB) ↓ **Lower is better**.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 549.1 | 604.8 | 495.5 | 176.3 | 170.9 | 548.2 | 467.3 |
| modal | 536.3 | 605.2 | 496.9 | 166.8 | 166.6 | 527.4 | 442.2 |
| download | 524.4 | 477.2 | 473.8 | 163.6 | 157.8 | 512.2 | 432.7 |
| tabs | 548.2 | 487.0 | 492.2 | 176.6 | 162.8 | 529.0 | 450.2 |
| auth | 541.8 | 599.7 (N=4) | 486.4 | 168.3 | 168.7 | 533.2 | 449.9 |

Cold native child-tree RSS (MiB) ↓ **Lower is better**. This is the memory score. The benchmark worker, controller, and fixture server are outside the score.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 1288.2 | 1279.2 | 854.7 | 583.3 | 570.2 | 920.0 | 806.8 |
| modal | 1298.6 | 1275.6 | 863.2 | 565.8 | 565.3 | 902.4 | 788.9 |
| download | 1274.3 | 1057.6 | 832.9 | 569.0 | 553.4 | 875.8 | 772.5 |
| tabs | 1284.5 | 1023.4 | 852.7 | 586.9 | 566.5 | 896.8 | 792.6 |
| auth | 1298.1 | 1269.1 (N=4) | 848.6 | 569.3 | 570.9 | 920.3 | 802.2 |

Cold sampled native child CPU time (seconds) ↓ **Lower is better**. This is a sampled lower bound. The benchmark worker, controller, and fixture server are outside the score.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 1.763 | 1.772 | 1.905 | 0.999 | 0.972 | 2.029 | 1.251 |
| modal | 1.597 | 1.631 | 1.736 | 1.018 | 0.893 | 1.891 | 1.113 |
| download | 1.544 | 1.352 | 1.478 | 0.935 | 0.930 | 1.839 | 1.060 |
| tabs | 1.736 | 1.383 | 1.674 | 1.026 | 0.949 | 1.945 | 1.132 |
| auth | 2.904 | 2.844 (N=4) | 2.687 | 1.685 | 1.596 | 3.706 | 1.852 |

Warm browser child physical footprint (MiB) ↓ **Lower is better**.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 469.6 | 577.5 | 480.8 | 173.6 | 172.4 | 524.9 | 455.2 |
| modal | 450.6 | 548.1 | 474.4 | 174.8 | 172.1 | 527.5 | 439.6 |
| download | 447.4 | 532.9 | 465.4 | 173.1 | 170.3 | 485.3 | 439.6 |
| tabs | 469.4 | 546.9 | 478.6 | 175.4 | 174.2 | 520.7 | 457.0 |

Warm native child-tree RSS (MiB) ↓ **Lower is better**. This is the memory score.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 957.1 | 1208.3 | 774.2 | 549.3 | 551.4 | 858.0 | 744.0 |
| modal | 901.0 | 1109.5 | 729.4 | 554.9 | 547.6 | 839.3 | 719.9 |
| download | 890.9 | 1063.5 | 721.3 | 543.6 | 542.9 | 832.7 | 721.6 |
| tabs | 886.0 | 1100.7 | 734.5 | 544.7 | 544.2 | 826.8 | 725.8 |

Warm observed task CPU delta (seconds) ↓ **Lower is better**. This is a sampled lower bound.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 0.252 | 0.404 | 0.443 | 0.122 | 0.125 | 0.442 | 0.268 |
| modal | 0.117 | 0.256 | 0.179 | 0.071 | 0.071 | 0.297 | 0.118 |
| download | 0.073 | 0.200 | 0.097 | 0.058 | 0.054 | 0.253 | 0.079 |
| tabs | 0.189 | 0.302 | 0.220 | 0.118 | 0.107 | 0.350 | 0.181 |

Both OpenBrowser surfaces use less median RSS than each of the five other interfaces on every cold and warm task. RSS and footprint are lower in 88 of 88 complete N5 comparisons for both OpenBrowser interfaces, with 448 wins plus 2 unknown of 450 pairs for each metric. The two remaining comparisons are the browser-use auth cell at N=4; its observed medians are also lower (RSS 570.875 and 569.281 against 1269.109 MiB; footprint 168.695 and 168.304 against 599.695 MiB) but are excluded from complete-N5 wins. CPU is lower in 88 of 88 complete N5 medians and 87 of 88 complete N5 p95s, with 446 wins, 2 losses, and 2 unknown of 450 pairs; the observed N4 medians are also lower (1.596 and 1.685 against 2.844 s). The two CPU pair exceptions are cold `wizard` (4 of 5, median 0.972 s against 1.251 s) and cold `download` (4 of 5, median 0.930 s against 1.060 s, p95 1.214 s against 1.112 s).

CPU charts: [cold](https://github.com/billy-enrizky/openbrowser-ai/blob/main/docs/images/native-interactive-cold-cpu.png) and [warm](https://github.com/billy-enrizky/openbrowser-ai/blob/main/docs/images/native-interactive-warm-cpu.png). Raw data: [cold resources JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-2026-11-29-n5.jsonl), [cold resource summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-2026-11-29-n5.summary.json), [warm resources JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-2026-11-29-n5.jsonl), [warm resource summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-2026-11-29-n5.summary.json), [warm resource provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-2026-11-29-n5.provenance.json). Retry attempts: [attempt 1](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-2026-11-29-n5.attempt1.jsonl), [attempt 2](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-2026-11-29-n5.attempt2.jsonl).

### 3.1. WebMCP capability lane

Pinned Chrome `159.0.8154.6` exposes `document.modelContext` only with `--enable-features=WebMCP`. The capability runner tests two tasks on OpenBrowser CLI `-c`, OpenBrowser MCP, Playwright CLI, and Playwright MCP. All eight task oracles pass for exact catalog discovery and invocation with 17 and 25 returning `{"content":[{"type":"text","text":"42"}]}`. This is a page-API bridge and makes no timing or memory claim. Run [webmcp_capability.py](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/webmcp_capability.py) without arguments to print the inert plan.

## 4. Arms

These interactive figures describe the configured native workflows. Every browser interface in the 2026-11-29 lanes uses the same pinned Chrome for Testing build, revision 1255, and complete executable bindings.

The harness registers seven interfaces. Native frontend selection and the explicit Python command are described in the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli). Each artifact records the installed build used for its observations.

| Arm | Native scripted surface | Browser |
| --- | --- | --- |
| `openbrowser-fast` | One `openbrowser-ai -c` Python cell with CSS helpers for fixture ids | Automatic local engine with `channel=chrome` |
| `openbrowser-mcp-fast` | MCP stdio `2026-07-28`: `create_context`, `execute_code`, `close_context`, with CSS helpers for fixture ids | Automatic local engine with `channel=chrome` |
| `chrome-devtools-mcp` | MCP stdio, `pageId` routing | System Chrome |
| `agent-browser` | CLI commands, one process per command | System Chrome |
| `browser-use` | Piped Python in one CLI process | Dedicated system Chrome |
| `playwright-mcp` | Pinned Playwright MCP native code tool | System Chrome |
| `playwright-cli` | Pinned Playwright CLI `run-code` | System Chrome |

Package and browser versions are recorded in each result artifact. They are not listed here because they change between runs. Cold runs use a fresh profile per run. Warm runs start each arm once and keep the browser open. All current lanes use a 1280x800 viewport and local fixtures only. Every Chrome launch includes `--use-mock-keychain`, and the harness checks the actual browser command line.

## 5. Tasks

| Task | Route | Exact oracle |
| --- | --- | --- |
| `wizard` | `/wizard` | Exactly one submission with `Alice Bench`, `alice@example.com`, `CA`, `ON`, `pro`, 5 seats, terms accepted, quote `Q-1`, and one post for each of the three steps |
| `modal` | `/modal` | At least two modal opens, at least one Escape close, then `Project Atlas` selected through the ARIA combobox |
| `download` | `/download` | One request and one completion for `report.csv`, file size 2229 bytes, SHA-256 `293ce662323595edec422dd7b0abebc9884971c8d7928de483fb23620c0cf2e3` |
| `tabs` | `/tabs` | Detail tab loaded with `window.opener`, approve clicked once, original tab received `approved:42`, detail tab close observed, original title `Tabs Bench` |
| `auth` | `/login` | Exactly one login POST, at least two account views across a browser restart, account secret `ACCOUNT-SECRET-42` read in phase 2, password absent from output |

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

- `p50` and `p95`: nearest-rank over successful runs. The current cold and
  warm lanes use five samples per arm and task. These are descriptive values,
  not a significance test. Older sections state their own sample count.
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
  chrome-devtools-mcp@1.13.0 agent-browser@0.43.0

npm install --prefix \
  ~/.cache/openbrowser-interactive-bench/playwright-native-0.0.86-0.1.25 \
  @playwright/mcp@0.0.86 @playwright/cli@0.1.25

uv venv ~/.cache/openbrowser-interactive-bench/browser-use-venv --python 3.12
uv pip install --python ~/.cache/openbrowser-interactive-bench/browser-use-venv/bin/python \
  browser-use==1.0.8

UV_PROJECT_ENVIRONMENT=~/.cache/openbrowser-interactive-bench/openbrowser-env \
  uv sync --locked --all-extras
```

The local `chrome-devtools-mcp` binary is the same 1.13.0 package that
`npx -y chrome-devtools-mcp@1.13.0` would download. The harness uses the local
install to remove network and npx startup jitter from the measurement.

The Playwright adapters use these pinned local binaries. Override their paths
with `PLAYWRIGHT_MCP_BIN` and `PLAYWRIGHT_CLI_BIN` when needed. Both adapters
use the same system Chrome, 1280x800 viewport, and mock-keychain flag.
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
export OPENBROWSER_BIN="$HOME/.cache/openbrowser-interactive-bench/openbrowser-env/bin/openbrowser-ai"
export CHROME_BIN="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="$("$CHROME_BIN" --version)"
```

Run the four lanes in sequence. Each command includes both Playwright
interfaces. Cold lanes include all five tasks. Warm lanes include the four
tasks that preserve the browser session.

```sh
uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.run_benchmark \
  --arms openbrowser-fast openbrowser-mcp-fast chrome-devtools agent-browser \
    browser-use playwright-mcp playwright-cli \
  --tasks wizard modal download tabs auth --samples 5 --rotate-arms \
  --workdir /tmp/ob-cold --output /tmp/ob-cold-latency.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_benchmark \
  --arms openbrowser-fast openbrowser-mcp-fast chrome-devtools agent-browser \
    browser-use playwright-mcp playwright-cli \
  --tasks wizard modal download tabs --samples 5 --rotate-arms \
  --workdir /tmp/ob-warm --output /tmp/ob-warm-latency.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.resource_compare \
  --arms openbrowser-fast openbrowser-mcp-fast chrome-devtools agent-browser \
    browser-use playwright-mcp playwright-cli \
  --tasks wizard modal download tabs auth --samples 5 \
  --workdir /tmp/ob-resource --output /tmp/ob-cold-resource.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_resource_compare \
  --arms openbrowser-fast openbrowser-mcp-fast chrome-devtools agent-browser \
    browser-use playwright-mcp playwright-cli \
  --tasks wizard modal download tabs --samples 5 \
  --run-workdir /tmp/ob-wr --output /tmp/ob-warm-resource.jsonl
```

Require complete task grids, exact oracles, verified cleanup, and unchanged
source and installation identities before publishing. Resource records include
sampler provenance. Resource-instrumented wall time stays in the resource lane.

A focused task:

```sh
uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.run_benchmark \
  --tasks tabs --arms openbrowser-fast agent-browser --samples 1
```

Useful flags:

- `--arms openbrowser-fast openbrowser-mcp-fast chrome-devtools agent-browser browser-use playwright-mcp playwright-cli`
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
