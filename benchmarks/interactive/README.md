# Interactive browser benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results, rotated, six collected samples](#2-current-results-rotated-six-collected-samples)
  - [2.1. Cold interactive](#21-cold-interactive)
  - [2.2. Warm interactive](#22-warm-interactive)
  - [2.3. Pair results](#23-pair-results)
  - [2.4. Timer and cleanup boundary](#24-timer-and-cleanup-boundary)
  - [2.5. Latest-version sweep, 2026-12-10](#25-latest-version-sweep-2026-12-10)
  - [2.6. Managed-profile blank startup, 0.1.106](#26-managed-profile-blank-startup-01106)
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

Last updated: December 7, 2026.

Versions compared: OpenBrowser `0.1.71`, agent-browser CLI `0.45.0`, browser-use CLI `1.0.9`, and Chrome DevTools MCP `1.15.0`. The Playwright arms use CLI `0.1.25` and MCP `0.0.86`. Section 2.5 adds a 2026-12-10 sweep with OpenBrowser `0.1.102`, browser-use `1.0.12`, and Chrome DevTools MCP `1.16.0`. Every Chromium arm uses Chrome for Testing `159.0.8154.6`, revision 1255.

The benchmark source is the OpenBrowser runtime with the `send_keys` fast-delay change. Release `0.1.71` also includes a prelaunch stdout-pipe fix merged after the measured cohort. The benchmark values do not measure that fix. Raw artifacts preserve the measured development version string and source commit.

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
| `wizard` | 1575.6 / 1621.3 | 1246.7 / 1501.0 | 4316.9 / 4349.9 | 518.0 / 558.5 | **503.2 / 532.6** | 2117.7 / 2265.7 | 1084.8 / 1092.9 |
| `modal` | 2091.1 / 2232.1 | 1658.5 / 2012.2 | 3513.3 / 3609.2 | 665.3 / 873.2 | **612.0 / 718.4** | 2013.5 / 2145.9 | 985.7 / 1015.9 |
| `download` | 1407.0 / 2033.9 | 1464.4 / 1535.8 | 1660.6 / 1714.0 | 804.2 / 915.7 | **769.6 / 912.7** | 2076.0 / 2638.9 | 1077.8 / 1346.3 |
| `tabs` | 1415.4 / 1658.5 | 1102.4 / 1224.2 | 2323.1 / 2513.0 | **519.0 / 685.3** | 526.1 / 637.1 | 1762.3 / 2833.9 | 838.0 / 929.9 |
| `auth` | 2360.2 / 3080.5 | 2749.2 / 3125.6 | 3746.6 / 3898.0 | 1060.5 / 1274.1 | **979.6 / 1226.3** | 3922.1 / 4785.3 | 1388.2 / 1683.6 |

Both OpenBrowser surfaces win 50 of 50 cold median groups, 50 of 50 cold p95 groups, and 250 of 250 cold pairs. OpenBrowser MCP has the lowest cold p50 on four tasks and the lowest p95 on all five. OpenBrowser CLI has the lowest p50 on `tabs`.

Raw evidence:

- [results-cold-seven-arm-2026-12-07-n6.jsonl](results/results-cold-seven-arm-2026-12-07-n6.jsonl)
- [results-cold-seven-arm-2026-12-07-n6.summary.json](results/results-cold-seven-arm-2026-12-07-n6.summary.json)
- [results-cold-seven-arm-2026-12-07-n6.meta.json](results/results-cold-seven-arm-2026-12-07-n6.meta.json)

### 2.2. Warm interactive

Warm-session readiness means each arm starts once. Every task gets a fresh fixture page and reuses the browser. The `auth` task is cold only because it restarts the browser.

All 168 collected rows passed. The table scores the 140 rows in samples 1 through 5.

Latency (ms), median / p95. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1391.1 / 1732.5 | 613.3 / 899.0 | 3490.4 / 3507.1 | 143.9 / 163.4 | **52.1 / 59.7** | 707.4 / 775.0 | 364.3 / 412.1 |
| `modal` | 1683.2 / 2009.5 | 802.7 / 1219.6 | 2727.8 / 2753.6 | 237.0 / 322.8 | **186.9 / 188.7** | 649.0 / 690.0 | 308.8 / 309.8 |
| `download` | 555.1 / 598.4 | 651.2 / 681.2 | 776.8 / 788.2 | 382.0 / 442.5 | **322.0 / 330.4** | 754.8 / 759.7 | 371.1 / 371.7 |
| `tabs` | 903.6 / 1782.6 | 302.8 / 348.8 | 1475.2 / 1488.4 | 127.9 / 201.7 | **69.5 / 70.6** | 501.8 / 600.0 | 144.9 / 156.5 |

OpenBrowser MCP has the lowest warm p50 and p95 on all four tasks. It wins 20 of 20 pairs against each of the five other interfaces and all 40 of its p50 and p95 groups. OpenBrowser CLI is second by p50 on `wizard`, `modal`, and `tabs`, and third on `download`.

OpenBrowser CLI wins 93 of 100 pairs against the five other interfaces and 36 of its 40 p50 and p95 groups. The four CLI group losses are against Playwright MCP on `download`.

Raw data:

- [results-warm-seven-arm-2026-12-07-n6.jsonl](results/results-warm-seven-arm-2026-12-07-n6.jsonl)
- [results-warm-seven-arm-2026-12-07-n6.summary.json](results/results-warm-seven-arm-2026-12-07-n6.summary.json)

### 2.3. Pair results

A pair is one OpenBrowser sample and one comparator sample on the same task and sample index.

Cold: each OpenBrowser surface won 25 of 25 pairs against each of the five other interfaces. MCP won the 25-pair OpenBrowser head-to-head 20 to 5.

Warm: MCP won 20 of 20 pairs against each of the five other interfaces and all 20 head-to-head pairs. CLI won 20 of 20 pairs against four comparators and 13 of 20 against Playwright MCP.

The raw artifacts keep the per-sample ledger.

### 2.4. Timer and cleanup boundary

The timer runs from the start of `arm.run` to its return. Cleanup runs once after that interval in `run_one` for every arm.

An earlier harness version also ran cleanup inside `arm.run`, so every arm paid teardown twice. The current lane removes the duplicate and runs cleanup once outside the timer for every arm.

The timer excludes final adapter cleanup. It includes any restart inside the task, such as the `auth` restart.

**Typing budget.** A paired interleaved N=10 A/B on the Python CLI to daemon `send_keys` path, against a 23-character email and an exact value oracle, measured baseline p50/p95/p99 `561.39` / `570.55` / `570.88 ms` and candidate `116.06` / `125.60` / `126.27 ms`. Candidate won 10 of 10 pairs; median paired saving `446.20 ms` with bootstrap 95% CI `438.40` to `454.21 ms`. All 20 values matched exactly.

### 2.5. Latest-version sweep, 2026-12-10

The section 2 tables are the OpenBrowser 0.1.71 cohort and stay unchanged. This
sweep reruns the same fixtures with OpenBrowser 0.1.102 and the latest comparator
releases: agent-browser 0.45.0, browser-use 1.0.12, Chrome DevTools MCP 1.16.0,
Playwright CLI 0.1.25, and Playwright MCP 0.0.86. Chrome remains Chrome for
Testing 159.0.8154.6, revision 1255. Raw files:
`results-cold-seven-arm-latest-2026-12-10.jsonl`,
`results-warm-seven-arm-latest-2026-12-10.jsonl`,
`results-cold-auth-n10-latest-2026-12-10.jsonl`, and
`results-cold-download-tabs-wizard-n10-latest-2026-12-10.jsonl`.

Cold, five samples per cell. The other-framework column is the best other arm for
that task:

| Task | OpenBrowser MCP p50 / p95 | Best other framework | Other p50 / p95 | p50 winner | p95 winner |
| --- | --- | --- | --- | --- | --- |
| wizard | 1009 / 1797 ms | playwright-mcp | 1131 / 1157 ms | OpenBrowser | Playwright |
| modal | 1024 / 1037 ms | playwright-mcp | 1047 / 1241 ms | OpenBrowser | OpenBrowser |
| download | 1162 / 1222 ms | playwright-mcp | 1130 / 1393 ms | Playwright | OpenBrowser |
| tabs | 918 / 964 ms | playwright-mcp | 897 / 1104 ms | Playwright | OpenBrowser |
| auth | 2020 / 2598 ms | playwright-mcp | 1526 / 2199 ms | Playwright | Playwright |

Cold repeats at ten samples resolve the tails. OpenBrowser MCP wins p95 on
wizard (1101 vs 1320 ms), auth (5958 vs 5970 ms), and tabs (1127 vs 1523 ms).
Playwright wins download p95 in the ten-sample repeat (1311 vs 1756 ms), after
OpenBrowser won the five-sample p95 (1222 vs 1393 ms). Full ten-sample values:
wizard 882 / 1101 vs 1129 / 1320; download 1170 / 1756 vs 1106 / 1311; tabs
915 / 1127 vs 871 / 1523; auth 1788 / 5958 vs 2046 / 5970. Download p50 remains
64 ms behind and tabs p50 44 ms behind at ten samples.

Warm, five samples per cell:

| Task | OpenBrowser MCP p50 / p95 | Best other framework | Other p50 / p95 | Winner |
| --- | --- | --- | --- | --- |
| wizard | 63 / 107 ms | playwright-mcp | 377 / 466 ms | OpenBrowser |
| modal | 201 / 228 ms | playwright-mcp | 305 / 338 ms | OpenBrowser |
| download | 343 / 392 ms | playwright-mcp | 383 / 412 ms | OpenBrowser |
| tabs | 105 / 130 ms | playwright-mcp | 149 / 201 ms | OpenBrowser |

Warm: OpenBrowser MCP wins every task on p50 and p95. The margin is 3.0x to
6.0x on p50 against the nearest comparator.

**Quiet-host correction, 2026-12-10.** The cold rows above ran under host load
7 to 24. A repeat on a quiet host (1-minute load 2.94) with OpenBrowser 0.1.104
and ten samples changes two conclusions. Cold download is a 4 ms tie (926 vs
922 ms p50); the earlier 64 ms loss reflected host-load drift. Cold tabs is 16 ms behind (673 vs 657 ms), and
cold auth is 111 ms behind (1136 vs 1025 ms). Wizard favors OpenBrowser on p50
(659 vs 896 ms); modal is 801 vs 829 ms. Raw file:
`results-cold-quiet-ob104-vs-playwright-2026-12-10.jsonl`.

Phase timings place the auth gap in the post-restart browser relaunch. The
reset call takes 40 to 46 ms. OpenBrowser reset takes 40 to 46 ms, then the next execute takes 402
to 476 ms. Playwright close takes 50 to 55 ms, then its next call takes 334 to
343 ms. The remaining cold gap is launch-transport cost.

**Startup-flag candidate, 0.1.105.** Chrome now receives the Playwright 1.5x
startup switches: skip the on-device model benchmark and stack profiler, disable
startup network time queries, AI Mode eligibility, search preconnects, and GAIA
account listing. Ten cold samples on the same quiet host: wizard 628 ms (638 at
0.1.104), tabs 646 ms (658), and auth 1082 ms (1130). Tabs now wins against
Playwright MCP (646 vs 657 ms), wizard wins (628 vs 896 ms), and auth is 57 ms
behind (1082 vs 1025 ms). The six-page external anti-bot sweep passes 6 of 6 on
attempt 1 with the candidate binary.

**Published 0.1.105 seven-arm cohort.** Full cold and warm lanes on the
published 0.1.105 wheel, five samples per cell. Cold: OpenBrowser MCP wins
wizard 634/827 ms against Playwright MCP 884/892, modal 782/790 against 824/848,
and download 921/924 against 923/941. Tabs is 653/668 against 640/651, and auth
is 1100/1116 against 1019/1025. Warm: OpenBrowser MCP wins every task, wizard
42/55, modal 191/194, download 329/334, and tabs 64/65. Raw files:
`results-cold-seven-arm-ob105-2026-12-10.jsonl` and
`results-warm-seven-arm-ob105-2026-12-10.jsonl`.


### 2.6. Managed-profile blank startup, 0.1.106

The section 2 tables are the OpenBrowser 0.1.71 cohort and stay unchanged. This
sweep runs the 0.1.106 release candidate native wheel (`0.1.106.dev4+g3571780a8`)
against the latest comparator releases: agent-browser `0.45.0`, browser-use
`1.0.12`, Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.25`, and Playwright
MCP `0.0.86`. Chrome remains Chrome for Testing `159.0.8154.6`, revision 1255.
The change starts OpenBrowser-managed profiles on `about:blank`. A managed
profile that restores a session or a URL list keeps its existing startup tabs.

Cold, six collected samples per cell, samples 1 through 5 scored. The
other-framework column is the best other arm for that task:

| Task | OpenBrowser MCP p50 / p95 | Best other framework | Other p50 / p95 | p50 winner | p95 winner |
| --- | --- | --- | --- | --- | --- |
| `wizard` | 584 / 624 ms | `playwright-mcp` | 887 / 924 ms | OpenBrowser | OpenBrowser |
| `modal` | 730 / 734 ms | `playwright-mcp` | 836 / 844 ms | OpenBrowser | OpenBrowser |
| `download` | 873 / 892 ms | `playwright-mcp` | 932 / 964 ms | OpenBrowser | OpenBrowser |
| `tabs` | 602 / 626 ms | `playwright-mcp` | 647 / 664 ms | OpenBrowser | OpenBrowser |
| `auth` | 986 / 1014 ms | `playwright-mcp` | 1005 / 1030 ms | OpenBrowser | OpenBrowser |

OpenBrowser MCP wins all five cold cells on p50 and p95. The host load was
`4.202`, `4.045`, and `4.045` before the lane, and `8.944`, `6.985`, and `5.387`
after it.

Warm, six collected samples per cell:

| Task | OpenBrowser MCP p50 / p95 | Best other framework | Other p50 / p95 | Winner |
| --- | --- | --- | --- | --- |
| `wizard` | 40 / 53 ms | `playwright-mcp` | 345 / 361 ms | OpenBrowser |
| `modal` | 190 / 194 ms | `playwright-mcp` | 280 / 283 ms | OpenBrowser |
| `download` | 325 / 326 ms | `playwright-mcp` | 390 / 400 ms | OpenBrowser |
| `tabs` | 67 / 69 ms | `playwright-mcp` | 117 / 121 ms | OpenBrowser |

Warm: OpenBrowser MCP wins every task on p50 and p95. Host load was `7.421`,
`6.759`, and `5.342` before the lane, and `3.705`, `5.520`, and `5.091` after it.

Raw data:

- [results-cold-seven-arm-ob106-2026-12-10.jsonl](results/results-cold-seven-arm-ob106-2026-12-10.jsonl)
- [results-cold-seven-arm-ob106-2026-12-10.summary.json](results/results-cold-seven-arm-ob106-2026-12-10.summary.json)
- [results-cold-seven-arm-ob106-2026-12-10.meta.json](results/results-cold-seven-arm-ob106-2026-12-10.meta.json)
- [results-warm-seven-arm-ob106-2026-12-10.jsonl](results/results-warm-seven-arm-ob106-2026-12-10.jsonl)
- [results-warm-seven-arm-ob106-2026-12-10.summary.json](results/results-warm-seven-arm-ob106-2026-12-10.summary.json)

## 3. Interactive resource lane

Lower memory, footprint, and CPU are better.

The cold resource lane is not published for `0.1.71`. Two independent full-lane attempts at N=5 produced a harness-level resource verification failure in a comparator cleanup, even when every task oracle passed. Replacing a failed observation would bias the lane, so the lane is excluded and disclosed. The valid memory evidence for this release is the warm interactive resource lane and the scraping resource lane.

The warm resource lane has 168 of 168 valid observations at six samples per cell. It scores every collected sample and uses the process-tree RSS, child footprint, and task CPU delta fields. The worker is inside the warm tree.

### 3.1. Cold resource results

Not published. The repeated failure occurred in the benchmark sampler and cleanup proof. OpenBrowser task oracles passed in both attempts. Cold memory is not used in any public claim for this release.

### 3.2. Warm resource results

Warm process-tree RSS (MiB), median. This is the memory score. The worker is inside the warm tree.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1016.4 | 1251.0 | 812.0 | **505.6** | 507.0 | 859.6 | 770.0 |
| `modal` | 1013.0 | 1202.9 | 824.7 | **503.1** | 504.8 | 864.2 | 758.0 |
| `download` | 1001.4 | 1164.7 | 824.5 | **500.2** | 500.5 | 847.7 | 757.5 |
| `tabs` | 1003.1 | 1180.6 | 825.3 | **501.7** | 503.1 | 854.6 | 757.1 |

Warm child footprint (MiB), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 505.0 | 581.9 | 525.7 | **135.4** | 138.0 | 555.5 | 474.1 |
| `modal` | 495.4 | 561.5 | 520.8 | **129.0** | 134.1 | 547.6 | 467.4 |
| `download` | 491.1 | 543.8 | 514.7 | **128.7** | 131.2 | 469.2 | 463.5 |
| `tabs` | 509.6 | 576.9 | 533.8 | **130.7** | 133.1 | 548.0 | 477.0 |

Warm task CPU delta (seconds), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.308 | 0.545 | 0.504 | 0.123 | **0.120** | 0.574 | 0.347 |
| `modal` | 0.144 | 0.334 | 0.250 | **0.063** | 0.065 | 0.369 | 0.155 |
| `download` | 0.090 | 0.258 | 0.116 | **0.053** | 0.057 | 0.322 | 0.103 |
| `tabs` | 0.259 | 0.401 | 0.300 | 0.108 | **0.106** | 0.435 | 0.220 |

Both OpenBrowser surfaces win 40 of 40 median groups, 40 of 40 maximum groups, and 240 of 240 pairs for each warm metric. Across the three metrics that is 120 of 120 medians, 120 of 120 maxima, and 720 of 720 pairs.

OpenBrowser uses `500.2` to `507.0 MiB` RSS task medians and `128.7` to `138.0 MiB` footprint task medians. Its sample maxima are `519.1 MiB` RSS, `141.3 MiB` footprint, and `0.160 s` CPU. Playwright MCP uses `757.1` to `770.0 MiB` RSS and `463.5` to `477.0 MiB` footprint task medians.

No comparison group is a loss. CPU remains a sampled lower bound. Summed RSS can count shared pages more than once.

Raw data:

- [results-warm-resources-seven-arm-2026-12-07-n6.jsonl](results/results-warm-resources-seven-arm-2026-12-07-n6.jsonl)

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

Runtime SLOs use exact-oracle pass rate 1.0 on every scored lane. The warm p95 ceilings are `200` / `390` / `540` / `250 ms` for CLI and `80` / `230` / `400` / `90 ms` for MCP on `wizard`, `modal`, `download`, and `tabs`. The typing SLO is p95 `150 ms`. Warm resource ceilings are `650 MiB` RSS, `180 MiB` footprint, and `0.2 s` CPU. The checked-in budgets are in [runtime-budgets.json](runtime-budgets.json). A test fails when the checked-in evidence exceeds a budget.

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
  chrome-devtools-mcp@1.16.0 agent-browser@0.45.0

npm install --prefix \
  ~/.cache/openbrowser-interactive-bench/playwright-native-0.0.86-0.1.25 \
  @playwright/mcp@0.0.86 @playwright/cli@0.1.25

uv venv ~/.cache/openbrowser-interactive-bench/browser-use-venv --python 3.12
uv pip install --python ~/.cache/openbrowser-interactive-bench/browser-use-venv/bin/python \
  browser-use==1.0.12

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
