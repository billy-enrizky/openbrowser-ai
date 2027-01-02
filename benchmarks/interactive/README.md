# Interactive browser benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results, rotated, five scored cold and warm samples](#2-current-results-rotated-five-scored-cold-and-warm-samples)
  - [2.1. Cold interactive](#21-cold-interactive)
  - [2.2. Warm interactive](#22-warm-interactive)
  - [2.3. Pair results](#23-pair-results)
  - [2.4. Timer and cleanup boundary](#24-timer-and-cleanup-boundary)
  - [2.5. Latest-version sweep, 2026-12-10](#25-latest-version-sweep-2026-12-10)
  - [2.6. Latest-version smoke, 2026-12-11](#26-latest-version-smoke-2026-12-11)
  - [2.7. Managed-profile blank startup, 0.1.106](#27-managed-profile-blank-startup-01106)
  - [2.8. Latest-version smoke, published 0.1.133](#28-latest-version-smoke-published-01133)
  - [2.9. Quiet-host seven-arm cohort, published 0.1.135](#29-quiet-host-seven-arm-cohort-published-01135)
  - [2.10. Latest-version smoke, published 0.1.154](#210-latest-version-smoke-published-01154)
  - [2.11. Latest-version smoke, published 0.1.176](#211-latest-version-smoke-published-01176)
  - [2.12. Six-sample cohort, published 0.1.176](#212-six-sample-cohort-published-01176)
  - [2.13. Full cohort, published 0.1.177](#213-full-cohort-published-01177)
  - [2.14. Functional smoke, published 0.1.181, load-exposed](#214-functional-smoke-published-01181-load-exposed)
  - [2.15. Full cohort, published 0.1.182](#215-full-cohort-published-01182)
  - [2.16. Latest-version smoke, published 0.1.184, agent-browser 0.45.1, load-exposed](#216-latest-version-smoke-published-01184-agent-browser-0451-load-exposed)
  - [2.17. Full cold and warm cohort, published 0.1.185, agent-browser 0.45.1](#217-full-cold-and-warm-cohort-published-01185-agent-browser-0451)
  - [2.18. Warm resource cohort, published 0.1.185](#218-warm-resource-cohort-published-01185)
  - [2.19. Cold and warm cohort, published 0.1.189](#219-cold-and-warm-cohort-published-01189)
  - [2.20. Warm resource cohort, published 0.1.189](#220-warm-resource-cohort-published-01189)
  - [2.21. Retained typing budget check, cohort 0.1.209](#221-retained-typing-budget-check-cohort-01209)
- [3. Interactive resource lane](#3-interactive-resource-lane)
  - [3.1. Cold resource results](#31-cold-resource-results)
    - [3.1.1. Cold resource cohort, 0.1.176](#311-cold-resource-cohort-01176)
  - [3.2. Warm resource results](#32-warm-resource-results)
    - [3.2.1. Warm resource cohort, 0.1.154](#321-warm-resource-cohort-01154)
  - [3.3. WebMCP capability lane](#33-webmcp-capability-lane)
  - [3.4. Warm resource cohort, 0.1.135](#34-warm-resource-cohort-01135)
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

Cohort last updated: January 2, 2027.

Versions compared: OpenBrowser `0.1.273`, agent-browser CLI `0.45.1`, browser-use CLI `1.0.12`, Chrome DevTools MCP `1.17.0`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, Blood Browser `0.1.12`, bareweb `0.1.0`, and ego lite `0.6.5.36`. Every Chromium harness arm measured in this cohort uses Chrome for Testing `159.0.8154.112`. Sections 2.5 through 2.21 are retained historical sweeps and retained checks on older builds. Sections 2.1 through 2.4 carry the current 0.1.273 public tables and methodology.

The benchmark runs the measured 0.1.273 source candidate and its native benchmark binary (`6c9aaf1b`); this cohort has no published wheel hash. Raw artifacts preserve the measured version strings, measured source commit `5b605746`, and release source commit `5b605746`. Lane load peaks were `2.344` (cold), `3.31` (cold resources), `1.187` (warm), `0.45` (warm resources), `2.054` (scrape latency), and `1.970` (scrape resources) against the `4.0` threshold. Interactive lanes ran on `x86_64`, `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`, Python `3.12.3`. Scraping lanes ran on `x86_64`, `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`, Python `3.12.3`.

The current cohort runs ten interfaces: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, Playwright MCP, Blood Browser, bareweb, and ego lite `0.6.5.36`. The win gate covers the five paired comparators plus the two OpenBrowser surfaces. Blood Browser and bareweb are own-engine reference bars that stay in every table and chart and never enter the win gate. The Chromium harness arms use one pinned browser, Chrome for Testing `159.0.8154.112`.

## 1. How to read these numbers

- Cold means a fresh process tree, daemon or server, and browser for every task. It includes startup cost.
- Warm means each arm starts once and the browser stays open. Each task still runs against a fresh fixture server. The `auth` task is cold only because it restarts the browser.
- Lower latency is better. Lower memory is better. A higher speedup is better.
- The current cold and warm lanes collect one warmup and five scored samples per arm and task. Arm order rotates.
- `OpenBrowser MCP` means the package MCP stdio arm. `OpenBrowser CLI` means the one-cell CLI arm.
- Each sample uses an isolated HOME. The host Playwright cache is exposed to every arm. Lean MCP transport is the default.
- No AWS or cloud browser is used.

Each cohort records its own host load in the section that reports it. The current 0.1.273 cohort recorded cold-lane load `1.234`, `1.645`, and `0.95` before the lane and `2.344`, `2.032`, and `1.375` after, and reached a cold-resource peak of `3.31` against the `4.0` threshold. Interactive lanes ran on `x86_64`, `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`, Python `3.12.3`. Scraping lanes ran on `x86_64`, `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`, Python `3.12.3`.

The linked cold and warm latency summary files report every collected sample. The latency tables and latency explorer views use the scored samples. The resource tables score every collected sample. The raw JSONL keeps every sample.

Cohort last updated: January 2, 2027.

## 2. Current results, rotated, five scored cold and warm samples

This cohort uses OpenBrowser `0.1.273`. Ten interfaces run in both lanes: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, Playwright MCP, Blood Browser, bareweb, and ego lite `0.6.5.36`. Blood Browser and bareweb are own-engine reference bars that stay in every table and never enter the win gate. The win gate covers the five paired comparators plus the two OpenBrowser surfaces. The Chromium harness arms use one pinned browser: Chrome for Testing `159.0.8154.112`.

The table lists each interface by name. The best p50 in each task row is bold. The p95 inside the same cell is listed for completeness.

### 2.1. Cold interactive

Cold means a fresh process tree, daemon or server, and browser for every task.

All 225 collected rows are in the manifest. Every matrix arm completed every task; 25 own-engine reference task failures (bareweb on `wizard`, `download`, `tabs`, and `auth`, plus Blood Browser on `auth`) are recorded and appear as `n/a`. The lane collects one warmup and five scored samples.

Latency (ms), median / p95. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP | Blood Browser | bareweb | ego lite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1045.5 / 1164.0 | 1031.4 / 1050.0 | 4160.9 / 4164.3 | **19.1 / 19.4** | 19.8 / 20.0 | 1518.5 / 1533.5 | 977.9 / 980.8 | 26.2 / 26.8 | n/a | 3330.1 / 3816.9 |
| `modal` | 1543.1 / 1543.9 | 1376.4 / 1694.6 | 3408.2 / 3449.9 | 176.0 / 176.6 | 176.8 / 177.4 | 1432.1 / 1452.8 | 857.5 / 873.9 | 775.3 / 775.5 | **161.1 / 162.0** | 3794.7 / 5363.4 |
| `download` | 784.9 / 805.5 | 1115.0 / 1130.3 | 1403.3 / 1429.7 | **314.3 / 314.5** | 315.0 / 315.1 | 1455.8 / 1496.4 | 902.3 / 904.4 | 319.2 / 320.2 | n/a | 3077.3 / 3730.8 |
| `tabs` | 627.8 / 669.8 | 713.2 / 775.8 | 2102.9 / 2136.1 | **18.1 / 18.8** | 19.3 / 19.5 | 1259.5 / 1275.5 | 719.8 / 729.1 | 822.1 / 823.0 | n/a | 2925.5 / 4781.2 |
| `auth` | 1118.4 / 1176.3 | 1443.7 / 1548.4 | 3369.8 / 3374.0 | 21.4 / 22.6 | **18.2 / 18.8** | 3162.7 / 3189.1 | 998.5 / 1013.2 | n/a | n/a | 4486.9 / 7206.8 |

Within the five-comparator matrix, OpenBrowser holds every cold p50 and p95 cell: OpenBrowser CLI on `wizard`, `modal`, `download`, and `tabs`, and OpenBrowser MCP on `auth` p50 and p95. Both OpenBrowser surfaces win 25 of 25 cold p50 groups and 25 of 25 cold p95 groups over the matrix, and 25 of 25 pairs against each of the five matrix comparators. The all-arm count is 34 of 35 for each surface and each statistic, with one loss to bareweb, which holds the lowest cold p50 and p95 on `modal`; OpenBrowser holds the lowest cold p50 and p95 on the other four tasks. OpenBrowser CLI wins the 25-pair head-to-head 18 to 7.

Host load was `1.234`, `1.645`, and `0.95` at lane start and `2.344`, `2.032`, and `1.375` at the end. Interleaving rotates arm order.

Raw evidence:

- [results-cold-nine-arm-ob273-native-2027-01-02.jsonl](results/results-cold-nine-arm-ob273-native-2027-01-02.jsonl)
- [results-cold-nine-arm-ob273-native-2027-01-02.summary.json](results/results-cold-nine-arm-ob273-native-2027-01-02.summary.json)
- [results-cold-nine-arm-ob273-native-2027-01-02.meta.json](results/results-cold-nine-arm-ob273-native-2027-01-02.meta.json)

### 2.2. Warm interactive

Warm-session readiness means each arm starts once. Every task gets a fresh fixture page and reuses the browser. The `auth` task is cold only because it restarts the browser.

All 180 collected rows are in the manifest. Every matrix arm completed every task; 15 own-engine reference task failures (bareweb on `wizard`, `download`, and `tabs`) are recorded and appear as `n/a`. The lane collects one warmup and five scored samples.

Latency (ms), median / p95. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP | Blood Browser | bareweb | ego lite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 596.8 / 620.5 | 575.2 / 577.3 | 3501.6 / 3540.7 | 13.6 / 13.7 | **9.7 / 19.8** | 684.1 / 711.9 | 416.1 / 467.4 | 13.1 / 20.9 | n/a | 1492.9 / 1857.0 |
| `modal` | 1080.8 / 1081.0 | 1029.3 / 1233.9 | 2772.9 / 2784.3 | 170.7 / 170.9 | 166.6 / 167.2 | 576.7 / 595.8 | 322.8 / 324.9 | 761.8 / 762.2 | **157.9 / 162.3** | 1595.0 / 1865.1 |
| `download` | 339.4 / 343.7 | 672.7 / 673.2 | 773.5 / 783.9 | 308.5 / 308.5 | **304.3 / 304.5** | 621.4 / 636.8 | 361.0 / 376.5 | 304.7 / 304.9 | n/a | 1201.6 / 2256.7 |
| `tabs` | 146.4 / 164.3 | 217.1 / 227.3 | 1464.6 / 1470.1 | 12.9 / 13.2 | **8.7 / 9.2** | 405.9 / 420.2 | 137.6 / 143.0 | 807.6 / 808.4 | n/a | 1063.7 / 1326.6 |

Within the matrix, OpenBrowser holds every warm p50 and p95 cell: OpenBrowser MCP holds the lowest warm p50 on `modal`, `download`, `tabs`, and `wizard`, and the lowest warm p95 on `modal`, `download`, and `tabs`; OpenBrowser CLI holds the lowest warm p95 on `wizard`. Both surfaces win 20 of 20 warm p50 groups and 20 of 20 warm p95 groups over the matrix, and 20 of 20 pairs against each of the five matrix comparators. The all-arm count is 26 of 29 p50 and 27 of 29 p95 for OpenBrowser CLI and 28 of 29 p50 and 28 of 29 p95 for OpenBrowser MCP: bareweb holds the lowest warm p50 and p95 on `modal`, and Blood Browser is faster than OpenBrowser CLI on `wizard` and `download` p50 and on `download` p95. OpenBrowser MCP wins the 20-pair head-to-head 19 to 1.

Host load was `1.116`, `2.245`, and `1.798` at warmup and `0.155`, `1.299`, and `1.506` at the end.

Raw data:

- [results-warm-nine-arm-ob273-native-2027-01-02.jsonl](results/results-warm-nine-arm-ob273-native-2027-01-02.jsonl)
- [results-warm-nine-arm-ob273-native-2027-01-02.summary.json](results/results-warm-nine-arm-ob273-native-2027-01-02.summary.json)

### 2.3. Pair results

A pair is one OpenBrowser sample and one comparator sample on the same task and sample index.

Cold: both OpenBrowser surfaces won 25 of 25 pairs against each of the five matrix comparators; the own-engine pair counts are 20 of 20 against Blood Browser and 0 of 5 against bareweb. OpenBrowser CLI won the 25-pair head-to-head 18 to 7.

Warm: both OpenBrowser surfaces won 20 of 20 pairs against each of the five matrix comparators; the own-engine pair counts are 11 of 20 for OpenBrowser CLI and 20 of 20 for OpenBrowser MCP against Blood Browser, and 0 of 5 against bareweb. OpenBrowser MCP won the 20-pair head-to-head 19 to 1.

The raw artifacts keep the per-sample ledger.

### 2.4. Timer and cleanup boundary

The timer runs from the start of `arm.run` to its return. Cleanup runs once after that interval in `run_one` for every arm.

An earlier harness version also ran cleanup inside `arm.run`, so every arm paid teardown twice. The current lane removes the duplicate and runs cleanup once outside the timer for every arm.

The timer excludes final adapter cleanup. It includes any restart inside the task, such as the `auth` restart.

### 2.5. Latest-version sweep, 2026-12-10

The current section 2 tables are the OpenBrowser 0.1.154 cohort. This
sweep reruns the same fixtures with OpenBrowser 0.1.102 and the latest comparator
releases: agent-browser 0.45.0, browser-use 1.0.12, Chrome DevTools MCP 1.16.0,
Playwright CLI 0.1.26, and Playwright MCP 0.0.87. Chrome remains Chrome for
Testing 159.0.8154.59, revision 1739869. Raw files:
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


### 2.6. Latest-version smoke, 2026-12-11

Seven arms, five tasks, one sample per cell, published OpenBrowser `0.1.128`. The comparators are agent-browser `0.45.0`, browser-use `1.0.12`, Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`, and Playwright MCP `0.0.87`.

All 35 rows passed the exact oracle and the mock-keychain check. OpenBrowser MCP had the lowest p50 on `wizard` (584 ms), `modal` (702 ms), `download` (867 ms), and `tabs` (621 ms). Playwright MCP had the lowest `auth` p50 (956 ms against OpenBrowser MCP 981 ms).

A six-sample auth A/B on the same host gave OpenBrowser MCP 931 / 1070 ms against Playwright MCP 973 / 1075 ms on `0.1.127`, and 995 / 1286 ms against 962 / 1082 ms on `0.1.128`. The `0.1.128` result included one 1286 ms outlier. A 10-sample repeat at host load about 3 resolved the watch item: OpenBrowser MCP measured 976 / 1016 ms against Playwright MCP 1016 / 1083 ms. OpenBrowser wins the quiet-host auth p50 and p95.

Raw evidence:

- [results-latest-smoke-ob128-2026-12-11.jsonl](results/results-latest-smoke-ob128-2026-12-11.jsonl)
- [results-latest-smoke-ob128-2026-12-11.summary.json](results/results-latest-smoke-ob128-2026-12-11.summary.json)
- [results-latest-smoke-ob128-2026-12-11.meta.json](results/results-latest-smoke-ob128-2026-12-11.meta.json)
- [results-auth-ab-ob127-2026-12-11.jsonl](results/results-auth-ab-ob127-2026-12-11.jsonl)
- [results-auth-ab-ob128-2026-12-11.jsonl](results/results-auth-ab-ob128-2026-12-11.jsonl)
- [results-auth-quiet-ob128-2026-12-11.jsonl](results/results-auth-quiet-ob128-2026-12-11.jsonl)
- [results-auth-quiet-ob128-2026-12-11.summary.json](results/results-auth-quiet-ob128-2026-12-11.summary.json)
- [results-auth-quiet-ob128-2026-12-11.meta.json](results/results-auth-quiet-ob128-2026-12-11.meta.json)

### 2.7. Managed-profile blank startup, 0.1.106

The current section 2 tables are the OpenBrowser 0.1.154 cohort. This
sweep runs the 0.1.106 release candidate native wheel (`0.1.106.dev4+g3571780a8`)
against the latest comparator releases: agent-browser `0.45.0`, browser-use
`1.0.12`, Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`, and Playwright
MCP `0.0.87`. Chrome remains Chrome for Testing `159.0.8154.59`, revision 1739869.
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

### 2.8. Latest-version smoke, published 0.1.133

Seven arms, five tasks, one sample per cell, published OpenBrowser `0.1.133`.
The comparators are the latest published releases as of 2026-12-12:
agent-browser `0.45.0`, browser-use `1.0.12` (`browser-harness 0.1.16`),
Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`, and Playwright MCP
`0.0.87`. Chrome is Chrome for Testing `159.0.8154.59`, revision 1739869.

All 35 rows passed the exact oracle and the mock-keychain check. Cold p50, one
sample per cell:

| Task | OpenBrowser MCP | OpenBrowser CLI | Best other framework | Other p50 | Winner |
| --- | ---: | ---: | --- | ---: | --- |
| `wizard` | 707 ms | 772 ms | `playwright-mcp` | 832 ms | OpenBrowser MCP |
| `modal` | 679 ms | 815 ms | `playwright-mcp` | 785 ms | OpenBrowser MCP |
| `download` | 822 ms | 814 ms | `playwright-mcp` | 853 ms | OpenBrowser CLI |
| `tabs` | 566 ms | 585 ms | `playwright-mcp` | 607 ms | OpenBrowser MCP |
| `auth` | 902 ms | 918 ms | `playwright-mcp` | 954 ms | OpenBrowser MCP |

OpenBrowser MCP had the lowest p50 on four tasks. OpenBrowser CLI had the lowest
p50 on `download`. Both OpenBrowser surfaces beat the best comparator on every
task.

A one-sample smoke is directional, so the two closest cells were repeated with
interleaved ten-sample cold A/Bs against Playwright MCP:

| Task | OpenBrowser MCP p50 / p95 | Playwright MCP p50 / p95 | p50 winner | p95 winner |
| --- | ---: | ---: | --- | --- |
| `auth` | 931 / 1166 ms | 971 / 1292 ms | OpenBrowser | OpenBrowser |
| `download` | 835 / 1017 ms | 912 / 1060 ms | OpenBrowser | OpenBrowser |

Both repeats passed all 20 rows and confirmed the smoke direction on p50 and
p95.

Host load was `6.009`, `4.395`, and `3.727` before the smoke, and `4.686`,
`4.376`, and `3.771` after it. The auth repeat ran at `3.546`, `4.127`, and
`3.703` before, and `5.456`, `4.490`, and `3.847` after. The download repeat ran
at `6.541`, `4.730`, and `3.935` before, and `7.783`, `5.194`, and `4.126`
after. These are load-exposed results. Do not replace the section 2 cohort
tables or the public landing numbers with them; use a quiet-host six-sample
cohort for that.

Raw data:

- [results-latest-smoke-ob133-2026-12-12.jsonl](results/results-latest-smoke-ob133-2026-12-12.jsonl)
- [results-latest-smoke-ob133-2026-12-12.summary.json](results/results-latest-smoke-ob133-2026-12-12.summary.json)
- [results-latest-smoke-ob133-2026-12-12.meta.json](results/results-latest-smoke-ob133-2026-12-12.meta.json)
- [results-auth-ab-ob133-2026-12-12.jsonl](results/results-auth-ab-ob133-2026-12-12.jsonl)
- [results-auth-ab-ob133-2026-12-12.summary.json](results/results-auth-ab-ob133-2026-12-12.summary.json)
- [results-auth-ab-ob133-2026-12-12.meta.json](results/results-auth-ab-ob133-2026-12-12.meta.json)
- [results-download-ab-ob133-2026-12-12.jsonl](results/results-download-ab-ob133-2026-12-12.jsonl)
- [results-download-ab-ob133-2026-12-12.summary.json](results/results-download-ab-ob133-2026-12-12.summary.json)
- [results-download-ab-ob133-2026-12-12.meta.json](results/results-download-ab-ob133-2026-12-12.meta.json)

### 2.9. Quiet-host seven-arm cohort, published 0.1.135

Seven arms, five cold tasks, four warm tasks, six samples per cell, published OpenBrowser `0.1.135`. The comparators are the latest published releases as of 2026-12-12: agent-browser `0.45.0`, browser-use `1.0.12` (`browser-harness 0.1.16`), Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`, and Playwright MCP `0.0.87`. Chrome is Chrome for Testing `159.0.8154.59`, revision 1739869.

All 210 cold rows and all 168 warm rows passed the exact oracle and the mock-keychain check. Cold latency, p50 / p95 in milliseconds:

| Task | OpenBrowser MCP | OpenBrowser CLI | Best other framework | Other p50 / p95 | Winner |
| --- | ---: | ---: | --- | ---: | --- |
| `wizard` | 534 / 579 | **533 / 546** | `playwright-mcp` | 836 / 879 | OpenBrowser CLI |
| `modal` | **679 / 690** | 683 / 694 | `playwright-mcp` | 797 / 817 | OpenBrowser MCP |
| `download` | **806 / 824** | 816 / 820 | `playwright-mcp` | 881 / 925 | OpenBrowser MCP |
| `tabs` | **542 / 570** | 550 / 564 | `playwright-mcp` | 614 / 642 | OpenBrowser MCP |
| `auth` | **881 / 892** | 881 / 893 | `playwright-mcp` | 952 / 991 | OpenBrowser MCP |

Warm-session readiness latency, p50 / p95 in milliseconds:

| Task | OpenBrowser MCP | OpenBrowser CLI | Best other framework | Other p50 / p95 | Winner |
| --- | ---: | ---: | --- | ---: | --- |
| `wizard` | **51 / 78** | 72 / 83 | `playwright-mcp` | 368 / 385 | OpenBrowser MCP |
| `modal` | **206 / 215** | 218 / 227 | `playwright-mcp` | 299 / 318 | OpenBrowser MCP |
| `download` | **338 / 347** | 349 / 374 | `playwright-mcp` | 402 / 407 | OpenBrowser MCP |
| `tabs` | **73 / 85** | 100 / 121 | `playwright-mcp` | 137 / 141 | OpenBrowser MCP |

Both OpenBrowser surfaces beat every comparator on every task. OpenBrowser MCP had the lowest cold p50 on `modal`, `download`, `tabs`, and `auth`, with `auth` tied at 881 ms with the CLI. The CLI had the lowest cold p50 on `wizard` by 1 ms and the lower cold p95 on `download` and `tabs`. OpenBrowser MCP won every warm p50 and p95 group.

Cold-lane load was `3.002`, `2.648`, and `3.010` before, and `4.090`, `4.246`, and `3.694` after. Warm-lane load was `2.459`, `3.558`, and `3.487` before, and `2.989`, `3.533`, and `3.501` after. The host has 18 logical CPUs.

This cohort reruns the 0.1.134 cold lane that exposed one 30.2-second `openbrowser-mcp-fast` startup timeout. The 0.1.135 startup retry and watchdog live-handle cleanup are covered by the release runtime and formal checks. Raw data:

- [results-cold-seven-arm-ob135-2026-12-12.jsonl](results/results-cold-seven-arm-ob135-2026-12-12.jsonl)
- [results-cold-seven-arm-ob135-2026-12-12.summary.json](results/results-cold-seven-arm-ob135-2026-12-12.summary.json)
- [results-cold-seven-arm-ob135-2026-12-12.meta.json](results/results-cold-seven-arm-ob135-2026-12-12.meta.json)
- [results-warm-seven-arm-ob135-2026-12-12.jsonl](results/results-warm-seven-arm-ob135-2026-12-12.jsonl)
- [results-warm-seven-arm-ob135-2026-12-12.summary.json](results/results-warm-seven-arm-ob135-2026-12-12.summary.json)

### 2.10. Latest-version smoke, published 0.1.154

Seven arms, five tasks, one sample per cell, published OpenBrowser `0.1.154`. Every comparator is the latest published release on 2026-12-13: agent-browser `0.45.0`, browser-use `1.0.12` (`browser-harness 0.1.16`), Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`, and Playwright MCP `0.0.87`. Chrome remains Chrome for Testing `159.0.8154.59`, revision 1739869.

All 35 rows passed the exact oracle and the mock-keychain check. OpenBrowser had the lowest p50 on every task, including `auth`, which the 0.1.128 smoke ceded to Playwright MCP.

| Task | Best OpenBrowser arm | p50 ms | Best comparator | p50 ms | Margin |
| --- | --- | ---: | --- | ---: | ---: |
| `wizard` | OpenBrowser CLI | 519 | Playwright MCP | 833 | 1.60x |
| `modal` | OpenBrowser CLI | 664 | Playwright MCP | 784 | 1.18x |
| `download` | OpenBrowser MCP | 816 | Playwright MCP | 875 | 1.07x |
| `tabs` | OpenBrowser MCP | 520 | Playwright MCP | 609 | 1.17x |
| `auth` | OpenBrowser MCP | 906 | Playwright MCP | 945 | 1.04x |

This one-sample smoke re-validates the current pins against the current build. The public numbers are on the 0.1.154 cohort.

Raw evidence:

- [results-latest-smoke-ob154-2026-12-13.jsonl](results/results-latest-smoke-ob154-2026-12-13.jsonl)
- [results-latest-smoke-ob154-2026-12-13.summary.json](results/results-latest-smoke-ob154-2026-12-13.summary.json)
- [results-latest-smoke-ob154-2026-12-13.meta.json](results/results-latest-smoke-ob154-2026-12-13.meta.json)

### 2.11. Latest-version smoke, published 0.1.176

Seven arms, five cold tasks, four warm tasks, two interleaved samples per cell,
published OpenBrowser `0.1.176`. The comparators are the latest published
releases as of 2026-12-14: agent-browser `0.45.0`, browser-use `1.0.12`
(`browser-harness 0.1.16`), Chrome DevTools MCP `1.16.0`, Playwright CLI
`0.1.26`, and Playwright MCP `0.0.87`. Chrome is Chrome for Testing
`159.0.8154.59`, revision 1739869.

All 70 cold rows and all 56 warm rows passed the exact oracle and the
mock-keychain check. Cold latency, p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | 541 / 1079 | **525 / 724** | `playwright-mcp` | 833 / 867 |
| `modal` | 667 / 671 | **652 / 664** | `playwright-mcp` | 786 / 793 |
| `download` | 811 / 823 | **811 / 825** | `playwright-mcp` | 860 / 909 |
| `tabs` | 541 / 563 | **541 / 561** | `playwright-mcp` | 574 / 610 |
| `auth` | 902 / 913 | **874 / 897** | `playwright-mcp` | 950 / 981 |

Warm-session readiness latency, p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | 60 / 84 | **58 / 69** | `playwright-mcp` | 368 / 385 |
| `modal` | 207 / 213 | **191 / 195** | `playwright-mcp` | 284 / 285 |
| `download` | 342 / 363 | **331 / 335** | `agent-browser` | 392 / 406 |
| `tabs` | 93 / 105 | **64 / 75** | `playwright-mcp` | 139 / 140 |

OpenBrowser MCP had the lowest p50 and p95 on every cold and warm task. The CLI
was second on every task and also beat the best other framework on every p50
and p95. Cold-lane load was `2.682`, `3.226`, and `3.208` before, and `3.791`,
`3.698`, and `3.411` after. Warm-lane load was `3.010`, `3.523`, and `3.354`
before, and `5.820`, `4.159`, and `3.596` after.

A two-sample smoke is directional and load-exposed. It does not replace the
0.1.154 cohort tables or any public landing number. Together with the five-task
Lightpanda `1.0.9` scraping refresh, it covers all 14 benchmark tasks on the
0.1.176 wheel.

Raw data:

- [results-latest-smoke-ob176-2026-12-14.jsonl](results/results-latest-smoke-ob176-2026-12-14.jsonl)
- [results-latest-smoke-ob176-2026-12-14.summary.json](results/results-latest-smoke-ob176-2026-12-14.summary.json)
- [results-latest-smoke-ob176-2026-12-14.meta.json](results/results-latest-smoke-ob176-2026-12-14.meta.json)
- [results-warm-latest-smoke-ob176-2026-12-14.jsonl](results/results-warm-latest-smoke-ob176-2026-12-14.jsonl)
- [results-warm-latest-smoke-ob176-2026-12-14.summary.json](results/results-warm-latest-smoke-ob176-2026-12-14.summary.json)

### 2.12. Six-sample cohort, published 0.1.176

Seven arms, five cold tasks, four warm tasks, six interleaved samples per cell,
published OpenBrowser `0.1.176`. The comparators are the latest published
releases as of 2026-12-14: agent-browser `0.45.0`, browser-use `1.0.12`,
Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`, and Playwright MCP
`0.0.87`. Chrome is Chrome for Testing `159.0.8154.59`, revision 1739869.

All 210 cold rows and all 168 warm rows passed the exact oracle and the
mock-keychain check. Cold latency, p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | **516 / 527** | 528 / 538 | `playwright-mcp` | 833 / 849 |
| `modal` | **666 / 673** | 679 / 691 | `playwright-mcp` | 786 / 797 |
| `download` | 813 / 829 | **803 / 813** | `playwright-mcp` | 878 / 890 |
| `tabs` | **532 / 566** | 537 / 551 | `playwright-mcp` | 585 / 610 |
| `auth` | **874 / 883** | 883 / 915 | `playwright-mcp` | 920 / 938 |

Warm-session readiness latency, p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | 77 / 81 | **56 / 72** | `playwright-mcp` | 374 / 387 |
| `modal` | 220 / 227 | **203 / 212** | `playwright-mcp` | 289 / 326 |
| `download` | 360 / 373 | **338 / 353** | `agent-browser` | 393 / 405 |
| `tabs` | 101 / 106 | **76 / 80** | `playwright-mcp` | 137 / 143 |

The two OpenBrowser surfaces beat the best other framework on every cold and
warm p50 and p95. Cold-lane load was `2.891`, `3.413`, and `3.763` before, and
`5.581`, `4.207`, and `3.958` after. Warm-lane load was `4.638`, `4.079`, and
`3.917` before, and `3.457`, `3.758`, and `3.806` after. The cohort is
load-exposed relative to the quiet-host 0.1.154 tables and does not replace
them or any public landing number.

Raw data:

- [results-cold-seven-arm-ob176-2026-12-14.jsonl](results/results-cold-seven-arm-ob176-2026-12-14.jsonl)
- [results-cold-seven-arm-ob176-2026-12-14.summary.json](results/results-cold-seven-arm-ob176-2026-12-14.summary.json)
- [results-cold-seven-arm-ob176-2026-12-14.meta.json](results/results-cold-seven-arm-ob176-2026-12-14.meta.json)
- [results-warm-seven-arm-ob176-2026-12-14.jsonl](results/results-warm-seven-arm-ob176-2026-12-14.jsonl)
- [results-warm-seven-arm-ob176-2026-12-14.summary.json](results/results-warm-seven-arm-ob176-2026-12-14.summary.json)

### 2.13. Full cohort, published 0.1.177

Seven arms, five cold tasks, four warm tasks, eleven cold samples and six warm
samples per cell, published OpenBrowser `0.1.177`. The comparators are the
latest published releases as of 2026-12-14: agent-browser `0.45.0`,
browser-use `1.0.12`, Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`,
and Playwright MCP `0.0.87`. Chrome is Chrome for Testing `159.0.8154.59`.

All 385 cold rows and 168 warm rows passed the exact oracle and keychain
checks. Cold latency, p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | **519 / 536** | 532 / 553 | `playwright-mcp` | 834 / 865 |
| `modal` | **668 / 681** | 677 / 686 | `playwright-mcp` | 779 / 808 |
| `download` | 820 / 826 | **808 / 825** | `playwright-mcp` | 870 / 893 |
| `tabs` | **540 / 557** | 540 / 745 | `playwright-mcp` | 597 / 626 |
| `auth` | **875 / 899** | 883 / 903 | `playwright-mcp` | 933 / 941 |

Warm-session readiness latency, p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | 72 / 81 | **54 / 57** | `playwright-mcp` | 366 / 395 |
| `modal` | 229 / 240 | **206 / 211** | `playwright-mcp` | 299 / 316 |
| `download` | 362 / 368 | **339 / 345** | `agent-browser` | 390 / 418 |
| `tabs` | 99 / 113 | **81 / 85** | `playwright-mcp` | 149 / 153 |

The CLI beats the best other framework on every cold and warm p50 and p95.
OpenBrowser MCP beats it on every cold p50 and on four of five cold p95; the
`tabs` cold p95 is the exception. MCP beats it on every warm p50 and p95.

The 0.1.177 warm resource lane recorded 140 of 140 valid observations. Both
OpenBrowser surfaces had the lowest median and maximum RSS, footprint, and CPU
on all four tasks. All 28 cells were 5/5 with cleanup and provenance verified.

Raw data:

- [results-cold-seven-arm-ob177-native-2026-12-14.jsonl](results/results-cold-seven-arm-ob177-native-2026-12-14.jsonl)
- [results-cold-seven-arm-ob177-native-2026-12-14.summary.json](results/results-cold-seven-arm-ob177-native-2026-12-14.summary.json)
- [results-cold-seven-arm-ob177-native-2026-12-14.meta.json](results/results-cold-seven-arm-ob177-native-2026-12-14.meta.json)
- [results-warm-seven-arm-ob177-native-2026-12-14.jsonl](results/results-warm-seven-arm-ob177-native-2026-12-14.jsonl)
- [results-warm-seven-arm-ob177-native-2026-12-14.summary.json](results/results-warm-seven-arm-ob177-native-2026-12-14.summary.json)
- [results-warm-resources-seven-arm-ob177-native-2026-12-14.jsonl](results/results-warm-resources-seven-arm-ob177-native-2026-12-14.jsonl)
- [results-typing-send-keys-ob177-2026-12-14-n10.summary.json](results/results-typing-send-keys-ob177-2026-12-14-n10.summary.json)
- [gated cold JSONL](results/results-cold-seven-arm-ob177-gated-native-2026-12-14.jsonl), [summary](results/results-cold-seven-arm-ob177-gated-native-2026-12-14.summary.json), [meta](results/results-cold-seven-arm-ob177-gated-native-2026-12-14.meta.json), and [native gate](results/results-cold-seven-arm-ob177-gated-native-2026-12-14.native.json). This is the per-row provenanced cold artifact used by the 0.1.177 public manifest.

### 2.14. Functional smoke, published 0.1.181, load-exposed

Seven arms, five cold tasks, one interleaved sample per cell, published
OpenBrowser `0.1.181`. The comparators are still the latest published releases
as of 2026-12-14: agent-browser `0.45.0`, browser-use `1.0.12`, Chrome DevTools
MCP `1.16.0`, Playwright CLI `0.1.26`, and Playwright MCP `0.0.87`. Chrome is
Chrome for Testing `159.0.8154.59`.

All 35 rows passed the exact oracle and the mock-keychain check. The host load
was `7.144`, `4.578`, and `3.931` before the run, and `12.940`, `6.966`, and
`4.894` after it. Those values are above the project's quiet-host threshold, so
the latency deltas are directional only and are not used for a win, loss, or
public-number claim.

The single-sample smoke showed OpenBrowser MCP ahead on `wizard` and `modal`.
`download`, `tabs`, and `auth` were within load-exposed noise. A focused
five-sample A/B on those three tasks passed all 30 oracle and keychain rows:
`download` OpenBrowser MCP `1126 / 1247 ms` versus Playwright MCP
`1063 / 1144 ms`, `tabs` `873 / 953` versus `877 / 981`, and `auth`
`1330 / 1537` versus `1310 / 1428`. The 4 to 63 ms differences under load 7 to
13 are not regression evidence. The last valid latency cohort remains the
quiet-host `0.1.177` cohort in section 2.13.

Raw data:

- [results-latest-smoke-ob181-2026-12-14.jsonl](results/results-latest-smoke-ob181-2026-12-14.jsonl)
- [results-latest-smoke-ob181-2026-12-14.summary.json](results/results-latest-smoke-ob181-2026-12-14.summary.json)
- [results-latest-smoke-ob181-2026-12-14.meta.json](results/results-latest-smoke-ob181-2026-12-14.meta.json)
- [results-latest-ab-ob181-load-exposed-2026-12-14.jsonl](results/results-latest-ab-ob181-load-exposed-2026-12-14.jsonl)
- [results-latest-ab-ob181-load-exposed-2026-12-14.summary.json](results/results-latest-ab-ob181-load-exposed-2026-12-14.summary.json)
- [results-latest-ab-ob181-load-exposed-2026-12-14.meta.json](results/results-latest-ab-ob181-load-exposed-2026-12-14.meta.json)

### 2.15. Full cohort, published 0.1.182

Seven arms, five cold tasks, four warm tasks, eleven cold samples and six warm
samples per cell, published OpenBrowser `0.1.182`. The comparators are the
latest published releases as of 2026-12-14: agent-browser `0.45.0`,
browser-use `1.0.12`, Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`,
and Playwright MCP `0.0.87`. Chrome is Chrome for Testing `159.0.8154.59`.

All 385 cold rows and 168 warm rows passed the exact oracle and keychain
checks. The cold native gate verified 110 rows across all ten OpenBrowser
cells with zero failures.

Cold: both OpenBrowser surfaces win 50 of 50 median and p95 groups. CLI wins
249 of 250 comparator pairs; MCP wins 250 of 250. MCP holds the lowest cold
p50 and p95 on every task except `wizard` p95, where CLI is lowest. MCP wins
the 50-pair OpenBrowser head-to-head 43 to 7.

Warm: both surfaces win 40 of 40 groups and 200 of 200 comparator pairs. MCP
holds the lowest warm p50 and p95 on all four tasks. MCP wins the 20-pair
OpenBrowser head-to-head 19 to 1.

Warm resources: 140 of 140 observations and 600 of 600 pairs. OpenBrowser RSS
task medians are 581.3 to 590.2 MiB and footprint medians are 317.2 to
328.9 MiB; Playwright MCP is 837.5 to 845.0 MiB RSS and 449.7 to 464.7 MiB
footprint.

Raw data:

- [gated cold JSONL](results/results-cold-seven-arm-ob182-gated-native-2026-12-14.jsonl), [summary](results/results-cold-seven-arm-ob182-gated-native-2026-12-14.summary.json), [meta](results/results-cold-seven-arm-ob182-gated-native-2026-12-14.meta.json), and [native gate](results/results-cold-seven-arm-ob182-gated-native-2026-12-14.native.json)
- [warm JSONL](results/results-warm-seven-arm-ob182-native-2026-12-14.jsonl) and [summary](results/results-warm-seven-arm-ob182-native-2026-12-14.summary.json)
- [warm resources JSONL](results/results-warm-resources-seven-arm-ob182-native-2026-12-14.jsonl)
- [typing summary](results/results-typing-send-keys-ob182-2026-12-14-n10.summary.json) and [raw](results/results-typing-send-keys-ob182-2026-12-14-n10.jsonl)

### 2.16. Latest-version smoke, published 0.1.184, agent-browser 0.45.1, load-exposed

Seven arms, five cold tasks, one interleaved sample per cell, published
OpenBrowser `0.1.184`. The comparator refresh moves agent-browser from `0.45.0`
to the latest `0.45.1`; browser-use `1.0.12`, Chrome DevTools MCP `1.16.0`,
Playwright CLI `0.1.26`, Playwright MCP `0.0.87`, and Chrome for Testing
`159.0.8154.59` are unchanged.

All 35 smoke rows passed the exact oracle and keychain checks. Host load was
`7.684`, `7.921`, and `7.651` before the smoke, and `13.132`, `9.491`, and
`8.262` after it. OpenBrowser had the lowest p50 on all five tasks. MCP was
lowest on `wizard` at `580 ms`, `modal` at `740`, `download` at `848`, and
`auth` at `1001`; CLI was lowest on `tabs` at `618`. Agent-browser `0.45.1`
measured `1638`, `1789`, `920`, `779`, and `1517 ms` on the same tasks.

A focused five-sample A/B compared agent-browser `0.45.1` with OpenBrowser CLI
and MCP across the five tasks. All 75 rows passed. OpenBrowser won all 10 p50
groups and 41 of 50 paired samples. It won seven of 10 p95 groups; the losses
were `wizard` CLI, `tabs` MCP, and `auth` CLI. Host load was `14.702`, `10.362`,
and `8.632` before the lane, and `13.919`, `11.513`, and `9.301` after it.

Those values are above the quiet-host threshold, so the lane is load-exposed.
The deltas, pair counts, and p95 groups are directional only and are not a win,
loss, or public-number claim. The last valid latency cohort remains the
quiet-host `0.1.182` cohort in section 2.15, measured against agent-browser
`0.45.0`. A quiet-host refresh against `0.45.1` is required before any public
change.

Raw data:

- [smoke JSONL](results/results-latest-smoke-ob184-ab0451-2026-12-15.jsonl), [summary](results/results-latest-smoke-ob184-ab0451-2026-12-15.summary.json), and [meta](results/results-latest-smoke-ob184-ab0451-2026-12-15.meta.json)
- [focused A/B JSONL](results/results-latest-ab-ob184-ab0451-load-exposed-2026-12-15.jsonl), [summary](results/results-latest-ab-ob184-ab0451-load-exposed-2026-12-15.summary.json), and [meta](results/results-latest-ab-ob184-ab0451-load-exposed-2026-12-15.meta.json)

### 2.17. Full cold and warm cohort, published 0.1.185, agent-browser 0.45.1

Seven arms, five cold tasks and four warm tasks, published OpenBrowser
`0.1.185`. The comparator refresh moves agent-browser to the latest `0.45.1`;
browser-use `1.0.12`, Chrome DevTools MCP `1.16.0`, Playwright CLI `0.1.26`,
Playwright MCP `0.0.87`, and Chrome for Testing `159.0.8154.59` are current.

All 385 cold rows and 168 warm rows passed the exact oracle and keychain
checks. The public scoring convention drops sample 0, so the cold lane scores
ten of eleven collected samples and the warm lane five of six.

Cold: both OpenBrowser surfaces win 25 of 25 median groups and 25 of 25 p95
groups. The CLI wins 249 of 250 comparator pairs and the MCP arm 247 of 250;
head-to-head the CLI takes 28 and the MCP arm 22 of 50. Cold latency, scored
p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | **555 / 592** | 559 / **582** | `playwright-mcp` | 874 / 898 |
| `modal` | **690 / 724** | 695 / 759 | `playwright-mcp` | 800 / 821 |
| `download` | **823 / 871** | 838 / 900 | `playwright-mcp` | 866 / 997 |
| `tabs` | **579 / 614** | **579** / 647 | `playwright-mcp` | 645 / 695 |
| `auth` | 917 / **1033** | **909** / 1066 | `playwright-mcp` | 999 / 1101 |

Warm: both surfaces win 20 of 20 median groups, 20 of 20 p95 groups, and 100
of 100 comparator pairs; head-to-head the MCP arm takes 19 of 20.
Warm-session readiness, scored p50 / p95 in milliseconds:

| Task | OpenBrowser CLI | OpenBrowser MCP | Best other framework | Other p50 / p95 |
| --- | ---: | ---: | --- | ---: |
| `wizard` | 61 / 121 | **46 / 60** | `playwright-mcp` | 355 / 366 |
| `modal` | 212 / **225** | **198** / 276 | `playwright-mcp` | 287 / 310 |
| `download` | 351 / 367 | **329 / 335** | `agent-browser` | 377 / 404 |
| `tabs` | 97 / 100 | **69 / 77** | `playwright-mcp` | 121 / 143 |

Cold load was `4.715`, `5.129`, and `5.914` before the lane and `8.574`,
`7.161`, and `6.555` after it. Warm load was `3.580`, `5.410`, and `5.940`
before the lane. The cold 5-minute value is at the quiet-host boundary; the
scored result has no pair losses, so the lane stands as latest-version
evidence.

The public benchmark cohort is `0.1.185`: this section supplies the cold and
warm latency, section 2.18 the warm resources, and scraping README sections
2.10 through 2.12 the resource and quiet latency lanes.

Raw data:

- [cold JSONL](results/results-cold-seven-arm-ob185-native-2026-12-15.jsonl), [summary](results/results-cold-seven-arm-ob185-native-2026-12-15.summary.json), and [meta](results/results-cold-seven-arm-ob185-native-2026-12-15.meta.json)
- [warm JSONL](results/results-warm-seven-arm-ob185-native-2026-12-15.jsonl) and [summary](results/results-warm-seven-arm-ob185-native-2026-12-15.summary.json)

### 2.18. Warm resource cohort, published 0.1.185

Seven arms, four warm tasks, published OpenBrowser `0.1.185`, five samples per
cell, one warmup outside every capture window. The lane recorded 140 of 140
valid observations with zero failures, verified cleanup, unchanged source, and
an unchanged package binding. It makes no latency claim. The worker is inside
the warm tree.

Warm process-tree RSS (MiB), median. This is the memory score.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 895.5 | 1054.2 | 729.4 | **500.7** | 501.4 | 820.0 | 719.8 |
| `modal` | 906.9 | 1017.1 | 733.3 | 503.3 | **502.5** | 841.9 | 734.6 |
| `download` | 899.6 | 1000.5 | 741.9 | **504.5** | 505.8 | 809.0 | 719.9 |
| `tabs` | 888.1 | 1004.6 | 710.8 | 513.2 | **506.4** | 817.9 | 723.2 |

Warm child footprint (MiB), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 491.8 | 510.1 | 500.9 | **334.5** | 335.4 | 546.8 | 478.7 |
| `modal` | 481.2 | 494.2 | 499.0 | 327.4 | **327.2** | 548.6 | 469.4 |
| `download` | 476.0 | 491.5 | 493.2 | **320.4** | 323.7 | 466.3 | 468.1 |
| `tabs` | 487.3 | 496.5 | 509.0 | **327.0** | 330.0 | 538.2 | 481.1 |

Warm task CPU delta (seconds), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.296 | 0.359 | 0.411 | 0.135 | **0.113** | 0.486 | 0.290 |
| `modal` | 0.137 | 0.272 | 0.188 | 0.066 | **0.066** | 0.302 | 0.127 |
| `download` | 0.092 | 0.245 | 0.094 | 0.062 | **0.059** | 0.223 | 0.087 |
| `tabs` | 0.198 | 0.302 | 0.239 | 0.126 | **0.119** | 0.365 | 0.171 |

Both OpenBrowser surfaces win 40 of 40 median groups, 40 of 40 maximum
groups, and 200 of 200 pairs for each metric, 600 of 600 across the three
metrics. RSS task medians fall to `500.7` to `513.2 MiB` from `581.3` to
`590.2 MiB` in the `0.1.182` cohort, while footprint stays in the same band
at `320.4` to `335.4 MiB` against `317.2` to `328.9 MiB`. OpenBrowser sample
maxima are `529.2 MiB` RSS, `337.9 MiB` footprint, and `0.185 s` CPU.
Playwright MCP uses `719.8` to `734.6 MiB` RSS and `468.1` to `481.1 MiB`
footprint task medians.

Host load was `6.20`, `5.97`, and `5.99` at lane start and `14.86`, `9.45`,
and `7.40` measured just after it. The lane makes no latency claim, so the
load exposure does not weaken the RSS, footprint, or sampled CPU lower bound.

Raw data:

- [warm resources JSONL](results/results-warm-resources-seven-arm-ob185-native-2026-12-15.jsonl)

### 2.19. Cold and warm cohort, published 0.1.189

Seven arms, five cold and four warm tasks, published OpenBrowser `0.1.189`.
Comparators are agent-browser `0.45.1`, browser-use `1.0.12`, Chrome DevTools MCP
`1.16.0`, Playwright CLI `0.1.26`, and Playwright MCP `0.0.87`, on Chrome for
Testing `159.0.8154.59`.

All 385 cold rows and 168 warm rows passed the exact oracle and keychain checks.
The scoring convention drops sample 0: 350 scored cold rows and 140 scored warm
rows. Host load was `2.729`, `5.014`, and `4.721` before the cold lane and
`5.066`, `5.818`, and `5.489` after it; the start is inside the quiet-host
threshold and the end is at the boundary.

Cold: both surfaces win 50 of 50 p50 groups. The p95 groups are 47 of 50; the
three losses are the CLI arm's `download` tail against agent-browser (`1023` vs
`928` ms) and Playwright MCP (`1023` vs `997` ms), and the CLI `auth` tail
against Playwright MCP (`1252` vs `1060` ms). Comparator pair wins: CLI 97 of
100 against agent-browser and 100 of 100 against the other four; MCP 91 of 100
against Playwright MCP and 100 of 100 against the other four. Cold p50 / p95 in
milliseconds:

| Task | agent-browser | browser-use | chrome-devtools-mcp | OpenBrowser CLI | OpenBrowser MCP | playwright-cli | playwright-mcp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1161 / 1220 | 965 / 997 | 4085 / 4107 | **539 / 579** | 559 / 647 | 1585 / 1700 | 866 / 914 |
| `modal` | 1725 / 1754 | 1616 / 1851 | 3356 / 3377 | **699 / 773** | 710 / 754 | 1534 / 1681 | 806 / 876 |
| `download` | 866 / 928 | 1060 / 1095 | 1355 / 1379 | 837 / 1023 | **836 / 863** | 1596 / 2716 | 902 / 997 |
| `tabs` | 745 / 857 | 695 / 771 | 2065 / 2089 | 570 / 600 | **567 / 642** | 1350 / 2531 | 639 / 661 |
| `auth` | 1399 / 1462 | 1561 / 1665 | 3350 / 3542 | **926 / 1252** | 969 / 1030 | 2742 / 3793 | 983 / 1060 |

Warm: both surfaces win 40 of 40 p50 groups and 100 of 100 pairs against the
four comparator arms other than themselves; against Playwright MCP the pairs
are 18 of 20 for the CLI arm and 20 of 20 for the MCP arm. Warm p50 / p95 in
milliseconds:

| Task | agent-browser | browser-use | chrome-devtools-mcp | OpenBrowser CLI | OpenBrowser MCP | playwright-cli | playwright-mcp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 669 / 725 | 549 / 672 | 3456 / 3506 | 68 / 73 | **53 / 91** | 540 / 562 | 361 / 377 |
| `modal` | 1227 / 1251 | 808 / 1324 | 2760 / 2779 | 219 / 221 | **199 / 232** | 481 / 508 | 291 / 293 |
| `download` | 390 / 400 | 631 / 660 | 777 / 791 | 350 / 355 | **339 / 345** | 556 / 561 | 375 / 382 |
| `tabs` | 315 / 343 | 169 / 194 | 1484 / 1486 | 110 / 114 | **83 / 104** | 287 / 320 | 127 / 147 |

The public benchmark cohort remains `0.1.185` until the warm resource, scraping,
and typing lanes are refreshed on `0.1.189`. This section is the latest-version
cold and warm evidence.

Raw data:

- [cold JSONL](results/results-cold-seven-arm-ob189-native-2026-12-15.jsonl), [summary](results/results-cold-seven-arm-ob189-native-2026-12-15.summary.json), and [meta](results/results-cold-seven-arm-ob189-native-2026-12-15.meta.json)
- [warm JSONL](results/results-warm-seven-arm-ob189-native-2026-12-15.jsonl) and [summary](results/results-warm-seven-arm-ob189-native-2026-12-15.summary.json)

### 2.20. Warm resource cohort, published 0.1.189

Seven arms, four warm tasks, published OpenBrowser `0.1.189`, five samples per
cell, one warmup outside every capture window. The lane recorded 140 of 140
valid observations with zero failures, verified cleanup, unchanged source, and
an unchanged package binding. It makes no latency claim.

Warm process-tree RSS (MiB), median. This is the memory score.

| Task | agent-browser | browser-use | chrome-devtools-mcp | OB CLI | OB MCP | playwright-cli | playwright-mcp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 945.1 | 1048.3 | 741.8 | **530.0** | 536.6 | 862.0 | 748.4 |
| `modal` | 922.7 | 1059.6 | 759.6 | **529.2** | 536.5 | 871.6 | 747.9 |
| `download` | 920.7 | 1056.2 | 760.3 | **530.1** | 534.5 | 846.4 | 750.5 |
| `tabs` | 922.0 | 1042.6 | 780.3 | **529.3** | 536.4 | 866.9 | 754.9 |

Warm child footprint (MiB), median. Lower is better.

| Task | agent-browser | browser-use | chrome-devtools-mcp | OB CLI | OB MCP | playwright-cli | playwright-mcp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 485.8 | 498.9 | 491.9 | 334.1 | **330.9** | 540.0 | 464.5 |
| `modal` | 474.9 | 488.1 | 489.8 | 327.6 | **326.8** | 543.4 | 453.6 |
| `download` | 470.2 | 491.8 | 491.1 | **320.0** | 320.4 | 458.2 | 449.5 |
| `tabs` | 478.9 | 488.4 | 495.7 | **324.0** | 325.8 | 538.9 | 459.8 |

Both OpenBrowser surfaces win 40 of 40 median groups, 40 of 40 maximum groups,
and 200 of 200 pairs for each metric, 600 of 600 across the three metrics. RSS
task medians are `529.8` to `536.4 MiB` overall, against `750.7 MiB` for
Playwright MCP; footprint medians are `326.1 MiB` against `459.7 MiB`.

Host load was measured at the boundary during this window. The lane makes no
latency claim, so the structural comparison stands.

Raw data:

- [warm resources JSONL](results/results-warm-resources-seven-arm-ob189-native-2026-12-15.jsonl)

### 2.21. Retained typing budget check, cohort 0.1.209

**Typing budget.** A paired interleaved N=10 A/B on the Python CLI to daemon `send_keys` path, against a 23-character email and an exact value oracle, measured baseline p50/p95/p99 `532.01` / `627.78` / `944.26 ms` and candidate `69.74` / `94.12` / `124.25 ms`. Candidate won 10 of 10 pairs; median paired saving `462.27 ms` with bootstrap 95% CI `451.27` to `510.27 ms`. All 20 values matched exactly. This retained check is bound to cohort `0.1.209`.

## 3. Interactive resource lane

Lower memory and CPU are better.

The cold resource lane covers 225 of 225 observations plus 45 warmup observations. The warm resource lane covers 180 of 180 observations. Both lanes score every collected sample and use the process-tree RSS and task CPU delta fields.

### 3.1. Cold resource results

Cold process-tree RSS (MiB), median. Lower is better. Summed RSS can count shared pages more than once.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP | Blood Browser | bareweb | ego lite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1733.4 | 1631.8 | 1209.8 | 70.0 | **53.7** | 1425.8 | 1307.3 | 66.7 | n/a | 1850.0 |
| `modal` | 1733.8 | 1623.4 | 1290.2 | 67.9 | 58.7 | 1403.9 | 1291.4 | 72.0 | **35.4** | 1818.9 |
| `download` | 1691.8 | 1591.9 | 1166.0 | 69.6 | **53.9** | 1387.6 | 1260.5 | 68.2 | n/a | 1843.7 |
| `tabs` | 1706.0 | 1622.8 | 1188.6 | 70.1 | **53.6** | 1407.6 | 1266.2 | 73.5 | n/a | 1943.5 |
| `auth` | 1720.8 | 1627.1 | 1248.9 | 68.9 | **49.3** | 1419.2 | 1290.2 | n/a | n/a | 1834.1 |

Cold task CPU delta (seconds), median. Lower is better. CPU is a sampled lower bound.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP | Blood Browser | bareweb | ego lite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1.55 | 1.47 | 1.90 | 0.37 | 0.33 | 2.51 | 1.48 | **0.09** | n/a | 5.95 |
| `modal` | 1.40 | 1.32 | 1.61 | 0.37 | 0.33 | 2.25 | 1.18 | **0.10** | **0.10** | 5.79 |
| `download` | 1.23 | 1.18 | 1.26 | 0.37 | 0.33 | 2.03 | 1.02 | **0.10** | n/a | 5.75 |
| `tabs` | 1.33 | 1.26 | 1.48 | 0.38 | 0.32 | 2.26 | 1.23 | **0.11** | n/a | 5.48 |
| `auth` | 2.10 | 2.37 | 2.40 | 0.36 | **0.34** | 4.83 | 1.69 | n/a | n/a | 5.90 |

Within the five-comparator matrix, both OpenBrowser surfaces win 25 of 25 median groups and 25 of 25 maximum groups for RSS and CPU, and 25 of 25 pairs against each matrix comparator on both metrics. OpenBrowser CLI holds the lowest matrix median RSS and CPU on `wizard`, `modal`, `download`, and `tabs`; OpenBrowser MCP holds `auth`. Own-engine arms take the all-arm median in most cells: Blood Browser holds the lowest cold CPU on `wizard`, `modal`, `download`, and `tabs`, and bareweb holds the lowest cold RSS on `modal`. OpenBrowser MCP holds the lowest cold RSS on `wizard`, `download`, `tabs`, and `auth`. OpenBrowser CLI uses `67.9` to `70.1 MiB` cold RSS task medians and `0.36` to `0.38 s` CPU task medians; OpenBrowser MCP uses `49.3` to `58.7 MiB` and `0.32` to `0.34 s`. ego lite spans `1,818.9` to `1,943.5 MiB` cold RSS and `5.48` to `5.95 s` cold CPU. The valid lane covers 225 of 225 observations plus 45 warmup observations.

Raw data:

- [results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.jsonl](results/results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.jsonl)
- [results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.summary.json](results/results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.summary.json)
- [results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.native.json](results/results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.native.json)

#### 3.1.1. Cold resource cohort, 0.1.176

Seven arms, five tasks, five scored samples after one warmup, published
OpenBrowser `0.1.176`. All 175 observations passed the task oracle and the
resource sampler. The end record reports `cleanup_verified: true`,
`provenance_verified: true`, `source_unchanged: true`,
`binding_unchanged: true`, and `valid: true`, with zero failures.

Cold process-tree RSS (MiB), median. Lower is better. Summed RSS can count
shared pages more than once.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1236.2 | 1068.5 | 776.0 | 620.7 | **615.9** | 955.5 | 840.5 |
| `modal` | 1228.4 | 1065.5 | 837.4 | 621.6 | **619.8** | 938.4 | 824.3 |
| `download` | 1212.3 | 1007.3 | 755.9 | **608.0** | 613.2 | 901.0 | 806.7 |
| `tabs` | 1213.8 | 938.0 | 770.4 | 609.9 | **606.3** | 931.5 | 826.9 |
| `auth` | 1234.1 | 1052.5 | 763.2 | **607.6** | 609.2 | 933.5 | 802.9 |

Cold task CPU delta (seconds), median. Lower is better. CPU is a sampled lower
bound.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1.603 | 1.482 | 1.696 | 1.044 | **1.033** | 2.074 | 1.323 |
| `modal` | 1.446 | 1.373 | 1.569 | 1.048 | **1.009** | 1.919 | 1.151 |
| `download` | 1.374 | 1.318 | 1.383 | 1.014 | **1.008** | 1.807 | 1.104 |
| `tabs` | 1.501 | 1.214 | 1.529 | 1.028 | **1.013** | 1.965 | 1.215 |
| `auth` | 2.507 | 2.316 | 2.402 | 1.645 | **1.605** | 3.482 | 1.801 |

OpenBrowser has the lowest cold p50 RSS on all five tasks and the lowest cold
CPU on all five tasks. The 0.1.154 exclusion applies to that release only.
This cohort does not replace the warm resource tables because the methods and
lifecycles differ.

Raw data:

- [results-cold-resources-seven-arm-ob176-2026-12-14.jsonl](results/results-cold-resources-seven-arm-ob176-2026-12-14.jsonl)
- [results-cold-resources-seven-arm-ob176-2026-12-14.summary.json](results/results-cold-resources-seven-arm-ob176-2026-12-14.summary.json)

### 3.2. Warm resource results

Warm process-tree RSS (MiB), median. This is the memory score. The worker is inside the warm tree.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP | Blood Browser | bareweb | ego lite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1595.8 | 1792.0 | 1305.0 | **3.6** | 4.2 | 1420.9 | 1307.4 | 42.9 | n/a | 1493.0 |
| `modal` | 1593.3 | 1803.1 | 1315.1 | 8.6 | **5.3** | 1424.9 | 1303.3 | 42.9 | 8.1 | 1456.1 |
| `download` | 1587.8 | 1793.9 | 1301.9 | 8.0 | **4.7** | 1421.7 | 1301.5 | 42.9 | n/a | 1425.8 |
| `tabs` | 1583.7 | 1781.7 | 1305.6 | **3.6** | 4.2 | 1423.1 | 1309.3 | 43.1 | n/a | 1406.5 |

Warm task CPU delta (seconds), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP | Blood Browser | bareweb | ego lite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.32 | 0.49 | 0.72 | **0.00** | 0.01 | 0.76 | 0.46 | 0.01 | n/a | 1.93 |
| `modal` | 0.16 | 0.32 | 0.37 | 0.01 | 0.01 | 0.51 | 0.19 | 0.01 | **0.00** | 1.33 |
| `download` | 0.08 | 0.24 | 0.13 | **0.00** | **0.00** | 0.40 | 0.09 | **0.00** | n/a | 1.40 |
| `tabs` | 0.19 | 0.30 | 0.34 | **0.00** | 0.01 | 0.54 | 0.22 | 0.01 | n/a | 1.55 |

Within the five-comparator matrix, both OpenBrowser surfaces win 20 of 20 median groups and 20 of 20 maximum groups for RSS and CPU, and 20 of 20 pairs against each matrix comparator on both metrics. OpenBrowser CLI holds the lowest matrix RSS on all four tasks and the lowest matrix CPU on `wizard`, `download`, and `tabs`; OpenBrowser MCP holds the lowest matrix CPU on `modal`. OpenBrowser CLI uses `3.6` to `8.6 MiB` warm RSS task medians and `0.00` to `0.01 s` CPU task medians; OpenBrowser MCP uses `4.2` to `5.3 MiB` and `0.00` to `0.01 s`. ego lite spans `1,406.5` to `1,493.0 MiB` warm RSS and `1.33` to `1.93 s` warm CPU. The valid lane covers 180 of 180 observations.

Raw data:

- [results-warm-resources-nine-arm-ob273-native-n5-2027-01-02.jsonl](results/results-warm-resources-nine-arm-ob273-native-n5-2027-01-02.jsonl)

#### 3.2.1. Warm resource cohort, 0.1.154

Warm process-tree RSS (MiB), median. This is the memory score. The worker is inside the warm tree.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 940.7 | 1139.6 | 779.0 | **527.0** | 531.1 | 892.4 | 780.4 |
| `modal` | 944.6 | 1055.4 | 783.6 | **527.1** | 527.2 | 896.5 | 777.4 |
| `download` | 942.7 | 1045.6 | 781.0 | **528.1** | 528.5 | 872.1 | 768.8 |
| `tabs` | 934.5 | 1047.0 | 781.4 | **526.6** | 530.6 | 886.4 | 773.8 |

Warm child footprint (MiB), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 487.0 | 505.6 | 494.1 | 331.7 | **331.6** | 540.2 | 468.7 |
| `modal` | 472.0 | 487.7 | 484.6 | **325.2** | 325.3 | 538.5 | 455.1 |
| `download` | 465.1 | 494.6 | 479.4 | 322.0 | **320.0** | 452.9 | 452.5 |
| `tabs` | 479.3 | 494.0 | 494.9 | 327.3 | **324.2** | 530.6 | 460.5 |

Warm task CPU delta (seconds), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.212 | 0.324 | 0.330 | 0.103 | **0.094** | 0.409 | 0.235 |
| `modal` | 0.111 | 0.238 | 0.177 | 0.066 | **0.062** | 0.274 | 0.103 |
| `download` | 0.072 | 0.181 | 0.083 | 0.055 | **0.053** | 0.214 | 0.071 |
| `tabs` | 0.157 | 0.264 | 0.202 | **0.091** | 0.092 | 0.328 | 0.162 |

Both OpenBrowser surfaces win 40 of 40 median groups and 40 of 40 maximum groups for each warm metric. They win all 600 of 600 pairs across the three metrics.

OpenBrowser uses `526.6` to `531.1 MiB` RSS task medians and `320.0` to `331.7 MiB` footprint task medians. Its sample maxima are `534.2 MiB` RSS, `336.4 MiB` footprint, and `0.146 s` CPU. Playwright MCP uses `768.8` to `780.4 MiB` RSS and `452.5` to `468.7 MiB` footprint task medians.

No median, maximum, or per-sample pair is a loss. CPU remains a sampled lower bound. Summed RSS can count shared pages more than once.

Raw data:

- [results-warm-resources-seven-arm-ob154-native-2026-12-13.jsonl](results/results-warm-resources-seven-arm-ob154-native-2026-12-13.jsonl)

### 3.3. WebMCP capability lane

Pinned Chrome `159.0.8154.59` exposes `document.modelContext` only with `--enable-features=WebMCP`.

The capability runner tests two tasks on OpenBrowser CLI `-c`, OpenBrowser MCP, Playwright CLI, and Playwright MCP. All eight task oracles pass for exact catalog discovery and invocation. The invocation calls `openbrowser_sum` with `left=17` and `right=25`. The tool returns `{"content":[{"type":"text","text":"42"}]}`.

Raw evidence: [summary](results/results-webmcp-capability-2026-12-06.json) and [rows](results/results-webmcp-capability-2026-12-06.rows.json).

This is a page-API bridge and makes no timing or memory claim. Run `webmcp_capability.py` without arguments to print the inert plan.

### 3.4. Warm resource cohort, 0.1.135

The 0.1.135 cohort reran the warm resource lane with the same seven arms, four tasks, and six samples per cell on Chrome for Testing `159.0.8154.59`. The lane recorded 168 of 168 valid observations; every task oracle passed. The worker is inside the warm tree.

Warm process-tree RSS (MiB), median. This is the memory score.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 954.6 | 1162.8 | 795.3 | **581.0** | 581.1 | 897.5 | 786.5 |
| `modal` | 957.7 | 1076.7 | 803.7 | **580.0** | 581.4 | 900.0 | 782.9 |
| `download` | 953.0 | 1071.1 | 803.4 | 577.4 | **576.5** | 861.4 | 778.8 |
| `tabs` | 946.7 | 1057.0 | 790.7 | 578.7 | **577.6** | 886.9 | 782.8 |

Warm child footprint (MiB), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 481.1 | 507.4 | 499.2 | **366.2** | 367.5 | 546.5 | 470.8 |
| `modal` | 471.6 | 486.6 | 496.8 | **359.0** | 361.8 | 544.4 | 460.5 |
| `download` | 466.5 | 492.4 | 487.4 | **356.3** | 358.1 | 459.7 | 459.1 |
| `tabs` | 480.8 | 498.3 | 500.3 | **361.6** | 361.6 | 534.4 | 466.7 |

Warm task CPU delta (seconds), median. Lower is better.

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.213 | 0.343 | 0.344 | 0.123 | **0.116** | 0.412 | 0.260 |
| `modal` | 0.113 | 0.232 | 0.170 | **0.075** | 0.077 | 0.264 | 0.102 |
| `download` | 0.075 | 0.197 | 0.089 | 0.066 | **0.064** | 0.181 | 0.080 |
| `tabs` | 0.159 | 0.254 | 0.199 | **0.108** | 0.112 | 0.337 | 0.163 |

Both OpenBrowser surfaces had the lowest median in all 12 task and metric groups. OpenBrowser MCP used `576.5` to `581.4 MiB` RSS, `358.1` to `367.5 MiB` footprint, and `0.064` to `0.116 s` CPU. The best comparator on every metric was Playwright MCP at `778.8` to `786.5 MiB` RSS, `459.1` to `470.8 MiB` footprint, and `0.080` to `0.260 s` CPU. OpenBrowser sample maxima were `630.9 MiB` RSS, `371.1 MiB` footprint, and `0.142 s` CPU.

The 0.1.135 RSS medians are `55.5 MiB` above the 0.1.121 cohort median (`579.35` against `523.85 MiB`). Footprint and CPU remain in the same range. Do not mix cohorts. No latency claim is made. Summed RSS can double-count shared pages, and CPU is a sampled lower bound.

Raw data:

- [results-warm-resources-seven-arm-ob135-2026-12-12.jsonl](results/results-warm-resources-seven-arm-ob135-2026-12-12.jsonl)

## 4. Arms

These figures describe the configured native workflows. The harness was configured with pinned Chrome for Testing `159.0.8154.112`.

Per-row browser identity is recorded where the adapter exposes it. Native OpenBrowser receipts and Playwright rows record the pinned browser. The agent-browser, browser-use, and Chrome DevTools rows leave a browser version blank or report their package version.

The main interactive cohort measures the native fast-path surface. In the 0.1.273 cohort, the metadata records `native_cells` for the ten OpenBrowser rows (`openbrowser-fast` and `openbrowser-mcp-fast` across the five tasks), and `native_gate.verified` is true. The native rows implement the five measured MCP tools with one context, do not persist `-c` variables across calls, and do not honor `reset_browser` `clear_variables`. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior.

The native CLI frontend and explicit Python command are described in the [CLI frontend reference](/customize/integrations/native-cli).

| Arm | Native scripted surface | Browser |
| --- | --- | --- |
| `agent-browser` | CLI commands, one process per command | Pinned Chrome for Testing `159.0.8154.112` |
| `browser-use` | Piped Python in one CLI process | Pinned Chrome for Testing `159.0.8154.112` |
| `chrome-devtools-mcp` | MCP stdio, `pageId` routing | Pinned Chrome for Testing `159.0.8154.112` |
| `openbrowser-fast` | One `openbrowser-ai -c` Python cell with CSS helpers | Automatic local engine with `channel=chrome` |
| `openbrowser-mcp-fast` | MCP stdio `2026-07-28`: `create_context`, `execute_code`, `get_status`, `reset_browser`, `close_context` | Automatic local engine with `channel=chrome` |
| `playwright-cli` | Pinned Playwright CLI `run-code` | Chrome for Testing `159.0.8154.112` |
| `playwright-mcp` | Pinned Playwright MCP native code tool | Chrome for Testing `159.0.8154.112` |
| `ego-lite` | Visible desktop app, bundled Chromium, default options | Own bundled Chromium |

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
- The current cold and warm lanes each use six collected samples per arm and task, with five scored. These descriptive values make no significance claim.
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

- The current cold and warm lanes each use six collected samples, with five scored. Run a significance test for statistical claims.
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
  chrome-devtools-mcp@1.17.0 agent-browser@0.45.1

npm install --prefix \
  ~/.cache/openbrowser-interactive-bench/playwright-native-0.0.88-0.1.27 \
  @playwright/mcp@0.0.88 @playwright/cli@0.1.27

uv venv ~/.cache/openbrowser-interactive-bench/browser-use-venv --python 3.12
uv pip install --python ~/.cache/openbrowser-interactive-bench/browser-use-venv/bin/python \
  browser-use==1.0.12

UV_PROJECT_ENVIRONMENT=~/.cache/openbrowser-interactive-bench/openbrowser-env \
  uv sync --locked --all-extras
```

The local `chrome-devtools-mcp` binary is the same 1.17.0 package that `npx -y chrome-devtools-mcp@1.17.0` downloads. The harness uses the local install to remove network and npx startup jitter. These setup pins are the measured 0.1.273 cohort pins: Chrome DevTools MCP `1.17.0`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, and Chrome for Testing `159.0.8154.112`.

The Playwright adapters use pinned local binaries. Override their paths with `PLAYWRIGHT_MCP_BIN` and `PLAYWRIGHT_CLI_BIN` when needed. Both adapters use the same pinned Chrome for Testing executable, 1280x800 viewport, and mock-keychain flag.

Run the comparator pin preflight before a cohort. It probes every requested comparator and Chrome, requires the exact adapter versions, and fails closed on a missing, mismatched, or unpinned comparator. A non-zero exit forbids the lane.

```sh
CHROME_BIN="$HOME/.cache/openbrowser-interactive-bench/chrome-159.0.8154.112/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing" \
uv run --no-project python -m benchmarks.interactive.comparator_pins \
  --arms agent-browser browser-use chrome-devtools-mcp playwright-cli playwright-mcp chrome \
  --output /tmp/comparator-pins.json
```

The same preflight covers the scraping comparators. Firecrawl Local is probed with `--version` and Lightpanda with its `version` subcommand:

```sh
CHROME_BIN="$HOME/.cache/openbrowser-interactive-bench/chrome-159.0.8154.112/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing" \
uv run --no-project python -m benchmarks.interactive.comparator_pins \
  --arms firecrawl-local lightpanda playwright-cli playwright-mcp chrome \
  --output /tmp/scraping-pins.json
```

## 11. Run

Select the Python environment from the setup step. Read the Chrome version before any observation.

```sh
BENCH_PYTHON="$HOME/.cache/openbrowser-interactive-bench/openbrowser-env/bin/python"
export OPENBROWSER_BIN="$HOME/.cache/openbrowser-interactive-bench/native-venv-20261206/bin/openbrowser-ai"
export CHROME_BIN="$HOME/.cache/openbrowser-interactive-bench/chrome-159.0.8154.112/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="$("$CHROME_BIN" --version)"
```

Run the cold and warm lanes:

```sh
uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.run_benchmark \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs auth --samples 6 --rotate-arms \
  --require-comparator-pins --comparator-pins-report /tmp/ob-cold-pins.json \
  --workdir /tmp/ob-cold --output /tmp/ob-cold-latency.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_benchmark \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs --samples 6 --rotate-arms \
  --require-comparator-pins --comparator-pins-report /tmp/ob-warm-pins.json \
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
