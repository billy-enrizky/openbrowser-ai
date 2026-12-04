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

Versions compared: OpenBrowser `0.1.62`, agent-browser CLI `0.45.0`, browser-use CLI `1.0.9`, Chrome DevTools MCP `1.15.0`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, Firecrawl Local `0.1.1`, Lightpanda `1.0.6`, and Chrome for Testing `159.0.8154.6` (revision 1255).

OpenBrowser release `0.1.63` ships the native scraping worker measured in the [scraping benchmark](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/README.md). These interactive rows remain measured on OpenBrowser `0.1.62` and were not rerun for that release.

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
- Cold-lane host load was 3.172, 2.995, 3.101 before and 6.670, 4.672, 3.881 after on 18 logical CPUs. Warm-lane host load was 3.932, 4.350, 4.137 before and 2.591, 3.555, 3.839 after.
- Cold latency is time to result. The timer measures task completion and any in-task restart. Final adapter cleanup runs once after the timed interval for every arm. The task timer excludes that cleanup.
- A paired win means one arm was faster on an individual sample matched against the same task and fixture. Treat it as a sample comparison; run a significance test for statistical claims.

## 2. Current results, rotated, five scored samples

Seven interfaces run in both lanes: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, and Playwright MCP. Table columns are ordered by median result across tasks, and the best value in each task row is bold green. Every lane collects six samples per cell and scores five after discarding sample 0; the arm order rotates between samples. One machine and one pinned browser serve every arm: Chrome for Testing `159.0.8154.6`, revision 1255.

All four lanes were recorded sequentially in one frozen cohort on OpenBrowser `0.1.62`.

### 2.1. Cold interactive

Cold means a fresh process tree, daemon or server, and browser for every task. All 210 collected rows passed the exact oracle and the mock-keychain check; the table scores the 175 rows in samples 1 through 5. Transport was lean. The host Playwright cache was exposed to every arm.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95. N=5, so p95 equals the slowest observation.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | browser-use CLI | agent-browser CLI | Playwright CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 470.221 / 481.341 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">430.933 / 471.262</strong> | 906.020 / 913.547 | 1070.037 / 1079.602 | 1492.485 / 1551.871 | 1631.969 / 1689.844 | 4196.024 / 4217.713 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">608.584 / 618.832</strong> | 610.620 / 631.154 | 849.592 / 872.881 | 1522.506 / 1665.103 | 2164.942 / 2287.374 | 1554.636 / 1592.004 | 3429.168 / 3451.009 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">723.681 / 759.413</strong> | 767.754 / 771.737 | 939.413 / 971.133 | 1123.127 / 1144.614 | 1368.528 / 1681.888 | 1628.137 / 1633.702 | 1424.057 / 1443.706 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">474.988 / 481.010</strong> | 479.386 / 491.082 | 665.436 / 686.255 | 745.973 / 759.570 | 1326.001 / 1451.626 | 1349.055 / 1444.088 | 2140.018 / 2148.233 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">823.918 / 836.386</strong> | 849.647 / 853.626 | 1009.648 / 1030.064 | 2418.271 / 2454.228 | 2307.186 / 2499.032 | 2811.297 / 2911.711 | 3475.894 / 3556.613 |

Across all five other interfaces, both OpenBrowser surfaces win 50 of 50 cold median groups, 50 of 50 cold p95 groups, and 250 of 250 cold pairs (125 of 125 for each surface). OpenBrowser MCP holds the lowest cold p50 and p95 on four of the five tasks. OpenBrowser CLI holds them on `wizard` at `430.933 / 471.262 ms` against MCP `470.221 / 481.341 ms`; the two surfaces are first and second on every task. The head-to-head pairs split 15 to 10 in favor of MCP. Full breakdown is in [the comparison page](https://docs.openbrowser.me/comparison) and [results-seven-arm-n5.scoreboard.md](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-seven-arm-n5.scoreboard.md).

Raw evidence:

- [results-cold-seven-arm-n5.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-seven-arm-n5.jsonl)
- [results-cold-seven-arm-n5.meta.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-seven-arm-n5.meta.json)
- [results-cold-seven-arm-n5.summary.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-seven-arm-n5.summary.json)
- [results-cold-seven-arm-n5.provenance.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-seven-arm-n5.provenance.json)

### 2.2. Warm interactive

Warm-session readiness uses the native session workflow with OpenBrowser `0.1.62`. Each arm starts once and every task gets a fresh fixture page. All 168 collected rows passed; the table scores the 140 rows in samples 1 through 5.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Playwright CLI | browser-use CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">60.356 / 64.742</strong> | 98.370 / 103.082 | 369.738 / 377.308 | 490.627 / 515.939 | 571.605 / 588.652 | 554.041 / 563.336 | 3522.062 / 3536.722 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">195.689 / 200.518</strong> | 238.221 / 245.275 | 312.544 / 323.380 | 1208.406 / 1229.963 | 519.051 / 523.551 | 840.395 / 1258.113 | 2807.536 / 2810.547 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">329.295 / 338.842</strong> | 361.397 / 375.815 | 393.899 / 402.658 | 438.666 / 448.147 | 618.208 / 627.110 | 675.341 / 688.213 | 792.112 / 808.083 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">55.590 / 71.063</strong> | 106.796 / 121.761 | 147.657 / 148.143 | 390.401 / 403.213 | 336.508 / 337.108 | 184.919 / 194.774 | 1505.757 / 1527.929 |

OpenBrowser MCP has the lowest warm p50 and p95 on all four tasks among all seven interfaces. OpenBrowser CLI is second by p50. Across all five other interfaces, both OpenBrowser surfaces win 40 of 40 median groups and 40 of 40 p95 groups, with each surface winning 100 of 100 pairs. The two OpenBrowser interfaces split their head-to-head pairs 20 to 0 in favor of MCP.

Raw data and method provenance:

- [results-warm-seven-arm-n5.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-warm-seven-arm-n5.jsonl)
- [results-warm-seven-arm-n5.summary.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-warm-seven-arm-n5.summary.json)
- [results-warm-seven-arm-n5.provenance.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-warm-seven-arm-n5.provenance.json)

### 2.3. Timer and cleanup boundary

The timer runs from the start of `arm.run` to its return. Cleanup runs once after that interval in `run_one` for every arm. An earlier harness version also ran cleanup inside `arm.run`, so every arm paid teardown twice and the timed interval included that teardown. The current lane removes the duplicate and runs cleanup once outside the timer for every arm; the resource lane terminals record the cleanup verification.

This is a harness change. The cold table above is the current measurement. An earlier harness version included teardown in the timed interval; the current lane excludes it.

## 3. Interactive resource lane

Memory and CPU: **Lower is better** ↓.

The cold lane collects 210 rows, five tasks by seven interfaces by six samples, and scores 175 after discarding sample 0. The warm lane collects 168 and scores 140. Every collected resource row passed the exact oracle, keychain check, resource gate, and cleanup. Latency rows passed the oracle and keychain checks. The launcher binding and application bytes were unchanged before and after each lane. No row needed a lower-bound exception; CPU remains a sampled lower bound.

Cold native child footprint (MiB) ↓ **Lower is better**.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">120.8</strong> | 126.9 | 466.6 | 487.6 | 556.8 | 555.0 | 617.2 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.5</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.5</strong> | 449.1 | 493.6 | 533.3 | 544.7 | 614.0 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">123.7</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">123.7</strong> | 439.3 | 469.2 | 512.5 | 533.5 | 489.5 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">123.9</strong> | 126.4 | 450.3 | 484.8 | 536.8 | 554.4 | 517.5 |
| `auth` | 124.6 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">120.9</strong> | 451.7 | 470.7 | 533.3 | 543.2 | 601.1 |

Cold native child-tree RSS (MiB) ↓ **Lower is better**. This is the memory score. The benchmark worker, controller, and fixture server are outside the score.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | browser-use CLI | agent-browser CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">483.7</strong> | 501.9 | 803.0 | 838.7 | 922.1 | 1280.0 | 1285.1 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">510.7</strong> | 511.9 | 789.7 | 901.8 | 902.6 | 1275.8 | 1295.1 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">497.2</strong> | 497.8 | 773.1 | 819.0 | 865.8 | 1058.8 | 1271.3 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">498.1</strong> | 508.0 | 779.5 | 834.5 | 897.4 | 1043.2 | 1284.5 |
| `auth` | 498.8 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">483.6</strong> | 793.6 | 824.1 | 908.3 | 1267.2 | 1283.8 |

Cold sampled native child CPU time (seconds) ↓ **Lower is better**. This is a sampled lower bound. The benchmark worker, controller, and fixture server are outside the score.

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | browser-use CLI | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.576</strong> | 0.585 | 1.143 | 1.541 | 1.665 | 1.625 | 1.870 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.565</strong> | 0.579 | 0.973 | 1.428 | 1.488 | 1.517 | 1.701 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.555</strong> | 0.576 | 0.980 | 1.353 | 1.349 | 1.256 | 1.652 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.570</strong> | 0.589 | 1.028 | 1.476 | 1.488 | 1.247 | 1.769 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.941</strong> | 0.960 | 1.617 | 2.579 | 2.462 | 2.536 | 3.447 |

Warm native child footprint (MiB) ↓ **Lower is better**.

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | Playwright CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">137.3</strong> | 137.5 | 475.6 | 505.1 | 509.9 | 546.3 | 582.4 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.4</strong> | 131.9 | 457.3 | 498.1 | 503.4 | 539.2 | 563.1 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">130.0</strong> | 131.1 | 454.7 | 493.6 | 499.9 | 452.2 | 564.0 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.9</strong> | 132.6 | 468.5 | 518.0 | 509.4 | 534.6 | 577.3 |

Warm process-tree RSS (MiB) ↓ **Lower is better**. This is the memory score.

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | Playwright CLI | Chrome DevTools MCP | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">559.5</strong> | 560.8 | 860.1 | 963.0 | 982.2 | 1256.0 | 1508.3 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">554.7</strong> | 555.1 | 850.8 | 968.3 | 983.3 | 1257.4 | 1419.7 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">554.4</strong> | 554.6 | 851.2 | 924.8 | 984.3 | 1255.5 | 1408.8 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">556.0</strong> | 556.4 | 856.6 | 960.8 | 984.7 | 1255.2 | 1405.3 |

Warm observed task CPU delta (seconds) ↓ **Lower is better**. This is a sampled lower bound.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | browser-use CLI | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.079</strong> | 0.088 | 0.239 | 0.217 | 0.344 | 0.320 | 0.416 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.045</strong> | 0.047 | 0.106 | 0.105 | 0.157 | 0.234 | 0.269 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.040</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.040</strong> | 0.073 | 0.064 | 0.081 | 0.191 | 0.161 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.073</strong> | 0.078 | 0.165 | 0.169 | 0.195 | 0.281 | 0.312 |

Both OpenBrowser surfaces win every interactive cold and warm resource cell. Cold: 50 of 50 median and 50 of 50 maximum groups and 250 of 250 pairs for native child footprint, native child-tree RSS, and sampled child CPU. Warm: 40 of 40 median and 40 of 40 maximum groups and 200 of 200 pairs for native child footprint, warm process-tree RSS, and observed task CPU. Combined per metric: 90 of 90 medians, 90 of 90 maxima, and 450 of 450 pairs, 1,350 pairs across the three metrics. Cold RSS and CPU exclude the worker; warm RSS and CPU are full process-tree measurements. No row needed a lower-bound exception; CPU remains a sampled lower bound.

CPU charts: [cold](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/docs/images/native-interactive-cold-cpu.png) and [warm](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/docs/images/native-interactive-warm-cpu.png). Raw data: [cold resources JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.jsonl), [cold resource summary](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.summary.json), [warm resources JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.jsonl), [warm resource summary](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.summary.json).

### 3.1. WebMCP capability lane

Pinned Chrome `159.0.8154.6` exposes `document.modelContext` only with `--enable-features=WebMCP`. The capability runner tests two tasks on OpenBrowser CLI `-c`, OpenBrowser MCP, Playwright CLI, and Playwright MCP. All eight task oracles pass for exact catalog discovery and invocation with 17 and 25 returning `{"content":[{"type":"text","text":"42"}]}`. This is a page-API bridge and makes no timing or memory claim. Run [webmcp_capability.py](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/webmcp_capability.py) without arguments to print the inert plan.

## 4. Arms

These interactive figures describe the configured native workflows. The harness was configured with pinned Chrome for Testing `159.0.8154.6`, revision 1255. Per-row browser identity is recorded where the adapter exposes it: the native OpenBrowser receipts and Playwright rows record the pinned browser, while the agent-browser, browser-use, and Chrome DevTools adapter rows leave a browser version blank or report their package version.

Native fast-path surface: the measured interactive OpenBrowser CLI and MCP rows use the native fast path enabled by the harness launch spec. The scraping OpenBrowser rows use the `scrape_page` paths described in the scraping benchmark README. It implements the four measured MCP tools (`create_context`, `execute_code`, `reset_browser`, `close_context`) with one context, does not persist `-c` variables across calls, and does not honor `reset_browser` `clear_variables`. The full Python server (seven tools, up to sixteen contexts, variable persistence) remains outside the measured fast path. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior. The native fast path serves as an opt-in benchmark surface; the default product surface uses the full Python path.

The harness registers seven interfaces. Native frontend selection and the explicit Python command are described in the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli). The frozen provenance sidecar records OpenBrowser `0.1.62`, entry hash, and app payload. Cold rows record `binary_version`; warm rows rely on the provenance sidecar and adapter receipts. Browser version is recorded where the adapter exposes it.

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
