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

Last updated: December 1, 2026.

Versions compared: OpenBrowser `0.1.61`, agent-browser CLI `0.43.0`, browser-use CLI `1.0.8`, Chrome DevTools MCP `1.13.0`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, Firecrawl Local `0.1.1`, Lightpanda `1.0.5`, and Chrome for Testing `159.0.8154.6` (revision 1255).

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
- Cold-lane host load was 7.851, 6.456, 5.330 before and 4.738, 4.885, 5.206 after on 18 logical CPUs. Warm-lane host load was 6.215, 6.139, 5.759 before and 8.247, 7.238, 6.309 after.
- Cold latency is time to result. The timer measures task completion and any in-task restart. Final adapter cleanup runs once after the timed interval for every arm. The task timer excludes that cleanup.
- A paired win means one arm was faster on an individual sample matched against the same task and fixture. Treat it as a sample comparison; run a significance test for statistical claims.

## 2. Current results, rotated, five scored samples

Seven interfaces run in both lanes: agent-browser CLI, browser-use CLI, Chrome DevTools MCP, OpenBrowser CLI, OpenBrowser MCP, Playwright CLI, and Playwright MCP. Table columns are ordered by median result across tasks, and the best value in each task row is bold green. Every lane collects six samples per cell and scores five after discarding sample 0; the arm order rotates between samples. One machine and one pinned browser serve every arm: Chrome for Testing `159.0.8154.6`, revision 1255.

All four lanes were recorded sequentially in one frozen cohort on OpenBrowser `0.1.61`.

### 2.1. Cold interactive

Cold means a fresh process tree, daemon or server, and browser for every task. All 210 collected rows passed the exact oracle and the mock-keychain check; the table scores the 175 rows in samples 1 through 5. Transport was lean. The host Playwright cache was exposed to every arm.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95. N=5, so p95 equals the slowest observation.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | browser-use CLI | agent-browser CLI | Playwright CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">439.276 / 482.759</strong> | 461.963 / 476.475 | 921.227 / 939.570 | 1145.772 / 1198.810 | 1495.280 / 1535.425 | 1735.569 / 1764.328 | 4226.875 / 4433.813 |
| modal | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">595.613 / 680.585</strong> | 621.172 / 651.356 | 856.606 / 881.472 | 1471.825 / 1719.897 | 2092.845 / 2233.295 | 1733.238 / 2003.497 | 3490.874 / 3560.948 |
| download | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">731.270 / 746.666</strong> | 746.411 / 763.082 | 948.236 / 972.632 | 1151.141 / 1177.669 | 1464.773 / 1517.536 | 1796.297 / 1849.098 | 1482.750 / 1645.263 |
| tabs | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">465.194 / 480.092</strong> | 470.649 / 480.801 | 680.444 / 717.295 | 826.491 / 837.197 | 1389.007 / 1437.923 | 1525.242 / 1567.904 | 2289.491 / 2463.733 |
| auth | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">828.071 / 880.687</strong> | 835.972 / 859.337 | 1081.646 / 1148.792 | 2503.483 / 2578.157 | 2410.234 / 2518.528 | 2989.625 / 3244.951 | 3584.669 / 3768.579 |

Across all five other interfaces, both OpenBrowser surfaces win 50 of 50 cold median groups, 50 of 50 cold p95 groups, and 250 of 250 cold pairs (125 of 125 for each surface). OpenBrowser MCP holds the lowest cold p50 on all five tasks, and OpenBrowser CLI is second by p50. Both surfaces stay below every other interface on all cold p95 groups; the table shows the internal p95 split (CLI lower on wizard, modal, and auth; MCP lower on download and tabs). Full breakdown is in [the comparison page](https://docs.openbrowser.me/comparison) and [results-seven-arm-n5.scoreboard.md](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-seven-arm-n5.scoreboard.md).

Raw evidence:

- [results-cold-seven-arm-n5.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.jsonl)
- [results-cold-seven-arm-n5.meta.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.meta.json)
- [results-cold-seven-arm-n5.summary.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.summary.json)
- [results-cold-seven-arm-n5.provenance.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.provenance.json)

### 2.2. Warm interactive

Warm-session readiness uses the native session workflow with OpenBrowser `0.1.61`. Each arm starts once and every task gets a fresh fixture page. All 168 collected rows passed; the table scores the 140 rows in samples 1 through 5.

Latency (ms) ↓ **Lower is better**. Each cell is median / p95.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Playwright CLI | browser-use CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">57.726 / 72.305</strong> | 78.783 / 107.425 | 387.865 / 420.288 | 546.009 / 557.283 | 621.142 / 653.565 | 599.297 / 645.297 | 3507.105 / 3516.671 |
| modal | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">195.709 / 195.944</strong> | 219.650 / 230.390 | 318.381 / 340.876 | 1198.918 / 1225.681 | 564.663 / 583.007 | 764.426 / 1311.409 | 2753.674 / 2765.004 |
| download | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">327.400 / 332.928</strong> | 366.225 / 371.716 | 384.386 / 413.936 | 445.496 / 568.550 | 669.702 / 756.731 | 630.930 / 693.105 | 785.505 / 795.712 |
| tabs | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">75.821 / 103.978</strong> | 114.419 / 133.880 | 164.300 / 191.659 | 461.262 / 518.612 | 402.005 / 446.572 | 294.632 / 375.579 | 1501.151 / 1507.204 |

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

Cold native child footprint (MiB) ↓ **Lower is better**.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 129.7 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">128.0</strong> | 462.3 | 491.2 | 556.4 | 549.8 | 611.2 |
| modal | 128.1 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">126.6</strong> | 446.8 | 494.0 | 530.1 | 538.3 | 613.6 |
| download | 119.4 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">119.3</strong> | 436.5 | 480.4 | 515.0 | 533.2 | 487.7 |
| tabs | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">122.8</strong> | 122.9 | 452.9 | 499.2 | 539.8 | 543.8 | 507.0 |
| auth | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">117.7</strong> | 123.6 | 446.4 | 484.1 | 538.1 | 539.0 | 614.6 |

Cold native child-tree RSS (MiB) ↓ **Lower is better**. This is the memory score. The benchmark worker, controller, and fixture server are outside the score.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | browser-use CLI | agent-browser CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 513.0 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">512.2</strong> | 806.5 | 855.6 | 920.4 | 1270.2 | 1290.6 |
| modal | 513.2 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">512.1</strong> | 793.6 | 837.1 | 905.9 | 1277.9 | 1293.8 |
| download | 499.0 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">498.9</strong> | 771.5 | 823.2 | 878.0 | 1059.9 | 1272.9 |
| tabs | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">507.2</strong> | 509.9 | 785.6 | 855.9 | 897.0 | 1037.6 | 1288.8 |
| auth | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">484.3</strong> | 508.5 | 800.7 | 812.9 | 907.5 | 1270.8 | 1286.6 |

Cold sampled native child CPU time (seconds) ↓ **Lower is better**. This is a sampled lower bound. The benchmark worker, controller, and fixture server are outside the score.

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | browser-use CLI | agent-browser CLI | Chrome DevTools MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.674</strong> | 0.701 | 1.248 | 1.799 | 1.757 | 1.986 | 2.070 |
| modal | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.635</strong> | 0.664 | 1.132 | 1.697 | 1.755 | 1.908 | 2.008 |
| download | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.626</strong> | 0.692 | 1.093 | 1.421 | 1.633 | 1.602 | 1.824 |
| tabs | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.631</strong> | 0.664 | 1.185 | 1.397 | 1.758 | 1.723 | 2.030 |
| auth | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.172</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.172</strong> | 1.945 | 2.864 | 3.122 | 3.062 | 3.879 |

Warm native child footprint (MiB) ↓ **Lower is better**.

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | Playwright CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">133.2</strong> | 134.2 | 461.2 | 474.2 | 480.6 | 546.6 | 557.8 |
| modal | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">127.2</strong> | 128.0 | 446.0 | 461.9 | 482.2 | 536.1 | 547.8 |
| download | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">126.6</strong> | 128.5 | 447.0 | 454.0 | 471.5 | 525.6 | 523.7 |
| tabs | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">129.5</strong> | 129.9 | 462.8 | 474.8 | 488.8 | 531.5 | 555.4 |

Warm process-tree RSS (MiB) ↓ **Lower is better**. This is the memory score.

| Task | OpenBrowser CLI | OpenBrowser MCP | Chrome DevTools MCP | Playwright MCP | Playwright CLI | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">488.6</strong> | 489.7 | 681.3 | 710.3 | 826.5 | 861.1 | 1090.5 |
| modal | 488.2 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">486.5</strong> | 690.1 | 701.5 | 809.1 | 856.1 | 1016.6 |
| download | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">480.7</strong> | 482.7 | 663.8 | 696.2 | 792.1 | 851.7 | 962.7 |
| tabs | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">483.6</strong> | 485.7 | 663.9 | 692.3 | 807.5 | 848.2 | 1000.4 |

Warm observed task CPU delta (seconds) ↓ **Lower is better**. This is a sampled lower bound.

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | browser-use CLI | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wizard | 0.097 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.089</strong> | 0.272 | 0.249 | 0.435 | 0.381 | 0.482 |
| modal | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.052</strong> | 0.053 | 0.127 | 0.127 | 0.191 | 0.284 | 0.297 |
| download | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.047</strong> | 0.048 | 0.111 | 0.086 | 0.132 | 0.223 | 0.276 |
| tabs | 0.086 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.085</strong> | 0.182 | 0.186 | 0.230 | 0.346 | 0.362 |

Both OpenBrowser surfaces win every per-lane resource cell. Cold: 50 of 50 median and 50 of 50 maximum groups and 250 of 250 pairs for native child footprint, native child-tree RSS, and sampled child CPU. Warm: 40 of 40 median and 40 of 40 maximum groups and 200 of 200 pairs for native child footprint, warm process-tree RSS, and observed task CPU. Combined per metric: 90 of 90 medians, 90 of 90 maxima, and 450 of 450 pairs, 1,350 pairs across the three metrics. Cold RSS and CPU exclude the worker; warm RSS and CPU are full process-tree measurements. No row needed a lower-bound exception; CPU remains a sampled lower bound.

CPU charts: [cold](https://github.com/billy-enrizky/openbrowser-ai/blob/main/docs/images/native-interactive-cold-cpu.png) and [warm](https://github.com/billy-enrizky/openbrowser-ai/blob/main/docs/images/native-interactive-warm-cpu.png). Raw data: [cold resources JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.jsonl), [cold resource summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.summary.json), [warm resources JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.jsonl), [warm resource summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.summary.json).

### 3.1. WebMCP capability lane

Pinned Chrome `159.0.8154.6` exposes `document.modelContext` only with `--enable-features=WebMCP`. The capability runner tests two tasks on OpenBrowser CLI `-c`, OpenBrowser MCP, Playwright CLI, and Playwright MCP. All eight task oracles pass for exact catalog discovery and invocation with 17 and 25 returning `{"content":[{"type":"text","text":"42"}]}`. This is a page-API bridge and makes no timing or memory claim. Run [webmcp_capability.py](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/webmcp_capability.py) without arguments to print the inert plan.

## 4. Arms

These interactive figures describe the configured native workflows. The harness was configured with pinned Chrome for Testing `159.0.8154.6`, revision 1255. Per-row browser identity is recorded where the adapter exposes it: the native OpenBrowser receipts and Playwright rows record the pinned browser, while the agent-browser, browser-use, and Chrome DevTools adapter rows leave a browser version blank or report their package version.

Native fast-path surface: the measured OpenBrowser CLI and MCP rows use the native fast path enabled by the harness launch spec. It implements the four measured MCP tools (`create_context`, `execute_code`, `reset_browser`, `close_context`) with one context, does not persist `-c` variables across calls, and does not honor `reset_browser` `clear_variables`. The full Python server (seven tools, up to sixteen contexts, variable persistence) remains outside the measured fast path. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior. The native fast path serves as an opt-in benchmark surface; the default product surface uses the full Python path.

The harness registers seven interfaces. Native frontend selection and the explicit Python command are described in the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli). The frozen provenance sidecar records OpenBrowser `0.1.61`, entry hash, and app payload. Cold rows record `binary_version`; warm rows rely on the provenance sidecar and adapter receipts. Browser version is recorded where the adapter exposes it.

| Arm | Native scripted surface | Browser |
| --- | --- | --- |
| `agent-browser` | CLI commands, one process per command | System Chrome |
| `browser-use` | Piped Python in one CLI process | Dedicated system Chrome |
| `chrome-devtools-mcp` | MCP stdio, `pageId` routing | System Chrome |
| `openbrowser-fast` | One `openbrowser-ai -c` Python cell with CSS helpers for fixture ids | Automatic local engine with `channel=chrome` |
| `openbrowser-mcp-fast` | MCP stdio `2026-07-28`: `create_context`, `execute_code`, `close_context`, with CSS helpers for fixture ids | Automatic local engine with `channel=chrome` |
| `playwright-cli` | Pinned Playwright CLI `run-code` | System Chrome |
| `playwright-mcp` | Pinned Playwright MCP native code tool | System Chrome |

The version block at the top of this file lists the packages used. Each result artifact records the exact package and browser versions observed for that run. Cold runs use a fresh profile per run. Warm runs start each arm once and keep the browser open. All current lanes use a 1280x800 viewport and local fixtures only. Every Chrome launch includes `--use-mock-keychain`, and the harness checks the actual browser command line.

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

Run the four lanes in sequence across all seven interfaces. Cold lanes include all five tasks. Warm lanes include the four tasks that preserve the browser session.

```sh
uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.run_benchmark \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs auth --samples 5 --rotate-arms \
  --workdir /tmp/ob-cold --output /tmp/ob-cold-latency.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_benchmark \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs --samples 5 --rotate-arms \
  --workdir /tmp/ob-warm --output /tmp/ob-warm-latency.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.resource_compare \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs auth --samples 5 \
  --workdir /tmp/ob-resource --output /tmp/ob-cold-resource.jsonl

uv run --no-project --python "$BENCH_PYTHON" python -m benchmarks.interactive.warm_resource_compare \
  --arms agent-browser browser-use chrome-devtools-mcp openbrowser-fast \
    openbrowser-mcp-fast playwright-cli playwright-mcp \
  --tasks wizard modal download tabs --samples 5 \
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
