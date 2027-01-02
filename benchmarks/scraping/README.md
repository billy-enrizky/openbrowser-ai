# Local scraping benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results](#2-current-results)
  - [2.1. Scraping latency](#21-scraping-latency)
  - [2.2. Scraping resource lane](#22-scraping-resource-lane)
  - [2.3. Latest-version resource sweep, 2026-12-10](#23-latest-version-resource-sweep-2026-12-10)
  - [2.4. Latest-version latency sweep, 0.1.106](#24-latest-version-latency-sweep-01106)
  - [2.5. Latest comparator smoke, 2026-12-11](#25-latest-comparator-smoke-2026-12-11)
  - [2.6. Latest comparator refresh, 2026-12-14: Lightpanda 1.0.9](#26-latest-comparator-refresh-2026-12-14-lightpanda-109)
  - [2.7. Seven-arm cohorts at 0.1.176](#27-seven-arm-cohorts-at-01176)
  - [2.8. Published 0.1.177 size-profile cohorts](#28-published-01177-size-profile-cohorts)
  - [2.9. Published 0.1.182 cohorts](#29-published-01182-cohorts)
  - [2.10. Published 0.1.185 resource lane](#210-published-01185-resource-lane)
  - [2.11. Published 0.1.185 latency lane, load-exposed](#211-published-01185-latency-lane-load-exposed)
  - [2.12. Published 0.1.185 quiet latency lane](#212-published-01185-quiet-latency-lane)
  - [2.13. Published 0.1.189 resource lane](#213-published-01189-resource-lane)
  - [2.14. Published 0.1.189 quiet latency lane](#214-published-01189-quiet-latency-lane)
- [3. Arms](#3-arms)
- [4. Tasks](#4-tasks)
- [5. Run](#5-run)
- [6. Batch harness](#6-batch-harness)
  - [6.1. 100-page batch proof](#61-100-page-batch-proof)
- [7. Firecrawl lane reference procedure](#7-firecrawl-lane-reference-procedure)
  - [7.1. Install and run](#71-install-and-run)
  - [7.2. Fairness rules](#72-fairness-rules)
  - [7.3. Correctness oracles](#73-correctness-oracles)
  - [7.4. Limits for this lane](#74-limits-for-this-lane)
- [8. Limits](#8-limits)

<!-- toc:end -->

The benchmark measures OpenBrowser render modes on deterministic local pages. The harness uses no external network, cloud browser, or LLM.

Cohort last updated: January 2, 2027.

The current cohort is OpenBrowser `0.1.273`. Sections 2.1 and 2.2 carry the current 0.1.273 ten-arm latency and resource results. Sections 2.3 through 2.14 are retained historical sweeps on older builds, including the 0.1.185 and 0.1.189 cohorts. The latency lane runs the Python `scrape_page` source path at measured source commit `5b605746`; the latency artifact records the source manifest string `0.1.272` from that commit. The resource lane runs the native candidate binary (SHA-256 `6c9aaf1b`). Scraping comparators are Firecrawl Local `0.1.1`, Lightpanda `1.0.11`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, and ego lite `0.6.5.36`. Blood Browser `0.1.12` and bareweb `0.1.0` are own-engine reference bars. The render path uses QuickJS `0.15.0`.

Every Chromium-based latency arm in the measured 0.1.273 cohort uses Chrome for Testing `159.0.8154.112`. The OpenBrowser resource fallback uses the Playwright headless shell at the same version. Firecrawl Local and both Playwright resource arms use Chrome for Testing.

The cohort has no published wheel hash: it measured the source candidate and its native benchmark binary. Raw artifacts preserve the measured version strings, measured source commit `5b605746`, and release source commit `5b605746`. Lane load peaks were `2.054` for the latency lane and `1.970` for the resource lane against the `4.0` threshold. Both lanes ran on `x86_64`, `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`, Python `3.12.3`.

The OpenBrowser resource rows use native HTTP for the three static tasks. The two JavaScript tasks use the embedded QuickJS DOM. Unsupported pages use the pinned Playwright headless shell `159.0.8154.112` as the fallback.

## 1. How to read these numbers

- Lower latency and lower memory are better.
- Latency is in milliseconds. Memory is service-tree RSS in MiB for arms that declare a service root.
- The harness samples the tree of each service root it declares. When an arm declares none, published RSS uses the cumulative child maximum and published CPU uses the live-tree fallback. The strict child audit is in section 2.2.
- A service root is the process whose tree the sampler records.
- Service-tree RSS sums the RSS of the service root and its descendants.
- The controller owns the sampler, fixture server, and oracle. It stays outside every service tree.
- The live-tree fallback measures the sampled process tree and includes controller work.
- A child maximum is the peak RSS of short-lived child processes.
- The scraping latency lane uses N=5 per arm and task after one warmup.
- The scraping resource lane uses N=5 after one warmup.
- The latency and resource lanes are separate runs from the 2026-12-26 scraping cohort.
- The harness uses no AWS or cloud browser.

## 2. Current results

The latency table lists the interfaces measured in the cohort. Bold marks the lowest p50 in a row. Each cell also lists p95.

The [comparison page](https://docs.openbrowser.me/comparison) shows all ten arms and uses a green background for the lower p50 or resource median. Its latency and resource tabs use interleaved arm order.

### 2.1. Scraping latency

Each cell is p50 / p95 task time in milliseconds. Ten arms, five tasks, five scored samples after one warmup run, interleaved.

All 225 measured samples passed the complete ordered oracles. The lane ran on OpenBrowser `0.1.273`.

| Task | OpenBrowser full | OpenBrowser lightweight | OpenBrowser no-render | Firecrawl Local | Lightpanda | Playwright CLI | Playwright MCP | ego lite | Blood Browser | bareweb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | **1.72 / 2.07** | 1.75 / 1.99 | 1.87 / 1.95 | 2.44 / 2.82 | 128.06 / 133.30 | 394.77 / 399.36 | 40.51 / 45.37 | 583.77 / 721.66 | 8.26 / 9.47 | 5.97 / 9.61 |
| `pagination` | **6.54 / 7.56** | 6.60 / 6.72 | 6.75 / 7.09 | 8.47 / 8.99 | 615.61 / 671.33 | 730.82 / 764.52 | 322.18 / 387.83 | 1010.90 / 1310.54 | 19.19 / 19.83 | 11.83 / 12.53 |
| `table` | 2.67 / 2.98 | **2.63 / 3.09** | 2.69 / 3.10 | 6.66 / 8.92 | 132.12 / 137.42 | 426.98 / 437.95 | 66.57 / 68.93 | 607.90 / 706.87 | 5.71 / 6.04 | 3.84 / 4.24 |
| `js_list` | 5.46 / 6.39 | **5.20 / 6.99** | 5.50 / 8.97 | 584.87 / 592.12 | 128.60 / 141.07 | 441.92 / 466.72 | 78.87 / 81.26 | 582.13 / 653.75 | 7.46 / 7.75 | 6.06 / 6.33 |
| `asset_heavy` | 4.11 / 4.74 | 3.71 / 5.37 | **3.17 / 4.85** | 622.67 / 632.62 | 139.84 / 200.11 | 478.63 / 492.03 | 89.47 / 117.40 | 695.31 / 767.22 | 7.58 / 7.85 | 6.28 / 6.43 |

OpenBrowser uses the namespace `scrape_page` helper with automatic HTTP or browser selection. Playwright uses its scripted MCP and CLI interfaces. Firecrawl Local uses its local service. Lightpanda uses its own engine.

All Chromium-based latency paths in the 0.1.273 cohort use Chrome for Testing `159.0.8154.112`. Lightpanda uses its own engine. Persistent-session arms start before timing. Lightpanda starts a fresh process per fetch inside the timed interval, so pagination includes five process startups.

HTTP handles the static article, pagination, and table tasks. The browser handles the JavaScript list and asset-heavy tasks. Playwright uses Chrome for every task.

Each OpenBrowser mode wins 20 of 20 p50 groups and 20 of 20 p95 groups over the four paired scraping comparators, and 25 of 25 pairs against each of those four comparators. Against the own-engine reference bars, OpenBrowser full wins 25 of 25 pairs against Blood Browser and 24 of 25 against bareweb; OpenBrowser lightweight wins 25 of 25 against Blood Browser and 23 of 25 against bareweb; OpenBrowser no-render wins 23 of 25 against Blood Browser and 23 of 25 against bareweb. The all-arm count is 35 of 35 p50 groups for each OpenBrowser mode; p95 is 34 of 35 for OpenBrowser full and lightweight and 33 of 35 for OpenBrowser no-render, because bareweb holds the lowest `js_list` p95 and Blood Browser is also faster than OpenBrowser no-render there.

The raw run record pins host load at lane start and end. Interleaving rotates arm order so slow host-load changes affect all arms. The raw run record pins the browser, comparator binaries, cleanup proof, and source commit. Host load was `1.35`, `1.752`, and `1.096` at lane start and `1.97`, `1.89`, and `1.174` at the end.

`asset_heavy` contains 20 images, 2 stylesheets, a web font, and 20 JavaScript-rendered headlines. Its oracle checks only the 20 headlines. The table measures task completion under each configured render policy. It makes no claim of equal subresource loading.

Raw observations:

- [results-scraping-latency-nine-arm-ob273-2027-01-02.json](results/results-scraping-latency-nine-arm-ob273-2027-01-02.json)
- [results-scraping-latency-nine-arm-ob273-2027-01-02.jsonl](results/results-scraping-latency-nine-arm-ob273-2027-01-02.jsonl)

### 2.2. Scraping resource lane

This lane measures each interface's service process tree where declared on OpenBrowser `0.1.273`. Lightpanda uses its child maximum.

The OpenBrowser render modes run in the native scrape worker. Static HTTP work stays in that process. Supported JavaScript pages run in the embedded QuickJS DOM.

Unsupported pages use the browser fallback to the pinned Playwright headless shell `159.0.8154.112`. The QuickJS lane caps memory at 64 MiB and the script deadline at 5 seconds. It also caps the script count at 256, the timer count at 1,024, and an inner-HTML fragment at 4 MiB.

Any limit failure, script error, or unsatisfied readiness selector uses the browser fallback. The browser fallback command arguments are `--use-mock-keychain --single-process --no-zygote --disable-dev-shm-usage --disable-gpu --js-flags=--jitless --max-connections-per-host=1`.

Playwright keeps its session process. The benchmark controller keeps the sampler, fixture server, and oracle. Service-tree cells exclude the controller.

The OpenBrowser resource fallback uses the Playwright headless shell with `--single-process`. Single-process Chromium removes site isolation. The benchmark uses this configuration only for guarded, scripted work. Firecrawl Local and both Playwright resource arms use Chrome for Testing `159.0.8154.112`.

Lightpanda declares no service root. Its published CPU cell is the live-tree fallback, which includes controller work.

The published scoreboard uses the declared method fields. OpenBrowser, Firecrawl Local, and Playwright use service-tree RSS and CPU. Lightpanda uses cumulative child maximum RSS and live-tree CPU fallback.

Under those fields the all-arm scoreboard has 420 cells: 413 OpenBrowser wins, 7 losses, 0 ties, 0 unknowns, and 0 validation errors. The paired scoreboard has 240 cells: 240 wins, 0 losses, 0 ties, 0 unknowns, and 0 validation errors. Against each paired comparator the scoreboard contains 60 comparisons: 60 wins against Firecrawl Local, 60 wins against Lightpanda, 60 wins against Playwright CLI, and 60 wins against Playwright MCP. Against Playwright combined, all 120 comparisons win.

Every one of the 225 resource rows passed its exact oracle. Every group is 5/5, and cleanup completed.

A resource comparison is one OpenBrowser mode, one task, one comparator arm, and one metric. The 240 paired comparisons are 3 modes, 5 tasks, 4 paired comparator arms, and 4 metrics: p50 latency, p95 latency, median RSS, and median CPU. The all-arm scoreboard covers all seven scraping comparators and has 420 cells.

The 240 comparisons span two engine classes. The native HTTP path covers the three static tasks. The QuickJS DOM covers `js_list` and `asset_heavy` for all three OpenBrowser modes.

The three OpenBrowser resource columns execute the same HTTP/QuickJS path on these five fixtures. Collapsing those labels gives 80 of 80 unique-path comparisons over the paired comparators.

OpenBrowser service-tree RSS has a `3.551 MiB` lowest task median and a `3.836 MiB` sample maximum. OpenBrowser service-tree CPU is `0.821` to `5.466 ms` median and `7.035 ms` sample maximum. Firecrawl Local service-tree RSS spans a `27.102 MiB` task median to a `3,020.602 MiB` task median. Playwright MCP service-tree RSS spans `1,238.121` to `1,331.973 MiB`; Playwright CLI spans `1,234.988` to `1,327.711 MiB`. Lightpanda publishes `122.379 MiB` RSS across tasks. ego lite spans `1,673.234` to `1,942.109 MiB` RSS and `562.673` to `1,114.961 ms` CPU.

This Linux cohort reads service CPU from schedstat in nanoseconds, so sub-millisecond OpenBrowser values are not rounded to `0.00 ms`. CPU is a sampled lower bound. The 50 ms sampler adds overhead. Use the scraping latency lane for clean task time.

Raw data:

- [results-scraping-resources-nine-arm-ob273-2027-01-02.json](results/results-scraping-resources-nine-arm-ob273-2027-01-02.json)
- [results-scraping-resources-nine-arm-ob273-2027-01-02.jsonl](results/results-scraping-resources-nine-arm-ob273-2027-01-02.jsonl)

### 2.3. Latest-version resource sweep, 2026-12-10

This sweep reruns the five scraping tasks with OpenBrowser 0.1.103 native,
Firecrawl Local 0.1.1, Lightpanda 1.0.7, Playwright CLI 0.1.26, and Playwright
MCP 0.0.87 on Chrome for Testing 159.0.8154.59. The section 2.1 and 2.2 tables
are the 0.1.154 cohort.

Five tasks, seven arms, five scored samples after one warmup. All ordered
oracles passed. The scoreboard reports 180 of 180 resource comparisons won,
with 0 losses and 0 unknowns. The strict Lightpanda child audit also reports
180 of 180 wins.

Per-sample fetch latency, best OpenBrowser mode against the best other
framework for that task:

| Task | OpenBrowser | Other framework | OpenBrowser p50 / p95 | Other p50 / p95 |
| --- | --- | --- | ---: | ---: |
| `static_article` | no-render | Firecrawl Local | 9.6 / 10.3 ms | 11.2 / 11.3 ms |
| `pagination` | lightweight | Firecrawl Local | 13.2 / 13.3 ms | 16.9 / 17.1 ms |
| `table` | full | Firecrawl Local | 10.4 / 10.7 ms | 13.6 / 13.6 ms |
| `js_list` | full | Playwright MCP | 12.9 / 13.1 ms | 41.0 / 41.7 ms |
| `asset_heavy` | full | Playwright MCP | 11.5 / 11.6 ms | 49.5 / 50.7 ms |

Resources on `asset_heavy`: OpenBrowser service-tree RSS is 6.1 MiB and CPU
2.1 s. Firecrawl Local is 2087.8 MiB and 218.6 s; Playwright MCP is 992.2 MiB
and 111.3 s. OpenBrowser wins every task on latency, RSS, and CPU.

Raw files:
`results-scraping-resources-seven-arm-latest-2026-12-10.json`,
`results-scraping-resources-lightpanda-strict-ob154-2026-12-13-n5.json`, and the
two `results-scraping-resources-all-arms-*-scoreboard-2026-12-10.json`
scoreboards.

**0.1.105 repeat.** The five tasks and seven arms were rerun with the published
0.1.105 wheel. Both scoreboards again report 180 of 180 wins, with 0 losses and
0 unknowns. Per-sample medians: static_article 7.6 ms against Firecrawl 9.1,
pagination 10.0 against 13.0, table 8.2 against 10.3, js_list 9.9 against
Playwright MCP 33.0, and asset_heavy 8.5 against Playwright MCP 38.0.


### 2.4. Latest-version latency sweep, 0.1.106

This sweep runs the five scraping tasks with the 0.1.106 release candidate
native wheel (`0.1.106.dev4+g3571780a8`) and the latest comparator releases:
Firecrawl Local `0.1.1`, Lightpanda `1.0.8`, Playwright CLI `0.1.26`, and
Playwright MCP `0.0.87`. Chrome remains Chrome for Testing `159.0.8154.59`,
revision 1739869. The lane uses three scored samples after one warmup and
interleaves arm order.

| Task | Best OpenBrowser arm p50 / p95 | Best other arm | Other p50 / p95 | p50 winner | p95 winner |
| --- | --- | --- | --- | --- | --- |
| `asset_heavy` | `openbrowser-no-render` 15.6 / 18.7 ms | `playwright-mcp` | 30.1 / 30.5 ms | OpenBrowser | OpenBrowser |
| `js_list` | `openbrowser-full` 13.4 / 13.5 ms | `playwright-mcp` | 23.5 / 25.6 ms | OpenBrowser | OpenBrowser |
| `pagination` | `openbrowser-no-render` 3.3 / 4.6 ms | `firecrawl-local` | 5.2 / 6.8 ms | OpenBrowser | OpenBrowser |
| `static_article` | `openbrowser-full` 1.0 / 1.9 ms | `firecrawl-local` | 1.9 / 2.4 ms | OpenBrowser | OpenBrowser |
| `table` | `openbrowser-no-render` 1.4 / 1.7 ms | `firecrawl-local` | 3.3 / 4.0 ms | OpenBrowser | OpenBrowser |

OpenBrowser wins all five tasks on p50 and p95. Raw data:

- [results-scraping-latency-seven-arm-ob106-2026-12-10.json](results/results-scraping-latency-seven-arm-ob106-2026-12-10.json)
- [results-scraping-latency-seven-arm-ob106-2026-12-10.jsonl](results/results-scraping-latency-seven-arm-ob106-2026-12-10.jsonl)

### 2.5. Latest comparator smoke, 2026-12-11

Lightpanda 1.0.8 was the latest release when this smoke ran on 2026-12-11. A two-arm smoke reran the five scraping
tasks on OpenBrowser 0.1.125 source commit `313dab81` with five interleaved
samples after one warmup and exact correctness checks. Both arms passed 5/5 on
every task. OpenBrowser no-render won every task:

| Task | OpenBrowser no-render p50 / p95 | Lightpanda 1.0.8 p50 / p95 | p50 advantage |
| --- | --- | --- | ---: |
| `asset_heavy` | 17.9 / 20.6 ms | 260.3 / 387.5 ms | 14.5x |
| `js_list` | 16.1 / 19.1 ms | 216.2 / 296.5 ms | 13.4x |
| `pagination` | 6.2 / 7.8 ms | 1216.2 / 1386.7 ms | 196.2x |
| `static_article` | 3.5 / 3.6 ms | 270.3 / 388.2 ms | 77.2x |
| `table` | 2.1 / 2.7 ms | 240.0 / 251.6 ms | 114.3x |

The full 0.1.154 cohort tables in sections 2.1 and 2.2 use Lightpanda 1.0.8.
The 1.0.8 smoke below is retained as prior evidence. Raw data:
[results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.json](results/results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.json)
and
[results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.jsonl](results/results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.jsonl).

### 2.6. Latest comparator refresh, 2026-12-14: Lightpanda 1.0.9

Lightpanda 1.0.9 is the current release. A two-arm refresh reran the five
scraping tasks on OpenBrowser 0.1.176 source commit `03a93ca8` with five
interleaved samples after one warmup and exact correctness checks. Both arms
passed 5/5 on every task. OpenBrowser no-render won every task on p50 and p95:

| Task | OpenBrowser no-render p50 / p95 | Lightpanda 1.0.9 p50 / p95 | p50 advantage |
| --- | --- | --- | ---: |
| `asset_heavy` | 15.2 / 24.8 ms | 129.3 / 131.7 ms | 8.5x |
| `js_list` | 14.0 / 20.0 ms | 128.5 / 133.4 ms | 9.2x |
| `pagination` | 7.5 / 9.4 ms | 709.2 / 741.2 ms | 94.9x |
| `static_article` | 2.9 / 3.6 ms | 140.7 / 152.7 ms | 48.8x |
| `table` | 3.0 / 4.2 ms | 134.5 / 154.5 ms | 45.4x |

The Lightpanda binary was `lightpanda-aarch64-macos` with SHA-256
`89eae2ee0520f6b0c80519ba2fe3eb1395c52d80c1e41d6265cf3953943bf5a8`.
Host load was 3.20, 3.02, and 3.15 at the start and 3.48, 3.09, and 3.17 at
the end. Raw data:
[results-scraping-lightpanda-1.0.9-smoke-ob176-2026-12-14.json](results/results-scraping-lightpanda-1.0.9-smoke-ob176-2026-12-14.json)
and
[results-scraping-lightpanda-1.0.9-smoke-ob176-2026-12-14.jsonl](results/results-scraping-lightpanda-1.0.9-smoke-ob176-2026-12-14.jsonl).

### 2.7. Seven-arm cohorts at 0.1.176

The 2026-12-14 cohorts rerun all seven arms on published OpenBrowser `0.1.176`
with Lightpanda `1.0.9`, Firecrawl Local `0.1.1`, Playwright CLI `0.1.26`,
Playwright MCP `0.0.87`, Playwright `1.66.0-alpha-2026-12-10`, and Chrome for
Testing `159.0.8154.59`. The native OpenBrowser binary SHA-256 is
`50feeca85784d0dfb16814a04b26b5b9223ee36cf4c98fec1adf4f5bcbdf6518`.

Latency uses ten interleaved samples after two warmups. All 35 cells and 350
rows passed the exact oracle. Best OpenBrowser arm and best other arm per task,
p50 / p95 in milliseconds:

| Task | Best OpenBrowser arm | Best other arm | Other p50 / p95 |
| --- | --- | --- | --- |
| `asset_heavy` | `openbrowser-lightweight` 25.8 / 27.5 | `playwright-mcp` | 38.9 / 67.1 |
| `js_list` | `openbrowser-full` 20.5 / 23.4 | `playwright-mcp` | 32.5 / 34.5 |
| `pagination` | `openbrowser-lightweight` 5.2 / 5.7 | `firecrawl-local` | 8.0 / 9.0 |
| `static_article` | `openbrowser-lightweight` 1.4 / 2.0 | `firecrawl-local` | 2.5 / 3.2 |
| `table` | `openbrowser-lightweight` 2.0 / 2.2 | `firecrawl-local` | 4.3 / 4.9 |

Resources use five samples after one warmup. All 35 cells and 175 rows passed.
The scoreboard reports 180 of 180 winning comparisons, zero losses, zero
unknowns, and zero validation errors. Service-tree RSS p50 on `asset_heavy`:

| Arm | RSS p50 (MiB) | RSS max (MiB) |
| --- | ---: | ---: |
| OpenBrowser full | **6.188** | **6.188** |
| Playwright CLI | 989.016 | 992.500 |
| Playwright MCP | 988.453 | 992.469 |
| Firecrawl Local | 1984.797 | 2091.000 |

The same proof pair as the homepage gives `160x` faster
(`243.298` ms Playwright CLI `static_article` divided by `1.525` ms OpenBrowser
full, `159.5x`) and `321x` lighter (`1984.797` MiB Firecrawl Local
`asset_heavy` divided by `6.188` MiB OpenBrowser full, `320.8x`). At the time of this cohort the homepage proof remained the quiet-host 0.1.154
cohort. The 0.1.177 size-profile release in section 2.8 supplies the current
homepage proof. This cohort stays as separate evidence.

The strict Lightpanda audit reran five samples on `1.0.9`; child RSS stayed in
the `27.19` to `27.39 MB` range with CPU `16.45` to `17.14 ms` per sample.

Raw data:

- [results-scraping-latency-seven-arm-ob176-2026-12-14.json](results/results-scraping-latency-seven-arm-ob176-2026-12-14.json)
- [results-scraping-latency-seven-arm-ob176-2026-12-14.jsonl](results/results-scraping-latency-seven-arm-ob176-2026-12-14.jsonl)
- [results-scraping-resources-seven-arm-ob176-2026-12-14.json](results/results-scraping-resources-seven-arm-ob176-2026-12-14.json)
- [results-scraping-resources-seven-arm-ob176-2026-12-14.jsonl](results/results-scraping-resources-seven-arm-ob176-2026-12-14.jsonl)
- [results-scraping-resources-all-arms-scoreboard-ob176-2026-12-14.json](results/results-scraping-resources-all-arms-scoreboard-ob176-2026-12-14.json)
- [results-scraping-resources-lightpanda-strict-ob176-2026-12-14-n5.json](results/results-scraping-resources-lightpanda-strict-ob176-2026-12-14-n5.json)

### 2.8. Published 0.1.177 size-profile cohorts

The 2026-12-14 release cohorts rerun all seven arms on the published `0.1.177`
wheel with the size-optimized native build. Comparators are Firecrawl Local
`0.1.1`, Lightpanda `1.0.9`, Playwright CLI `0.1.26`, Playwright MCP `0.0.87`,
and Chrome for Testing `159.0.8154.59`.

Latency uses ten interleaved samples after two warmups. All 35 cells and 350
rows passed. On `static_article`, OpenBrowser full measured `1.071` ms p50 and
Playwright CLI measured `179.875` ms p50, a `168x` advantage.

Resources use five samples after one warmup. All 35 cells and 175 rows passed.
The scoreboard reports 180 of 180 winning comparisons with zero losses. On
`asset_heavy`, OpenBrowser full service-tree RSS was `5.375` MiB against
Firecrawl Local at `1987.297` MiB, a `370x` advantage. The same pair on the
0.1.176 wheel measured `6.188` MiB, so the size profile removed `13.1%` of the
OpenBrowser worker RSS.

The homepage proof now uses this cohort: `370x` more efficient, `168x` faster,
and `269x` more revenue. The strict Lightpanda audit reran five samples on
`1.0.9` and passed.

The 0.1.177 latency lane passed all 350 measured samples. OpenBrowser wins 60 of
60 p50 groups and 60 of 60 p95 groups, and 598 of 600 paired samples. Each
OpenBrowser mode wins at least 47 of 50 pairs against each comparator. The two
pair losses are `openbrowser-no-render` against Playwright MCP on `js_list`.

The 0.1.177 strict Lightpanda audit measured `25.328` to `27.531 MiB` median RSS
across the five tasks, with a `27.656 MiB` sample maximum.

Raw data:

- [results-scraping-latency-seven-arm-ob177-2026-12-14.json](results/results-scraping-latency-seven-arm-ob177-2026-12-14.json)
- [results-scraping-latency-seven-arm-ob177-2026-12-14.jsonl](results/results-scraping-latency-seven-arm-ob177-2026-12-14.jsonl)
- [results-scraping-resources-seven-arm-ob177-2026-12-14.json](results/results-scraping-resources-seven-arm-ob177-2026-12-14.json)
- [results-scraping-resources-seven-arm-ob177-2026-12-14.jsonl](results/results-scraping-resources-seven-arm-ob177-2026-12-14.jsonl)
- [results-scraping-resources-all-arms-scoreboard-ob177-2026-12-14.json](results/results-scraping-resources-all-arms-scoreboard-ob177-2026-12-14.json)
- [results-scraping-resources-lightpanda-strict-ob177-2026-12-14-n5.json](results/results-scraping-resources-lightpanda-strict-ob177-2026-12-14-n5.json)

### 2.9. Published 0.1.182 cohorts

The 2026-12-14 release cohorts rerun all seven arms on the published `0.1.182`
wheel. Comparators are Firecrawl Local `0.1.1`, Lightpanda `1.0.9`, Playwright
CLI `0.1.26`, Playwright MCP `0.0.87`, and Chrome for Testing `159.0.8154.59`.

Latency uses ten interleaved samples after two warmups. All 350 measured
samples and 600 of 600 paired samples passed. OpenBrowser wins 60 of 60 p50
groups and 60 of 60 p95 groups. Each OpenBrowser mode wins at least 47 of 50
pairs against each comparator. On `static_article`, OpenBrowser full measured
`1.333` ms p50 and Playwright CLI measured `250.254` ms p50, a `187.7x`
advantage.

Resources use five samples after one warmup. All 175 rows and 180 of 180
normal and strict cells passed. On `asset_heavy`, OpenBrowser full service-tree
RSS was `5.406` MiB against Firecrawl Local at `1990.578` MiB, a `368.2x`
advantage. The strict Lightpanda audit measured `25.312` to `27.453 MiB` median RSS, with a `27.484 MiB` sample maximum.

The homepage proof for this cohort is `368x` more efficient, `188x` faster,
and `278x` more revenue.

Raw data:

- [latency JSON](results/results-scraping-latency-seven-arm-ob182-2026-12-14.json) and [raw JSONL](results/results-scraping-latency-seven-arm-ob182-2026-12-14.jsonl)
- [resource JSON](results/results-scraping-resources-seven-arm-ob182-2026-12-14.json) and [raw JSONL](results/results-scraping-resources-seven-arm-ob182-2026-12-14.jsonl)
- [scoreboard](results/results-scraping-resources-all-arms-scoreboard-ob182-2026-12-14.json)
- [strict child audit](results/results-scraping-resources-lightpanda-strict-ob182-2026-12-14-n5.json) and [strict scoreboard](results/results-scraping-resources-all-arms-strict-scoreboard-ob182-2026-12-14.json)

### 2.10. Published 0.1.185 resource lane

The 2026-12-15 resource lane reruns all seven arms on the published `0.1.185`
wheel at source commit `2243c683b6e330358ca7db6ebd88cb5c57714db9`.
Comparators are unchanged: Firecrawl Local `0.1.1`, Lightpanda `1.0.9`,
Playwright CLI `0.1.26`, Playwright MCP `0.0.87`, and Chrome for Testing
`159.0.8154.59`.

Resources use five samples after one warmup. All 175 rows passed their exact
oracles with `cleanup_completed: true` and zero cleanup errors, and 180 of 180
normal and strict cells passed with zero losses. On `asset_heavy`, the
OpenBrowser full service-tree RSS median is `5.469` MiB against Firecrawl
Local at `1985.766` MiB, a `363.1x` advantage. OpenBrowser full service-tree
RSS task medians span `2.734` to `5.469` MiB. Playwright MCP spans `772.766`
to `974.297` MiB and Playwright CLI `785.453` to `986.875` MiB. The strict
Lightpanda audit measured group medians from `25.234` to `27.484` MiB with a
`26.000` MiB median.

Host load was `7.54`, `8.59`, and `7.33` at lane start and `7.55`, `8.41`,
and `7.32` after it. The resource lane makes no latency claim, so the load
exposure does not weaken the structural RSS comparison.

The quiet latency lane in section 2.12 completes this cohort for the homepage
proof.

Raw data:

- [resource JSON](results/results-scraping-resources-seven-arm-ob185-2026-12-15.json) and [raw JSONL](results/results-scraping-resources-seven-arm-ob185-2026-12-15.jsonl)
- [scoreboard](results/results-scraping-resources-all-arms-scoreboard-ob185-2026-12-15.json)
- [strict child audit](results/results-scraping-resources-lightpanda-strict-ob185-2026-12-15-n5.json) and [strict scoreboard](results/results-scraping-resources-all-arms-strict-scoreboard-ob185-2026-12-15.json)

### 2.11. Published 0.1.185 latency lane, load-exposed

The 2026-12-15 latency lane runs all seven arms on the published `0.1.185`
source package at commit `2243c683b6e330358ca7db6ebd88cb5c57714db9` with ten
interleaved samples after two warmups. Comparators are Firecrawl Local `0.1.1`,
Lightpanda `1.0.9`, Playwright CLI `0.1.26`, Playwright MCP `0.0.87`, and
Chrome for Testing `159.0.8154.59`.

All 350 measured samples and all 35 groups passed their exact oracles with
cleanup completed, and the OpenBrowser full arm won all 200 of 200 paired
samples against the four comparators. Latency p50 / p95 in milliseconds:

| Task | OB full | OB lightweight | OB no-render | firecrawl-local | lightpanda | playwright-cli | playwright-mcp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | **1.1 / 1.2** | 1.1 / 1.2 | 1.3 / 1.6 | 2.0 / 2.5 | 133.0 / 197.8 | 179.2 / 236.9 | 10.8 / 12.3 |
| `pagination` | **3.2 / 4.5** | 3.2 / 4.2 | 3.6 / 5.4 | 5.5 / 8.3 | 769.0 / 928.5 | 396.6 / 423.8 | 220.8 / 234.7 |
| `table` | 1.6 / 1.8 | **1.5 / 1.6** | 1.7 / 2.0 | 3.8 / 4.4 | 146.5 / 268.4 | 195.1 / 232.4 | 20.5 / 22.7 |
| `js_list` | 15.8 / 22.8 | **15.3 / 24.7** | 18.2 / 23.2 | 549.8 / 575.4 | 173.0 / 251.1 | 204.8 / 246.2 | 27.5 / 36.2 |
| `asset_heavy` | 20.5 / 25.2 | **16.3 / 18.6** | 17.9 / 20.3 | 567.8 / 578.0 | 167.4 / 256.1 | 206.0 / 219.3 | 32.4 / 34.0 |

OpenBrowser full is `165.9x` faster than Playwright CLI on `static_article`,
`124.4x` on `pagination`, `123.8x` on `table`, `13.0x` on `js_list`, and
`10.0x` on `asset_heavy`. The nearest comparator on each task is Firecrawl
Local on the three static tasks and Playwright MCP on the two JavaScript
tasks, and OpenBrowser leads those by `1.7x` to `2.4x`.

Host load was `5.64`, `5.74`, and `6.05` at lane start and `7.74`, `6.36`, and
`6.26` after it. This lane started above the quiet-host threshold and is
labeled load-exposed. The 200 of 200 pair wins make the win direction clear,
but the exact ratios do not replace the quiet-host `0.1.185` lane in section
2.12 for public numbers.

Raw data:

- [latency JSON](results/results-scraping-latency-seven-arm-ob185-2026-12-15.json) and [raw JSONL](results/results-scraping-latency-seven-arm-ob185-2026-12-15.jsonl)

### 2.12. Published 0.1.185 quiet latency lane

The 2026-12-15 quiet lane reruns all seven arms on the published `0.1.185`
source package at commit `2243c683b6e330358ca7db6ebd88cb5c57714db9` with ten
interleaved samples after two warmups. Comparators are Firecrawl Local `0.1.1`,
Lightpanda `1.0.9`, Playwright CLI `0.1.26`, Playwright MCP `0.0.87`, and
Chrome for Testing `159.0.8154.59`.

All 350 measured samples and all 35 groups passed their exact oracles with
cleanup completed. The OpenBrowser full arm won 199 of 200 paired samples
against the four comparators. The single loss is `static_article` sample 9 at
`2.09` ms against Firecrawl Local at `1.95` ms, and every p50 and p95 group
belongs to OpenBrowser. Latency p50 / p95 in milliseconds:

| Task | OB full | OB lightweight | OB no-render | firecrawl-local | lightpanda | playwright-cli | playwright-mcp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | 1.1 / 2.1 | **1.1 / 1.3** | 1.3 / 2.2 | 2.0 / 2.8 | 138.7 / 238.5 | 181.3 / 206.8 | 10.9 / 15.7 |
| `pagination` | 4.7 / 5.4 | **4.6 / 5.3** | 4.7 / 6.6 | 7.9 / 11.6 | 741.2 / 798.4 | 388.2 / 413.1 | 231.3 / 233.9 |
| `table` | 1.5 / 1.8 | **1.5 / 1.7** | 1.6 / 2.3 | 3.9 / 5.6 | 147.1 / 184.2 | 186.1 / 197.3 | 19.9 / 24.3 |
| `js_list` | **13.4 / 16.1** | 15.0 / 18.0 | 17.3 / 26.0 | 549.7 / 555.9 | 142.0 / 233.0 | 188.6 / 205.1 | 26.4 / 27.9 |
| `asset_heavy` | 20.6 / 26.4 | **17.6 / 22.1** | 19.3 / 29.7 | 570.1 / 581.7 | 134.6 / 166.4 | 202.7 / 266.8 | 31.0 / 61.3 |

OpenBrowser full is `162.3x` faster than Playwright CLI on `static_article`,
`82.4x` on `pagination`, `124.4x` on `table`, `14.1x` on `js_list`, and `9.8x`
on `asset_heavy`. The nearest comparator on each task is Firecrawl Local on the
three static tasks and Playwright MCP on the two JavaScript tasks, and
OpenBrowser leads those by `1.7x` to `2.6x`.

Host load was `4.67`, `6.28`, and `7.01` at lane start and `6.06`, `6.33`, and
`6.98` after it. The 1-minute start value is inside the quiet-host threshold
and the 5-minute value sits at the boundary, with one pair loss and no group
losses. This lane supplies the homepage proof.

Raw data:

- [latency JSON](results/results-scraping-latency-seven-arm-ob185-quiet-2026-12-15.json) and [raw JSONL](results/results-scraping-latency-seven-arm-ob185-quiet-2026-12-15.jsonl)

### 2.13. Published 0.1.189 resource lane

The 2026-12-15 resource lane reruns all seven arms on the published `0.1.189`
wheel at source commit `36f9e81e18dbc3a3218b37177857d0b251167a69`.
Comparators are unchanged: Firecrawl Local `0.1.1`, Lightpanda `1.0.9`,
Playwright CLI `0.1.26`, Playwright MCP `0.0.87`, and Chrome for Testing
`159.0.8154.59`.

Resources use five samples after one warmup. All 175 rows passed their exact
oracles with `cleanup_completed: true` and zero cleanup errors, and 180 of 180
normal and strict cells passed with zero losses. On `asset_heavy`, the
OpenBrowser full service-tree RSS median is `5.531` MiB against Firecrawl
Local at `1983.641` MiB, a `358.6x` advantage. OpenBrowser full service-tree
RSS task medians span `2.797` to `5.531` MiB. Playwright MCP spans `770.172`
to `977.844` MiB and Playwright CLI `777.672` to `981.641` MiB. The strict
Lightpanda audit measured `25.297` to `27.641` MiB with a `26.109` MiB median.

Host load was `4.729`, `5.047`, and `5.135` at lane start and `5.003`, `5.031`,
and `5.119` after it. The resource lane makes no latency claim, so the load
exposure does not weaken the structural RSS comparison.

The quiet latency lane in section 2.14 completes this cohort for the homepage
proof.

Raw data:

- [resource JSON](results/results-scraping-resources-seven-arm-ob189-2026-12-15.json) and [raw JSONL](results/results-scraping-resources-seven-arm-ob189-2026-12-15.jsonl)
- [scoreboard](results/results-scraping-resources-all-arms-scoreboard-ob189-2026-12-15.json)
- [strict child audit](results/results-scraping-resources-lightpanda-strict-ob189-2026-12-15-n5.json) and [strict scoreboard](results/results-scraping-resources-all-arms-strict-scoreboard-ob189-2026-12-15.json)

### 2.14. Published 0.1.189 quiet latency lane

The 2026-12-15 quiet lane reruns all seven arms on the published OpenBrowser
`0.1.189` source package at commit `36f9e81e18dbc3a3218b37177857d0b251167a69` with ten
interleaved samples after two warmups. Comparators are Firecrawl Local `0.1.1`,
Lightpanda `1.0.9`, Playwright CLI `0.1.26`, Playwright MCP `0.0.87`, and
Chrome for Testing `159.0.8154.59`.

All 350 measured samples and all 35 groups passed their exact oracles with
cleanup completed. The OpenBrowser full and lightweight arms each won 200 of
200 paired samples against the four comparators; the no-render arm won 195 of
200. The five losses are against Playwright MCP on `js_list` and `asset_heavy`,
and every p50 and p95 group belongs to OpenBrowser. Latency p50 / p95 in
milliseconds:

| Task | OB full | OB lightweight | OB no-render | firecrawl-local | lightpanda | playwright-cli | playwright-mcp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | **1.1 / 1.5** | 1.3 / 1.6 | 1.3 / 2.2 | 2.2 / 3.8 | 187.6 / 229.2 | 178.3 / 192.2 | 10.8 / 11.7 |
| `pagination` | 4.9 / 5.7 | **4.8 / 5.6** | 5.6 / 6.9 | 9.4 / 13.3 | 992.6 / 1027.9 | 391.7 / 418.6 | 232.8 / 236.0 |
| `table` | **1.3 / 1.8** | 1.3 / 1.8 | 1.7 / 2.7 | 4.0 / 6.6 | 192.1 / 204.4 | 183.5 / 239.2 | 19.1 / 21.5 |
| `js_list` | **13.4 / 16.6** | 13.6 / 16.6 | 15.2 / 27.4 | 551.9 / 559.8 | 195.4 / 216.9 | 188.9 / 211.8 | 24.9 / 26.9 |
| `asset_heavy` | 21.7 / 24.9 | **18.6 / 20.1** | 19.0 / 30.5 | 575.7 / 583.0 | 201.4 / 215.0 | 213.3 / 337.8 | 33.8 / 38.6 |

OpenBrowser full is `159.1x` faster than Playwright CLI on `static_article`,
`80.0x` on `pagination`, `141.7x` on `table`, `14.1x` on `js_list`, and
`9.8x` on `asset_heavy`. The nearest comparator on each task is Firecrawl
Local on the three static tasks and Playwright MCP on the two JavaScript
tasks, and OpenBrowser leads those by `1.6x` to `3.1x`.

Host load was `3.37`, `3.69`, and `4.20` at lane start and `4.63`, `3.93`, and
`4.25` after it. The 1-minute start value is inside the quiet-host threshold,
the 5-minute value is below 4, and every p50 and p95 group belongs to
OpenBrowser. This lane supplies the homepage proof.

Raw data:

- [latency JSON](results/results-scraping-latency-seven-arm-ob189-quiet-2026-12-15.json) and [raw JSONL](results/results-scraping-latency-seven-arm-ob189-quiet-2026-12-15.jsonl)

## 3. Arms

| Arm | Resource-lane engine | Render mode |
| --- | --- | --- |
| `firecrawl-local` | Firecrawl Local 0.1.1, `waitFor: 1` on `asset_heavy` only | service-managed |
| `blood-browser` | Blood Browser 0.1.12 native CLI, built-in engine, default options | full |
| `bareweb` | bareweb 0.1.0 headless dump with `--js` (QuickJS) | full |
| `ego-lite` | ego lite 0.6.5.36 visible desktop app, bundled Chromium, default options | full |
| `lightpanda` | Lightpanda 1.0.11 | no-render |
| `openbrowser-full` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 159.0.8154.112 fallback, `engine=auto` | full |
| `openbrowser-lightweight` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 159.0.8154.112 fallback, `engine=auto` | lightweight |
| `openbrowser-no-render` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 159.0.8154.112 fallback, `engine=auto` | no-render |
| `playwright-cli` | Pinned Playwright CLI, Chrome for Testing 159.0.8154.112 | full |
| `playwright-mcp` | Pinned Playwright MCP, Chrome for Testing 159.0.8154.112 | full |

The latency lane measures the Python `scrape_page` path with full Chrome for the two JavaScript tasks and native HTTP for the three static tasks. The resource lane measures the native worker.

The worker uses the QuickJS DOM only when `engine=auto`, `wait_for` is non-empty, and `wait_until` is unset. The format must be `text`, `json`, or `html`. `extract_links` and `only_main_content` must be false. `include_tags`, `exclude_tags`, and `max_chars` must be unset.

The worker uses the browser fallback for an unsupported script or API. It also uses the fallback when a script fails, the page needs HTTPS, or the `wait_for` selector is not satisfied. It also uses the fallback when a selector is unsupported or a module script is present. It starts one warm Playwright headless shell and drives it over the existing CDP pipe engine.

## 4. Tasks

| Task | What it checks |
| --- | --- |
| `static_article` | 50 ordered `Item`/`Value` pairs. The script decoy must not appear. |
| `pagination` | 5 server-rendered pages and 100 unique row IDs |
| `table` | 100 rows by 6 columns |
| `js_list` | 30 SKU cards rendered by JavaScript after an API fetch |
| `asset_heavy` | 20 images, 2 stylesheets, a web font, and 20 JavaScript-rendered headlines |

The fixture server records every request and response body size. The harness checks correctness before it counts latency. A failed run counts as a failure.

This cohort uses OpenBrowser `0.1.273`, Firecrawl Local `0.1.1`, Lightpanda `1.0.11`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, Blood Browser `0.1.12`, bareweb `0.1.0`, and ego lite `0.6.5.36`.

## 5. Run

Run every command from the repository root. Install Firecrawl Local 0.1.1 as shown in section 7.1. Install Lightpanda 1.0.11, Playwright CLI 0.1.27, Playwright MCP 0.0.88, and Chrome for Testing 159.0.8154.112 with the matching headless shell before the resource run.

```sh
uv run --locked python -m benchmarks.scraping.scrape_compare \
  --samples 3 --warmups 1 \
  --output benchmarks/scraping/results-openbrowser-n3.json
```

The example above is an OpenBrowser-only smoke test. The published 0.1.268 latency lane uses `--samples 5 --warmups 1 --interleave`. The resource lane uses five scored samples after one warmup with `--interleave`.

Use `--interleave` to alternate arm order for each sample. This mode starts each arm once and keeps it running until the task set finishes.

Use `--raw-jsonl PATH` to write a run record and one record per measured sample. Warmup samples are not included in the JSONL file. The summary JSON remains at `--output`.

Run the eight measured resource arms with the native wheel entry:

```sh
OPENBROWSER_BUILD_NATIVE=1 uv build --wheel --out-dir /tmp/ob-native-wheel-dist
CHROME="$HOME/.cache/openbrowser-interactive-bench/chrome-159.0.8154.112/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
HEADLESS_SHELL="$HOME/.cache/openbrowser-interactive-bench/chrome-headless-shell-159.0.8154.112/chrome-headless-shell-mac-arm64/chrome-headless-shell"
uv venv /tmp/ob-native-venv --python 3.12
uv pip install --python /tmp/ob-native-venv/bin/python /tmp/ob-native-wheel-dist/*.whl
```

Run the next block in the same shell because it uses `CHROME`, `HEADLESS_SHELL`, and the source commit. Build the native wheel from the same `HEAD` commit that the block records.

```sh
export CHROME_BIN="$CHROME"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="$("$CHROME" --version)"
export PWTEST_SOCKETS_DIR=/tmp/pw-sockets-native
export OPENBROWSER_SOURCE_COMMIT="$(git rev-parse HEAD)"
export LIGHTPANDA="$HOME/.cache/openbrowser-interactive-bench/lightpanda-1.0.11/lightpanda"
OUTDIR=$(mktemp -d /tmp/openbrowser-scraping-resources.XXXXXX)
PYTHONPATH=. /tmp/ob-native-venv/bin/python -m benchmarks.scraping.resource_compare \
  --samples 5 --warmups 1 --interleave \
  --tasks static_article pagination table js_list asset_heavy \
  --arms openbrowser-full openbrowser-lightweight openbrowser-no-render \
    firecrawl-local lightpanda playwright-cli playwright-mcp ego-lite \
  --chrome "$CHROME" \
  --ob-native-bin /tmp/ob-native-venv/bin/openbrowser-ai \
  --ob-native-browser "$HEADLESS_SHELL" \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --lightpanda-bin "$LIGHTPANDA" \
  --output "$OUTDIR/resources-cohort.json" \
  --raw-jsonl "$OUTDIR/resources-cohort.jsonl"
```

Build the scoreboards:

```sh
uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input "$OUTDIR/resources-cohort.json" \
  --output "$OUTDIR/resources-scoreboard.json"

PYTHONPATH=. uv run --locked python -m benchmarks.scraping.lightpanda_strict_resource \
  --samples 5 --warmups 1 \
  --lightpanda-bin "$LIGHTPANDA" \
  --output "$OUTDIR/resources-lightpanda-strict-n5.json"

uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input "$OUTDIR/resources-cohort.json" \
  --strict-lightpanda "$OUTDIR/resources-lightpanda-strict-n5.json" \
  --output "$OUTDIR/resources-scoreboard-strict.json"
```

The `results/` files linked in the published sections are immutable evidence. Write every next-cohort run to a fresh `$OUTDIR`, inspect the JSONL, raw JSON, and scoreboard together, and publish only a complete set whose meta records the cohort and versions. Run the resource and scoreboard blocks in the same shell so `$OUTDIR` and `$LIGHTPANDA` remain set.

## 6. Batch harness

This separate harness compares OpenBrowser HTTP batch scraping with Firecrawl Local batch scraping at concurrency 5. Its result is separate from the eight-arm table above. It writes JSON to the path passed with `--output`.

```sh
uv run --locked python -m benchmarks.scraping.batch_firecrawl_compare \
  --samples 10 --warmups 1 --concurrency 5 \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --output /tmp/openbrowser-batch-firecrawl-results.json
```

### 6.1. 100-page batch proof

This lane compares OpenBrowser HTTP batch scraping with Playwright CLI on 100 deterministic pagination pages and 2,000 ordered rows. Both arms must return the exact ordered row IDs on every sample. OpenBrowser uses `scrape_pages` at concurrency 5. Playwright CLI follows the fixture next links on one warmed session. Ten samples per arm are interleaved.

```sh
uv run --locked python -m benchmarks.scraping.batch_100_page_compare --samples 10
```

On 2026-12-11 with OpenBrowser 0.1.128 and Playwright CLI 0.1.26:

| Arm | p50 | p95 | Samples | Exact-oracle passes |
| --- | ---: | ---: | ---: | ---: |
| OpenBrowser HTTP batch | 46.971 ms | 60.631 ms | 10 | 10/10 |
| Playwright CLI | 5,414.368 ms | 7,951.815 ms | 10 | 10/10 |

The paired p50 speedup is `115.27x` with a 95 percent bootstrap confidence interval of `110.944x` to `145.734x`. Host load was 15.950, 7.075, and 5.855 at lane start and 8.114, 6.486, and 5.722 at the end.

This is a separate 100-page lane. It does not replace the seven-arm static-article numbers in section 2.1 or the published 0.1.154 cohort. Raw artifact: [results-scraping-batch-100p-ob128-2026-12-11.json](results/results-scraping-batch-100p-ob128-2026-12-11.json).

## 7. Firecrawl lane reference procedure

### 7.1. Install and run

```sh
cargo install firecrawl-local --version 0.1.1 --locked \
  --root "$HOME/.local/firecrawl-tools"
"$HOME/.local/firecrawl-tools/bin/firecrawl-local" --version
# firecrawl-local 0.1.1
```

The harness starts `firecrawl-local serve` on a free loopback port with `FIRECRAWL_CLOUD=off` and these flags:

```sh
firecrawl-local serve --port <free port> --allow-private --browser auto
```

The fixture needs `--allow-private` because it runs on loopback, and Firecrawl Local refuses private targets by default.

To use an existing server instead, pass `--firecrawl-url http://127.0.0.1:3002` and start it with the same environment and flags.

### 7.2. Fairness rules

- The Firecrawl arm posts `{"url": "<fixture URL>", "formats": ["markdown"], "maxAge": 0, "storeInCache": false}`.
- On `asset_heavy`, the body adds `waitFor: 1`. The other tasks omit it.
- No cache hit can hide fetch or render work.
- No cloud fallback can serve a blocked page.
- Firecrawl Local service startup stays outside the timed sample.
- This override is a benchmark configuration. Firecrawl Local product defaults stay outside this lane.

### 7.3. Correctness oracles

Every Firecrawl row must pass the same task oracle as the other arms. A failed oracle counts as a failure.

### 7.4. Limits for this lane

- Firecrawl Local is a local service. The Firecrawl cloud product is outside this lane.
- The lane measures one local host.
- The `asset_heavy` arm forces its browser with a `waitFor` override.

## 8. Limits

- The resource lane uses service-tree RSS where declared. Summed RSS can count shared pages more than once.
- CPU is a sampled lower bound. The 50 ms sampler adds overhead.
- Lightpanda published RSS is a child maximum. The strict audit uses a 1 ms sampler.
- The fixtures are local and deterministic. They do not include external network, anti-bot behavior, or cloud services.
- The QuickJS lane extracts text. Image, CSS, font, and media loading stay outside it.
