# Local scraping benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results and reference lanes](#2-current-results-and-reference-lanes)
  - [2.1. Scraping latency](#21-scraping-latency)
  - [2.2. Scraping resource lane](#22-scraping-resource-lane)
  - [2.3. Retained OpenBrowser 0.1.61 no-browser MCP scrape_web memory lane](#23-retained-openbrowser-0161-no-browser-mcp-scrape_web-memory-lane)
  - [2.4. Firecrawl Local sequential, N=10](#24-firecrawl-local-sequential-n10)
  - [2.5. Firecrawl Local batch, N=10](#25-firecrawl-local-batch-n10)
  - [2.6. Earlier Lightpanda 1.0.5 no-render reference, N=10](#26-earlier-lightpanda-105-no-render-reference-n10)
- [3. Arms](#3-arms)
- [4. Tasks](#4-tasks)
- [5. Run](#5-run)
- [6. Batch harness](#6-batch-harness)
- [7. Firecrawl lane reference procedure](#7-firecrawl-lane-reference-procedure)
  - [7.1. Install and run](#71-install-and-run)
  - [7.2. Fairness rules](#72-fairness-rules)
  - [7.3. Correctness oracles](#73-correctness-oracles)
  - [7.4. Limits for this lane](#74-limits-for-this-lane)
- [8. Limits](#8-limits)

<!-- toc:end -->

Measure OpenBrowser render modes on deterministic local pages. No external network, cloud browser, or LLM is used.

Last updated: December 3, 2026.

Current lanes use OpenBrowser `0.1.62`, agent-browser CLI `0.45.0`, browser-use CLI `1.0.9`, Chrome DevTools MCP `1.15.0`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, Firecrawl Local `0.1.1`, Lightpanda `1.0.6`, and Chrome for Testing `159.0.8154.6` (revision 1255). The retained Firecrawl sequential lane used OpenBrowser `0.1.61` and Firecrawl Local `0.1.1`. The retained Lightpanda lane used OpenBrowser `0.1.61` and Lightpanda `1.0.5`. The batch lane records no product build.

## 1. How to read these numbers

- Latency is lower is better ↓. Memory is lower is better ↓.
- Latency is in milliseconds. Memory is process-tree RSS in MiB, divided by 1048576.
- The `scrape_web` memory lane uses N=5 for both one call and 25 concurrent calls. The Firecrawl Local and Lightpanda latency lanes use N=10 per arm and task.
- The seven-interface scraping latency and resource lanes share one cohort label. The single-product memory lane and each reference lane keep their own method scope.
- No AWS or cloud browser was used.
- The scraping latency and resource lanes record host load and background activity. Each reference lane retains host metadata where the artifact records it; the batch lane records none.
- Published Lightpanda and Firecrawl figures provide context and come from other measurement scopes.

## 2. Current results and reference lanes

Each scraping table lists the interfaces measured in that cohort, orders the columns by median result across tasks, and marks the best value in each task row in green bold. Chart legends follow the same order.

Overview chart covering all seven configured scraping arms: [native-scraping-current-p50.png](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/docs/images/native-scraping-current-p50.png).

### 2.1. Scraping latency

Each cell is **p50 / p95 task time in milliseconds**. **Lower is better** ↓. Seven arms, five scored samples after one runner warmup, interleaved arm order. All 175 measured samples passed the complete ordered oracles. The lane ran on OpenBrowser `0.1.62`.

| Task | OpenBrowser lightweight | OpenBrowser no-render | OpenBrowser full | Firecrawl Local | Playwright MCP | Lightpanda | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | 1.140 / 1.259 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.101 / 1.528</strong> | 1.183 / 1.725 | 1.745 / 2.661 | 11.189 / 12.708 | 159.585 / 177.049 | 201.492 / 213.593 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">3.868 / 5.110</strong> | 4.188 / 6.733 | 4.619 / 4.883 | 6.319 / 11.732 | 228.124 / 229.787 | 861.361 / 1033.889 | 443.469 / 451.524 |
| `table` | 1.556 / 1.691 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.526 / 2.387</strong> | 1.567 / 2.173 | 3.962 / 5.330 | 19.874 / 20.296 | 161.944 / 171.212 | 232.992 / 235.473 |
| `js_list` | 13.179 / 14.545 | 13.236 / 17.085 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">12.818 / 14.239</strong> | 548.324 / 549.825 | 23.869 / 24.735 | 162.079 / 168.121 | 223.824 / 247.064 |
| `asset_heavy` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">14.043 / 18.398</strong> | 14.297 / 29.949 | 19.839 / 22.515 | 565.302 / 573.915 | 28.708 / 30.409 | 173.116 / 178.894 | 235.237 / 284.105 |

OpenBrowser uses the namespace `scrape_page` helper with automatic HTTP or browser selection. The Playwright arms use Playwright's MCP and CLI scripted interfaces; Firecrawl Local uses its local service; Lightpanda uses its own engine. All Chromium-based paths use Chrome for Testing 159.0.8154.6, revision 1255; Lightpanda uses its own engine. Persistent-session arms start before timing; Lightpanda starts a fresh process per fetch inside the timed interval, so pagination includes five process startups. Warmup and cleanup are outside timing. Memory and CPU are measured in the separate resource lane.

HTTP handles the static article, pagination, and table tasks. The browser handles the JavaScript list and asset-heavy tasks. Playwright uses Chrome for every task. All 60 pre-registered cross-interface cells passed the median, p95, and at-least-four-of-five pair rule. OpenBrowser won 298 of 300 matched time pairs across all 12 mode-and-interface comparisons. Two pairs were slower: the full mode on `static_article` sample 1 (`1.725 ms` against Firecrawl Local `1.555 ms`) and no-render on `asset_heavy` sample 4 (`29.949 ms` against Playwright MCP `27.583 ms`). Against Firecrawl Local, full won 24 of 25 pairs; lightweight and no-render each won 25 of 25. Every OpenBrowser mode won 25 of 25 pairs against Lightpanda and Playwright CLI. Against Playwright MCP, full and lightweight each won 25 of 25 pairs; no-render won 24 of 25. The static-page serializers return different text layouts while preserving every required field.

Host load was 2.518/2.850/3.102 at lane start on 18 logical cores. Background applications and an existing OpenBrowser daemon remained active. Interleaving shares that host load across the arms; these observations describe the configured run.

[Raw observations](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-scraping-latency-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-scraping-latency-seven-arm-n5.json), and [source and scope](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-scraping-latency-seven-arm-n5.provenance.json).

### 2.2. Scraping resource lane

This resource lane measures each interface's own service process tree on OpenBrowser `0.1.62`. OpenBrowser render modes run in a dedicated worker process that owns the browser session and Chrome; Playwright keeps its session process; the benchmark controller keeps the sampler, fixture server, and oracle and is excluded from every arm. The earlier in-process method measured OpenBrowser inside the controller, so the sampler and fixture were charged to that arm; that method is retained only for audit.

Native RSS, median / maximum MiB, service tree where the arm declares one, lower is better ↓.

| Task | Firecrawl Local | OpenBrowser lightweight | OpenBrowser full | OpenBrowser no-render | Lightpanda | Playwright MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">13.4 / 13.4</strong> | 62.1 / 62.2 | 62.2 / 62.2 | 62.2 / 62.3 | 212.5 / 212.5 | 771.8 / 775.9 | 777.4 / 783.2 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">13.5 / 13.5</strong> | 62.4 / 62.4 | 62.4 / 62.5 | 62.5 / 62.5 | 212.5 / 212.5 | 878.3 / 909.0 | 876.0 / 904.2 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">15.0 / 15.1</strong> | 62.6 / 62.7 | 62.7 / 62.8 | 62.7 / 62.8 | 212.5 / 212.5 | 934.7 / 945.3 | 936.4 / 951.5 |
| `js_list` | 1405.5 / 1666.8 | 566.4 / 572.3 | 562.4 / 570.7 | 565.7 / 572.0 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">212.5 / 212.5</strong> | 960.9 / 963.2 | 965.2 / 967.6 |
| `asset_heavy` | 2081.6 / 2189.2 | 594.5 / 605.4 | 597.3 / 608.6 | 593.6 / 603.5 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">212.5 / 212.5</strong> | 974.0 / 976.3 | 977.5 / 981.2 |

Native CPU, median milliseconds, service tree where the arm declares one, lower is better ↓.

| Task | Firecrawl Local | OpenBrowser no-render | OpenBrowser full | OpenBrowser lightweight | Lightpanda | Playwright MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.756</strong> | 0.839 | 0.813 | 0.896 | 39.911 | 28.898 | 40.504 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">2.161</strong> | 2.239 | 2.278 | 2.508 | 143.969 | 236.050 | 254.088 |
| `table` | 2.193 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.893</strong> | 0.901 | 0.944 | 40.955 | 39.124 | 52.215 |
| `js_list` | 120.055 | 26.489 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">25.487</strong> | 26.375 | 43.125 | 46.151 | 59.107 |
| `asset_heavy` | 151.751 | 28.681 | 60.137 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">28.659</strong> | 39.916 | 79.289 | 79.484 |

Across all 180 cells including Firecrawl Local and Lightpanda as references, OpenBrowser wins 143 and loses 37. Against Playwright only, all 90 Playwright-only cells win: 60 of 60 RSS median and maximum cells and 30 of 30 CPU median cells. OpenBrowser selects HTTP for `static_article`, `pagination`, and `table` and Chrome for `js_list` and `asset_heavy`; Playwright uses Chrome for all five. The two browser-vs-browser tasks share the pinned Chrome for Testing build; the three HTTP tasks compare an HTTP product path against a browser path. Cleanup status, source binding, engine version, and the worker protocol are recorded in the environment record and provenance sidecar; every group is 5/5 with zero errors.

Lightpanda declares no service root, so its RSS is primary-process RSS and its CPU is the live-tree fallback. Firecrawl Local and Lightpanda remain outside the Playwright-only cells. Firecrawl Local uses less service-tree RSS on the three HTTP tasks and less CPU on `static_article` and `pagination`. Lightpanda uses less RSS on `js_list` and `asset_heavy` and less CPU than the full OpenBrowser mode on `asset_heavy`. Those rows measure different service boundaries and remain reference-only; do not combine them into a direct memory victory claim.

Raw data: [results-scraping-resources-seven-arm-n5-v4.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-scraping-resources-seven-arm-n5-v4.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-scraping-resources-seven-arm-n5-v4.provenance.json).

### 2.3. Retained OpenBrowser 0.1.61 no-browser MCP scrape_web memory lane

**Single-product reference.** This lane measures OpenBrowser without a second interface, so it stays outside the seven-interface comparison page. The retained artifact records OpenBrowser 0.1.61; this lane was not rerun on 0.1.62.

The `scrape_web` MCP tool runs without Chromium, Blink, or V8. It performs an HTTP fetch and parses the response. It does not run JavaScript, take screenshots, or use browser cookies.

Lower is better for memory ↓.

| Mode | Peak process-tree RSS | Browser processes observed | Correct results |
| --- | ---: | ---: | ---: |
| One `scrape_web` call | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">46.188 MiB median (45.859 to 51.641, N=5)</strong> | 0 | 5 of 5 |
| 25 concurrent `scrape_web` calls | 63.188 MiB median (60.781 to 65.250, N=5) | 0 | 25 of 25 in 5 of 5 runs |

Each of the ten observations started a fresh MCP server. All 130 calls passed the exact content, truncation, length, and HTTP-engine checks. The sampler observes the MCP server and its descendants every 5 ms. Short-lived peaks can occur between samples.

Raw evidence:

- [results-mcp-scrape-web-resource-n5.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.json)
- [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.provenance.json)

Chart: [native-mcp-http-memory.png](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/docs/images/native-mcp-http-memory.png). The chart has been regenerated from the same artifact with these medians and is labeled `Lower is better ↓` for memory. It shows only OpenBrowser process-tree RSS and does not overlay Lightpanda or Firecrawl.

Published context from other measurement scopes:

- Lightpanda: 21.2 MB for one automation page, and 123 MB PSS for 25 parallel crawler processes on Ubuntu AWS.
- Firecrawl Local static: about 155 MiB in an earlier local measurement with a different process boundary.

Do not place these figures on one axis with the OpenBrowser RSS values. Do not claim that one `scrape_web` call uses less memory than Lightpanda's 21.2 MB. Do not claim a direct memory win against Lightpanda or Firecrawl.

Scope rules:

- Our numbers are process-tree RSS in MiB, divided by 1048576. RSS can count shared pages more than once. RSS and PSS are not directly comparable.
- Our 25-call number is one server process that handles 25 concurrent calls. Lightpanda's 123 MB is PSS for 25 separate processes crawling 933 pages on Ubuntu AWS.
- The lane uses one local static fixture.
- The Python MCP server process and any observed descendants are included.
- The no-browser mode cannot execute JavaScript, take screenshots, or use browser cookies.
- State our numbers only as OpenBrowser process-tree RSS for this local fixture.

### 2.4. Firecrawl Local sequential, N=10

This retained lane used OpenBrowser `0.1.61` and Firecrawl Local `0.1.1`. OpenBrowser lightweight won 50 of 50 paired samples across five tasks. The full arm won 49 of 50, with one static sample 0.13 ms slower. Each task used 10 pairs. All 150 measured runs passed the complete ordered oracle. HTTP-only tasks do not start a browser. Browser tasks start their browser before the timed sample. A zero-warmup run also passed all 150 correctness checks, but the first static sample per arm pays the HTTP client setup and can lose one pair. The published lane keeps one warmup so both arms compare steady-state task work.

Lower is better for latency ↓ (p50 ms). The table lists the interfaces measured in this cohort.

| Task | OpenBrowser full | OpenBrowser lightweight | Firecrawl Local |
| --- | ---: | ---: | ---: |
| `static_article` | 0.8 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.7</strong> | 1.2 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">2.8</strong> | 2.9 | 4.4 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.0</strong> | 1.1 | 2.9 |
| `js_list` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">13.1</strong> | 15.1 | 556.4 |
| `asset_heavy` | 56.8 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">17.1</strong> | 570.7 |

This retained lane has no dedicated chart; the current seven-arm overview chart in section 2.1 does not show these values.

Raw evidence:

- [results-firecrawl-final6-n10-interleaved.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-firecrawl-final6-n10-interleaved.json)
- [results-firecrawl-final6-n10-interleaved.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-firecrawl-final6-n10-interleaved.jsonl)

### 2.5. Firecrawl Local batch, N=10

Lower is better for latency ↓.

| Arm | p50 ms |
| --- | ---: |
| OpenBrowser no-browser batch | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">2.834</strong> |
| Firecrawl Local batch | 13.448 |

OpenBrowser won 10 of 10 pairs and was 4.75 times faster at p50. Raw evidence:

- [results-batch-firecrawl-final-n10.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-batch-firecrawl-final-n10.json)

### 2.6. Earlier Lightpanda 1.0.5 no-render reference, N=10

This retained lane used OpenBrowser `0.1.61` and Lightpanda `1.0.5`. Lower is better for latency ↓ (p50 ms). The table lists the interfaces measured in this cohort.

| Task | OpenBrowser no-render | Lightpanda |
| --- | ---: | ---: |
| `static_article` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.9</strong> | 236.7 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">4.9</strong> | 1160.3 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">3.3</strong> | 228.5 |
| `js_list` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">14.5</strong> | 209.9 |
| `asset_heavy` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">16.1</strong> | 219.5 |

All 100 runs passed.

Overview chart (seven scraping interfaces): [native-scraping-current-p50.png](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/docs/images/native-scraping-current-p50.png).

Caveat: Lightpanda starts a fresh process per fetch, so its startup dominates static tasks and pagination includes five process startups. OpenBrowser used HTTP for `static_article`, `pagination`, and `table`, and browser no-render for `js_list` and `asset_heavy`; the three HTTP tasks compare an HTTP path with a browser engine. Use the ordering across arms. Read the Lightpanda absolute value within those engine and per-fetch startup boundaries. On the two browser tasks, OpenBrowser no-render keeps Blink and V8 and blocks CSS, images, fonts, media, and text tracks. Lightpanda uses its own engine.

Raw evidence:

- [results-lightpanda-final6-n10-interleaved.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-lightpanda-final6-n10-interleaved.json)
- [results-lightpanda-final6-n10-interleaved.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-lightpanda-final6-n10-interleaved.jsonl)

## 3. Arms

| Arm | Engine | Render mode |
| --- | --- | --- |
| `firecrawl-local` | Firecrawl Local 0.1.1, native per-task wait | not applicable |
| `firecrawl-local-auto` | Firecrawl Local 0.1.1, no `waitFor` override | not applicable |
| `lightpanda` | Lightpanda 1.0.6 | no-render |
| `openbrowser-full` | Chromium, `engine=auto` | full |
| `openbrowser-lightweight` | Chromium, `engine=auto` | lightweight |
| `openbrowser-no-render` | Chromium, `engine=auto` | no-render |
| `playwright-cli` | Pinned Playwright CLI, Chrome for Testing 1255 | full |
| `playwright-mcp` | Pinned Playwright MCP, Chrome for Testing 1255 | full |

`engine=auto` uses HTTP when the server-rendered text is substantial, and
falls back to Chromium when the page is a thin JavaScript shell.

## 4. Tasks

| Task | What it checks |
| --- | --- |
| `static_article` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">50 article rows, title, links, and a script decoy that must not appear</strong> |
| `js_list` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">30 SKU cards rendered by JavaScript after an API fetch</strong> |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">5 server-rendered pages, 100 unique row IDs</strong> |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">100 rows by 6 columns</strong> |
| `asset_heavy` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">20 images, 2 stylesheets, a web font, and 20 JavaScript-rendered headlines</strong> |

The fixture server records every request and response body size. Correctness is
checked before latency counts. A failed run counts as a failure.

## 5. Run

```sh
uv run --locked python benchmarks/scraping/scrape_compare.py \
  --samples 3 --warmups 1 \
  --output benchmarks/scraping/results-firecrawl-local-n3.json
```

For a longer run, use `--samples 30`. Report p50 and p95 with confidence
intervals before making a claim.

Use `--interleave` to alternate arm order for each sample. This mode starts each
arm once and keeps it running until the task set finishes. Use
`--raw-jsonl <path>` to write a run record and one record per measured sample.
Warmup samples are not included in the JSONL file. The summary JSON remains at
`--output`.

## 6. Batch harness

```sh
uv run --locked python benchmarks/scraping/batch_compare.py \
  --samples 10 --warmups 1 --concurrency 4 \
  --output /tmp/openbrowser-batch-results.json
```

The batch harness serves five deterministic pages with 20 rows each. The
OpenBrowser arm checks 100 unique row IDs; the Firecrawl arm checks 100 names
as a set. It reports p50, p95, request count, response bytes, and output bytes
for a sequential HTTP loop and for `scrape_pages`.

## 7. Firecrawl lane reference procedure

*This section keeps the install, fairness, and oracle rules for the Firecrawl Local lane. Current results are in section 2.2 and section 2.3.*

Compare Firecrawl Local 0.1.1 with OpenBrowser on the same fixtures, browser
binary, correctness oracles, samples, and warmups. Firecrawl Cloud is not used.
There is no API key, no Docker, and no AWS.

Recorded paths replace the user home directory with `$HOME`.

### 7.1. Install and run

```sh
cargo install firecrawl-local --version 0.1.1 --locked \
  --root "$HOME/.local/firecrawl-tools"
"$HOME/.local/firecrawl-tools/bin/firecrawl-local" --version
# firecrawl-local 0.1.1

CHROME="$HOME/Library/Caches/ms-playwright/chromium-1255/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"

uv run --locked python benchmarks/scraping/scrape_compare.py \
  --arms openbrowser-full openbrowser-lightweight openbrowser-no-render \
    firecrawl-local firecrawl-local-auto \
  --samples 10 --warmups 2 \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --chrome "$CHROME" \
  --output benchmarks/scraping/results-firecrawl-local.json

uv run --locked python benchmarks/scraping/scrape_compare.py \
  --arms openbrowser-full openbrowser-lightweight openbrowser-no-render \
    firecrawl-local firecrawl-local-auto \
  --samples 3 --warmups 1 \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --chrome "$CHROME" \
  --output benchmarks/scraping/results-firecrawl-local-n3.json
```

The harness starts `firecrawl-local serve` on a free loopback port with
`FIRECRAWL_CLOUD=off` and these flags:

```sh
firecrawl-local serve --port <free port> --allow-private --browser auto
```

`--allow-private` is required because the fixture runs on loopback and
Firecrawl Local refuses private targets by default. To use an existing server
instead, pass `--firecrawl-url http://127.0.0.1:3002` and start it yourself with
the same environment and flags.

The Firecrawl adapter posts the documented v2 body:

```json
{"url": "<fixture URL>", "formats": ["markdown"], "maxAge": 0, "storeInCache": false}
```

No cache hit can hide fetch or render work, and no cloud fallback can serve a
blocked page.

### 7.2. Fairness rules

- One browser binary for both arms. `--chrome` sets
  `BrowserProfile.executable_path` for OpenBrowser and `FIRECRAWL_CHROME_PATH`
  for Firecrawl Local. The recorded run used Google Chrome for Testing
  159.0.8154.6, the Playwright chromium-1255 build.
- Headless only. OpenBrowser launches add `--use-mock-keychain`. Firecrawl
  Local already passes that flag. With those flags, neither launch reads or
  writes the macOS login keychain, and no benchmark step resets or modifies the
  Keychain.
- Firecrawl Local runs with `FIRECRAWL_CLOUD=off`, `maxAge: 0`, and
  `storeInCache: false`. OpenBrowser arms run with default extensions disabled
  and a fresh in-process fixture.
- The fair Firecrawl arm passes `waitFor: 1` for `asset_heavy` only. Without a
  request-level wait, Firecrawl Local's router chose the static fetch for that
  page and returned zero JavaScript-rendered headlines. One millisecond forces
  the local browser and adds no measurable sleep. The `firecrawl-local-auto`
  arm keeps the product default and exists to show that behavior.
- Each arm runs its warmups and samples in sequence. The recorded run used 1
  warmup and 10 measured samples per arm and task.
- Firecrawl Local behaves like it launches a browser for each JavaScript
  scrape. Every measured JavaScript run stays near 600 ms after warmup, and the
  `metadata.engine` field reports `local-browser` on every run. OpenBrowser keeps
  one browser per arm. That is a product architecture difference, measured as it
  behaves.
- Firecrawl Local skips the `json` format and ignores `actions`. Every Firecrawl
  task therefore returns markdown, while the OpenBrowser arms can return
  structured JSON rows for `js_list`, `pagination`, and `table`. Output bytes are
  the raw bytes each tool returned.

### 7.3. Correctness oracles

The oracle is exact for every task and runs before latency counts.

| Task | Firecrawl markdown oracle | OpenBrowser oracle |
| --- | --- | --- |
| `static_article` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">All `Item 0` to `Item 49` in order, script decoy absent</strong> | Same |
| `js_list` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Exact ordered sequence of 30 rendered name plus price pairs, and exactly 30 `Product` matches. Markdown drops `data-sku`, so the card order and count are the proof</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">30 `SKU-000` to `SKU-029` rows</strong> |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Complete ordered 100 row names across five pages</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Complete ordered 100 row IDs across five pages</strong> |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Exact ordered 100 by 6 cell matrix</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">Exact ordered 100 by 6 cell matrix including every row ID</strong> |
| `asset_heavy` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">`Headline 1` to `Headline 20` in order, each exactly once</strong> | Same |

### 7.4. Limits for this lane

- This is Firecrawl Local 0.1.1. It has no `json` or
  `summary` format, no screenshots without Chrome, no page actions, and
  in-memory crawl jobs. Do not compare these numbers to Cloud latency.
- `serve` refuses loopback and private targets unless `--allow-private` is set.
  The harness sets it for the fixture only.
- Ten samples on a shared host are a smoke-scale result. Sub 10 ms ratios are
  order-of-magnitude values.
- Local fixtures do not cover anti-bot behavior, real login providers, or live
  sites.
- Report the split on each task. Scope every claim to the measured task.

## 8. Limits

- Local fixtures do not cover anti-bot pages, real login providers, CAPTCHAs,
  or the full diversity of production sites.
- Three samples are a smoke baseline. Use 30 or more before claiming a
  statistically meaningful difference.
- The HTTP path strips scripts before extraction. A browser page with a
  trivial script but substantial server text correctly uses the HTTP path.
- `no-render` still runs Blink layout internally. It disables screenshots and
  visual-only actions while Blink layout continues. Do not claim Lightpanda-level
  memory or startup.
- The latency lane does not measure peak RSS or CPU. Use the
  resource lane for same-surface memory and CPU and the MCP memory
  lane for the no-browser path, and state their process boundaries before
  comparing them.
