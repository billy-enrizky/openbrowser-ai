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
  - [5.1. Native all-interface resource rerun](#51-native-all-interface-resource-rerun)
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

OpenBrowser release `0.1.64` ships the native scraping worker and the embedded QuickJS DOM lane measured below. Current scraping lanes use OpenBrowser `0.1.64`, the measured native wheel built from the same source that release `0.1.64` ships, Firecrawl Local `0.1.1`, Lightpanda `1.0.6`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, QuickJS `0.15.0`, and Chrome for Testing `159.0.8154.6` (revision 1255). The OpenBrowser resource rows run simple JavaScript pages in the embedded QuickJS DOM and use the pinned Playwright headless shell `159.0.8154.6` (revision 1255) as the fallback. The retained Firecrawl sequential lane used OpenBrowser `0.1.61` and Firecrawl Local `0.1.1`. The retained Lightpanda lane used OpenBrowser `0.1.61` and Lightpanda `1.0.5`. The batch lane records no product build.

## 1. How to read these numbers

- Latency is lower is better ↓. Memory is lower is better ↓.
- Latency is in milliseconds. Memory is service-tree RSS in MiB for arms that declare a service root. A service root is the harness-declared process whose tree is sampled. When an arm declares none, published RSS uses the cumulative child maximum and published CPU uses the live-tree fallback; the strict child audit is in section 2.2.
- The `scrape_web` memory lane uses N=5 for both one call and 25 concurrent calls. The Firecrawl Local and Lightpanda latency lanes use N=10 per arm and task.
- The seven-interface scraping latency and resource lanes share one cohort label. The single-product memory lane and each reference lane keep their own method scope.
- No AWS or cloud browser was used.
- The scraping latency and resource lanes record host load and background activity. Each reference lane retains host metadata where the artifact records it; the batch lane records none.
- Published Lightpanda and Firecrawl figures provide context and come from other measurement scopes.

## 2. Current results and reference lanes

Each scraping table lists the interfaces measured in that cohort and orders the numeric benchmark columns by the median result across tasks, using the p50 or median value in each cell. The green background identifies the lower p50 in a latency row or the lower median in a resource row. The p95 or maximum inside that cell is listed for completeness and is not a best-value marker.

Overview chart covering all seven configured scraping arms: [native-scraping-current-p50.png](https://github.com/billy-enrizky/openbrowser-ai/blob/main/docs/images/native-scraping-current-p50.png). The chart retains its prior cohort; the tables in this document use the native-wheel cohort below.

### 2.1. Scraping latency

Each cell is **p50 / p95 task time in milliseconds**. **Lower is better** ↓. Seven arms, ten scored samples after two runner warmups, interleaved arm order. All 350 measured samples passed the complete ordered oracles. The lane ran on OpenBrowser `0.1.64`.

| Task | OpenBrowser lightweight | OpenBrowser full | OpenBrowser no-render | Firecrawl Local | Playwright MCP | Lightpanda | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.892 / 0.981</strong> | 0.914 / 1.137 | 1.070 / 1.256 | 1.847 / 2.290 | 11.430 / 14.485 | 162.809 / 230.576 | 195.262 / 200.199 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">3.118 / 4.544</strong> | 3.238 / 3.618 | 3.606 / 4.391 | 5.733 / 7.955 | 233.787 / 236.516 | 835.776 / 927.755 | 416.509 / 421.386 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.223 / 1.304</strong> | 1.242 / 1.309 | 1.430 / 1.747 | 3.478 / 4.085 | 22.132 / 27.366 | 159.004 / 233.242 | 207.000 / 219.404 |
| `js_list` | 13.350 / 14.791 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">12.815 / 16.769</strong> | 14.899 / 18.012 | 548.132 / 551.649 | 26.906 / 29.518 | 168.439 / 228.638 | 211.192 / 231.816 |
| `asset_heavy` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">16.533 / 20.506</strong> | 19.399 / 23.953 | 17.316 / 21.527 | 563.935 / 580.900 | 31.386 / 34.853 | 175.234 / 225.083 | 218.309 / 261.477 |

OpenBrowser uses the namespace `scrape_page` helper with automatic HTTP or browser selection. A request with `wait_for` goes directly to the browser path, because the HTTP path cannot run scripts or wait for a selector. The Playwright arms use Playwright's MCP and CLI scripted interfaces. Firecrawl Local uses its local service. Lightpanda uses its own engine. All Chromium-based latency paths use Chrome for Testing 159.0.8154.6, revision 1255. Persistent-session arms start before timing. Lightpanda starts a fresh process per fetch inside the timed interval, so pagination includes five process startups. Warmup and cleanup stay outside timing. The separate resource lane measures memory and CPU.

HTTP handles the static article, pagination, and table tasks. The browser handles the JavaScript list and asset-heavy tasks. Playwright uses Chrome for every task. All 60 p50 cells and all 60 p95 cells are wins. OpenBrowser wins 600 of 600 paired samples. Each OpenBrowser mode wins 50 of 50 pairs against Firecrawl Local, 50 of 50 pairs against Playwright MCP, 50 of 50 pairs against Lightpanda, and 50 of 50 pairs against Playwright CLI. These are observed N=10 cell results under the pre-registered protocol and remain descriptive. The static-page serializers return different text layouts while preserving every required field.

Host load was 4.397/6.826/7.805 at lane start and 4.552/6.430/7.589 at the end on 18 logical cores, as 1/5/15-minute averages. Background applications and existing OpenBrowser daemons remained active. Interleaving shares that host load across the arms. The end one-minute load exceeded the earlier 5.0 advisory trigger. The lane remains a descriptive interleaved run. A lower-load replication remains open.

[Raw observations](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-latency-seven-arm-native-n10-final2.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-latency-seven-arm-native-n10-final2.json), and [source and scope](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-latency-seven-arm-native-n10-final2.provenance.json).

### 2.2. Scraping resource lane

This resource lane measures each interface's own service process tree on OpenBrowser `0.1.64`. The OpenBrowser render modes run in the native scrape worker. Static HTTP work stays in that process. JavaScript pages run in an embedded QuickJS DOM when their scripts use the supported API surface. A page that needs a module script, an unsupported selector or API, HTTPS, or any failed script falls back to the pinned Playwright headless shell `159.0.8154.6`. The QuickJS lane caps memory at 64 MiB, the script deadline at 5 seconds, the script count at 256, the timer count at 1,024, and an inner-HTML fragment at 4 MiB. Any limit failure, script error, or unsatisfied readiness selector returns to the browser path. The browser fallback launch args are `--use-mock-keychain --single-process --no-zygote --disable-dev-shm-usage --disable-gpu --js-flags=--jitless --max-connections-per-host=1`. Playwright keeps its session process. The benchmark controller keeps the sampler, fixture server, and oracle. Service-tree cells exclude the controller. Lightpanda declares no service root, so its published CPU cell is the live-tree fallback, which includes controller work. The strict child audit below separates the controller from Lightpanda. The earlier in-process method measured OpenBrowser inside the controller, so the sampler and fixture were charged to that arm. That method remains for audit only.

Native RSS, median / maximum MiB, service tree where the arm declares one, lower is better ↓.

| Task | OpenBrowser no-render | OpenBrowser full | OpenBrowser lightweight | Firecrawl Local | Lightpanda | Playwright MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | 2.844 / 2.875 | 2.844 / 2.859 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">2.828 / 2.859</strong> | 13.438 / 13.438 | 211.812 / 211.812 | 768.609 / 772.547 | 778.312 / 784.234 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">3.172 / 3.219</strong> | 3.188 / 3.219 | 3.172 / 3.203 | 13.953 / 13.984 | 211.812 / 211.812 | 877.453 / 906.734 | 876.500 / 904.875 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">3.781 / 3.797</strong> | 3.797 / 3.812 | 3.828 / 3.828 | 14.875 / 14.922 | 211.812 / 211.812 | 931.844 / 942.531 | 939.266 / 954.453 |
| `js_list` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">5.734 / 5.844</strong> | 5.797 / 5.844 | 5.938 / 6.031 | 1404.422 / 1666.141 | 211.812 / 211.812 | 958.172 / 961.047 | 971.781 / 975.234 |
| `asset_heavy` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">5.891 / 5.969</strong> | 5.906 / 5.938 | 6.141 / 6.172 | 2080.906 / 2188.719 | 211.812 / 211.812 | 970.328 / 972.750 | 987.906 / 992.672 |

Native CPU, median milliseconds, service tree where the arm declares one, lower is better ↓.

| Task | OpenBrowser full | OpenBrowser no-render | OpenBrowser lightweight | Firecrawl Local | Lightpanda | Playwright MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | 0.251 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.239</strong> | 0.252 | 0.809 | 21.810 | 28.494 | 45.517 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.852</strong> | 0.869 | 0.913 | 2.302 | 92.020 | 239.527 | 252.924 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.528</strong> | 0.532 | 0.529 | 2.325 | 21.824 | 38.312 | 56.763 |
| `js_list` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">2.123</strong> | 2.126 | 2.130 | 119.655 | 21.917 | 44.493 | 54.899 |
| `asset_heavy` | 1.442 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.433</strong> | 1.454 | 152.895 | 29.198 | 78.611 | 90.726 |

The published scoreboard uses the declared method fields. OpenBrowser, Firecrawl Local, and Playwright use service-tree RSS and CPU. Lightpanda uses the cumulative child maximum RSS and live-tree CPU fallback. Under those fields OpenBrowser wins **180 of 180 published cells**, with 0 losses, 0 unknowns, and 0 validation errors. Against each other arm the scoreboard contains 45 cells: 45 against Firecrawl Local, 45 against Lightpanda, 45 against Playwright CLI, and 45 against Playwright MCP. Against Playwright combined, all 90 cells win. Every one of the 175 raw rows passed its exact oracle, every group is 5/5, and cleanup completed. A per-sample audit shows every OpenBrowser sample was below every corresponding other-arm sample under the published fields.

The 180 cells span several engine classes. The native HTTP path covers the three static tasks. The QuickJS DOM covers `js_list` and `asset_heavy` for all three OpenBrowser modes. The three OpenBrowser resource columns execute the same HTTP/QuickJS path on these five fixtures. The render-mode labels remain part of the configured-arm accounting. Collapsing the three labels to one unique OpenBrowser path gives **60 of 60 unique-path cells**, all wins. The QuickJS lane extracts text. Image, CSS, font, and media loading stay outside that lane. The Playwright fallback remains available for pages outside the QuickJS API surface. The `asset_heavy` oracle checks the 20 rendered headlines. The green `asset_heavy` cells are text-extraction results. Image, CSS, font, and media loading stay outside this lane.

**Strict child boundary.** Lightpanda's published RSS is a cumulative `RUSAGE_CHILDREN` high-water mark, repeated at `211.906 MiB` across tasks. Its published CPU is the live-tree fallback, which includes controller work. The main resource sampler samples every 50 ms, so its CPU column is a sampled lower bound. A separate same-fixture audit samples each Lightpanda child process tree every 1 ms and reads CPU from `RUSAGE_CHILDREN`. It measured 24.844 to 27.062 MiB median RSS, 24.969 to 27.125 MiB maximum RSS, and 16.930 to 90.405 ms median CPU. The OpenBrowser QuickJS service tree measured 5.734 to 6.141 MiB median RSS, 5.844 to 6.172 MiB maximum RSS, and 1.433 to 2.130 ms median CPU on the two JavaScript tasks. The strict scoreboard substitutes only the 45 Lightpanda-comparison cells with the 1 ms child audit. It keeps the 135 other cells and every OpenBrowser value from the main run. Under that strict substitution OpenBrowser also wins **180 of 180 cells**, with 0 losses, 0 unknowns, and 0 validation errors. The strict evidence is [results-scraping-resources-lightpanda-strict-n5-final.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-n5-final.json) and [the strict scoreboard](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-resources-all-arms-strict-scoreboard-final.json). The main resource artifact records cleanup, source binding, engine versions, and the worker protocol. The strict sidecar records the Lightpanda binary hash, method, scope, and sampler interval. The resource lane started at host load 4.989/6.207/7.430 as 1/5/15-minute averages. The artifact records no end-load reading.

Raw data: [results-scraping-resources-seven-arm-native-n5-final.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5-final.json), [raw JSONL](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5-final.jsonl), [all-arms scoreboard](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-resources-all-arms-native-scoreboard-final.json), [strict scoreboard](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-resources-all-arms-strict-scoreboard-final.json), and [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5-final.provenance.json).

### 2.3. Retained OpenBrowser 0.1.61 no-browser MCP scrape_web memory lane

**Single-product reference.** This lane measures OpenBrowser without a second interface, so it stays outside the seven-interface comparison page. The retained artifact records OpenBrowser 0.1.61; this lane was not rerun on the current native-wheel build.

The `scrape_web` MCP tool runs without Chromium, Blink, or V8. It performs an HTTP fetch and parses the response. It does not run JavaScript, take screenshots, or use browser cookies.

Lower is better for memory ↓.

| Mode | Peak process-tree RSS | Browser processes observed | Correct results |
| --- | ---: | ---: | ---: |
| One `scrape_web` call | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">46.188 MiB median (45.859 to 51.641, N=5)</strong> | 0 | 5 of 5 |
| 25 concurrent `scrape_web` calls | 63.188 MiB median (60.781 to 65.250, N=5) | 0 | 25 of 25 in 5 of 5 runs |

Each of the ten observations started a fresh MCP server. All 130 calls passed the exact content, truncation, length, and HTTP-engine checks. The sampler observes the MCP server and its descendants every 5 ms. Short-lived peaks can occur between samples.

Raw evidence:

- [results-mcp-scrape-web-resource-n5.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.json)
- [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.provenance.json)

Chart: [native-mcp-http-memory.png](https://github.com/billy-enrizky/openbrowser-ai/blob/main/docs/images/native-mcp-http-memory.png). The chart has been regenerated from the same artifact with these medians and is labeled `Lower is better ↓` for memory. It shows only OpenBrowser process-tree RSS and does not overlay Lightpanda or Firecrawl.

Published context from other measurement scopes:

- Lightpanda: 21.2 MB for one automation page, and 123 MB PSS for 25 parallel crawler processes on Ubuntu AWS, from the [Lightpanda benchmark details](https://github.com/lightpanda-io/demo/blob/main/BENCHMARKS.md).
- Firecrawl Local static: about 155 MiB in an earlier local measurement with a different process boundary; that observation has no retained artifact.

Do not place these figures on one axis with the OpenBrowser RSS values. Do not claim that one `scrape_web` call uses less memory than Lightpanda's 21.2 MB. Do not claim a direct memory win against Lightpanda or Firecrawl.

Scope rules:

- Our numbers are process-tree RSS in MiB, divided by 1048576. RSS can count shared pages more than once. RSS and PSS are not directly comparable.
- Our 25-call number is one server process that handles 25 concurrent calls. Lightpanda's 123 MB is PSS for 25 separate processes crawling 933 pages on Ubuntu AWS.
- The lane uses one local static fixture.
- The Python MCP server process and any observed descendants are included.
- The no-browser mode cannot execute JavaScript, take screenshots, or use browser cookies.
- State our numbers only as OpenBrowser process-tree RSS for this local fixture.

### 2.4. Firecrawl Local sequential, N=10

This retained lane used OpenBrowser `0.1.61` and Firecrawl Local `0.1.1`. OpenBrowser lightweight won 50 of 50 paired samples across five tasks. The full arm won 49 of 50, with one static sample 0.13 ms slower. Each task used 10 pairs. All 150 measured runs passed the complete ordered oracle. HTTP-only tasks do not start a browser. OpenBrowser browser tasks start their browser before the timed sample. Firecrawl Local launches its local browser inside each JavaScript task. A zero-warmup run also passed all 150 correctness checks. The first static sample per arm pays the HTTP client setup and can lose one pair. The published lane keeps one warmup so both arms compare steady-state task work.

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

- [results-firecrawl-final6-n10-interleaved.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-firecrawl-final6-n10-interleaved.json)
- [results-firecrawl-final6-n10-interleaved.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-firecrawl-final6-n10-interleaved.jsonl)

### 2.5. Firecrawl Local batch, N=10

Lower is better for latency ↓.

| Arm | p50 ms |
| --- | ---: |
| OpenBrowser no-browser batch | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">2.834</strong> |
| Firecrawl Local batch | 13.448 |

OpenBrowser won 10 of 10 pairs and was 4.75 times faster at p50. Raw evidence:

- [results-batch-firecrawl-final-n10.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-batch-firecrawl-final-n10.json)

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

Overview chart (seven scraping interfaces): [native-scraping-current-p50.png](https://github.com/billy-enrizky/openbrowser-ai/blob/main/docs/images/native-scraping-current-p50.png). This chart is the prior cohort and does not show the retained `0.1.61` and `1.0.5` lane values below.

Caveat: Lightpanda starts a fresh process per fetch, so its startup dominates static tasks and pagination includes five process startups. OpenBrowser used HTTP for `static_article`, `pagination`, and `table`, and browser no-render for `js_list` and `asset_heavy`; the three HTTP tasks compare an HTTP path with a browser engine. Use the ordering across arms. Read the Lightpanda absolute value within those engine and per-fetch startup boundaries. On the two browser tasks, OpenBrowser no-render keeps Blink and V8 and blocks CSS, images, fonts, media, and text tracks. Lightpanda uses its own engine.

Raw evidence:

- [results-lightpanda-final6-n10-interleaved.json](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-lightpanda-final6-n10-interleaved.json)
- [results-lightpanda-final6-n10-interleaved.jsonl](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/scraping/results/results-lightpanda-final6-n10-interleaved.jsonl)

## 3. Arms

| Arm | Resource-lane engine | Render mode |
| --- | --- | --- |
| `firecrawl-local` | Firecrawl Local 0.1.1, native per-task wait | service-managed |
| `lightpanda` | Lightpanda 1.0.6 | no-render |
| `openbrowser-full` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 1255 fallback, `engine=auto` | full |
| `openbrowser-lightweight` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 1255 fallback, `engine=auto` | lightweight |
| `openbrowser-no-render` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 1255 fallback, `engine=auto` | no-render |
| `playwright-cli` | Pinned Playwright CLI, Chrome for Testing 1255 | full |
| `playwright-mcp` | Pinned Playwright MCP, Chrome for Testing 1255 | full |

The table describes the current resource cohort. The `firecrawl-local-auto` option exists for the default-policy audit and stays outside this cohort. The latency lane measures the Python `scrape_page` path with full Chrome for the two JavaScript tasks and native HTTP for the three static tasks. The resource lane measures this native worker. A benchmark request enters the QuickJS DOM when it has `wait_for`, uses `text`, `json`, or `html`, and has no `wait_until`, link extraction, main-content filter, include or exclude tags, or character cap. If the page uses an unsupported script or API, fails a script, needs HTTPS, or does not satisfy the readiness selector, the worker launches one warm Playwright headless shell and drives it over the existing CDP pipe engine. `engine=auto` uses HTTP when the page is static and falls back to the browser when the QuickJS lane cannot complete the page.

## 4. Tasks

| Task | What it checks |
| --- | --- |
| `static_article` | 50 ordered `Item`/`Value` pairs; the script decoy must not appear. The oracle does not check the title or links. |
| `js_list` | 30 SKU cards rendered by JavaScript after an API fetch |
| `pagination` | 5 server-rendered pages, 100 unique row IDs |
| `table` | 100 rows by 6 columns |
| `asset_heavy` | The page has 20 images, 2 stylesheets, a web font, and 20 JavaScript-rendered headlines. The oracle checks only `Headline 1` to `Headline 20` in order. |

The fixture server records every request and response body size. Correctness is
checked before latency counts. A failed run counts as a failure.

## 5. Run

```sh
uv run --locked python benchmarks/scraping/scrape_compare.py \
  --samples 3 --warmups 1 \
  --output benchmarks/scraping/results-openbrowser-n3.json
```

The published lane uses five scored samples with exact oracles and interleaved
order. It reports an observed run. For a distributional or confidence-interval
claim, use `--samples 30` and report the interval with the sample count.

Use `--interleave` to alternate arm order for each sample. This mode starts each
arm once and keeps it running until the task set finishes. Use
`--raw-jsonl <path>` to write a run record and one record per measured sample.
Warmup samples are not included in the JSONL file. The summary JSON remains at
`--output`.


### 5.1. Native all-interface resource rerun

The resource lane needs the native wheel entry and the Playwright headless
shell. Build the wheel from a clean checkout of the measured product commit
`4d75f8d454afbf6381d32b80cc890ce776cb2b8c`, verify it, and install it in a
clean virtual environment. Run the harness from the evidence or docs checkout,
and pass the product commit explicitly. Do not use `git rev-parse HEAD` for the
product identity unless `HEAD` is that product commit.

```sh
OPENBROWSER_BUILD_NATIVE=1 uv build --wheel --out-dir /tmp/ob-native-wheel-dist
CHROME="$HOME/Library/Caches/ms-playwright/chromium-1255/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
HEADLESS_SHELL="$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell"
uv venv /tmp/ob-native-venv --python 3.12
uv pip install --python /tmp/ob-native-venv/bin/python /tmp/ob-native-wheel-dist/*.whl
# The verifier compares the wheel with the package source. Build output under the package would be treated as source.
mv src/openbrowser/native_client/rust/target /tmp/ob-native-rust-target
PYTHONPATH=. uv run --locked python scripts/ci/verify_native_wheel.py \
  --wheel /tmp/ob-native-wheel-dist/*.whl \
  --expected-package src/openbrowser \
  --output /tmp/native-wheel-verification.json
```

Run all seven arms with the native wheel entry, then build the scoreboard:

```sh
export CHROME_BIN="$CHROME"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="$("$CHROME" --version)"
export PWTEST_SOCKETS_DIR=/tmp/pw-sockets-native
export OPENBROWSER_SOURCE_COMMIT="4d75f8d454afbf6381d32b80cc890ce776cb2b8c"
PYTHONPATH=. /tmp/ob-native-venv/bin/python -m benchmarks.scraping.resource_compare \
  --samples 5 --warmups 1 \
  --tasks static_article pagination table js_list asset_heavy \
  --arms openbrowser-full openbrowser-lightweight openbrowser-no-render \
    firecrawl-local lightpanda playwright-cli playwright-mcp \
  --chrome "$CHROME" \
  --ob-native-bin /tmp/ob-native-venv/bin/openbrowser-ai \
  --ob-native-browser "$HEADLESS_SHELL" \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --lightpanda-bin "$HOME/.cache/openbrowser-lightpanda-bench/lightpanda" \
  --output benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.json \
  --raw-jsonl benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.jsonl

uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.json \
  --output benchmarks/scraping/results/results-scraping-resources-all-arms-native-scoreboard.json

PYTHONPATH=. uv run --locked python -m benchmarks.scraping.lightpanda_strict_resource \
  --samples 5 --warmups 1 \
  --lightpanda-bin "$HOME/.cache/openbrowser-lightpanda-bench/lightpanda" \
  --output benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-n5.json

uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.json \
  --strict-lightpanda benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-n5.json \
  --output benchmarks/scraping/results/results-scraping-resources-all-arms-strict-scoreboard.json
```

Use the same wheel and pins for the latency rerun with
`benchmarks.scraping.scrape_compare`, `--interleave`, and the same `--samples`,
`--warmups`, `--tasks`, `--arms`, `--firecrawl-bin`, and `--lightpanda-bin`
values. Use `--raw-jsonl` to retain all 175 latency rows. The resource
scoreboard builder does not accept a partial resource cohort.

## 6. Batch harness

```sh
uv run --locked python benchmarks/scraping/batch_firecrawl_compare.py \
  --samples 10 --warmups 1 --concurrency 5 \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --output /tmp/openbrowser-batch-firecrawl-results.json
```

The batch comparison serves five deterministic pages with 20 rows each. The
OpenBrowser `openbrowser-http-batch` arm checks 100 unique row IDs; the
`firecrawl-local-batch` arm checks the 100 ordered names as a set. The harness
reports latency, request count, and output bytes.

## 7. Firecrawl lane reference procedure

*This section keeps the install, fairness, and oracle rules for the Firecrawl Local lane. Current results are in sections 2.4 and 2.5.*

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
  --arms openbrowser-full openbrowser-lightweight firecrawl-local \
  --samples 10 --warmups 1 \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --chrome "$CHROME" \
  --output benchmarks/scraping/results-firecrawl-local.json

uv run --locked python benchmarks/scraping/scrape_compare.py \
  --arms openbrowser-full openbrowser-lightweight firecrawl-local \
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

- One browser binary for both arms when the artifact records it. `--chrome`
  sets `BrowserProfile.executable_path` for OpenBrowser and
  `FIRECRAWL_CHROME_PATH` for Firecrawl Local. The retained artifact records
  `chrome_path: null` and `chrome_version: ""` for this older lane, so this
  document does not claim a recorded same-binary match for it.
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
| `static_article` | All `Item 0` to `Item 49` in order, script decoy absent | Same |
| `js_list` | Exact ordered sequence of 30 rendered name plus price pairs, and exactly 30 `Product` matches. Markdown drops `data-sku`, so the card order and count are the proof | 30 `SKU-000` to `SKU-029` rows |
| `pagination` | Complete ordered 100 row names across five pages | Complete ordered 100 row IDs across five pages |
| `table` | Exact ordered 100 by 6 cell matrix | Exact ordered 100 by 6 cell matrix including every row ID |
| `asset_heavy` | `Headline 1` to `Headline 20` in order, each exactly once | Same |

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
- The CLI example uses three samples. The published lane uses five, which is a
  smoke baseline. Use 30 or more before claiming a statistically meaningful
  difference.
- The HTTP path strips scripts before extraction. A browser page with a
  trivial script but substantial server text correctly uses the HTTP path.
- In the latency lane and browser fallback, `no-render` still runs Blink layout
  internally. It disables screenshots and visual-only actions while Blink layout
  continues. The measured resource `no-render` rows use native HTTP and QuickJS,
  so their memory does not include Blink. Do not claim Lightpanda-level memory
  or startup for a browser-backed no-render run.
- The latency lane does not measure peak RSS or CPU. Use the
  resource lane for same-surface memory and CPU and the MCP memory
  lane for the no-browser path, and state their process boundaries before
  comparing them.
