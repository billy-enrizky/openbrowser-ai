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

Cohort last updated: December 10, 2026. Latest comparator smoke: December 11, 2026.

Current scraping lanes use OpenBrowser `0.1.121`. The latency lane runs the Python `scrape_page` source path. The resource lane runs the native wheel built from that source. Scraping comparators are Firecrawl Local `0.1.1`, Lightpanda `1.0.7`, Playwright CLI `0.1.26`, and Playwright MCP `0.0.87`. The render path uses QuickJS `0.15.0`.

Every Chromium-based latency arm uses Chrome for Testing `159.0.8154.59`, revision 1739869. The OpenBrowser resource fallback uses the Playwright headless shell at the same version. Firecrawl Local and both Playwright resource arms use Chrome for Testing.

The benchmark runs the published `0.1.121` native wheel for resources and the byte-identical source package for latency. Both share one application digest. Raw artifacts preserve the measured version strings and the pinned release commit `14f22359`.

The OpenBrowser resource rows use native HTTP for the three static tasks. The two JavaScript tasks use the embedded QuickJS DOM. Unsupported pages use the pinned Playwright headless shell `159.0.8154.59` as the fallback.

## 1. How to read these numbers

- Lower latency and lower memory are better.
- Latency is in milliseconds. Memory is service-tree RSS in MiB for arms that declare a service root.
- The harness samples the tree of each service root it declares. When an arm declares none, published RSS uses the cumulative child maximum and published CPU uses the live-tree fallback. The strict child audit is in section 2.2.
- A service root is the process whose tree the sampler records.
- Service-tree RSS sums the RSS of the service root and its descendants.
- The controller owns the sampler, fixture server, and oracle. It stays outside every service tree.
- The live-tree fallback measures the sampled process tree and includes controller work.
- A child maximum is the peak RSS of short-lived child processes.
- The strict child audit samples one Lightpanda child tree every 1 ms and excludes the controller.
- The scraping latency lane uses N=10 per arm and task after two warmups.
- The scraping resource lane uses N=5 after one warmup.
- The latency and resource lanes are separate runs from the 2026-12-10 scraping cohort.
- The harness uses no AWS or cloud browser.

## 2. Current results

The latency table lists the interfaces measured in the cohort. Bold marks the lowest p50 in a row. Each cell also lists p95.

The [comparison page](https://docs.openbrowser.me/comparison) shows all seven arms and uses a green background for the lower p50 or resource median. Its latency tabs use interleaved arm order. Its resource tabs use sequential arm blocks.

### 2.1. Scraping latency

Each cell is p50 / p95 task time in milliseconds. Seven arms, five tasks, ten scored samples after two warmup runs, interleaved.

All 350 measured samples passed the complete ordered oracles. The lane ran on OpenBrowser `0.1.121`.

| Task | OpenBrowser full | OpenBrowser lightweight | OpenBrowser no-render | Firecrawl Local | Lightpanda | Playwright MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | 1.184 / 1.735 | **1.138 / 1.386** | 1.377 / 2.009 | 2.166 / 3.643 | 193.549 / 245.620 | 12.671 / 18.967 | 181.235 / 195.861 |
| `pagination` | 3.712 / 5.000 | **3.647 / 6.430** | 4.351 / 7.674 | 7.019 / 11.724 | 1092.715 / 1188.916 | 245.008 / 272.913 | 409.135 / 442.249 |
| `table` | 1.558 / 1.944 | **1.544 / 1.900** | 1.720 / 2.411 | 4.052 / 5.844 | 217.774 / 252.037 | 21.423 / 24.259 | 195.637 / 243.311 |
| `js_list` | **16.937 / 33.854** | 17.685 / 25.676 | 21.815 / 29.499 | 578.994 / 639.876 | 198.713 / 264.241 | 35.481 / 51.186 | 208.235 / 245.794 |
| `asset_heavy` | 23.470 / 28.915 | 20.678 / 24.584 | **18.855 / 35.075** | 599.410 / 617.371 | 208.119 / 256.427 | 33.447 / 57.526 | 204.898 / 217.122 |

OpenBrowser uses the namespace `scrape_page` helper with automatic HTTP or browser selection. Playwright uses its scripted MCP and CLI interfaces. Firecrawl Local uses its local service. Lightpanda uses its own engine.

All Chromium-based latency paths use Chrome for Testing `159.0.8154.59`, revision 1739869. Lightpanda uses its own engine. Persistent-session arms start before timing. Lightpanda starts a fresh process per fetch inside the timed interval, so pagination includes five process startups.

HTTP handles the static article, pagination, and table tasks. The browser handles the JavaScript list and asset-heavy tasks. Playwright uses Chrome for every task.

All 60 p50 groups and 60 p95 groups are wins. OpenBrowser wins 598 of 600 paired samples. Each OpenBrowser mode wins at least 48 of 50 pairs against each of Firecrawl Local, Playwright MCP, Lightpanda, and Playwright CLI. The two pair losses are `openbrowser-no-render` against Playwright MCP on `asset_heavy` sample 2 (`35.075` against `28.474 ms`) and on `js_list` sample 6 (`29.499` against `27.488 ms`).

Host load was 5.805, 5.962, and 6.232 at lane start and 5.509, 6.022, and 6.245 at the end. Interleaving rotates arm order so slow host-load changes affect all arms. The raw run record pins the browser, comparator binaries, cleanup proof, and source commit.

`asset_heavy` contains 20 images, 2 stylesheets, a web font, and 20 JavaScript-rendered headlines. Its oracle checks only the 20 headlines. The OpenBrowser full mode averaged 24.0 requests, lightweight 3.0, and no-render 1.0. Firecrawl Local and both Playwright arms averaged 24.0. The table measures task completion under each configured render policy. It makes no claim of equal subresource loading.

Raw observations:

- [results-scraping-latency-seven-arm-ob121-2026-12-10.json](results/results-scraping-latency-seven-arm-ob121-2026-12-10.json)
- [results-scraping-latency-seven-arm-ob121-2026-12-10.jsonl](results/results-scraping-latency-seven-arm-ob121-2026-12-10.jsonl)

### 2.2. Scraping resource lane

This lane measures each interface's service process tree where declared on OpenBrowser `0.1.121`. Lightpanda uses its child maximum.

The OpenBrowser render modes run in the native scrape worker. Static HTTP work stays in that process. Supported JavaScript pages run in the embedded QuickJS DOM.

Unsupported pages use the browser fallback to the pinned Playwright headless shell `159.0.8154.59`. The QuickJS lane caps memory at 64 MiB and the script deadline at 5 seconds. It also caps the script count at 256, the timer count at 1,024, and an inner-HTML fragment at 4 MiB.

Any limit failure, script error, or unsatisfied readiness selector uses the browser fallback. The browser fallback command arguments are `--use-mock-keychain --single-process --no-zygote --disable-dev-shm-usage --disable-gpu --js-flags=--jitless --max-connections-per-host=1`.

Playwright keeps its session process. The benchmark controller keeps the sampler, fixture server, and oracle. Service-tree cells exclude the controller.

The OpenBrowser resource fallback uses the Playwright headless shell with `--single-process`. Single-process Chromium removes site isolation. The benchmark uses this configuration only for guarded, scripted work. Firecrawl Local and both Playwright resource arms use Chrome for Testing `159.0.8154.59`.

Lightpanda declares no service root. Its published CPU cell is the live-tree fallback, which includes controller work. The strict child audit below separates the controller from Lightpanda.

The published scoreboard uses the declared method fields. OpenBrowser, Firecrawl Local, and Playwright use service-tree RSS and CPU. Lightpanda uses cumulative child maximum RSS and live-tree CPU fallback.

Under those fields OpenBrowser wins 180 of 180 published comparisons, with 0 losses, 0 unknowns, and 0 validation errors. Against each other arm the scoreboard contains 45 comparisons: 45 against Firecrawl Local, 45 against Lightpanda, 45 against Playwright CLI, and 45 against Playwright MCP. Against Playwright combined, all 90 comparisons win.

Every one of the 175 resource rows passed its exact oracle. Every group is 5/5, and cleanup completed. The resource report recorded host load 3.463, 4.595, and 4.769 at report time. A per-sample audit shows every OpenBrowser sample was below every corresponding other-arm sample under the published fields.

A resource comparison is one OpenBrowser mode, one task, one comparator arm, and one metric. The 180 published comparisons are 3 modes, 5 tasks, 4 comparator arms, and 3 metrics. The metrics are median RSS, maximum RSS, and median CPU.

The 180 comparisons span two engine classes. The native HTTP path covers the three static tasks. The QuickJS DOM covers `js_list` and `asset_heavy` for all three OpenBrowser modes.

The three OpenBrowser resource columns execute the same HTTP/QuickJS path on these five fixtures. Collapsing those labels gives 60 of 60 unique-path comparisons.

OpenBrowser service-tree RSS spans a `2.891 MiB` task median to a `6.000 MiB` sample maximum. OpenBrowser service-tree CPU is `0.291` to `2.275 ms` median. Firecrawl Local service-tree RSS spans a `13.422 MiB` task median to a `1,919.312 MiB` sample maximum. Playwright MCP service-tree RSS spans a `773.234 MiB` task median to a `973.359 MiB` sample maximum. Playwright CLI service-tree RSS spans a `786.766 MiB` task median to a `918.438 MiB` sample maximum.

**Strict child boundary.** Lightpanda's published RSS is a cumulative `RUSAGE_CHILDREN` high-water mark. Its published CPU is the live-tree fallback, which includes controller work.

The main resource sampler samples every 50 ms. Its CPU column is a sampled lower bound. A separate same-fixture audit samples each Lightpanda child process tree every 1 ms and reads CPU from `RUSAGE_CHILDREN`.

The strict audit measured `25.094` to `27.312 MiB` median RSS across the five tasks, with a `27.328 MiB` sample maximum, and `16.060` to `81.745 ms` median CPU. The published Lightpanda RSS is `210.000 MiB`. The strict scoreboard substitutes only the 45 Lightpanda comparisons with the 1 ms child audit. It marks them with `strict_substituted: true`. It keeps the other 135 comparisons and every OpenBrowser value from the main run. Under that strict substitution OpenBrowser also wins 180 of 180 comparisons, with 0 losses, 0 unknowns, and 0 validation errors.

Raw data:

- [results-scraping-resources-seven-arm-ob121-2026-12-10.json](results/results-scraping-resources-seven-arm-ob121-2026-12-10.json)
- [results-scraping-resources-seven-arm-ob121-2026-12-10.jsonl](results/results-scraping-resources-seven-arm-ob121-2026-12-10.jsonl)
- [results-scraping-resources-all-arms-scoreboard-ob121-2026-12-10.json](results/results-scraping-resources-all-arms-scoreboard-ob121-2026-12-10.json)
- [results-scraping-resources-lightpanda-strict-ob121-2026-12-10-n5.json](results/results-scraping-resources-lightpanda-strict-ob121-2026-12-10-n5.json)
- [results-scraping-resources-all-arms-strict-scoreboard-ob121-2026-12-10.json](results/results-scraping-resources-all-arms-strict-scoreboard-ob121-2026-12-10.json)

### 2.3. Latest-version resource sweep, 2026-12-10

This sweep reruns the five scraping tasks with OpenBrowser 0.1.103 native,
Firecrawl Local 0.1.1, Lightpanda 1.0.7, Playwright CLI 0.1.26, and Playwright
MCP 0.0.87 on Chrome for Testing 159.0.8154.59. The section 2.1 and 2.2 tables
are the 0.1.121 cohort and stay unchanged.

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
`results-scraping-resources-lightpanda-strict-ob121-2026-12-10-n5.json`, and the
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
Firecrawl Local `0.1.1`, Lightpanda `1.0.7`, Playwright CLI `0.1.26`, and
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

Lightpanda 1.0.8 is the latest release. A two-arm smoke reran the five scraping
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

The full 0.1.121 cohort tables in sections 2.1 and 2.2 remain pinned to
Lightpanda 1.0.7. The next full cohort should use 1.0.8. Raw data:
[results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.json](results/results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.json)
and
[results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.jsonl](results/results-scraping-lightpanda-1.0.8-smoke-ob125-2026-12-11.jsonl).

## 3. Arms

| Arm | Resource-lane engine | Render mode |
| --- | --- | --- |
| `firecrawl-local` | Firecrawl Local 0.1.1, `waitFor: 1` on `asset_heavy` only | service-managed |
| `lightpanda` | Lightpanda 1.0.8 | no-render |
| `openbrowser-full` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 1255 fallback, `engine=auto` | full |
| `openbrowser-lightweight` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 1255 fallback, `engine=auto` | lightweight |
| `openbrowser-no-render` | Native scrape worker: native HTTP for static tasks, QuickJS 0.15.0 DOM for supported JavaScript, Playwright headless shell 1255 fallback, `engine=auto` | no-render |
| `playwright-cli` | Pinned Playwright CLI, Chrome for Testing 1255 | full |
| `playwright-mcp` | Pinned Playwright MCP, Chrome for Testing 1255 | full |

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

## 5. Run

Run every command from the repository root. Install Firecrawl Local 0.1.1 as shown in section 7.1. Install Lightpanda 1.0.7, Playwright CLI 0.1.26, Playwright MCP 0.0.87, and Chrome for Testing revision 1739869 before the resource run.

```sh
uv run --locked python benchmarks/scraping/scrape_compare.py \
  --samples 3 --warmups 1 \
  --output benchmarks/scraping/results-openbrowser-n3.json
```

The example above is an OpenBrowser-only smoke test. The published latency lane uses `--samples 10 --warmups 2 --interleave` with all seven arms. The resource lane uses five scored samples after one warmup.

Use `--interleave` to alternate arm order for each sample. This mode starts each arm once and keeps it running until the task set finishes.

Use `--raw-jsonl PATH` to write a run record and one record per measured sample. Warmup samples are not included in the JSONL file. The summary JSON remains at `--output`.

Run all seven resource arms with the native wheel entry:

```sh
OPENBROWSER_BUILD_NATIVE=1 uv build --wheel --out-dir /tmp/ob-native-wheel-dist
CHROME="$HOME/Library/Caches/ms-playwright/chromium-1255/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
HEADLESS_SHELL="$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell"
uv venv /tmp/ob-native-venv --python 3.12
uv pip install --python /tmp/ob-native-venv/bin/python /tmp/ob-native-wheel-dist/*.whl
```

Run the next block in the same shell because it uses `CHROME` and `HEADLESS_SHELL`.

```sh
export CHROME_BIN="$CHROME"
export PLAYWRIGHT_BENCH_BROWSER_VERSION="$("$CHROME" --version)"
export PWTEST_SOCKETS_DIR=/tmp/pw-sockets-native
export OPENBROWSER_SOURCE_COMMIT=14f22359e46642ebe09b2f3efa8cc576ffdad291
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
  --output benchmarks/scraping/results/results-scraping-resources-seven-arm-ob121-2026-12-10.json \
  --raw-jsonl benchmarks/scraping/results/results-scraping-resources-seven-arm-ob121-2026-12-10.jsonl
```

Build the scoreboards:

```sh
uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input benchmarks/scraping/results/results-scraping-resources-seven-arm-ob121-2026-12-10.json \
  --output benchmarks/scraping/results/results-scraping-resources-all-arms-scoreboard-ob121-2026-12-10.json

PYTHONPATH=. uv run --locked python -m benchmarks.scraping.lightpanda_strict_resource \
  --samples 5 --warmups 1 \
  --lightpanda-bin "$HOME/.cache/openbrowser-lightpanda-bench/lightpanda" \
  --output benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-ob121-2026-12-10-n5.json

uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input benchmarks/scraping/results/results-scraping-resources-seven-arm-ob121-2026-12-10.json \
  --strict-lightpanda benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-ob121-2026-12-10-n5.json \
  --output benchmarks/scraping/results/results-scraping-resources-all-arms-strict-scoreboard-ob121-2026-12-10.json
```

## 6. Batch harness

This separate harness compares OpenBrowser HTTP batch scraping with Firecrawl Local batch scraping at concurrency 5. Its result is separate from the seven-arm table above. It writes JSON to the path passed with `--output`.

```sh
uv run --locked python benchmarks/scraping/batch_firecrawl_compare.py \
  --samples 10 --warmups 1 --concurrency 5 \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --output /tmp/openbrowser-batch-firecrawl-results.json
```

### 6.1. 100-page batch proof

This lane compares OpenBrowser HTTP batch scraping with Playwright CLI on 100 deterministic pagination pages and 2,000 ordered rows. Both arms must return the exact ordered row IDs on every sample. OpenBrowser uses `scrape_pages` at concurrency 5. Playwright CLI follows the fixture next links on one warmed session. Ten samples per arm are interleaved.

```sh
uv run --locked python benchmarks/scraping/batch_100_page_compare.py --samples 10
```

On 2026-12-11 with OpenBrowser 0.1.128 and Playwright CLI 0.1.26:

| Arm | p50 | p95 | Samples | Exact-oracle passes |
| --- | ---: | ---: | ---: | ---: |
| OpenBrowser HTTP batch | 46.971 ms | 60.631 ms | 10 | 10/10 |
| Playwright CLI | 5,414.368 ms | 7,951.815 ms | 10 | 10/10 |

The paired p50 speedup is `115.27x` with a 95 percent bootstrap confidence interval of `110.944x` to `145.734x`. Host load was 15.950, 7.075, and 5.855 at lane start and 8.114, 6.486, and 5.722 at the end.

This is a separate 100-page lane. It does not replace the seven-arm static-article numbers in section 2.1 or the published 0.1.121 cohort. Raw artifact: [results-scraping-batch-100p-ob128-2026-12-11.json](results/results-scraping-batch-100p-ob128-2026-12-11.json).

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
