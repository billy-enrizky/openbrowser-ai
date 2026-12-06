# Local scraping benchmark

<!-- toc:start -->
## Contents

- [1. How to read these numbers](#1-how-to-read-these-numbers)
- [2. Current results](#2-current-results)
  - [2.1. Scraping latency](#21-scraping-latency)
  - [2.2. Scraping resource lane](#22-scraping-resource-lane)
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

The benchmark measures OpenBrowser render modes on deterministic local pages. The harness uses no external network, cloud browser, or LLM.

Last updated: December 6, 2026.

Current scraping lanes use measured candidate OpenBrowser `0.1.65.dev12+gdd02d6ef7.d20261206`. The latency lane runs the Python `scrape_page` source path. The resource lane runs the native wheel built from that source. Scraping comparators are Firecrawl Local `0.1.1`, Lightpanda `1.0.7`, Playwright CLI `0.1.25`, and Playwright MCP `0.0.86`. The render path uses QuickJS `0.15.0`.

Every Chromium-based latency arm uses Chrome for Testing `159.0.8154.6`, revision 1255. The OpenBrowser resource fallback uses the Playwright headless shell at the same version. Firecrawl Local and both Playwright resource arms use Chrome for Testing.

The measured candidate is base commit `dd02d6ef758c8e8a802d253a1b1e13ea14cd3817` plus `36a4af65c`, `7bb96ee9e`, `07065c51e`, and `802e2ba16`. The final commit is the run source. Treat the build as an unreleased candidate.

The OpenBrowser resource rows use native HTTP for the three static tasks. The two JavaScript tasks use the embedded QuickJS DOM. Unsupported pages use the pinned Playwright headless shell `159.0.8154.6` as the fallback.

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
- The latency and resource lanes are separate runs from the 2026-12-06 scraping cohort.
- The harness uses no AWS or cloud browser.

## 2. Current results

The latency table lists the interfaces measured in the cohort. Bold marks the lowest p50 in a row. Each cell also lists p95.

The [comparison page](https://docs.openbrowser.me/comparison) shows all seven arms and uses a green background for the lower p50 or resource median. Its latency tabs use interleaved arm order. Its resource tabs use sequential arm blocks.

### 2.1. Scraping latency

Each cell is p50 / p95 task time in milliseconds. Seven arms, five tasks, ten scored samples after two warmup runs, interleaved.

All 350 measured samples passed the complete ordered oracles. The lane ran on measured candidate OpenBrowser `0.1.65.dev12+gdd02d6ef7.d20261206`.

| Task | OpenBrowser full | OpenBrowser lightweight | OpenBrowser no-render | Firecrawl Local | Lightpanda | Playwright MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | **0.860 / 1.023** | 0.911 / 1.245 | 1.118 / 1.331 | 1.724 / 2.351 | 185.254 / 204.390 | 13.098 / 14.932 | 283.355 / 302.063 |
| `pagination` | 3.114 / 3.239 | **3.093 / 3.670** | 3.259 / 4.030 | 5.377 / 6.279 | 784.088 / 831.841 | 229.500 / 236.246 | 447.535 / 475.386 |
| `table` | 1.480 / 1.618 | **1.441 / 1.674** | 1.767 / 2.387 | 3.739 / 5.478 | 153.908 / 165.216 | 20.546 / 24.389 | 211.431 / 222.339 |
| `js_list` | **12.579 / 16.965** | 13.569 / 16.779 | 16.529 / 21.773 | 544.532 / 555.091 | 154.073 / 209.105 | 28.751 / 36.125 | 249.152 / 269.444 |
| `asset_heavy` | 19.321 / 22.876 | **16.410 / 17.219** | 17.338 / 29.002 | 564.201 / 601.739 | 148.551 / 165.323 | 31.804 / 55.117 | 241.790 / 337.897 |

OpenBrowser uses the namespace `scrape_page` helper with automatic HTTP or browser selection. Playwright uses its scripted MCP and CLI interfaces. Firecrawl Local uses its local service. Lightpanda uses its own engine.

All Chromium-based latency paths use Chrome for Testing `159.0.8154.6`, revision 1255. Lightpanda uses its own engine. Persistent-session arms start before timing. Lightpanda starts a fresh process per fetch inside the timed interval, so pagination includes five process startups.

HTTP handles the static article, pagination, and table tasks. The browser handles the JavaScript list and asset-heavy tasks. Playwright uses Chrome for every task.

All 60 p50 groups and 60 p95 groups are wins. OpenBrowser wins 600 of 600 paired samples. Each OpenBrowser mode wins 50 of 50 pairs against each of Firecrawl Local, Playwright MCP, Lightpanda, and Playwright CLI.

Host load was 5.574, 5.243, and 5.289 at 1, 5, and 15 minutes at lane start. It was 5.234, 5.269, and 5.296 at the end. Interleaving rotates arm order so slow load changes affect all arms.

`asset_heavy` contains 20 images, 2 stylesheets, a web font, and 20 JavaScript-rendered headlines. Its oracle checks only the 20 headlines. The OpenBrowser full mode averaged 23.8 requests, lightweight 3.0, and no-render 1.1. Firecrawl Local and both Playwright arms averaged 24.0. The table measures task completion under each configured render policy. It makes no claim of equal subresource loading.

Raw observations:

- [results-scraping-latency-seven-arm-2026-12-06-n10.json](results/results-scraping-latency-seven-arm-2026-12-06-n10.json)
- [results-scraping-latency-seven-arm-2026-12-06-n10.jsonl](results/results-scraping-latency-seven-arm-2026-12-06-n10.jsonl)

### 2.2. Scraping resource lane

This lane measures each interface's service process tree where declared on measured candidate OpenBrowser `0.1.65.dev12+gdd02d6ef7.d20261206`. Lightpanda uses its child maximum.

The OpenBrowser render modes run in the native scrape worker. Static HTTP work stays in that process. Supported JavaScript pages run in the embedded QuickJS DOM.

Unsupported pages use the browser fallback to the pinned Playwright headless shell `159.0.8154.6`. The QuickJS lane caps memory at 64 MiB and the script deadline at 5 seconds. It also caps the script count at 256, the timer count at 1,024, and an inner-HTML fragment at 4 MiB.

Any limit failure, script error, or unsatisfied readiness selector uses the browser fallback. The browser fallback command arguments are `--use-mock-keychain --single-process --no-zygote --disable-dev-shm-usage --disable-gpu --js-flags=--jitless --max-connections-per-host=1`.

Playwright keeps its session process. The benchmark controller keeps the sampler, fixture server, and oracle. Service-tree cells exclude the controller.

The OpenBrowser resource fallback uses the Playwright headless shell with `--single-process`. Single-process Chromium removes site isolation. The benchmark uses this configuration only for guarded, scripted work. Firecrawl Local and both Playwright resource arms use Chrome for Testing `159.0.8154.6`.

Lightpanda declares no service root. Its published CPU cell is the live-tree fallback, which includes controller work. The strict child audit below separates the controller from Lightpanda.

The published scoreboard uses the declared method fields. OpenBrowser, Firecrawl Local, and Playwright use service-tree RSS and CPU. Lightpanda uses cumulative child maximum RSS and live-tree CPU fallback.

Under those fields OpenBrowser wins 180 of 180 published comparisons, with 0 losses, 0 unknowns, and 0 validation errors. Against each other arm the scoreboard contains 45 comparisons: 45 against Firecrawl Local, 45 against Lightpanda, 45 against Playwright CLI, and 45 against Playwright MCP. Against Playwright combined, all 90 comparisons win.

Every one of the 175 resource rows passed its exact oracle. Every group is 5/5, and cleanup completed. A per-sample audit shows every OpenBrowser sample was below every corresponding other-arm sample under the published fields.

A resource comparison is one OpenBrowser mode, one task, one comparator arm, and one metric. The 180 published comparisons are 3 modes, 5 tasks, 4 comparator arms, and 3 metrics. The metrics are median RSS, maximum RSS, and median CPU.

The 180 comparisons span two engine classes. The native HTTP path covers the three static tasks. The QuickJS DOM covers `js_list` and `asset_heavy` for all three OpenBrowser modes.

The three OpenBrowser resource columns execute the same HTTP/QuickJS path on these five fixtures. Collapsing those labels gives 60 of 60 unique-path comparisons.

OpenBrowser service-tree RSS spans a `2.797 MiB` task median to a `6.047 MiB` sample maximum. OpenBrowser service-tree CPU is `0.267` to `2.219 ms` median. Firecrawl Local service-tree RSS spans a `13.453 MiB` task median to a `2,182.422 MiB` sample maximum. Playwright MCP service-tree RSS spans a `766.844 MiB` task median to a `972.297 MiB` sample maximum. Playwright CLI service-tree RSS spans a `780.531 MiB` task median to a `986.094 MiB` sample maximum.

**Strict child boundary.** Lightpanda's published RSS is a cumulative `RUSAGE_CHILDREN` high-water mark. Its published CPU is the live-tree fallback, which includes controller work.

The main resource sampler samples every 50 ms. Its CPU column is a sampled lower bound. A separate same-fixture audit samples each Lightpanda child process tree every 1 ms and reads CPU from `RUSAGE_CHILDREN`.

The strict audit measured `24.922` to `27.062 MiB` median RSS across the five tasks, with a `27.141 MiB` sample maximum, and `15.799` to `80.423 ms` median CPU. The published Lightpanda RSS is `210.172 MiB`. The strict scoreboard substitutes only the 45 Lightpanda comparisons with the 1 ms child audit. It marks them with `strict_substituted: true`. It keeps the other 135 comparisons and every OpenBrowser value from the main run. Under that strict substitution OpenBrowser also wins 180 of 180 comparisons, with 0 losses, 0 unknowns, and 0 validation errors.

Raw data:

- [results-scraping-resources-seven-arm-2026-12-06-n5.json](results/results-scraping-resources-seven-arm-2026-12-06-n5.json)
- [results-scraping-resources-seven-arm-2026-12-06-n5.jsonl](results/results-scraping-resources-seven-arm-2026-12-06-n5.jsonl)
- [results-scraping-resources-all-arms-scoreboard-2026-12-06.json](results/results-scraping-resources-all-arms-scoreboard-2026-12-06.json)
- [results-scraping-resources-lightpanda-strict-2026-12-06-n5.json](results/results-scraping-resources-lightpanda-strict-2026-12-06-n5.json)
- [results-scraping-resources-all-arms-strict-scoreboard-2026-12-06.json](results/results-scraping-resources-all-arms-strict-scoreboard-2026-12-06.json)

## 3. Arms

| Arm | Resource-lane engine | Render mode |
| --- | --- | --- |
| `firecrawl-local` | Firecrawl Local 0.1.1, `waitFor: 1` on `asset_heavy` only | service-managed |
| `lightpanda` | Lightpanda 1.0.7 | no-render |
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

Run every command from the repository root. Install Firecrawl Local 0.1.1 as shown in section 7.1. Install Lightpanda 1.0.7, Playwright CLI 0.1.25, Playwright MCP 0.0.86, and Chrome for Testing revision 1255 before the resource run.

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
export OPENBROWSER_SOURCE_COMMIT=802e2ba1614bac4de11c67c54142b23b1ba008c5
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
  --output benchmarks/scraping/results/results-scraping-resources-seven-arm-2026-12-06-n5.json \
  --raw-jsonl benchmarks/scraping/results/results-scraping-resources-seven-arm-2026-12-06-n5.jsonl
```

Build the scoreboards:

```sh
uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input benchmarks/scraping/results/results-scraping-resources-seven-arm-2026-12-06-n5.json \
  --output benchmarks/scraping/results/results-scraping-resources-all-arms-scoreboard-2026-12-06.json

PYTHONPATH=. uv run --locked python -m benchmarks.scraping.lightpanda_strict_resource \
  --samples 5 --warmups 1 \
  --lightpanda-bin "$HOME/.cache/openbrowser-lightpanda-bench/lightpanda" \
  --output benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-2026-12-06-n5.json

uv run --locked python scripts/build_scraping_resource_scoreboard.py \
  --input benchmarks/scraping/results/results-scraping-resources-seven-arm-2026-12-06-n5.json \
  --strict-lightpanda benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-2026-12-06-n5.json \
  --output benchmarks/scraping/results/results-scraping-resources-all-arms-strict-scoreboard-2026-12-06.json
```

## 6. Batch harness

This separate harness compares OpenBrowser HTTP batch scraping with Firecrawl Local batch scraping at concurrency 5. Its result is separate from the seven-arm table above. It writes JSON to the path passed with `--output`.

```sh
uv run --locked python benchmarks/scraping/batch_firecrawl_compare.py \
  --samples 10 --warmups 1 --concurrency 5 \
  --firecrawl-bin "$HOME/.local/firecrawl-tools/bin/firecrawl-local" \
  --output /tmp/openbrowser-batch-firecrawl-results.json
```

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
