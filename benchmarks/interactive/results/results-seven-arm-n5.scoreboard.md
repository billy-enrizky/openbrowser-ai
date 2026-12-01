# Seven-interface scoreboard

<!-- toc:start -->
## Contents

- [1. Scope](#1-scope)
- [2. Time](#2-time)
  - [2.1. Cold](#21-cold)
  - [2.2. Warm](#22-warm)
- [3. Memory and CPU](#3-memory-and-cpu)
  - [3.1. Cold native child footprint (MiB)](#31-cold-native-child-footprint-mib)
  - [3.2. Cold native child-tree RSS (MiB)](#32-cold-native-child-tree-rss-mib)
  - [3.3. Cold sampled native child CPU (seconds)](#33-cold-sampled-native-child-cpu-seconds)
  - [3.4. Warm native child footprint (MiB)](#34-warm-native-child-footprint-mib)
  - [3.5. Warm process-tree RSS (MiB)](#35-warm-process-tree-rss-mib)
  - [3.6. Warm observed task CPU (seconds)](#36-warm-observed-task-cpu-seconds)
- [4. Raw artifacts](#4-raw-artifacts)

<!-- toc:end -->

## 1. Scope

Cold: 210 collected rows and 175 scored latency and resource observations. Warm: 168 collected and 140 scored. Each lane collects six samples per task and arm and scores samples 1 through 5 after discarding sample 0. Arms rotate between samples. The harness was configured with pinned Chrome for Testing `159.0.8154.6`, revision 1255. Per-row browser identity is recorded where the adapter exposes it; the native OpenBrowser receipts and Playwright rows record the pinned browser, while three adapter rows leave the browser version empty.

The four lanes ran in one frozen cohort on OpenBrowser `0.1.61`. Every scored row passed its exact oracle and keychain check. Resource rows additionally passed the resource gate, and their lane terminals record cleanup, provenance, and source binding; the latency lanes report task time and correctness. No row needed a lower-bound exception; CPU remains a sampled lower bound.

Time, memory, and CPU: lower is better. Native task time excludes external metadata validation and teardown. Cold RSS is sampled peak native child-tree RSS with the worker outside the score; warm RSS is sampled peak process-tree RSS including the worker. Summed RSS can count shared pages more than once. CPU is a sampled lower bound; cold uses sampled native child CPU and warm uses the observed task process-tree CPU delta. With five scored samples the harness p95 equals the maximum.

| Lane | Median time wins | p95 time wins | Median footprint wins | Median RSS wins | Median CPU wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold (5 tasks x 2 OpenBrowser x 5 other) | 50 / 50 | 50 / 50 | 50 / 50 | 50 / 50 | 50 / 50 |
| Warm (4 tasks x 2 OpenBrowser x 5 other) | 40 / 40 | 40 / 40 | 40 / 40 | 40 / 40 | 40 / 40 |
| **Combined** | **90 / 90** | **90 / 90** | **90 / 90** | **90 / 90** | **90 / 90** |

Both OpenBrowser surfaces also win all 90 of 90 maximum footprint, 90 of 90 maximum RSS, and 90 of 90 maximum CPU groups. Pairs: 250/250 cold latency, 200/200 warm latency, 1,350/1,350 resource pairs (450 footprint, 450 RSS, 450 CPU). Head-to-head time: cold OpenBrowser MCP lower in 16 of 25 pairs; warm MCP lower in 20 of 20.

## 2. Time

Median / p95 milliseconds.

### 2.1. Cold

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | browser-use CLI | agent-browser CLI | Playwright CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">439.276 / 482.759</strong> | 461.963 / 476.475 | 921.227 / 939.570 | 1145.772 / 1198.810 | 1495.280 / 1535.425 | 1735.569 / 1764.328 | 4226.875 / 4433.813 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">595.613 / 680.585</strong> | 621.172 / 651.356 | 856.606 / 881.472 | 1471.825 / 1719.897 | 2092.845 / 2233.295 | 1733.238 / 2003.497 | 3490.874 / 3560.948 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">731.270 / 746.666</strong> | 746.411 / 763.082 | 948.236 / 972.632 | 1151.141 / 1177.669 | 1464.773 / 1517.536 | 1796.297 / 1849.098 | 1482.750 / 1645.263 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">465.194 / 480.092</strong> | 470.649 / 480.801 | 680.444 / 717.295 | 826.491 / 837.197 | 1389.007 / 1437.923 | 1525.242 / 1567.904 | 2289.491 / 2463.733 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">828.071 / 880.687</strong> | 835.972 / 859.337 | 1081.646 / 1148.792 | 2503.483 / 2578.157 | 2410.234 / 2518.528 | 2989.625 / 3244.951 | 3584.669 / 3768.579 |

### 2.2. Warm

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Playwright CLI | browser-use CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">57.726 / 72.305</strong> | 78.783 / 107.425 | 387.865 / 420.288 | 546.009 / 557.283 | 621.142 / 653.565 | 599.297 / 645.297 | 3507.105 / 3516.671 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">195.709 / 195.944</strong> | 219.650 / 230.390 | 318.381 / 340.876 | 1198.918 / 1225.681 | 564.663 / 583.007 | 764.426 / 1311.409 | 2753.674 / 2765.004 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">327.400 / 332.928</strong> | 366.225 / 371.716 | 384.386 / 413.936 | 445.496 / 568.550 | 669.702 / 756.731 | 630.930 / 693.105 | 785.505 / 795.712 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">75.821 / 103.978</strong> | 114.419 / 133.880 | 164.300 / 191.659 | 461.262 / 518.612 | 402.005 / 446.572 | 294.632 / 375.579 | 1501.151 / 1507.204 |

## 3. Memory and CPU

### 3.1. Cold native child footprint (MiB)

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 129.7 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">128.0</strong> | 462.3 | 491.2 | 556.4 | 549.8 | 611.2 |
| `modal` | 128.1 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">126.6</strong> | 446.8 | 494.0 | 530.1 | 538.3 | 613.6 |
| `download` | 119.4 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">119.3</strong> | 436.5 | 480.4 | 515.0 | 533.2 | 487.7 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">122.8</strong> | 122.9 | 452.9 | 499.2 | 539.8 | 543.8 | 507.0 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">117.7</strong> | 123.6 | 446.4 | 484.1 | 538.1 | 539.0 | 614.6 |

### 3.2. Cold native child-tree RSS (MiB)

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | browser-use CLI | agent-browser CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 513.0 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">512.2</strong> | 806.5 | 855.6 | 920.4 | 1270.2 | 1290.6 |
| `modal` | 513.2 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">512.1</strong> | 793.6 | 837.1 | 905.9 | 1277.9 | 1293.8 |
| `download` | 499.0 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">498.9</strong> | 771.5 | 823.2 | 878.0 | 1059.9 | 1272.9 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">507.2</strong> | 509.9 | 785.6 | 855.9 | 897.0 | 1037.6 | 1288.8 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">484.3</strong> | 508.5 | 800.7 | 812.9 | 907.5 | 1270.8 | 1286.6 |

### 3.3. Cold sampled native child CPU (seconds)

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | browser-use CLI | agent-browser CLI | Chrome DevTools MCP | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.674</strong> | 0.701 | 1.248 | 1.799 | 1.757 | 1.986 | 2.070 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.635</strong> | 0.664 | 1.132 | 1.697 | 1.755 | 1.908 | 2.008 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.626</strong> | 0.692 | 1.093 | 1.421 | 1.633 | 1.602 | 1.824 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.631</strong> | 0.664 | 1.185 | 1.397 | 1.758 | 1.723 | 2.030 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.172</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.172</strong> | 1.945 | 2.864 | 3.122 | 3.062 | 3.879 |

### 3.4. Warm native child footprint (MiB)

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | Playwright CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">133.2</strong> | 134.2 | 461.2 | 474.2 | 480.6 | 546.6 | 557.8 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">127.2</strong> | 128.0 | 446.0 | 461.9 | 482.2 | 536.1 | 547.8 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">126.6</strong> | 128.5 | 447.0 | 454.0 | 471.5 | 525.6 | 523.7 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">129.5</strong> | 129.9 | 462.8 | 474.8 | 488.8 | 531.5 | 555.4 |

### 3.5. Warm process-tree RSS (MiB)

| Task | OpenBrowser CLI | OpenBrowser MCP | Chrome DevTools MCP | Playwright MCP | Playwright CLI | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">488.6</strong> | 489.7 | 681.3 | 710.3 | 826.5 | 861.1 | 1090.5 |
| `modal` | 488.2 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">486.5</strong> | 690.1 | 701.5 | 809.1 | 856.1 | 1016.6 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">480.7</strong> | 482.7 | 663.8 | 696.2 | 792.1 | 851.7 | 962.7 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">483.6</strong> | 485.7 | 663.9 | 692.3 | 807.5 | 848.2 | 1000.4 |

### 3.6. Warm observed task CPU (seconds)

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | browser-use CLI | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.097 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.089</strong> | 0.272 | 0.249 | 0.435 | 0.381 | 0.482 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.052</strong> | 0.053 | 0.127 | 0.127 | 0.191 | 0.284 | 0.297 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.047</strong> | 0.048 | 0.111 | 0.086 | 0.132 | 0.223 | 0.276 |
| `tabs` | 0.086 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.085</strong> | 0.182 | 0.186 | 0.230 | 0.346 | 0.362 |

## 4. Raw artifacts

- [Cold latency](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.provenance.json)
- [Cold resources](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.provenance.json)
- [Warm latency](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.provenance.json)
- [Warm resources](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.provenance.json)
