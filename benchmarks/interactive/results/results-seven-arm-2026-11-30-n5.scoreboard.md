# Seven-interface scoreboard, 2026-11-30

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

Cold: 210 collected rows and 175 scored latency and resource observations. Warm: 168 collected and 140 scored. Each lane collects six samples per task and arm and scores samples 1 through 5 after discarding sample 0. Arms rotate between samples. The harness was configured with pinned Chrome for Testing `159.0.8154.6`, revision 1255. Per-row browser identity is recorded where the adapter exposes it; the native OpenBrowser receipts and Playwright rows record the pinned browser, while three adapter rows do not emit a browser version.

The four lanes ran in one frozen cohort on the shipped wheel `0.1.61.dev359+gc8be2a777` (product source `6102a7c83`, harness freeze `c8be2a777`; native entry `e8795ea5`, app payload `cff8af5d` byte-equal to the measured dev354 wheel, pins `4406be4c`). Every scored row passed its exact oracle and keychain check. Resource rows additionally passed the resource gate, and their lane terminals record cleanup, provenance, and source binding; the latency lanes do not emit a separate engine or cleanup terminal. No row needed a lower-bound exception; CPU remains a sampled lower bound.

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

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1495.280 / 1535.425 | 1145.772 / 1198.810 | 4226.875 / 4433.813 | 461.963 / 476.475 | 439.276 / 482.759 | 1735.569 / 1764.328 | 921.227 / 939.570 |
| `modal` | 2092.845 / 2233.295 | 1471.825 / 1719.897 | 3490.874 / 3560.948 | 621.172 / 651.356 | 595.613 / 680.585 | 1733.238 / 2003.497 | 856.606 / 881.472 |
| `download` | 1464.773 / 1517.536 | 1151.141 / 1177.669 | 1482.750 / 1645.263 | 746.411 / 763.082 | 731.270 / 746.666 | 1796.297 / 1849.098 | 948.236 / 972.632 |
| `tabs` | 1389.007 / 1437.923 | 826.491 / 837.197 | 2289.491 / 2463.733 | 470.649 / 480.801 | 465.194 / 480.092 | 1525.242 / 1567.904 | 680.444 / 717.295 |
| `auth` | 2410.234 / 2518.528 | 2503.483 / 2578.157 | 3584.669 / 3768.579 | 835.972 / 859.337 | 828.071 / 880.687 | 2989.625 / 3244.951 | 1081.646 / 1148.792 |

### 2.2. Warm

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 546.009 / 557.283 | 599.297 / 645.297 | 3507.105 / 3516.671 | 78.783 / 107.425 | 57.726 / 72.305 | 621.142 / 653.565 | 387.865 / 420.288 |
| `modal` | 1198.918 / 1225.681 | 764.426 / 1311.409 | 2753.674 / 2765.004 | 219.650 / 230.390 | 195.709 / 195.944 | 564.663 / 583.007 | 318.381 / 340.876 |
| `download` | 445.496 / 568.550 | 630.930 / 693.105 | 785.505 / 795.712 | 366.225 / 371.716 | 327.400 / 332.928 | 669.702 / 756.731 | 384.386 / 413.936 |
| `tabs` | 461.262 / 518.612 | 294.632 / 375.579 | 1501.151 / 1507.204 | 114.419 / 133.880 | 75.821 / 103.978 | 402.005 / 446.572 | 164.300 / 191.659 |

## 3. Memory and CPU

### 3.1. Cold native child footprint (MiB)

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 549.8 | 611.2 | 491.2 | 128.0 | 129.7 | 556.4 | 462.3 |
| `modal` | 538.3 | 613.6 | 494.0 | 126.6 | 128.1 | 530.1 | 446.8 |
| `download` | 533.2 | 487.7 | 480.4 | 119.3 | 119.4 | 515.0 | 436.5 |
| `tabs` | 543.8 | 507.0 | 499.2 | 122.9 | 122.8 | 539.8 | 452.9 |
| `auth` | 539.0 | 614.6 | 484.1 | 123.6 | 117.7 | 538.1 | 446.4 |

### 3.2. Cold native child-tree RSS (MiB)

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1290.6 | 1270.2 | 855.6 | 512.2 | 513.0 | 920.4 | 806.5 |
| `modal` | 1293.8 | 1277.9 | 837.1 | 512.1 | 513.2 | 905.9 | 793.6 |
| `download` | 1272.9 | 1059.9 | 823.2 | 498.9 | 499.0 | 878.0 | 771.5 |
| `tabs` | 1288.8 | 1037.6 | 855.9 | 509.9 | 507.2 | 897.0 | 785.6 |
| `auth` | 1286.6 | 1270.8 | 812.9 | 508.5 | 484.3 | 907.5 | 800.7 |

### 3.3. Cold sampled native child CPU (seconds)

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 1.757 | 1.799 | 1.986 | 0.674 | 0.701 | 2.070 | 1.248 |
| `modal` | 1.755 | 1.697 | 1.908 | 0.635 | 0.664 | 2.008 | 1.132 |
| `download` | 1.633 | 1.421 | 1.602 | 0.626 | 0.692 | 1.824 | 1.093 |
| `tabs` | 1.758 | 1.397 | 1.723 | 0.631 | 0.664 | 2.030 | 1.185 |
| `auth` | 3.122 | 2.864 | 3.062 | 1.172 | 1.172 | 3.879 | 1.945 |

### 3.4. Warm native child footprint (MiB)

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 474.2 | 557.8 | 480.6 | 133.2 | 134.2 | 546.6 | 461.2 |
| `modal` | 461.9 | 547.8 | 482.2 | 127.2 | 128.0 | 536.1 | 446.0 |
| `download` | 454.0 | 523.7 | 471.5 | 126.6 | 128.5 | 525.6 | 447.0 |
| `tabs` | 474.8 | 555.4 | 488.8 | 129.5 | 129.9 | 531.5 | 462.8 |

### 3.5. Warm process-tree RSS (MiB)

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 861.1 | 1090.5 | 681.3 | 488.6 | 489.7 | 826.5 | 710.3 |
| `modal` | 856.1 | 1016.6 | 690.1 | 488.2 | 486.5 | 809.1 | 701.5 |
| `download` | 851.7 | 962.7 | 663.8 | 480.7 | 482.7 | 792.1 | 696.2 |
| `tabs` | 848.2 | 1000.4 | 663.9 | 483.6 | 485.7 | 807.5 | 692.3 |

### 3.6. Warm observed task CPU (seconds)

| Task | agent-browser CLI | browser-use CLI | Chrome DevTools MCP | OpenBrowser CLI | OpenBrowser MCP | Playwright CLI | Playwright MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 0.249 | 0.381 | 0.435 | 0.097 | 0.089 | 0.482 | 0.272 |
| `modal` | 0.127 | 0.284 | 0.191 | 0.052 | 0.053 | 0.297 | 0.127 |
| `download` | 0.086 | 0.223 | 0.132 | 0.047 | 0.048 | 0.276 | 0.111 |
| `tabs` | 0.186 | 0.346 | 0.230 | 0.086 | 0.085 | 0.362 | 0.182 |

## 4. Raw artifacts

- [Cold latency](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-2026-11-30-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-2026-11-30-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-2026-11-30-n5.provenance.json)
- [Cold resources](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-2026-11-30-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-2026-11-30-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-2026-11-30-n5.provenance.json)
- [Warm latency](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-2026-11-30-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-2026-11-30-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-2026-11-30-n5.provenance.json)
- [Warm resources](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-2026-11-30-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-2026-11-30-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-2026-11-30-n5.provenance.json)
