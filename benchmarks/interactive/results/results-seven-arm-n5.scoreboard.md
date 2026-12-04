# Seven-interface scoreboard, 2026-12-03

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

Cold: 210 collected latency and resource observations. Warm: 168 collected latency and resource observations. Each lane collects six samples per task and arm and scores samples 1 through 5 after discarding sample 0. Arms rotate between samples. Chrome for Testing `159.0.8154.6`, revision 1255, is pinned on one machine for all seven interfaces, listed best-first above.

The four lanes ran in one frozen cohort on the rebuilt OpenBrowser `0.1.62` native wheel. Product source is `6a31377fb`, native entry `e8795ea5`, app payload `c1dc53c8`, and wheel SHA-256 `78009b38`. Pins are `4406be4c`. Every scored row passed its exact oracle, keychain check, engine check, resource gate, and cleanup; no lower-bound row was needed.

Time, memory, and CPU: lower is better. Native task time excludes external metadata validation and teardown. RSS is sampled peak native child-tree RSS, with the benchmark worker, controller, and fixture server outside the score. Summed RSS can count shared pages more than once. CPU is a sampled lower bound. With five scored samples the harness p95 equals the maximum.

| Lane | Median time wins | p95 time wins | Median footprint wins | Median RSS wins | Median CPU wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold (5 tasks x 2 OpenBrowser x 5 other) | 50 / 50 | 50 / 50 | 50 / 50 | 50 / 50 | 50 / 50 |
| Warm (4 tasks x 2 OpenBrowser x 5 other) | 40 / 40 | 40 / 40 | 40 / 40 | 40 / 40 | 40 / 40 |
| **Combined** | **90 / 90** | **90 / 90** | **90 / 90** | **90 / 90** | **90 / 90** |

Both OpenBrowser surfaces also win all 90 of 90 maximum footprint, 90 of 90 maximum RSS, and 90 of 90 maximum CPU groups. Pairs: 250/250 cold latency, 200/200 warm latency, and 1,350/1,350 resource pairs (450 footprint, 450 RSS, 450 CPU). Head-to-head time: cold OpenBrowser MCP lower in 15 of 25 pairs; warm MCP lower in 20 of 20.

## 2. Time

Median / p95 milliseconds.

### 2.1. Cold

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | browser-use CLI | agent-browser CLI | Playwright CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 470.221 / 481.341 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">430.933 / 471.262</strong> | 906.020 / 913.547 | 1070.037 / 1079.602 | 1492.485 / 1551.871 | 1631.969 / 1689.844 | 4196.024 / 4217.713 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">608.584 / 618.832</strong> | 610.620 / 631.154 | 849.592 / 872.881 | 1522.506 / 1665.103 | 2164.942 / 2287.374 | 1554.636 / 1592.004 | 3429.168 / 3451.009 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">723.681 / 759.413</strong> | 767.754 / 771.737 | 939.413 / 971.133 | 1123.127 / 1144.614 | 1368.528 / 1681.888 | 1628.137 / 1633.702 | 1424.057 / 1443.706 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">474.988 / 481.010</strong> | 479.386 / 491.082 | 665.436 / 686.255 | 745.973 / 759.570 | 1326.001 / 1451.626 | 1349.055 / 1444.088 | 2140.018 / 2148.233 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">823.918 / 836.386</strong> | 849.647 / 853.626 | 1009.648 / 1030.064 | 2418.271 / 2454.228 | 2307.186 / 2499.032 | 2811.297 / 2911.711 | 3475.894 / 3556.613 |

### 2.2. Warm

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Playwright CLI | browser-use CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">60.356 / 64.742</strong> | 98.370 / 103.082 | 369.738 / 377.308 | 490.627 / 515.939 | 571.605 / 588.652 | 554.041 / 563.336 | 3522.062 / 3536.722 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">195.689 / 200.518</strong> | 238.221 / 245.275 | 312.544 / 323.380 | 1208.406 / 1229.963 | 519.051 / 523.551 | 840.395 / 1258.113 | 2807.536 / 2810.547 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">329.295 / 338.842</strong> | 361.397 / 375.815 | 393.899 / 402.658 | 438.666 / 448.147 | 618.208 / 627.110 | 675.341 / 688.213 | 792.112 / 808.083 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">55.590 / 71.063</strong> | 106.796 / 121.761 | 147.657 / 148.143 | 390.401 / 403.213 | 336.508 / 337.108 | 184.919 / 194.774 | 1505.757 / 1527.929 |

## 3. Memory and CPU

### 3.1. Cold native child footprint (MiB)

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">120.8</strong> | 126.9 | 466.6 | 487.6 | 556.8 | 555.0 | 617.2 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.5</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.5</strong> | 449.1 | 493.6 | 533.3 | 544.7 | 614.0 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">123.7</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">123.7</strong> | 439.3 | 469.2 | 512.5 | 533.5 | 489.5 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">123.9</strong> | 126.4 | 450.3 | 484.8 | 536.8 | 554.4 | 517.5 |
| `auth` | 124.6 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">120.9</strong> | 451.7 | 470.7 | 533.3 | 543.2 | 601.1 |

### 3.2. Cold native child-tree RSS (MiB)

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | Chrome DevTools MCP | Playwright CLI | browser-use CLI | agent-browser CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">483.7</strong> | 501.9 | 803.0 | 838.7 | 922.1 | 1280.0 | 1285.1 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">510.7</strong> | 511.9 | 789.7 | 901.8 | 902.6 | 1275.8 | 1295.1 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">497.2</strong> | 497.8 | 773.1 | 819.0 | 865.8 | 1058.8 | 1271.3 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">498.1</strong> | 508.0 | 779.5 | 834.5 | 897.4 | 1043.2 | 1284.5 |
| `auth` | 498.8 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">483.6</strong> | 793.6 | 824.1 | 908.3 | 1267.2 | 1283.8 |

### 3.3. Cold sampled native child CPU (seconds)

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | browser-use CLI | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.576</strong> | 0.585 | 1.143 | 1.541 | 1.665 | 1.625 | 1.870 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.565</strong> | 0.579 | 0.973 | 1.428 | 1.488 | 1.517 | 1.701 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.555</strong> | 0.576 | 0.980 | 1.353 | 1.349 | 1.256 | 1.652 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.570</strong> | 0.589 | 1.028 | 1.476 | 1.488 | 1.247 | 1.769 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.941</strong> | 0.960 | 1.617 | 2.579 | 2.462 | 2.536 | 3.447 |

### 3.4. Warm native child footprint (MiB)

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | Playwright CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">137.3</strong> | 137.5 | 475.6 | 505.1 | 509.9 | 546.3 | 582.4 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.4</strong> | 131.9 | 457.3 | 498.1 | 503.4 | 539.2 | 563.1 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">130.0</strong> | 131.1 | 454.7 | 493.6 | 499.9 | 452.2 | 564.0 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">131.9</strong> | 132.6 | 468.5 | 518.0 | 509.4 | 534.6 | 577.3 |

### 3.5. Warm process-tree RSS (MiB)

| Task | OpenBrowser CLI | OpenBrowser MCP | Playwright MCP | Playwright CLI | Chrome DevTools MCP | agent-browser CLI | browser-use CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">559.5</strong> | 560.8 | 860.1 | 963.0 | 982.2 | 1256.0 | 1508.3 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">554.7</strong> | 555.1 | 850.8 | 968.3 | 983.3 | 1257.4 | 1419.7 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">554.4</strong> | 554.6 | 851.2 | 924.8 | 984.3 | 1255.5 | 1408.8 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">556.0</strong> | 556.4 | 856.6 | 960.8 | 984.7 | 1255.2 | 1405.3 |

### 3.6. Warm observed task CPU (seconds)

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Chrome DevTools MCP | browser-use CLI | Playwright CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.079</strong> | 0.088 | 0.239 | 0.217 | 0.344 | 0.320 | 0.416 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.045</strong> | 0.047 | 0.106 | 0.105 | 0.157 | 0.234 | 0.269 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.040</strong> | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.040</strong> | 0.073 | 0.064 | 0.081 | 0.191 | 0.161 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.073</strong> | 0.078 | 0.165 | 0.169 | 0.195 | 0.281 | 0.312 |

## 4. Raw artifacts

- [Cold latency](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-seven-arm-n5.provenance.json)
- [Cold resources](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-cold-resources-seven-arm-n5.provenance.json)
- [Warm latency](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-seven-arm-n5.provenance.json)
- [Warm resources](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.jsonl), [summary](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.summary.json), [provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/results/results-warm-resources-seven-arm-n5.provenance.json)
