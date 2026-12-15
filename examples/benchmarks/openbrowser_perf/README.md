# Deterministic browser-tool perf suite

<!-- toc:start -->
## Contents

- [1. Measured result, 2026-12-15](#1-measured-result-2026-12-15)

<!-- toc:end -->

Seven deterministic tasks with local fixtures and exact oracles. Each task
drives Chromium over CDP through OpenBrowser's `BrowserSession` and measures
every action, whole-task wall time, process-tree CPU, and peak RSS.

```bash
uv run --frozen python examples/benchmarks/openbrowser_perf/run_perf.py
uv run --frozen python examples/benchmarks/openbrowser_perf/run_perf.py --drag-steps 6
```

| Task | Oracle |
| --- | --- |
| navigate | exact title and heading |
| form | exact saved name and email |
| scroll | target row visible after a scroll |
| drag | exact final order `B,C,A` |
| table | exact active names |
| modal | exact result `confirmed` |
| screenshot | non-empty PNG capture |

## 1. Measured result, 2026-12-15

Source `0b26daa3`, headless Chromium over CDP, one warm session.

| Measure | Value |
| --- | --- |
| Browser launch | 575.7 ms |
| Peak RSS | 615.2 MB |
| CPU | 0.57 s |
| Navigate p50 | 25.6 ms |
| Screenshot | 39.2 ms |
| Click p50 | 0.73 ms |
| Type per key p50 | 0.38 ms |
| Scroll | 1.79 ms |
| Read DOM p50 | 0.49 ms |
| Drag, 12 moves | 217.6 ms |
| Drag, 6 moves | 119.3 ms |

The 6-move drag passed the same oracle and saved 98.3 ms. Six interpolation
steps are enough for the fixture and are a candidate for any drag helper that
does not need dense pointer events.

The browser actions are not the dominant task cost. The benchmark report
measures a 2.82 s median model gap per turn, so tool work is a small share of a
60 s task. The bottleneck remains model turns and the number of turns a task
needs.
