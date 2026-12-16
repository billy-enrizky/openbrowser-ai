# Odysseys2 with OpenBrowser and Codex CLI

<!-- toc:start -->
## Contents

- [1. Requirements](#1-requirements)
- [2. Run one task](#2-run-one-task)
- [3. Deterministic fixture](#3-deterministic-fixture)
- [4. Profiles and replay](#4-profiles-and-replay)
- [5. Video](#5-video)
- [6. Output](#6-output)
- [7. Limits](#7-limits)

<!-- toc:end -->

This adapter runs the 100-task Odysseys2 release through two OpenBrowser entries:

- `mcp`: Codex CLI calls the OpenBrowser MCP server.
- `cli`: Codex CLI calls `openbrowser-ai -c -`.

The default agent is `rits/Amazon-FMR/Ergo` through LiteLLM. The default judge is `rits/deepseek-ai/DeepSeek-V4.1-Flash-1017` through ICA. The judge is a fresh read-only Codex CLI session with no fallback model.

## 1. Requirements

- A checkout of [odysseys2-benchmark](https://github.com/ljang0/odysseys2-benchmark) at commit `02d42e1437b0154bd1313026957d4262f627102a`.
- `LITELLM_API_KEY` for the agent.
- `CODEX_ICA_API_KEY` for the judge.
- Chrome or Chrome for Testing.
- `ffmpeg` for the video tools.

The runner validates `SHA256SUMS`, 100 task IDs, 982 weight-1 rubric items, and the JSON/CSV rubric agreement before starting a browser.

## 2. Run one task

```bash
uv run --locked python examples/benchmarks/odysseys2/run_codex_eval.py \
  --benchmark-root local_docs/external/odysseys2-benchmark \
  --transport mcp \
  --task-ids cmub-045 \
  --task-timeout 0 \
  --judge codex
```

Use `--transport cli` for the CLI entry. `--task-timeout 0` removes the per-task harness deadline; use a positive value only for a labeled stress lane. Use `--judge none` for an unjudged latency or lifecycle run. `--rescore-dir` judges saved traces without rerunning the browser.

The agent receives only the instruction and start URL. The rubric is written to `task.json` after the agent exits. The judge receives the trajectory, final response, output files, screenshots, and rubric with the released `judge-prompt.txt`.

## 3. Deterministic fixture

```bash
uv run --locked python local_docs/skills/verify-openbrowser-odysseys2/verify.py \
  --transport mcp --task-timeout 300
uv run --locked python local_docs/skills/verify-openbrowser-odysseys2/verify.py \
  --transport cli --task-timeout 300
```

The loopback fixture verifies trusted typing, clicking, dragging, scrolling, delayed content, screenshots, deliverables, and cleanup on real Chrome.

## 4. Profiles and replay

```bash
uv run --locked python examples/benchmarks/odysseys2/profile_runs.py \
  local_docs/verification/odysseys2/<run-dir> \
  --output local_docs/verification/odysseys2/profile.json

uv run --locked python examples/benchmarks/odysseys2/replay_run.py \
  local_docs/verification/odysseys2/<run-dir>/cmub-045/trace.json \
  --output-dir local_docs/verification/odysseys2/<run-dir>/cmub-045/replay
```

Replay extraction keeps successful OpenBrowser code blocks in trace order. It excludes rubric text and foreign browser automation.

## 5. Video

```bash
uv run --locked python examples/benchmarks/odysseys2/record_run.py \
  --task-id cmub-045 --task-timeout 0 --out /tmp/odysseys2-cmub-045.mp4

uv run --locked python examples/benchmarks/odysseys2/build_capture_manifest.py \
  --run-root local_docs/verification/odysseys2 \
  --release-root local_docs/external/odysseys2-benchmark \
  --input-demo local_docs/verification/odysseys2/<fixture>/harness-video \
  --out local_docs/odysseys2/capture-manifest.json

uv run --locked python examples/benchmarks/odysseys2/build_montage.py \
  --manifest local_docs/odysseys2/capture-manifest.json \
  --out docs/images/openbrowser-odysseys2-speedrun.mp4 \
  --poster docs/images/openbrowser-odysseys2-poster.jpg
```

`record_run.py` captures the real browser with a pointer, click, drag, scroll, and keyboard overlay. `record_input_demo.py` records a scripted, non-agent demonstration of the same trusted input primitives on the loopback fixture. `--task-timeout 0` keeps the agent free of a per-task deadline. The 60-second limit applies only to the edited montage, never to a task.

`build_capture_manifest.py` scans saved runs, prefers verified-perfect real captures, uses harness screenshots only as provenance, and emits an explicit title card when a task has no recording. `build_montage.py` samples each capture across its full duration, emits a 1280x720 H.264 montage below 60 seconds with all 100 task IDs, and writes a WebVTT caption cue for every segment. The scripted input demo is always labeled as non-agent footage.

## 6. Output

Each run root contains `config.json` and `results.json`. Each task directory contains:

- `trace.json`: final response, numbered steps, output files, and screenshots.
- `result.json`: execution metrics, findings, score, and judge provenance.
- `codex-events.jsonl` and `codex-timeline.jsonl`: raw process evidence.
- `workspace/`: deliverables.
- `screenshots/`: agent-selected images.
- `harness-screenshots/`: independent CDP captures labeled by step.
- `harness-video/`: timestamped CDP screencast frames when `--record-video` is set.
- `capture.json`: real recording manifest for the montage builder.
- `judge/`: judge input, schema, output, events, and exact preflight sizes.
- `task.json`: written after the agent exits.

## 7. Limits

The public release supplies the judge prompt and score policy, but not the original BrowserCode runner or complete evidence builder. These results are OpenBrowser Codex-entry results under the released prompt and policy. They do not replay the published BrowserCode protocol.

The judge is a model judgment with no human-validation reference. Live sites change. A task that does not reach 100 remains explicitly unresolved.

A public `verified_perfect` row requires two distinct no-time-limit runs with score and item credit 100, exact agent and judge models and providers, no fallback, no schema repair, and independent harness artifacts on disk. The public report builder rejects finite-timeout rows, agent or judge fallback, provider mismatches, and a row-level harness flag without the corresponding receipt and images.
