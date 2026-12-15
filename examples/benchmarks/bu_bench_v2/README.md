# BU Bench V2.1 with OpenBrowser

<!-- toc:start -->
## Contents

- [1. Requirements](#1-requirements)
- [2. API-key-free Codex entries](#2-api-key-free-codex-entries)
- [3. Official run](#3-official-run)
- [4. 60-second stress lane](#4-60-second-stress-lane)
- [5. Rescore existing traces](#5-rescore-existing-traces)
- [6. Unjudged and nonofficial modes](#6-unjudged-and-nonofficial-modes)
- [7. Privacy](#7-privacy)
- [8. Output](#8-output)

<!-- toc:end -->

This runner executes the 200-task BU Bench V2.1 suite with the OpenBrowser
`Agent` while reusing the benchmark's encrypted dataset, findings judge,
screenshot preparation, and task selection.

It is a benchmark adapter. It does not ship the benchmark dataset and it does
not decrypt tasks into the OpenBrowser repository.

## 1. Requirements

- A pinned checkout of `browser-use/benchmark` at `v2.1.1` or a reviewed later tag.
- OpenBrowser source from this repository on `PYTHONPATH`.
- `GOOGLE_API_KEY` for the OpenBrowser agent.
- `OPENAI_API_KEY` for the official V2.1 findings judge.
- A Chrome or Chrome for Testing executable.

The benchmark virtual environment needs the OpenBrowser base dependencies that
are not already present in `browser-use`:

```bash
cd /path/to/browser-use-benchmark
uv sync --frozen --python 3.12
uv pip install --python .venv/bin/python \
  filelock selectolax 'ddgs>=9.16.1,<10.0.0' 'numpy>=2.4.0' 'pandas>=2.2.0'
```


## 2. API-key-free Codex entries

The Codex runner adds two entries that use Codex CLI as the agent and
DeepSeek V4.1 Flash 1017 as the model. OpenBrowser MCP and OpenBrowser CLI
code mode do not need a separate model API key.

```bash
# OpenBrowser MCP plus Codex CLI
cd /path/to/browser-use-benchmark
PYTHONPATH=/path/to/openbrowser-production/src \
  uv run --frozen python \
  /path/to/openbrowser-production/examples/benchmarks/bu_bench_v2/run_codex_eval.py \
  --benchmark-root /path/to/browser-use-benchmark \
  --transport mcp \
  --task-timeout 60 \
  --judge none

# OpenBrowser CLI plus Codex CLI
PYTHONPATH=/path/to/openbrowser-production/src \
  uv run --frozen python \
  /path/to/openbrowser-production/examples/benchmarks/bu_bench_v2/run_codex_eval.py \
  --benchmark-root /path/to/browser-use-benchmark \
  --transport cli \
  --task-timeout 60 \
  --judge none
```

The runner creates a minimal per-task `CODEX_HOME`, uses a short isolated
daemon socket for the CLI entry, writes private task metadata only after the
agent finishes, and kills the Codex process group on timeout. The MCP entry
uses the `OPENBROWSER_MCP_CODEX_COMPAT` catalog so Codex receives short,
operational tool descriptions. Each result records peak process-tree RSS,
peak process count, CPU seconds, wall time, time to the first event, time to
`thread.started`, and time to the first browser action.

For an optional local fixture smoke test:

```bash
--fixture-task /path/to/verify-openbrowser-codex-bench/fixture.json
```

The official findings judge still requires `OPENAI_API_KEY`; use
`--judge official` only when that key is available. `--judge codex` runs the
same rubric prompt through Codex CLI and DeepSeek without another API key. It is
an internal approximation and is labeled `official: false`; do not publish it
as an official BU Bench score.

Rejudge an existing trace without rerunning the agent:

```bash
... --rescore-dir /path/to/run_data/codex_mcp_<stamp> --judge codex
```

Do not publish unjudged, fixture, or Codex-judge results as official scores.

## 3. Official run

```bash
cd /path/to/browser-use-benchmark
PYTHONPATH=/path/to/openbrowser-production/src \
  uv run --frozen python \
  /path/to/openbrowser-production/examples/benchmarks/bu_bench_v2/run_openbrowser_eval.py \
  --benchmark-root /path/to/browser-use-benchmark \
  --env-file /path/to/openbrowser-production/.env \
  --chrome-bin "/path/to/Google Chrome for Testing" \
  --tasks 5
```

The official judge requires `OPENAI_API_KEY`. A missing key fails before any
browser starts. Results are written under `run_data/` in the benchmark checkout
and include the dataset hash, runner hash, model, judge configuration, timeout,
and per-task metrics.

## 4. 60-second stress lane

```bash
... --task-timeout 60 --max-steps 10 --model gemini-3.1-flash-lite \
    --extraction-model gemini-3.1-flash-lite --flash-mode --no-thinking
```

The 60-second lane is a latency experiment. The benchmark's default timeout is
longer, and a 60-second completion is partial progress evidence. Complex tasks
in the suite request large source inventories or multi-page verification that a
single minute may not cover.

## 5. Rescore existing traces

When a judged key becomes available after an unjudged run, rejudge the saved
traces without rerunning the agent:

```bash
... --rescore-dir /path/to/run_data/openbrowser_<stamp>
```

Use `--force-rescore` to replace an existing score. The original `config.json`
is preserved and the new judge configuration is written to `rescore.json`.

## 6. Unjudged and nonofficial modes

- `--unjudged` runs the agent and saves the trace without a rubric score. It is
  useful for latency, cleanup, and evidence checks. Do not publish these runs as
  BU Bench scores.
- `--nonofficial-google-judge` uses Gemini for an internal-only rubric
  approximation. The output records `official: false` and must not be published
  as an official BU Bench result.

## 7. Privacy

- `run_data/` contains decrypted task text and must stay private.
- Do not commit `run_data/`, task JSON, rubrics, canary values, or judge inputs.
- The public example and docs must reference aggregate metrics and the pinned
  runner.

## 8. Output

Each task directory contains:

- `task.json`: private task record.
- `trace.json`: agent result, synthesized steps, screenshots, and output files.
- `result.json`: status, duration, steps, score, and cleanup errors.
- `judge_input.json` and `judge_response.json` when a judge runs.
- `workspace/outputs/`: managed deliverables.

The run root contains `config.json` and `results.json`.
