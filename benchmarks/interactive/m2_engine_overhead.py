#!/usr/bin/env python3
"""Gate-5 engine-overhead diagnostic lane analyzer.

Compares the non-browser process CPU of the native engine with the Python path for the same arm,
fixture, tasks, and sample count. Both inputs are ``resource_compare`` JSONL lanes: one with native
cells declared, one without. The analyzer subtracts every Chrome process (main and helpers) and the
benchmark worker, requires at least one client or service process per sample, and fails when a
required role is absent or the native engine is worse than the Python path in p50 or p95.

This is a diagnostic lane: it makes no task-latency or publication claim.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.interactive.run_benchmark import percentile  # noqa: E402

CHROME_MARKERS = ("Google Chrome", "chrome_crashpad", "Chrome Helper", "chromium")


def engine_processes(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the non-browser, non-worker processes of one sample."""
    resources = row.get("resources") or {}
    engine: list[dict[str, Any]] = []
    for process in resources.get("processes") or []:
        name = str(process.get("name") or "")
        if process.get("role") == "worker" or process.get("browser_main") is True:
            continue
        if any(marker.lower() in name.lower() for marker in CHROME_MARKERS):
            continue
        engine.append(process)
    return engine


def load_lane(path: Path, arm: str = "openbrowser-fast") -> dict[str, list[dict[str, Any]]]:
    samples: dict[str, list[dict[str, Any]]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("record_type") != "sample" or row.get("arm") != arm:
            continue
        samples.setdefault(str(row.get("task")), []).append(row)
    return samples


def cpu_by_sample(
    rows: list[dict[str, Any]], *, require_role: bool, require_provenance: bool
) -> dict[int, float]:
    values: dict[int, float] = {}
    for row in rows:
        if not (row.get("ok") and row.get("resource_ok")):
            continue
        if require_provenance and row.get("provenance_verified") is not True:
            continue
        processes = engine_processes(row)
        if require_role and not processes:
            raise SystemExit(
                f"{row.get('task')} sample {row.get('sample')} has no client or service process to attribute"
            )
        values[int(row["sample"])] = sum(float(process.get("observed_cpu_seconds") or 0.0) for process in processes)
    return values


def summarize(values: dict[int, float]) -> dict[str, Any]:
    ordered = [values[key] for key in sorted(values)]
    return {
        "count": len(ordered),
        "median": statistics.median(ordered) if ordered else None,
        "p95": percentile(ordered, 0.95) if ordered else None,
        "samples": {str(key): values[key] for key in sorted(values)},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True, help="resource lane with native cells")
    parser.add_argument("--python", type=Path, required=True, help="resource lane with the Python path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--arm", default="openbrowser-fast", help="Arm to attribute; other arms are excluded")
    args = parser.parse_args()

    native = load_lane(args.native, args.arm)
    python = load_lane(args.python, args.arm)
    tasks = args.tasks or sorted(set(native) & set(python))
    problems: list[str] = []
    analysis: dict[str, Any] = {}
    for task in tasks:
        try:
            native_values = cpu_by_sample(native.get(task, []), require_role=True, require_provenance=True)
            python_values = cpu_by_sample(python.get(task, []), require_role=True, require_provenance=False)
        except SystemExit as error:
            problems.append(f"{task}: {error}")
            continue
        if not native_values or not python_values:
            problems.append(f"{task}: empty lane (native {len(native_values)}, python {len(python_values)})")
            continue
        native_cell = summarize(native_values)
        python_cell = summarize(python_values)
        median_ok = native_cell["median"] <= python_cell["median"]
        p95_ok = native_cell["p95"] <= python_cell["p95"]
        if not median_ok:
            problems.append(f"{task}: native median engine CPU is higher than the Python path")
        if not p95_ok:
            problems.append(f"{task}: native p95 engine CPU is higher than the Python path")
        analysis[task] = {
            "native": native_cell,
            "python": python_cell,
            "median_ok": median_ok,
            "p95_ok": p95_ok,
        }
    result = {
        "schema": "openbrowser-native-engine-overhead-v1",
        "native_lane": str(args.native),
        "python_lane": str(args.python),
        "tasks": tasks,
        "analysis": {"engine_overhead": analysis},
        "pass": not problems,
        "problems": problems,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": result["pass"], "problems": problems, "tasks": tasks}, indent=1))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
