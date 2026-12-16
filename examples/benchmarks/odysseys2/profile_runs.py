"""Summarize Odysseys2 run latency, resources, scores, and finding failures."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("odysseys2.profile")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _result_rows(run_dir: Path) -> list[dict[str, Any]]:
    payload = _load_json(run_dir / "results.json")
    if isinstance(payload, list):
        return payload
    for key in ("results", "tasks"):
        rows = payload.get(key)
        if isinstance(rows, list):
            return rows
    raise ValueError(f"No result rows in {run_dir / 'results.json'}")


def _number(row: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _failure_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        findings = row.get("findings") or []
        for finding in findings:
            if finding.get("status") == "met":
                continue
            label = finding.get("name") or finding.get("id") or "unknown"
            counts[f"{finding.get('status', 'unknown')}:{label}"] += 1
    return counts


def summarize(run_dir: Path) -> dict[str, Any]:
    rows = _result_rows(run_dir)
    config_path = run_dir / "config.json"
    config = _load_json(config_path) if config_path.is_file() else {}
    durations = [value for row in rows if (value := _number(row, "duration", "wall_seconds")) is not None]
    rss = [value for row in rows if (value := _number(row, "peak_rss_bytes")) is not None]
    cpu = [value for row in rows if (value := _number(row, "cpu_seconds")) is not None]
    scores = [value for row in rows if (value := _number(row, "final_score", "score")) is not None]
    first_action = [value for row in rows if (value := _number(row, "first_action_seconds")) is not None]
    thread_started = [value for row in rows if (value := _number(row, "thread_started_seconds")) is not None]
    judge = config.get("judge") or {}
    return {
        "run_dir": str(run_dir),
        "transport": config.get("transport"),
        "agent_model": config.get("agent_model") or config.get("model"),
        "judge_model": judge.get("model"),
        "tasks": len(rows),
        "scored": len(scores),
        "perfect": sum(value == 100 for value in scores),
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "median_duration_seconds": _median(durations),
        "median_first_action_seconds": _median(first_action),
        "median_thread_started_seconds": _median(thread_started),
        "median_peak_rss_bytes": _median(rss),
        "median_cpu_seconds": _median(cpu),
        "timeouts": sum(bool(row.get("timed_out") or row.get("harness_timed_out")) for row in rows),
        "failures": _failure_counts(rows).most_common(),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries = [summarize(path.resolve()) for path in args.run_dirs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    for summary in summaries:
        logger.info(
            "%s tasks=%d scored=%d perfect=%d mean=%s median_duration=%s",
            summary["transport"],
            summary["tasks"],
            summary["scored"],
            summary["perfect"],
            summary["mean_score"],
            summary["median_duration_seconds"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
