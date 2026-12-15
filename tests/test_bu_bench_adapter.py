from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "examples" / "benchmarks" / "bu_bench_v2" / "run_openbrowser_eval.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("bu_bench_runner", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_args_rejects_unjudged_and_nonofficial_judge():
    runner = _load_runner()
    with pytest.raises(SystemExit):
        runner.parse_args(["--unjudged", "--nonofficial-google-judge"])


def test_select_tasks_preserves_requested_order_and_limit():
    runner = _load_runner()
    tasks = [{"task_id": "a"}, {"task_id": "b"}, {"task_id": "c"}]
    args = runner.parse_args(["--task-ids", "c", "a", "--tasks", "1"])
    assert runner._select_tasks(tasks, args) == [{"task_id": "c"}]


def test_select_tasks_rejects_unknown_id():
    runner = _load_runner()
    tasks = [{"task_id": "a"}]
    args = runner.parse_args(["--task-ids", "missing"])
    with pytest.raises(ValueError):
        runner._select_tasks(tasks, args)


def test_summary_keeps_unjudged_runs_unscored():
    runner = _load_runner()
    summary = runner._summary(
        [
            {"task_id": "a", "status": "unjudged", "duration": 10.0, "steps": 2, "unjudged": True},
            {"task_id": "b", "status": "unjudged", "duration": 20.0, "steps": 3, "unjudged": True},
        ]
    )
    assert summary["tasks_scored"] == 0
    assert summary["mean_score"] is None
    assert summary["unjudged"] is True
    assert summary["total_duration"] == 30.0
    assert summary["p50_duration"] == 10.0


def test_summary_reports_scored_and_timeout_counts():
    runner = _load_runner()
    summary = runner._summary(
        [
            {"task_id": "a", "status": "judged", "score": 0.5, "raw_score": 0.5, "duration": 10.0, "steps": 2},
            {
                "task_id": "b",
                "status": "judged",
                "score": 0.25,
                "raw_score": 0.25,
                "duration": 20.0,
                "steps": 3,
                "execution_error": "Task timed out after 60s",
            },
        ]
    )
    assert summary["tasks_scored"] == 2
    assert summary["mean_score"] == 0.375
    assert summary["timeouts"] == 1
    assert summary["unjudged"] is False
