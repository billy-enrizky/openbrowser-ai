"""Deterministic checks for checked-in runtime evidence and performance budgets."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = ROOT / "benchmarks/interactive/runtime-budgets.json"
TYPING = ROOT / "benchmarks/interactive/results/results-typing-send-keys-2026-12-07-n10.json"
COLD = ROOT / "benchmarks/interactive/results/results-cold-seven-arm-2026-12-07-n6.jsonl"
WARM = ROOT / "benchmarks/interactive/results/results-warm-seven-arm-2026-12-07-n6.jsonl"
WARM_RESOURCES = ROOT / "benchmarks/interactive/results/results-warm-resources-seven-arm-2026-12-07-n6.jsonl"
SCRAPING_LATENCY = ROOT / "benchmarks/scraping/results/results-scraping-latency-seven-arm-2026-12-07-n10.json"
SCRAPING_RESOURCES = ROOT / "benchmarks/scraping/results/results-scraping-resources-seven-arm-2026-12-07-n5.json"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(0.95 * (len(ordered) - 1))))]


def test_typing_send_keys_evidence_is_within_budget() -> None:
    budgets = json.loads(BUDGETS.read_text())
    evidence = json.loads(TYPING.read_text())
    budget = budgets["budgets"]["typing_send_keys_n10"]
    candidate = evidence["variants"]["candidate"]
    assert budgets["schema"] == "openbrowser-runtime-budgets-v2"
    assert evidence["schema"] == "openbrowser-typing-latency-budget-v1"
    assert evidence["character_count"] == 23
    assert evidence["samples"] == 10
    assert candidate["n"] == 10
    assert evidence["paired"]["pairs"] == 10
    assert evidence["paired"]["candidate_faster"] == 10
    assert evidence["paired"]["baseline_faster"] == 0
    assert candidate["p50_ms"] <= budget["p50_ms"]
    assert candidate["p95_ms"] <= budget["p95_ms"]
    assert candidate["p99_ms"] <= budget["p99_ms"]
    assert budget["accuracy"] == 1.0


def test_cold_and_warm_p95_budgets_pass() -> None:
    budgets = json.loads(BUDGETS.read_text())["budgets"]
    for path, budget_name in ((COLD, "cold_interactive_p95_ms"), (WARM, "warm_interactive_p95_ms")):
        rows = [
            row
            for row in _rows(path)
            if row.get("record_type") not in {"run", "end"} and row.get("sample", 0) >= 1 and row.get("ok") is True
        ]
        assert rows
        for arm, task_budgets in budgets[budget_name].items():
            for task, ceiling in task_budgets.items():
                values = [float(row["latency_ms"]) for row in rows if row["arm"] == arm and row["task"] == task]
                assert len(values) == 5
                assert _p95(values) <= ceiling, (path.name, arm, task, _p95(values), ceiling)


def test_warm_interactive_resource_budget_passes() -> None:
    budgets = json.loads(BUDGETS.read_text())["budgets"]
    rows = [row for row in _rows(WARM_RESOURCES) if row.get("record_type") == "sample"]
    assert len(rows) == 168
    assert all(row.get("resource_ok") is True for row in rows)
    warm = [row for row in rows if row["arm"] in {"openbrowser-fast", "openbrowser-mcp-fast"}]
    assert len(warm) == 48
    warm_budget = budgets["warm_interactive_resources"]
    assert max(row["warm_peak_tree_rss_bytes"] for row in warm) / (1024 * 1024) <= warm_budget["rss_mib_max"]
    assert (
        max(row["warm_peak_child_footprint_bytes"] for row in warm) / (1024 * 1024) <= warm_budget["footprint_mib_max"]
    )
    assert max(row["warm_task_tree_cpu_delta_seconds"] for row in warm) <= warm_budget["cpu_seconds_max"]


def test_scraping_latency_and_service_budgets_pass() -> None:
    budgets = json.loads(BUDGETS.read_text())["budgets"]
    latency = json.loads(SCRAPING_LATENCY.read_text())
    p95_values = [
        group["latency"]["p95_ms"]
        for group in latency["groups"]
        if group["arm"].startswith("openbrowser-") and group["latency"]["p95_ms"] is not None
    ]
    assert p95_values
    assert max(p95_values) <= budgets["scraping_latency_p95_ms"]
    resources = json.loads(SCRAPING_RESOURCES.read_text())
    openbrowser = [row for row in resources["records"] if row["arm"].startswith("openbrowser-")]
    assert len(openbrowser) == 75
    assert max(row["service_tree_rss_mb"] for row in openbrowser) <= budgets["scraping_service_rss_mib_max"]
    assert max(row["service_tree_cpu_ms"] for row in openbrowser) <= budgets["scraping_service_cpu_ms_max"]


def test_typing_send_keys_all_rows_are_ok() -> None:
    rows = [json.loads(line) for line in TYPING.with_suffix(".jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 20
    assert all(row.get("ok") is True for row in rows)
