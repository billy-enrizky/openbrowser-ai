"""The interactive docs explorer keeps exact medians from the pinned summaries."""

from __future__ import annotations

import json
import re
import runpy
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_docs_benchmark_data.py"
OUTPUT = ROOT / "docs" / "snippets" / "benchmark-data.jsx"


def module():
    return runpy.run_path(str(SCRIPT))


def test_generated_docs_data_matches_its_sources():
    generated = module()
    data = generated["build_dataset"]()
    assert generated["render"](data) == OUTPUT.read_text(encoding="utf-8")
    lanes = {lane["id"]: lane for lane in data["lanes"]}
    expected_arms = {
        "cold": 7,
        "warm": 7,
        "scraping": 7,
    }
    assert set(lanes) == set(expected_arms)
    for lane in lanes.values():
        assert len(lane["arms"]) == expected_arms[lane["id"]]
        assert lane["metrics"]
        for metric in lane["metrics"]:
            assert set(metric["rows"]) == {task["id"] for task in lane["tasks"]}
            for task_rows in metric["rows"].values():
                assert len(task_rows) == expected_arms[lane["id"]]


def test_docs_latency_medians_match_the_scored_cold_samples():
    generated = module()
    data = generated["build_dataset"]()
    cold = next(lane for lane in data["lanes"] if lane["id"] == "cold")
    latency = next(metric for metric in cold["metrics"] if metric["id"] == "latency")
    p95 = next(metric for metric in cold["metrics"] if metric["id"] == "p95")
    rows = [json.loads(line) for line in generated["COLD_LATENCY"].read_text().splitlines() if line.strip()]
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row.get("sample", 0) < 1 or row.get("ok") is not True:
            continue
        if row.get("adapter_ok") is not True or row.get("oracle_ok") is not True:
            continue
        grouped.setdefault((row["task"], row["arm"]), []).append(float(row["latency_ms"]))
    for (task, arm), values in grouped.items():
        ordered = sorted(values)
        assert latency["rows"][task][arm] == ordered[round(0.50 * (len(ordered) - 1))]
        assert p95["rows"][task][arm] == ordered[round(0.95 * (len(ordered) - 1))]


def test_docs_resource_medians_match_the_scored_cold_samples():
    generated = module()
    data = generated["build_dataset"]()
    cold = next(lane for lane in data["lanes"] if lane["id"] == "cold")
    expected = {"latency", "p95", "memory", "footprint", "cpu"}
    assert {metric["id"] for metric in cold["metrics"]} == expected
    fields = {
        "memory": "peak_child_tree_rss_bytes",
        "footprint": "peak_child_footprint_bytes",
        "cpu": "observed_child_cpu_seconds",
    }
    rows = [json.loads(line) for line in generated["COLD_RESOURCES"].read_text().splitlines() if line.strip()]
    for metric_id, field in fields.items():
        metric = next(item for item in cold["metrics"] if item["id"] == metric_id)
        grouped: dict[tuple[str, str], list[float]] = {}
        for row in rows:
            if row.get("record_type") != "sample" or row.get("ok") is not True or row.get("resource_ok") is not True:
                continue
            grouped.setdefault((row["task"], row["arm"]), []).append(float(row["resources"][field]))
        divisor = 1024 * 1024 if metric_id != "cpu" else 1
        for (task, arm), values in grouped.items():
            assert metric["rows"][task][arm] == pytest.approx(statistics.median(values) / divisor)


def test_docs_resource_medians_match_the_scored_warm_samples():
    generated = module()
    data = generated["build_dataset"]()
    warm = next(lane for lane in data["lanes"] if lane["id"] == "warm")
    fields = {
        "memory": "warm_peak_tree_rss_bytes",
        "footprint": "warm_peak_child_footprint_bytes",
        "cpu": "warm_task_tree_cpu_delta_seconds",
    }
    rows = [json.loads(line) for line in generated["WARM_RESOURCES"].read_text().splitlines() if line.strip()]
    for metric_id, field in fields.items():
        metric = next(item for item in warm["metrics"] if item["id"] == metric_id)
        grouped: dict[tuple[str, str], list[float]] = {}
        for row in rows:
            if row.get("record_type") != "sample" or row.get("ok") is not True or row.get("resource_ok") is not True:
                continue
            grouped.setdefault((row["task"], row["arm"]), []).append(float(row[field]))
        divisor = 1024 * 1024 if metric_id != "cpu" else 1
        for (task, arm), values in grouped.items():
            assert metric["rows"][task][arm] == pytest.approx(statistics.median(values) / divisor)


def test_public_latency_tables_match_the_five_scored_samples():
    generated = module()
    readme = (ROOT / "benchmarks" / "interactive" / "README.md").read_text()
    labels = {
        "agent-browser CLI": "agent-browser",
        "browser-use CLI": "browser-use",
        "Chrome DevTools MCP": "chrome-devtools-mcp",
        "OpenBrowser CLI": "openbrowser-fast",
        "OpenBrowser MCP": "openbrowser-mcp-fast",
        "Playwright CLI": "playwright-cli",
        "Playwright MCP": "playwright-mcp",
    }
    for heading, result_path in (
        ("### 2.1. Cold interactive", generated["COLD_LATENCY"]),
        ("### 2.2. Warm interactive", generated["WARM_LATENCY"]),
    ):
        start = readme.index(heading)
        table_start = readme.index("| Task |", start)
        header = [cell.strip() for cell in readme[table_start].strip().strip("|").split("|")]
        rows = []
        cursor = table_start
        while cursor < len(readme):
            line_end = readme.find("\n", cursor)
            line = readme[cursor:line_end]
            if not line.startswith("| `"):
                break
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
            cursor = line_end + 1
        raw = [json.loads(line) for line in result_path.read_text().splitlines() if line.strip()]
        for row in rows:
            task = row[0].strip("`")
            for label, cell in zip(header[1:], row[1:], strict=True):
                values = sorted(
                    row["latency_ms"]
                    for row in raw
                    if row.get("task") == task
                    and row.get("arm") == labels[label]
                    and row.get("sample", 0) >= 1
                    and row.get("ok") is True
                    and row.get("adapter_ok") is True
                    and row.get("oracle_ok") is True
                )
                p50 = statistics.median(values)
                p95 = values[round(0.95 * (len(values) - 1))]
                match = re.fullmatch(r"(?:\*\*)?(\d+\.\d+) / (\d+\.\d+)(?:\*\*)?", cell)
                assert match, (heading, task, label, cell)
                assert float(match.group(1)) == pytest.approx(p50, abs=0.05)
                assert float(match.group(2)) == pytest.approx(p95, abs=0.05)


def test_explorer_component_is_wired_into_the_comparison_page():
    component = (ROOT / "docs" / "snippets" / "BenchmarkExplorer.jsx").read_text(encoding="utf-8")
    assert "data-benchmark-explorer" in component
    assert "data-chip" in component
    assert "data-arm" in component
    assert "geometric mean" in component
    assert "geometricMean" in component
    assert "axisTicks" in component
    # Phone layout: each arm stacks into label/value, full-width bar, then multiplier and best badge.
    assert "grid grid-cols-2" in component
    assert "sm:flex sm:items-center sm:gap-3 sm:py-1" in component
    assert "hidden items-end" in component
    assert "flex w-full gap-1" in component
    assert 'role="group" aria-label="Benchmark metric"' in component
    assert "aria-pressed" in component
    assert "order-2 whitespace-nowrap" in component
    assert "order-5 justify-self-end" in component
    assert 'from "react"' not in component
    page = (ROOT / "docs" / "comparison.mdx").read_text(encoding="utf-8")
    assert 'import { BenchmarkExplorer } from "/snippets/BenchmarkExplorer.jsx"' in page
    assert 'defaultLane="cold"' in page
    assert 'defaultLane="scraping"' in page
