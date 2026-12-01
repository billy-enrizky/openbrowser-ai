"""The interactive docs explorer keeps exact medians from the pinned summaries."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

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
        "firecrawl": 3,
        "firecrawl-batch": 2,
        "render-policy": 4,
        "lightpanda": 2,
    }
    assert set(lanes) == set(expected_arms)
    for lane in lanes.values():
        assert len(lane["arms"]) == expected_arms[lane["id"]]
        assert lane["metrics"]
        for metric in lane["metrics"]:
            assert set(metric["rows"]) == {task["id"] for task in lane["tasks"]}
            for task_rows in metric["rows"].values():
                assert len(task_rows) == expected_arms[lane["id"]]


def test_docs_latency_medians_match_the_cold_summary():
    generated = module()
    data = generated["build_dataset"]()
    cold = next(lane for lane in data["lanes"] if lane["id"] == "cold")
    latency = next(metric for metric in cold["metrics"] if metric["id"] == "latency")
    rows = json.loads(generated["COLD_LATENCY"].read_text())
    for row in rows:
        assert latency["rows"][row["task"]][row["arm"]] == row["p50_ms"]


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


def test_comparison_page_is_light_only_and_phone_explorer_shows_one_task():
    config = json.loads((ROOT / "docs" / "docs.json").read_text())
    assert config["appearance"] == {"default": "light", "strict": True}
    component = (ROOT / "docs" / "snippets" / "BenchmarkExplorer.jsx").read_text(encoding="utf-8")
    assert "Benchmark task" in component
    assert "hidden sm:block" in component
    assert "task.id === taskId" in component
    assert "Tap a task to switch the plot" in component
    css = (ROOT / "docs" / "style.css").read_text(encoding="utf-8")
    assert "[data-assistant-bar]" in css
    assert "max-width: 767px" in css
