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
    expected_arms = {"cold": 9, "warm": 9, "scraping": 9}
    matrix_arms = {
        "cold": {
            "agent-browser",
            "browser-use",
            "chrome-devtools-mcp",
            "openbrowser-fast",
            "openbrowser-mcp-fast",
            "playwright-cli",
            "playwright-mcp",
        },
    }
    matrix_arms["warm"] = matrix_arms["cold"]
    matrix_arms["scraping"] = {
        "firecrawl-local",
        "lightpanda",
        "openbrowser-full",
        "openbrowser-lightweight",
        "openbrowser-no-render",
        "playwright-cli",
        "playwright-mcp",
    }
    # Own-engine arms (blood-browser, bareweb) failed some interactive tasks; those cells are
    # absent from the dataset rather than zero-filled, so every row must carry the full matrix
    # arm set and only a subset of the two own-engine arms.
    partial_rows = {
        "cold": {"wizard": 8, "modal": 9, "download": 8, "tabs": 8, "auth": 7},
        "warm": {"wizard": 8, "modal": 9, "download": 8, "tabs": 8},
        "scraping": {},
    }
    assert set(lanes) == set(expected_arms)
    for lane in lanes.values():
        assert len(lane["arms"]) == expected_arms[lane["id"]], lane["id"]
        arm_ids = {arm["id"] for arm in lane["arms"]}
        assert matrix_arms[lane["id"]] <= arm_ids
        assert "ego-lite" not in arm_ids
        assert lane["metrics"]
        for metric in lane["metrics"]:
            assert set(metric["rows"]) == {task["id"] for task in lane["tasks"]}
            for task, task_rows in metric["rows"].items():
                assert matrix_arms[lane["id"]] <= set(task_rows), (lane["id"], metric["id"], task)
                expected = partial_rows[lane["id"]].get(task, expected_arms[lane["id"]])
                assert len(task_rows) == expected, (lane["id"], metric["id"], task, len(task_rows))


def test_ego_lite_is_excluded_from_the_default_cohort():
    generated = module()
    data = generated["build_dataset"]()
    assert [lane["id"] for lane in data["lanes"]] == ["cold", "warm", "scraping"]
    for lane in data["lanes"]:
        arms = [arm["id"] for arm in lane["arms"]]
        assert "ego-lite" not in arms, lane["id"]
        assert all("ego lite" not in arm["label"].lower() for arm in lane["arms"]), lane["id"]
        for task in lane["tasks"]:
            for metric in lane["metrics"]:
                assert "ego-lite" not in metric["rows"][task["id"]], (lane["id"], task["id"], metric["id"])


def test_docs_latency_medians_match_the_scored_cold_samples():
    generated = module()
    data = generated["build_dataset"]()
    cold = next(lane for lane in data["lanes"] if lane["id"] == "cold")
    latency = next(metric for metric in cold["metrics"] if metric["id"] == "latency")
    p95 = next(metric for metric in cold["metrics"] if metric["id"] == "p95")
    rows = [json.loads(line) for line in generated["COLD_LATENCY"].read_text().splitlines() if line.strip()]
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row.get("record_type") in {"run", "end", "warmup"}:
            continue
        if row.get("ok") is not True:
            continue
        if row.get("adapter_ok") is not True or row.get("oracle_ok") is not True:
            continue
        grouped.setdefault((row["task"], row["arm"]), []).append(float(row["latency_ms"]))
    for (task, arm), values in grouped.items():
        ordered = sorted(values)
        assert latency["rows"][task][arm] == statistics.median(ordered)
        assert p95["rows"][task][arm] == ordered[round(0.95 * (len(ordered) - 1))]


def test_docs_resource_medians_match_the_scored_cold_and_warm_samples():
    generated = module()
    data = generated["build_dataset"]()
    cold = next(lane for lane in data["lanes"] if lane["id"] == "cold")
    warm = next(lane for lane in data["lanes"] if lane["id"] == "warm")
    assert {metric["id"] for metric in cold["metrics"]} == {"latency", "p95", "memory", "cpu"}
    assert {metric["id"] for metric in warm["metrics"]} == {"latency", "p95", "memory", "cpu"}
    cold_fields = {
        "memory": ("peak_tree_rss_bytes", 1024 * 1024),
        "cpu": ("observed_tree_cpu_seconds", 1),
    }
    warm_fields = {
        "memory": ("warm_peak_tree_rss_bytes", 1024 * 1024),
        "cpu": ("warm_task_tree_cpu_delta_seconds", 1),
    }
    cold_rows = [json.loads(line) for line in generated["COLD_RESOURCES"].read_text().splitlines() if line.strip()]
    warm_rows = [json.loads(line) for line in generated["WARM_RESOURCES"].read_text().splitlines() if line.strip()]
    for lane, rows, fields, getter in (
        (cold, cold_rows, cold_fields, lambda row, field: (row.get("resources") or {}).get(field)),
        (warm, warm_rows, warm_fields, lambda row, field: row.get(field)),
    ):
        for metric_id, (field, divisor) in fields.items():
            metric = next(item for item in lane["metrics"] if item["id"] == metric_id)
            grouped: dict[tuple[str, str], list[float]] = {}
            for row in rows:
                if row.get("record_type") not in (None, "sample"):
                    continue
                if row.get("ok") is not True or row.get("resource_ok") is not True:
                    continue
                value = getter(row, field)
                if value is None:
                    continue
                grouped.setdefault((row["task"], row["arm"]), []).append(float(value))
            assert grouped, (lane["id"], metric_id)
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
        "Blood Browser": "blood-browser",
        "bareweb": "bareweb",
    }
    for heading, result_path in (
        ("### 2.1. Cold interactive", generated["COLD_LATENCY"]),
        ("### 2.2. Warm interactive", generated["WARM_LATENCY"]),
    ):
        start = readme.index(heading)
        table_start = readme.index("| Task |", start)
        header_end = readme.find("\n", table_start)
        header = [cell.strip() for cell in readme[table_start:header_end].strip().strip("|").split("|")]
        assert header[0] == "Task", (heading, header)
        assert len(header) == 10, (heading, header)
        assert set(header[1:]) == set(labels), (heading, header)
        rows = []
        cursor = header_end + 1
        cursor = readme.find("\n", cursor) + 1
        while cursor < len(readme):
            line_end = readme.find("\n", cursor)
            line = readme[cursor:line_end]
            if not line.startswith("| `"):
                break
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
            cursor = line_end + 1
        raw = [json.loads(line) for line in result_path.read_text().splitlines() if line.strip()]
        assert len(rows) == len({row["task"] for row in raw}), (heading, len(rows))
        for row in rows:
            task = row[0].strip("`")
            for label, cell in zip(header[1:], row[1:], strict=True):
                values = sorted(
                    row["latency_ms"]
                    for row in raw
                    if row.get("task") == task
                    and row.get("arm") == labels[label]
                    and row.get("ok") is True
                    and row.get("adapter_ok") is True
                    and row.get("oracle_ok") is True
                )
                if not values:
                    assert cell == "n/a", (heading, task, label, cell)
                    continue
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


def test_docs_provenance_matches_the_public_manifest():
    generated = module()
    data = generated["build_dataset"]()
    public = json.loads(generated["PUBLIC_NUMBERS"].read_text(encoding="utf-8"))
    assert data["releaseVersion"] == public["release_version"]
    assert data["sourceCommit"] == public["measured_source_commit"]
    assert data["lastUpdated"] == public["last_updated"]
