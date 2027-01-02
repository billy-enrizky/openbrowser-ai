"""The interactive docs explorer keeps exact medians from the pinned summaries."""

from __future__ import annotations

import json
import math
import re
import runpy
import shutil
import statistics
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_docs_benchmark_data.py"
OUTPUT = ROOT / "docs" / "snippets" / "benchmark-data.jsx"
EGO_MANIFEST = ROOT / "benchmarks" / "public_numbers" / "openbrowser-0.1.209.json"
OWN_ENGINE_ARMS = {"blood-browser", "bareweb"}


def module():
    return runpy.run_path(str(SCRIPT))


def _ego():
    return json.loads(EGO_MANIFEST.read_text(encoding="utf-8"))


def test_generated_docs_data_matches_its_sources():
    generated = module()
    data = generated["build_dataset"]()
    assert generated["render"](data) == OUTPUT.read_text(encoding="utf-8")
    lanes = {lane["id"]: lane for lane in data["lanes"]}
    expected_arms = {"cold": 10, "warm": 10, "scraping": 10}
    arm_ids_expected = {
        "cold": {
            "agent-browser",
            "bareweb",
            "blood-browser",
            "browser-use",
            "chrome-devtools-mcp",
            "ego-lite",
            "openbrowser-fast",
            "openbrowser-mcp-fast",
            "playwright-cli",
            "playwright-mcp",
        },
    }
    arm_ids_expected["warm"] = arm_ids_expected["cold"]
    arm_ids_expected["scraping"] = {
        "bareweb",
        "blood-browser",
        "ego-lite",
        "firecrawl-local",
        "lightpanda",
        "openbrowser-full",
        "openbrowser-lightweight",
        "openbrowser-no-render",
        "playwright-cli",
        "playwright-mcp",
    }
    assert set(lanes) == set(expected_arms)
    for lane in lanes.values():
        assert len(lane["arms"]) == expected_arms[lane["id"]], lane["id"]
        arm_ids = {arm["id"] for arm in lane["arms"]}
        assert arm_ids == arm_ids_expected[lane["id"]]
        assert lane["metrics"]
        for metric in lane["metrics"]:
            assert set(metric["rows"]) == {task["id"] for task in lane["tasks"]}
            for task, task_rows in metric["rows"].items():
                assert set(task_rows) <= arm_ids_expected[lane["id"]], (lane["id"], metric["id"], task)
                if lane["id"] == "scraping":
                    assert set(task_rows) == arm_ids_expected["scraping"], (metric["id"], task)
                else:
                    # Own-engine arms that fail a task oracle score n/a; the matrix and ego lite always score.
                    assert arm_ids_expected[lane["id"]] - OWN_ENGINE_ARMS <= set(task_rows), (
                        lane["id"],
                        metric["id"],
                        task,
                    )


def test_ego_lite_is_an_ordinary_published_vendor():
    generated = module()
    data = generated["build_dataset"]()
    assert [lane["id"] for lane in data["lanes"]] == ["cold", "warm", "scraping"]
    for lane in data["lanes"]:
        arms = [arm["id"] for arm in lane["arms"]]
        assert "ego-lite" in arms, lane["id"]
        assert OWN_ENGINE_ARMS <= set(arms), lane["id"]
        labels = {arm["id"]: arm["label"] for arm in lane["arms"]}
        assert labels["ego-lite"] == "ego lite"
    ego = _ego()
    cold = next(lane for lane in data["lanes"] if lane["id"] == "cold")
    cold_latency = next(metric for metric in cold["metrics"] if metric["id"] == "latency")
    cold_memory = next(metric for metric in cold["metrics"] if metric["id"] == "memory")
    cold_cpu = next(metric for metric in cold["metrics"] if metric["id"] == "cpu")
    raw = [
        json.loads(line)
        for line in generated["RETAINED_EGO_COLD_RESOURCES"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eligible = [
        row
        for row in raw
        if row.get("record_type") == "sample" and row.get("arm") == "ego-lite" and row.get("resource_ok") is True
    ]
    for task in ("wizard", "modal", "download", "tabs", "auth"):
        assert cold_latency["rows"][task]["ego-lite"] == pytest.approx(
            ego["interactive"]["cold"]["latency"][task]["ego-lite"]["p50_ms"]
        )
        rss = [row["resources"]["peak_tree_rss_bytes"] / (1024 * 1024) for row in eligible if row["task"] == task]
        cpu = [row["resources"]["observed_tree_cpu_seconds"] for row in eligible if row["task"] == task]
        assert cold_memory["rows"][task]["ego-lite"] == pytest.approx(statistics.median(rss))
        assert cold_cpu["rows"][task]["ego-lite"] == pytest.approx(statistics.median(cpu))
    warm = next(lane for lane in data["lanes"] if lane["id"] == "warm")
    warm_memory = next(metric for metric in warm["metrics"] if metric["id"] == "memory")
    warm_cpu = next(metric for metric in warm["metrics"] if metric["id"] == "cpu")
    for task in ("wizard", "modal", "download", "tabs"):
        assert warm_memory["rows"][task]["ego-lite"] == pytest.approx(
            ego["interactive"]["warm_resources"]["summaries"]["rss_mib"][task]["ego-lite"]["median"]
        )
        assert warm_cpu["rows"][task]["ego-lite"] == pytest.approx(
            ego["interactive"]["warm_resources"]["summaries"]["cpu_seconds"][task]["ego-lite"]["median"]
        )
    scraping = next(lane for lane in data["lanes"] if lane["id"] == "scraping")
    scrape_latency = next(metric for metric in scraping["metrics"] if metric["id"] == "latency")
    for task in ("static_article", "pagination", "table", "js_list", "asset_heavy"):
        assert scrape_latency["rows"][task]["ego-lite"] == pytest.approx(
            ego["scraping"]["latency"]["latency"][task]["ego-lite"]["p50_ms"]
        )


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
        "bareweb": "bareweb",
        "Blood Browser": "blood-browser",
        "browser-use CLI": "browser-use",
        "Chrome DevTools MCP": "chrome-devtools-mcp",
        "OpenBrowser CLI": "openbrowser-fast",
        "OpenBrowser MCP": "openbrowser-mcp-fast",
        "Playwright CLI": "playwright-cli",
        "Playwright MCP": "playwright-mcp",
        "ego lite": "ego-lite",
    }
    ego = _ego()
    for heading, result_path in (
        ("### 2.1. Cold interactive", generated["COLD_LATENCY"]),
        ("### 2.2. Warm interactive", generated["WARM_LATENCY"]),
    ):
        start = readme.index(heading)
        table_start = readme.index("| Task |", start)
        header_end = readme.find("\n", table_start)
        header = [cell.strip() for cell in readme[table_start:header_end].strip().strip("|").split("|")]
        assert header[0] == "Task", (heading, header)
        assert len(header) == 11, (heading, header)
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
        assert len(rows) == len({row["task"] for row in raw})
        for row in rows:
            task = row[0].strip("`")
            for label, cell in zip(header[1:], row[1:], strict=True):
                if labels[label] == "ego-lite":
                    section = "cold" if "Cold" in heading else "warm"
                    expected = ego["interactive"][section]["latency"][task]["ego-lite"]
                    p50, p95 = expected["p50_ms"], expected["p95_ms"]
                else:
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
    assert "vs best" in component
    assert "multiplier(value, best, metric.kind, metric.unit)" in component
    assert "thinRatioTicks" in component
    assert "formatNonZero" in component
    assert "armOrder" in component
    assert "Axis ticks thin to at most six labels so they never overlap." in component
    assert 'from "react"' not in component
    page = (ROOT / "docs" / "comparison.mdx").read_text(encoding="utf-8")
    assert 'import { BenchmarkExplorer } from "/snippets/BenchmarkExplorer.jsx"' in page
    assert 'defaultLane="cold"' in page
    assert 'defaultLane="scraping"' in page
    assert "Axis tick labels thin to at most six." in page


def test_explorer_chart_scale_cpu_precision_and_zero_best_without_overlapping_labels():
    component = (ROOT / "docs" / "snippets" / "BenchmarkExplorer.jsx").read_text(encoding="utf-8")
    assert "barPosition(tick.value, best, worst)" in component
    assert 'scale.kind === "linear"' in component
    assert "linear scale from zero when the task best is zero" in component
    assert "absolute difference from the best in the metric unit when the task best is zero" in component
    assert "summaryMethod" in component
    assert "arithmetic mean when a metric includes a zero task median" in component

    raw = OUTPUT.read_text(encoding="utf-8")
    data = json.loads(raw[raw.index("{") : raw.rindex(";")])
    lane = next(entry for entry in data["lanes"] if entry["id"] == "scraping")
    metric = next(entry for entry in lane["metrics"] if entry["id"] == "cpu")
    real_cpu_values = [metric["rows"][task["id"]][arm["id"]] for task in lane["tasks"] for arm in lane["arms"]]
    assert all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in real_cpu_values)
    assert min(real_cpu_values) == pytest.approx(0.821)
    for task in lane["tasks"]:
        firecrawl = metric["rows"][task["id"]]["firecrawl-local"]
        openbrowser_values = [
            metric["rows"][task["id"]][arm_id]
            for arm_id in ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render")
        ]
        assert all(value < firecrawl for value in openbrowser_values)

    zero_best_tasks = [
        [0, 20, 0, 0, 0, 563, 80, 60, 40, 30],
        [0, 5, 0.1, 0.2, 0, 100, 10, 8, 6, 4],
        [0, 40, 1, 2, 0, 1000, 200, 150, 90, 70],
        [0, 10, 0.01, 0.02, 0, 50, 5, 4, 3, 2],
        [0, 30, 0.5, 1, 0, 750, 120, 90, 60, 45],
    ]
    zero_best_worsts = [max(row) for row in zero_best_tasks]

    node = shutil.which("node")
    assert node is not None, "node is required to verify the docs explorer chart scale"
    helpers = component[
        component.index("function formatNonZero(") : component.index("export function BenchmarkExplorer(")
    ]
    arm_values = {arm["id"]: [metric["rows"][task["id"]][arm["id"]] for task in lane["tasks"]] for arm in lane["arms"]}
    tick_cases = []
    for lane_entry in data["lanes"]:
        for metric_entry in lane_entry["metrics"]:
            for task_entry in lane_entry["tasks"]:
                finite = sorted(
                    value
                    for value in (
                        metric_entry["rows"][task_entry["id"]].get(arm["id"]) for arm in lane_entry["arms"]
                    )
                    if isinstance(value, (int, float)) and math.isfinite(value)
                )
                tick_cases.append(
                    {
                        "lane": lane_entry["id"],
                        "metric": metric_entry["id"],
                        "task": task_entry["id"],
                        "best": finite[0],
                        "worst": finite[-1],
                    }
                )
    script = (
        helpers
        + f"""
const worsts = {json.dumps(zero_best_worsts)};
const zero = worsts.map((worst) => {{
  const ticks = axisTicks(0, worst);
  return {{
    labels: ticks.map((tick) => tick.label),
    positions: ticks.map((tick) => barPosition(tick.value, 0, worst)),
    bars: [0, worst / 4, worst / 2, worst].map((value) => barPosition(value, 0, worst)),
  }};
}});
const ratioBest = 3.973;
const ratioWorst = 3047.605;
const ratioTicks = axisTicks(ratioBest, ratioWorst);
const tickCases = {json.dumps(tick_cases)};
const allTicks = tickCases.map((entry) => {{
  const ticks = axisTicks(entry.best, entry.worst);
  return {{
    lane: entry.lane,
    metric: entry.metric,
    task: entry.task,
    kind: axisScale(entry.best, entry.worst).kind,
    labels: ticks.map((tick) => tick.label),
    positions: ticks.map((tick) => barPosition(tick.value, entry.best, entry.worst)),
  }};
}});
const wideTicks = axisTicks(1, 10000);
const zeroBestTasks = {json.dumps(zero_best_tasks)};
const zeroBestMultipliers = zeroBestTasks.map((values) =>
  values.filter((value) => Number.isFinite(value)).map((value) => multiplier(value, 0, "ms", "ms")),
);
const armValues = {json.dumps(arm_values)};
const methods = Object.fromEntries(
  Object.entries(armValues).map(([arm, values]) => [arm, summaryMethod(values)]),
);
const cpuMethod = summaryMethod(Object.values(armValues).flat());
const ranked = Object.entries(armValues)
  .map(([arm, values]) => [arm, summaryMean(values, cpuMethod)])
  .sort((left, right) => left[1] - right[1]);
process.stdout.write(JSON.stringify({{
  zero,
  ratioLabels: ratioTicks.map((tick) => tick.label),
  ratioPositions: ratioTicks.map((tick) => barPosition(tick.value, ratioBest, ratioWorst)),
  ratioBounds: [barPosition(ratioBest, ratioBest, ratioWorst), barPosition(ratioWorst, ratioBest, ratioWorst)],
  allTicks,
  wideLabels: wideTicks.map((tick) => tick.label),
  widePositions: wideTicks.map((tick) => barPosition(tick.value, 1, 10000)),
  methods,
  cpuMethod,
  ranked,
  zeroBestMultipliers,
  formatPrecision: [0, 0.382, 0.0406, 0.00406, 0.000406, 0.000000406, 0.000000000000406].map((value) =>
    formatValue(value, "ms"),
  ),
  multipliers: [
    multiplier(0, 0, "ms", "ms"),
    multiplier(20, 0, "ms", "ms"),
    multiplier(1114.961, 0, "ms", "ms"),
    multiplier(3.973, 3.973, "ms", "ms"),
    multiplier(7.946, 3.973, "ms", "ms"),
    multiplier(0.000000812, 0.000000406, "ms", "ms"),
    multiplier(Number.NaN, 0, "ms", "ms"),
  ],
}}));
"""
    )
    completed = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)

    for row in result["zero"]:
        assert len(row["labels"]) == 5
        assert row["labels"][0] == "0"
        assert all(not label.endswith("x") for label in row["labels"])
        assert row["positions"] == pytest.approx([4, 28, 52, 76, 100])
        assert all(right - left >= 20 for left, right in zip(row["positions"], row["positions"][1:], strict=False))
        assert all(math.isfinite(position) for position in row["bars"])
        assert row["bars"] == sorted(row["bars"])
        assert row["bars"][0] == pytest.approx(4)
        assert row["bars"][-1] == pytest.approx(100)
    largest = result["zero"][zero_best_worsts.index(max(zero_best_worsts))]
    assert largest["labels"][-1] == f"{round(max(zero_best_worsts)):,}"

    assert result["ratioLabels"] == ["1x", "5x", "20x", "300x"]
    assert all(math.isfinite(position) for position in result["ratioPositions"])
    assert result["ratioPositions"] == sorted(result["ratioPositions"])
    assert result["ratioBounds"] == pytest.approx([4, 100])

    def tick_boxes(labels: list[str], positions: list[float]) -> list[tuple[float, float]]:
        boxes = []
        for label, position in zip(labels, positions, strict=True):
            width = len(label) * 7.0 + 2.0
            center = position / 100 * 372
            if position < 10:
                left = center
            elif position > 90:
                left = center - width
            else:
                left = center - width / 2
            boxes.append((left, left + width))
        return boxes

    def boxes_overlap(boxes: list[tuple[float, float]]) -> bool:
        for index, left in enumerate(boxes):
            for right in boxes[index + 1 :]:
                if left[0] < right[1] - 0.5 and right[0] < left[1] - 0.5:
                    return True
        return False

    assert result["wideLabels"] == ["1x", "10x", "100x", "1000x", "10000x"]
    assert result["widePositions"] == pytest.approx([4, 28, 52, 76, 100])
    assert not boxes_overlap(tick_boxes(result["wideLabels"], result["widePositions"]))
    assert max(len(entry["labels"]) for entry in result["allTicks"]) <= 6
    for entry in result["allTicks"]:
        labels = entry["labels"]
        positions = entry["positions"]
        assert positions == sorted(positions), entry
        assert all(math.isfinite(position) for position in positions), entry
        assert not boxes_overlap(tick_boxes(labels, positions)), entry
        if entry["kind"] == "linear":
            assert len(labels) == 5, entry
        elif labels:
            assert labels[0].startswith("1"), entry
            assert positions[0] == pytest.approx(4), entry
            assert positions[-1] <= 100, entry

    assert result["formatPrecision"] == [
        "0.00",
        "0.382",
        "0.0406",
        "0.00406",
        "0.000406",
        "0.0000004",
        "4.060e-13",
    ]
    assert result["cpuMethod"] == "geometric"
    assert all(method == "geometric" for method in result["methods"].values())
    assert [arm for arm, _ in result["ranked"]] == [
        "openbrowser-full",
        "openbrowser-lightweight",
        "openbrowser-no-render",
        "blood-browser",
        "bareweb",
        "lightpanda",
        "firecrawl-local",
        "playwright-mcp",
        "playwright-cli",
        "ego-lite",
    ]
    assert [value for _, value in result["ranked"]] == pytest.approx(
        [
            3.1324194790985573,
            3.167649577638877,
            3.201877050236364,
            15.353734691552889,
            15.54845106627933,
            23.31366068004756,
            26.0902220872812,
            167.54666782443667,
            182.96145631970722,
            688.2979893469185,
        ]
    )
    assert result["multipliers"] == ["0.00 ms", "+20.0 ms", "+1115 ms", "1.0x", "2.0x", "2.0x", "n/a"]
    assert result["zeroBestMultipliers"][0] == [
        "0.00 ms",
        "+20.0 ms",
        "0.00 ms",
        "0.00 ms",
        "0.00 ms",
        "+563 ms",
        "+80.0 ms",
        "+60.0 ms",
        "+40.0 ms",
        "+30.0 ms",
    ]
    for task_multipliers in result["zeroBestMultipliers"]:
        assert len(task_multipliers) == 10
        assert all(label != "n/a" for label in task_multipliers)
        assert all(label.endswith(" ms") for label in task_multipliers)
        assert all(not label.startswith("-") for label in task_multipliers)


def test_docs_provenance_matches_the_public_manifest():
    generated = module()
    data = generated["build_dataset"]()
    public = json.loads(generated["PUBLIC_NUMBERS"].read_text(encoding="utf-8"))
    assert data["releaseVersion"] == public["release_version"]
    assert data["sourceCommit"] == public["measured_source_commit"]
    assert data["lastUpdated"] == public["last_updated"]
