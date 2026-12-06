"""The resource scoreboard must reproduce the published method exactly."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.build_scraping_resource_scoreboard import build_scoreboard

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "benchmarks/scraping/results/results-scraping-resources-seven-arm-n5-v4.json"
SCOREBOARD = ROOT / "benchmarks/scraping/results/results-scraping-resources-all-arms-scoreboard.json"
NATIVE_RESULT = ROOT / "benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.json"
NATIVE_SCOREBOARD = ROOT / "benchmarks/scraping/results/results-scraping-resources-all-arms-native-scoreboard.json"
NATIVE_JSONL = ROOT / "benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.jsonl"
STRICT_LIGHTPANDA = ROOT / "benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-n5.json"
STRICT_SCOREBOARD = ROOT / "benchmarks/scraping/results/results-scraping-resources-all-arms-strict-scoreboard.json"


def _payload() -> dict:
    return json.loads(RESULT.read_text(encoding="utf-8"))


def test_reproduces_published_143_win_37_loss_scoreboard() -> None:
    published = json.loads(SCOREBOARD.read_text(encoding="utf-8"))
    rebuilt = build_scoreboard(_payload(), source_name=published["input"])
    assert rebuilt == published


def test_rejects_a_slower_openbrowser_cell() -> None:
    payload = copy.deepcopy(_payload())
    for group in payload["groups"]:
        if group["task"] == "asset_heavy" and group["arm"] == "openbrowser-full":
            group["primary_cpu_ms_p50"] = 9999.0
            group["service_tree_cpu_ms_p50"] = 9999.0
    rebuilt = build_scoreboard(payload, source_name="synthetic.json")
    assert rebuilt["all_win"] is False
    assert "cpu_median:asset_heavy:openbrowser-full:vs:lightpanda" in rebuilt["losses"]


def test_missing_group_fails_the_scoreboard() -> None:
    payload = copy.deepcopy(_payload())
    payload["groups"] = [
        group for group in payload["groups"] if not (group["task"] == "table" and group["arm"] == "playwright-mcp")
    ]
    rebuilt = build_scoreboard(payload, source_name="synthetic.json")
    assert rebuilt["all_win"] is False
    assert "missing group: table:playwright-mcp" in rebuilt["validation_errors"]


@pytest.mark.parametrize("required", ["cell_count", "expected_cell_count", "all_win", "losses", "unknowns"])
def test_scoreboard_has_required_top_level_fields(required: str) -> None:
    assert required in build_scoreboard(_payload(), source_name="synthetic.json")


def test_native_all_interface_scoreboard_is_180_of_180() -> None:
    published = json.loads(NATIVE_SCOREBOARD.read_text(encoding="utf-8"))
    rebuilt = build_scoreboard(
        json.loads(NATIVE_RESULT.read_text(encoding="utf-8")),
        source_name=published["input"],
    )
    assert rebuilt == published
    assert rebuilt["all_win"] is True
    assert rebuilt["cell_count"] == 180
    assert rebuilt["expected_cell_count"] == 180
    assert rebuilt["losses"] == []
    assert rebuilt["unknowns"] == []
    assert rebuilt["validation_errors"] == []


def test_native_resource_rows_are_exact_and_complete() -> None:
    payload = json.loads(NATIVE_RESULT.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in NATIVE_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 7 * 5 * 5
    assert all(row["ok"] is True for row in rows)
    assert all(group["ok"] is True and group["successes"] == 5 and group["runs"] == 5 for group in payload["groups"])
    assert payload["environment"]["cleanup_completed"] is True
    assert payload["environment"]["cleanup_errors"] == []
    expected_engines = {
        "static_article": "http",
        "pagination": "http",
        "table": "http",
        "js_list": "quickjs",
        "asset_heavy": "quickjs",
    }
    for row in rows:
        if row["arm"].startswith("openbrowser-"):
            assert row["engine"] == expected_engines[row["task"]], row


def test_strict_lightpanda_child_boundary_is_also_180_of_180() -> None:
    result = json.loads(NATIVE_RESULT.read_text(encoding="utf-8"))
    strict = json.loads(STRICT_LIGHTPANDA.read_text(encoding="utf-8"))
    published = json.loads(STRICT_SCOREBOARD.read_text(encoding="utf-8"))
    rebuilt = build_scoreboard(
        result,
        source_name=published["input"],
        strict_lightpanda=strict,
    )
    assert rebuilt == published
    assert rebuilt["all_win"] is True
    assert rebuilt["cell_count"] == 180
    assert rebuilt["losses"] == []
    assert rebuilt["unknowns"] == []
    assert rebuilt["validation_errors"] == []
    assert sum(1 for cell in rebuilt["cells"].values() if cell.get("strict_substituted")) == 45
