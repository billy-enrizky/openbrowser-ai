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
