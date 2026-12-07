"""Deterministic checks for the checked-in runtime evidence and budgets."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = ROOT / "benchmarks/interactive/runtime-budgets.json"
EVIDENCE = ROOT / "benchmarks/interactive/results/results-typing-send-keys-2026-12-07-n10.json"


def test_typing_send_keys_evidence_is_within_budget() -> None:
    budgets = json.loads(BUDGETS.read_text())
    evidence = json.loads(EVIDENCE.read_text())
    budget = budgets["budgets"]["typing_send_keys_n10"]
    candidate = evidence["variants"]["candidate"]
    assert budgets["schema"] == "openbrowser-runtime-budgets-v1"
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
