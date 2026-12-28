"""Tests for the cohort lane quiet wait helper."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "cohort-0262-quiet-wait.py"


def load_module():
    spec = importlib.util.spec_from_file_location("cohort_0262_quiet_wait", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_returns_after_the_hold_with_load_under_target():
    module = load_module()
    clock = iter([0.0, 0.0, 10.0, 20.0, 30.0])
    loads = iter([1.5, 1.0, 1.0, 1.0])
    slept: list[float] = []
    result = module.wait_for_quiet(
        2.0,
        30.0,
        5.0,
        900.0,
        load=lambda: (next(loads), 0.0, 0.0),
        monotonic=lambda: next(clock),
        sleep=slept.append,
    )
    assert result == {"quiet": True, "seconds": 30.0, "load1": 1.0}
    assert slept == [5.0, 5.0, 5.0]


def test_resets_the_hold_when_load_rises_again():
    module = load_module()
    clock = iter([0.0, 0.0, 10.0, 20.0, 30.0, 50.0])
    loads = iter([1.0, 3.0, 1.0, 1.0, 1.0])
    result = module.wait_for_quiet(
        2.0,
        30.0,
        5.0,
        900.0,
        load=lambda: (next(loads), 0.0, 0.0),
        monotonic=lambda: next(clock),
        sleep=lambda _: None,
    )
    assert result == {"quiet": True, "seconds": 50.0, "load1": 1.0}


def test_returns_timeout_when_load_never_settles():
    module = load_module()
    clock = iter([0.0, 0.0, 10.0, 20.0, 30.0])
    loads = iter([5.0, 5.0, 5.0, 5.0])
    result = module.wait_for_quiet(
        2.0,
        30.0,
        5.0,
        30.0,
        load=lambda: (next(loads), 0.0, 0.0),
        monotonic=lambda: next(clock),
        sleep=lambda _: None,
    )
    assert result == {"quiet": False, "seconds": 30.0, "load1": 5.0}
