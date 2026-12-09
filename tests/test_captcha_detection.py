"""CAPTCHA detection state mapping and namespace exposure."""

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

from openbrowser.browser.captcha import captcha_state, normalize_captcha_result, wait_for_captcha_state


def test_state_mapping():
    assert captcha_state(False, False) == "absent"
    assert captcha_state(True, False) == "needs_human"
    assert captcha_state(True, True) == "solved"
    assert captcha_state(False, True) == "solved"


def test_normalize_shapes():
    assert normalize_captcha_result({"present": True, "solved": False, "providers": ["turnstile"]}) == {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["turnstile"],
        "details": [],
    }
    assert normalize_captcha_result({"present": False, "solved": False})["state"] == "absent"
    assert normalize_captcha_result(None) == {
        "state": "absent",
        "present": False,
        "solved": False,
        "providers": [],
        "details": [],
    }
    assert normalize_captcha_result({"present": "yes", "solved": 1, "providers": "bad"}) == {
        "state": "solved",
        "present": True,
        "solved": True,
        "providers": [],
        "details": [],
    }


def test_namespace_exposes_detect_captcha():
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(root / "src"), os.environ.get("PYTHONPATH")))),
    }
    program = """
from unittest.mock import MagicMock
from openbrowser.code_use.namespace import create_namespace

namespace = create_namespace(MagicMock())
assert callable(namespace["detect_captcha"])
assert callable(namespace["solve_captcha"])
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr


def test_wait_returns_absent_immediately():
    calls = {"n": 0}

    async def detect():
        calls["n"] += 1
        return {"state": "absent", "present": False, "solved": False, "providers": []}

    result = asyncio.run(wait_for_captcha_state(detect, timeout=5, poll=0.1))
    assert result["state"] == "absent"
    assert calls["n"] == 1


def test_wait_returns_when_solved():
    calls = {"n": 0}

    async def detect():
        calls["n"] += 1
        solved = calls["n"] >= 3
        return {
            "state": "solved" if solved else "needs_human",
            "present": True,
            "solved": solved,
            "providers": ["turnstile"],
        }

    result = asyncio.run(wait_for_captcha_state(detect, timeout=2, poll=0.1))
    assert result["state"] == "solved"
    assert calls["n"] == 3


def test_wait_times_out_as_needs_human():
    calls = {"n": 0}

    async def detect():
        calls["n"] += 1
        return {"state": "needs_human", "present": True, "solved": False, "providers": ["recaptcha"]}

    started = time.monotonic()
    result = asyncio.run(wait_for_captcha_state(detect, timeout=0.3, poll=0.1))
    elapsed = time.monotonic() - started
    assert result["state"] == "needs_human"
    assert 0.25 <= elapsed < 1.5
    assert calls["n"] >= 2


def test_wait_negative_timeout_checks_once():
    calls = {"n": 0}

    async def detect():
        calls["n"] += 1
        return {"state": "needs_human", "present": True, "solved": False, "providers": []}

    result = asyncio.run(wait_for_captcha_state(detect, timeout=-5, poll=0.1))
    assert result["state"] == "needs_human"
    assert calls["n"] == 1


def test_wait_for_present_catches_a_late_widget():
    calls = {"n": 0}

    async def detect():
        calls["n"] += 1
        present = calls["n"] >= 3
        return {
            "state": "needs_human" if present else "absent",
            "present": present,
            "solved": False,
            "providers": ["turnstile"] if present else [],
            "details": [],
        }

    result = asyncio.run(wait_for_captcha_state(detect, timeout=2, poll=0.1, wait_for_present=True))
    assert result["state"] == "needs_human"
    assert calls["n"] == 3


def test_wait_for_present_times_out_absent():
    calls = {"n": 0}

    async def detect():
        calls["n"] += 1
        return {"state": "absent", "present": False, "solved": False, "providers": [], "details": []}

    started = time.monotonic()
    result = asyncio.run(wait_for_captcha_state(detect, timeout=0.3, poll=0.1, wait_for_present=True))
    assert result["state"] == "absent"
    assert calls["n"] >= 2
    assert 0.25 <= time.monotonic() - started < 1.5


def test_normalize_preserves_friendly_solution_field():
    result = normalize_captcha_result(
        {
            "present": True,
            "solved": False,
            "providers": ["friendlycaptcha"],
            "details": [
                {
                    "provider": "friendlycaptcha",
                    "kind": "v2",
                    "sitekey": "FC123",
                    "solution_field": "my-field",
                    "token_present": False,
                }
            ],
        }
    )
    assert result["details"][0]["solution_field"] == "my-field"


def test_namespace_exposes_captcha_functions_with_supplied_tools():
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(root / "src"), os.environ.get("PYTHONPATH")))),
    }
    program = """
from unittest.mock import MagicMock
from openbrowser.code_use.namespace import create_namespace

namespace = create_namespace(MagicMock(), tools=MagicMock())
for name in ("detect_captcha", "wait_for_captcha", "solve_captcha"):
    assert callable(namespace[name]), name
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
