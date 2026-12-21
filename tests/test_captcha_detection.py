"""CAPTCHA detection state mapping and namespace exposure."""

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbrowser.browser.captcha import (
    CAPTCHA_PROBE_JS,
    _merge_frame_results,
    captcha_state,
    detect_captcha_in_frames,
    normalize_captcha_result,
    wait_for_captcha_state,
)


def test_state_mapping():
    assert captcha_state(False, False) == "absent"
    assert captcha_state(True, False) == "needs_human"
    assert captcha_state(True, True) == "solved"
    assert captcha_state(False, True) == "solved"


def test_merge_frame_results_includes_typed_state():
    assert _merge_frame_results([])["state"] == "absent"
    assert _merge_frame_results([{"present": True, "solved": False}])["state"] == "needs_human"
    assert _merge_frame_results([{"present": True, "solved": True}])["state"] == "solved"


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


def _frame_session(session_id: str, response: dict, contexts: list[int | None]) -> SimpleNamespace:
    class Runtime:
        async def evaluate(self, **kwargs):
            contexts.append(kwargs["params"].get("contextId"))
            return {"result": {"value": response}}

    class Page:
        async def createIsolatedWorld(self, **kwargs):
            return {"executionContextId": 42}

    return SimpleNamespace(
        session_id=session_id,
        cdp_client=SimpleNamespace(send=SimpleNamespace(Runtime=Runtime(), Page=Page())),
    )


@pytest.mark.asyncio
async def test_detect_captcha_in_frames_merges_cross_origin_details():
    contexts: list[int | None] = []
    top = _frame_session(
        "top",
        {
            "present": True,
            "solved": False,
            "providers": ["turnstile"],
            "details": [
                {
                    "provider": "turnstile",
                    "kind": "managed",
                    "frame_url": "https://challenges.cloudflare.com/turnstile",
                }
            ],
        },
        contexts,
    )
    child = _frame_session(
        "child",
        {
            "present": True,
            "solved": False,
            "providers": ["turnstile"],
            "details": [{"provider": "turnstile", "kind": "managed", "sitekey": "site-key"}],
        },
        contexts,
    )
    sessions = {"top-target": top, "child-target": child}

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "root": {"id": "root", "url": "https://example.test", "frameTargetId": "top-target"},
                    "child": {
                        "id": "child",
                        "url": "https://challenges.cloudflare.com/turnstile?sitekey=site-key",
                        "frameTargetId": "child-target",
                        "parentFrameId": "root",
                    },
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            if target_id is None:
                return top
            return sessions[target_id]

    result = await detect_captcha_in_frames(Session())

    assert result["state"] == "needs_human"
    assert result["present"] is True
    assert result["solved"] is False
    assert result["providers"] == ["turnstile"]
    assert len(result["details"]) == 1
    detail = result["details"][0]
    assert detail["sitekey"] == "site-key"
    assert detail["sitekey_source"] == "widget"
    assert detail["frame_id"] == "child"
    assert detail["frame_target_id"] == "child-target"
    assert detail["frame_document_url"].startswith("https://challenges.cloudflare.com/")
    assert detail["frame_depth"] == 1
    assert contexts == [None, 42]


@pytest.mark.asyncio
async def test_detect_captcha_in_frames_reads_sitekey_from_frame_url():
    contexts: list[int | None] = []
    top = _frame_session(
        "top",
        {
            "present": True,
            "providers": ["recaptcha"],
            "details": [
                {
                    "provider": "recaptcha",
                    "kind": "v2_checkbox",
                    "frame_url": "https://www.google.com/recaptcha/api2/anchor",
                }
            ],
        },
        contexts,
    )
    child = _frame_session(
        "child",
        {
            "present": True,
            "providers": ["recaptcha"],
            "details": [{"provider": "recaptcha", "kind": "v2_checkbox"}],
        },
        contexts,
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "root": {"id": "root", "url": "https://example.test", "frameTargetId": "top"},
                    "anchor": {
                        "id": "anchor",
                        "url": "https://www.google.com/recaptcha/api2/anchor?k=frame-key",
                        "frameTargetId": "child",
                        "parentFrameId": "root",
                    },
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            return {"top": top, "child": child}[target_id]

    result = await detect_captcha_in_frames(Session())

    assert len(result["details"]) == 1
    detail = result["details"][0]
    assert detail["sitekey"] == "frame-key"
    assert detail["sitekey_source"] == "frame_url"
    assert detail["frame_depth"] == 1


@pytest.mark.asyncio
async def test_detect_captcha_in_frames_prefers_richer_inner_detail():
    contexts: list[int | None] = []
    top = _frame_session(
        "top",
        {
            "present": True,
            "providers": ["recaptcha"],
            "details": [
                {
                    "provider": "recaptcha",
                    "kind": "v2_checkbox",
                    "sitekey": "site",
                    "callback": "onSolved",
                }
            ],
        },
        contexts,
    )
    child = _frame_session(
        "child",
        {
            "present": True,
            "providers": ["recaptcha"],
            "details": [
                {
                    "provider": "recaptcha",
                    "kind": "v2_checkbox",
                    "sitekey": "site",
                    "token_present": True,
                }
            ],
        },
        contexts,
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "root": {"id": "root", "url": "https://example.test", "frameTargetId": "top"},
                    "anchor": {
                        "id": "anchor",
                        "url": "https://www.google.com/recaptcha/api2/anchor?k=site",
                        "frameTargetId": "child",
                        "parentFrameId": "root",
                    },
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            return {"top": top, "child": child}[target_id]

    result = await detect_captcha_in_frames(Session())

    assert len(result["details"]) == 1
    detail = result["details"][0]
    assert detail["token_present"] is True
    assert detail["callback"] == "onSolved"
    assert detail["frame_id"] == "anchor"
    assert detail["frame_depth"] == 1


@pytest.mark.asyncio
async def test_detect_captcha_in_frames_falls_back_to_focused_document():
    contexts: list[int | None] = []
    top = _frame_session(
        "top",
        {
            "present": True,
            "providers": ["hcaptcha"],
            "details": [{"provider": "hcaptcha", "kind": "checkbox", "sitekey": "hc"}],
        },
        contexts,
    )

    class Session:
        async def get_all_frames(self):
            raise RuntimeError("frame tree unavailable")

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            return top

    result = await detect_captcha_in_frames(Session())

    assert result["state"] == "needs_human"
    assert result["present"] is True
    assert result["providers"] == ["hcaptcha"]
    assert result["details"][0]["sitekey"] == "hc"
    assert contexts == [None]


@pytest.mark.asyncio
async def test_detect_captcha_in_frames_empty_frame_tree_returns_typed_state():
    contexts: list[int | None] = []
    top = _frame_session(
        "top",
        {
            "present": True,
            "providers": ["turnstile"],
            "details": [{"provider": "turnstile", "kind": "managed", "sitekey": "empty-tree"}],
        },
        contexts,
    )

    class Session:
        async def get_all_frames(self):
            return ({}, {})

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            return top

    result = await detect_captcha_in_frames(Session())

    assert result["state"] == "needs_human"
    assert result["present"] is True
    assert result["providers"] == ["turnstile"]
    assert result["details"][0]["sitekey"] == "empty-tree"
    assert contexts == [None]


@pytest.mark.asyncio
async def test_detect_captcha_in_frames_total_probe_failure_returns_absent_state():
    class Session:
        async def get_all_frames(self):
            raise RuntimeError("frame tree unavailable")

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            raise RuntimeError("top session unavailable")

    result = await detect_captcha_in_frames(Session())

    assert result == {
        "state": "absent",
        "present": False,
        "solved": False,
        "providers": [],
        "details": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_mode", ["empty", "raise"])
@pytest.mark.parametrize(
    ("probe", "expected"),
    [
        (None, "absent"),
        ({"present": False, "solved": False}, "absent"),
        ({"present": True, "solved": False, "providers": ["recaptcha"]}, "needs_human"),
        ({"present": True, "solved": True, "providers": ["recaptcha"]}, "solved"),
        ("raise", "absent"),
    ],
)
async def test_detect_captcha_in_frames_fallback_always_returns_typed_state(monkeypatch, frame_mode, probe, expected):
    from openbrowser.browser import captcha as captcha_module

    async def fake_probe(session, context_id):
        if probe == "raise":
            raise RuntimeError("probe failed")
        return dict(probe) if isinstance(probe, dict) else probe

    monkeypatch.setattr(captcha_module, "_evaluate_captcha_probe", fake_probe)

    class Session:
        async def get_all_frames(self):
            if frame_mode == "raise":
                raise RuntimeError("frame tree unavailable")
            return ({}, {})

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            return object()

    result = await detect_captcha_in_frames(Session())

    assert result["state"] == expected
    assert set(result) == {"state", "present", "solved", "providers", "details"}


@pytest.mark.asyncio
async def test_detect_captcha_in_frames_respects_frame_limit():
    contexts: list[int | None] = []
    top = _frame_session(
        "top",
        {
            "present": True,
            "providers": ["turnstile"],
            "details": [{"provider": "turnstile", "kind": "managed", "sitekey": "outer"}],
        },
        contexts,
    )
    child = _frame_session(
        "child",
        {
            "present": True,
            "providers": ["turnstile"],
            "details": [{"provider": "turnstile", "kind": "managed", "sitekey": "inner"}],
        },
        contexts,
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "root": {"id": "root", "url": "https://example.test", "frameTargetId": "top"},
                    "child": {
                        "id": "child",
                        "url": "https://challenges.cloudflare.com/turnstile",
                        "frameTargetId": "child",
                        "parentFrameId": "root",
                    },
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            return {"top": top, "child": child}[target_id]

    result = await detect_captcha_in_frames(Session(), max_frames=1)

    assert len(result["details"]) == 1
    assert result["details"][0]["sitekey"] == "outer"
    assert contexts == [None]


def test_captcha_probe_js_collects_open_shadow_roots():
    assert "element.shadowRoot" in CAPTCHA_PROBE_JS
    assert "collectShadowRoots" in CAPTCHA_PROBE_JS
    assert "roots.length < 128" in CAPTCHA_PROBE_JS


def test_geetest_provider_scripts_alone_do_not_mark_a_challenge():
    # A vendor-domain analytics script is not a GeeTest client script, and a
    # client script without a widget or token is not a challenge surface.
    assert 'script[src*="geetest.com"]' not in CAPTCHA_PROBE_JS
    assert "geetestV3Token || geetestV4Token || geetestV3Script" not in CAPTCHA_PROBE_JS
    assert "else if (geetestV3Token || geetestV4Token) {" in CAPTCHA_PROBE_JS
    assert 'script[src*="/gt.js"]' in CAPTCHA_PROBE_JS
    assert 'script[src*="geetest.com/get.php"]' in CAPTCHA_PROBE_JS
    assert 'script[src*="geetest.com/gettype.php"]' in CAPTCHA_PROBE_JS


def test_merge_drops_bare_recaptcha_v3_when_hcaptcha_widget_is_present():
    result = _merge_frame_results(
        [
            {
                "present": True,
                "solved": False,
                "providers": ["recaptcha", "hcaptcha"],
                "details": [
                    {
                        "provider": "recaptcha",
                        "kind": "v3_score",
                        "sitekey": None,
                        "action": None,
                        "token_present": False,
                        "frame_depth": 0,
                    },
                    {
                        "provider": "hcaptcha",
                        "kind": "checkbox",
                        "sitekey": "a5f74b19-9e45-40e0-b45d-47ff91b7a6c2",
                        "token_present": False,
                        "frame_depth": 0,
                    },
                ],
            }
        ]
    )

    assert result["providers"] == ["hcaptcha"]
    assert [detail["provider"] for detail in result["details"]] == ["hcaptcha"]


def test_merge_keeps_a_genuine_recaptcha_v3_detail():
    result = _merge_frame_results(
        [
            {
                "present": True,
                "solved": False,
                "providers": ["recaptcha"],
                "details": [
                    {
                        "provider": "recaptcha",
                        "kind": "v3_score",
                        "sitekey": "v3-key",
                        "action": "login",
                        "token_present": False,
                        "frame_depth": 0,
                    }
                ],
            }
        ]
    )

    assert result["providers"] == ["recaptcha"]
    assert result["details"][0]["kind"] == "v3_score"
