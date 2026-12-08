"""Opt-in humanized pointer and typing helpers: bounds, order, and errors."""

import os
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from openbrowser.browser import humanize


def test_namespace_exposes_human_click_selector():
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(root / "src"), os.environ.get("PYTHONPATH")))),
    }
    program = """
from unittest.mock import MagicMock
from openbrowser.code_use.namespace import create_namespace

namespace = create_namespace(MagicMock())
assert callable(namespace["human_click_selector"])
with_tools = create_namespace(MagicMock(), tools=MagicMock())
assert callable(with_tools["human_click_selector"])
assert callable(with_tools["human_click_text"])
assert callable(with_tools["human_type"])
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr


def _session():
    session = MagicMock()
    session.session_id = "session"
    session.cdp_client.send.Input.dispatchKeyEvent = AsyncMock()
    session.cdp_client.send.Input.dispatchMouseEvent = AsyncMock()
    browser_session = MagicMock()
    browser_session.get_or_create_cdp_session = AsyncMock(return_value=session)
    return browser_session, session


@pytest.mark.asyncio
async def test_humanized_type_order_and_bounds():
    browser_session, session = _session()
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    message = await humanize.humanized_type(browser_session, "hi", rng=random.Random(1), sleep=sleep)

    assert message == "Typed 2 characters with humanized timing"
    assert session.cdp_client.send.Input.dispatchKeyEvent.await_count == 4
    kinds = [call.kwargs["params"]["type"] for call in session.cdp_client.send.Input.dispatchKeyEvent.await_args_list]
    assert kinds == ["keyDown", "keyUp", "keyDown", "keyUp"]
    holds = delays[0::2]
    gaps = delays[1::2]
    assert all(humanize.KEY_HOLD[0] <= value <= humanize.KEY_HOLD[1] for value in holds)
    assert all(humanize.CHAR_DELAY[0] <= value <= humanize.CHAR_DELAY[1] for value in gaps)


@pytest.mark.asyncio
async def test_humanized_click_path_order_and_bounds():
    _, session = _session()
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    await humanize.humanized_click_at(session, 200, 150, rng=random.Random(2), sleep=sleep)

    kinds = [call.kwargs["params"]["type"] for call in session.cdp_client.send.Input.dispatchMouseEvent.await_args_list]
    moves = [kind for kind in kinds if kind == "mouseMoved"]
    assert humanize.MOUSE_STEPS[0] <= len(moves) <= humanize.MOUSE_STEPS[1]
    assert kinds[-2:] == ["mousePressed", "mouseReleased"]
    move_delays = delays[: len(moves)]
    assert all(humanize.MOVE_DELAY[0] <= value <= humanize.MOVE_DELAY[1] for value in move_delays)
    assert humanize.HOLD_DELAY[0] <= delays[-1] <= humanize.HOLD_DELAY[1]


@pytest.mark.asyncio
async def test_humanized_click_text_uses_element_center(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(
        humanize,
        "_evaluate",
        AsyncMock(return_value={"status": "matched", "x": 120.0, "y": 80.0}),
    )
    clicked = {}

    async def click_at(session_arg, x, y, **kwargs):
        clicked.update({"x": x, "y": y})

    monkeypatch.setattr(humanize, "humanized_click_at", click_at)
    await humanize.humanized_click_text(browser_session, "Go")
    assert clicked == {"x": 120.0, "y": 80.0}


@pytest.mark.asyncio
async def test_humanized_click_selector_uses_element_center(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(
        humanize, "_evaluate_on_session", AsyncMock(return_value={"status": "ok", "x": 210.0, "y": 190.0})
    )
    clicked = {}

    async def click_at(session_arg, x, y, **kwargs):
        clicked.update({"x": x, "y": y})

    monkeypatch.setattr(humanize, "humanized_click_at", click_at)
    await humanize.humanized_click_selector(browser_session, "#target", timeout=1)
    assert clicked == {"x": 210.0, "y": 190.0}


@pytest.mark.asyncio
async def test_humanized_click_selector_invalid_raises(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(
        humanize,
        "_evaluate_on_session",
        AsyncMock(return_value={"status": "invalid", "message": "bad selector"}),
    )
    with pytest.raises(ValueError, match="invalid selector"):
        await humanize.humanized_click_selector(browser_session, "[")


@pytest.mark.asyncio
async def test_humanized_click_selector_special_target_raises(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(
        humanize,
        "_evaluate_on_session",
        AsyncMock(return_value={"status": "special", "message": "use click_selector_and_wait_for_new_tab()"}),
    )
    with pytest.raises(TypeError, match=r"dedicated helper|click_selector_and_wait_for_new_tab"):
        await humanize.humanized_click_selector(browser_session, "a[target=_blank]")


@pytest.mark.asyncio
async def test_humanized_click_selector_missing_times_out(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(humanize, "_evaluate_on_session", AsyncMock(return_value={"status": "missing"}))

    async def no_sleep(seconds):
        return None

    with pytest.raises(LookupError, match="No visible element"):
        await humanize.humanized_click_selector(browser_session, "#missing", timeout=0, sleep=no_sleep)


@pytest.mark.asyncio
async def test_humanized_click_text_missing_has_hint(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(humanize, "_evaluate_on_session", AsyncMock(return_value={"status": "missing"}))
    with pytest.raises(LookupError, match="get_browser_state_summary"):
        await humanize.humanized_click_text(browser_session, "Missing")


@pytest.mark.asyncio
async def test_humanized_type_rejects_bulk_text():
    browser_session, _ = _session()
    with pytest.raises(ValueError, match="send_keys"):
        await humanize.humanized_type(browser_session, "x" * (humanize.MAX_HUMAN_TYPE_CHARS + 1))
