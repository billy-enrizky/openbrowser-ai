"""Opt-in humanized pointer and typing helpers: bounds, order, and errors."""

import math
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


def _typing_state(value="", start=0, end=None, tag="input"):
    return {
        "status": "ok",
        "tag": tag,
        "editable": True,
        "focused": True,
        "read_only": False,
        "disabled": False,
        "value": value,
        "selection_start": start,
        "selection_end": start if end is None else end,
    }


def _session():
    session = MagicMock()
    session.session_id = "session"
    session.cdp_client.send.Input.dispatchKeyEvent = AsyncMock()
    session.cdp_client.send.Input.dispatchMouseEvent = AsyncMock()
    session.cdp_client.send.Runtime.evaluate = AsyncMock(return_value={"result": {"value": _typing_state()}})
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

    params = [call.kwargs["params"] for call in session.cdp_client.send.Input.dispatchMouseEvent.await_args_list]
    kinds = [param["type"] for param in params]
    points = [param for param in params if param["type"] == "mouseMoved"]
    assert humanize.MOUSE_STEPS[0] <= len(points) <= humanize.MOUSE_STEPS[1]
    assert kinds[-2:] == ["mousePressed", "mouseReleased"]
    move_delays = delays[: len(points)]
    previous = (10.0, 10.0)
    for point, delay in zip(points, move_delays, strict=True):
        distance = math.hypot(point["x"] - previous[0], point["y"] - previous[1])
        floor = distance / humanize.MAX_POINTER_SPEED_PX_S
        assert delay >= floor
        assert delay <= max(humanize.MOVE_TAIL[1], floor)
        previous = (point["x"], point["y"])
    assert humanize.HOLD_DELAY[0] <= delays[-1] <= humanize.HOLD_DELAY[1]


def test_human_click_offset_avoids_exact_center():
    for seed in range(20):
        offset_x, offset_y = humanize._human_click_offset(500.0, 40.0, random.Random(seed))
        assert 4.0 <= abs(offset_x) <= 12.0
        assert 4.0 <= abs(offset_y) <= 8.0
    assert humanize._human_click_offset(10.0, 10.0, random.Random(0)) == (0.0, 0.0)


def test_plan_move_delays_keeps_tail_share():
    for seed in range(20):
        for steps in range(humanize.MOUSE_STEPS[0], humanize.MOUSE_STEPS[1] + 1):
            delays = humanize._plan_move_delays(random.Random(seed), steps)
            tails = [value for value in delays if humanize.MOVE_TAIL[0] <= value <= humanize.MOVE_TAIL[1]]
            regular = [value for value in delays if humanize.MOVE_DELAY[0] <= value <= humanize.MOVE_DELAY[1]]
            assert len(delays) == steps
            assert len(tails) == steps // humanize.MOVE_TAIL_EVERY
            assert len(tails) + len(regular) == steps


def test_planned_session_keeps_detector_bucket_share():
    # Pixelscan counts a robotic pattern when fewer than a tenth of the pointer
    # intervals fall in distinct 10 ms buckets. Eight clicks with the measured
    # probe pacing must stay below that ratio for every checked seed.
    for seed in range(20):
        rng = random.Random(seed)
        intervals = []
        for _ in range(8):
            steps = rng.randint(humanize.MOUSE_STEPS[0], humanize.MOUSE_STEPS[1])
            intervals.extend(delay * 1000.0 for delay in humanize._plan_move_delays(rng, steps))
            intervals.append(rng.uniform(500.0, 2500.0))
        buckets = {10 * round(value / 10) for value in intervals}
        assert len(buckets) >= 0.1 * len(intervals)


@pytest.mark.asyncio
async def test_humanized_click_starts_where_the_pointer_stopped():
    _, session = _session()

    async def sleep(seconds):
        return None

    await humanize.humanized_click_at(session, 300, 200, rng=random.Random(3), sleep=sleep)
    session.cdp_client.send.Input.dispatchMouseEvent.reset_mock()
    await humanize.humanized_click_at(session, 500, 300, rng=random.Random(4), sleep=sleep)

    moves = [
        call.kwargs["params"]
        for call in session.cdp_client.send.Input.dispatchMouseEvent.await_args_list
        if call.kwargs["params"]["type"] == "mouseMoved"
    ]
    first = moves[0]
    assert abs(first["x"] - 300) < 30
    assert abs(first["y"] - 200) < 30


@pytest.mark.asyncio
async def test_remember_pointer_position_feeds_the_next_click():
    _, session = _session()

    async def sleep(seconds):
        return None

    humanize.remember_pointer_position(session, 700, 500)
    await humanize.humanized_click_at(session, 900, 600, rng=random.Random(5), sleep=sleep)

    first = next(
        call.kwargs["params"]
        for call in session.cdp_client.send.Input.dispatchMouseEvent.await_args_list
        if call.kwargs["params"]["type"] == "mouseMoved"
    )
    assert abs(first["x"] - 700) < 30
    assert abs(first["y"] - 500) < 30


@pytest.mark.asyncio
async def test_humanized_click_text_avoids_exact_center(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(
        humanize,
        "_evaluate",
        AsyncMock(
            return_value={
                "status": "matched",
                "x": 120.0,
                "y": 80.0,
                "width": 200.0,
                "height": 40.0,
            }
        ),
    )
    clicked = {}

    async def click_at(session_arg, x, y, **kwargs):
        clicked.update({"x": x, "y": y})

    monkeypatch.setattr(humanize, "humanized_click_at", click_at)
    rng = random.Random(0)
    await humanize.humanized_click_text(browser_session, "Go", rng=rng)
    expected_x, expected_y = humanize._human_click_offset(200.0, 40.0, random.Random(0))
    assert clicked == {"x": 120.0 + expected_x, "y": 80.0 + expected_y}


@pytest.mark.asyncio
async def test_humanized_click_text_missing_includes_retry_hints(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(humanize, "_evaluate", AsyncMock(return_value={"status": "missing"}))
    with pytest.raises(LookupError) as error:
        await humanize.humanized_click_text(browser_session, "Row title")
    message = str(error.value)
    assert "exact=False" in message
    assert "timeout=5.0" in message


@pytest.mark.asyncio
async def test_humanized_click_selector_avoids_exact_center(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(
        humanize,
        "_evaluate_on_session",
        AsyncMock(
            return_value={
                "status": "ok",
                "x": 210.0,
                "y": 190.0,
                "width": 200.0,
                "height": 100.0,
            }
        ),
    )
    clicked = {}

    async def click_at(session_arg, x, y, **kwargs):
        clicked.update({"x": x, "y": y})

    monkeypatch.setattr(humanize, "humanized_click_at", click_at)
    await humanize.humanized_click_selector(browser_session, "#target", timeout=1, rng=random.Random(0))
    expected_x, expected_y = humanize._human_click_offset(200.0, 100.0, random.Random(0))
    assert clicked == {"x": 210.0 + expected_x, "y": 190.0 + expected_y}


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
async def test_humanized_click_text_matches_accessible_names(monkeypatch):
    browser_session, _ = _session()
    evaluate = AsyncMock(return_value={"status": "matched", "x": 10.0, "y": 20.0, "width": 30.0, "height": 40.0})
    monkeypatch.setattr(humanize, "_evaluate", evaluate)
    clicked = {}

    async def click_at(session_arg, x, y, **kwargs):
        clicked.update({"x": x, "y": y})

    monkeypatch.setattr(humanize, "humanized_click_at", click_at)
    await humanize.humanized_click_text(browser_session, "Reply", rng=random.Random(0))
    expression = evaluate.await_args.args[1]
    assert "getAttribute('aria-label')" in expression
    assert "labelParts" in expression
    assert "countLike" in expression
    assert "values.includes(target)" in expression
    assert clicked


@pytest.mark.asyncio
async def test_humanized_type_rejects_bulk_text():
    browser_session, _ = _session()
    with pytest.raises(ValueError, match="send_keys"):
        await humanize.humanized_type(browser_session, "x" * (humanize.MAX_HUMAN_TYPE_CHARS + 1))


@pytest.mark.asyncio
async def test_humanized_type_requires_editable_focus(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(humanize, "_typing_state", AsyncMock(return_value={"status": "not_editable", "tag": "body"}))
    with pytest.raises(LookupError, match="focused input"):
        await humanize.humanized_type(browser_session, "hi")


@pytest.mark.asyncio
async def test_humanized_type_rejects_invalid_typo_rate():
    browser_session, _ = _session()
    for rate in (-0.1, 0.2, float("nan"), True):
        with pytest.raises((TypeError, ValueError)):
            await humanize.humanized_type(browser_session, "hi", typo_rate=rate)


@pytest.mark.asyncio
async def test_humanized_type_checked_typo_recovery(monkeypatch):
    browser_session, session = _session()
    states = [
        _typing_state(""),
        _typing_state(""),
        _typing_state("x", start=1, end=1),
        _typing_state(""),
        _typing_state("hi", start=2, end=2),
    ]
    monkeypatch.setattr(humanize, "_typing_state", AsyncMock(side_effect=states))
    monkeypatch.setattr(humanize, "_wrong_character", MagicMock(side_effect=["x", None]))

    class Rng:
        def random(self):
            return 0.0

        def uniform(self, minimum, maximum):
            return minimum

        def lognormvariate(self, mu, sigma):
            return 95.0

        def randint(self, minimum, maximum):
            return minimum

    message = await humanize.humanized_type(browser_session, "hi", typo_rate=0.1, rng=Rng(), sleep=AsyncMock())
    assert message == "Typed 2 characters with humanized timing and corrected 1 typo(s)"
    kinds = [call.kwargs["params"]["type"] for call in session.cdp_client.send.Input.dispatchKeyEvent.await_args_list]
    assert kinds.count("keyDown") == 4
    assert kinds.count("keyUp") == 4
    backspaces = [
        call.kwargs["params"]
        for call in session.cdp_client.send.Input.dispatchKeyEvent.await_args_list
        if call.kwargs["params"].get("key") == "Backspace"
    ]
    assert len(backspaces) == 2


@pytest.mark.asyncio
async def test_humanized_type_value_only_typo_recovery(monkeypatch):
    browser_session, _ = _session()

    def value_only(value=""):
        state = _typing_state(value)
        state["selection_start"] = None
        state["selection_end"] = None
        return state

    states = [
        value_only("pre"),
        value_only("pre"),
        value_only("prex"),
        value_only("pre"),
        value_only("prehi"),
    ]
    monkeypatch.setattr(humanize, "_typing_state", AsyncMock(side_effect=states))
    monkeypatch.setattr(humanize, "_wrong_character", MagicMock(side_effect=["x", None]))
    monkeypatch.setattr(humanize, "_type_key", AsyncMock())
    press_backspace = AsyncMock()
    press_end = AsyncMock()
    monkeypatch.setattr(humanize, "_press_backspace", press_backspace)
    monkeypatch.setattr(humanize, "_press_end", press_end)

    class Rng:
        def random(self):
            return 0.0

        def uniform(self, minimum, maximum):
            return minimum

        def lognormvariate(self, mu, sigma):
            return 95.0

        def randint(self, minimum, maximum):
            return minimum

    message = await humanize.humanized_type(browser_session, "hi", typo_rate=0.1, rng=Rng(), sleep=AsyncMock())
    assert message == "Typed 2 characters with humanized timing and corrected 1 typo(s)"
    press_end.assert_awaited_once()
    press_backspace.assert_awaited_once()


@pytest.mark.asyncio
async def test_humanized_type_aborts_when_typo_restore_fails(monkeypatch):
    browser_session, _ = _session()
    states = [
        _typing_state(""),
        _typing_state(""),
        _typing_state("x", start=1, end=1),
        _typing_state("broken", start=6, end=6),
    ]
    monkeypatch.setattr(humanize, "_typing_state", AsyncMock(side_effect=states))
    monkeypatch.setattr(humanize, "_wrong_character", MagicMock(side_effect=["x", None]))
    monkeypatch.setattr(humanize, "_type_key", AsyncMock())
    monkeypatch.setattr(humanize, "_press_backspace", AsyncMock())

    class Rng:
        def random(self):
            return 0.0

        def uniform(self, minimum, maximum):
            return minimum

        def lognormvariate(self, mu, sigma):
            return 95.0

        def randint(self, minimum, maximum):
            return minimum

    with pytest.raises(RuntimeError, match="could not restore"):
        await humanize.humanized_type(browser_session, "hi", typo_rate=0.1, rng=Rng(), sleep=AsyncMock())


@pytest.mark.asyncio
async def test_humanized_type_skips_typo_for_non_empty_selection(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(
        humanize,
        "_typing_state",
        AsyncMock(
            side_effect=[
                _typing_state("abc", start=1, end=2),
                _typing_state("abc", start=1, end=2),
                _typing_state("aHIc", start=3, end=3),
            ]
        ),
    )
    monkeypatch.setattr(humanize, "_wrong_character", MagicMock(side_effect=["x", None]))
    monkeypatch.setattr(humanize, "_type_key", AsyncMock())
    backspace = AsyncMock()
    monkeypatch.setattr(humanize, "_press_backspace", backspace)

    class Rng:
        def random(self):
            return 0.0

        def uniform(self, minimum, maximum):
            return minimum

        def lognormvariate(self, mu, sigma):
            return 95.0

        def randint(self, minimum, maximum):
            return minimum

    message = await humanize.humanized_type(browser_session, "HI", typo_rate=0.1, rng=Rng(), sleep=AsyncMock())
    assert message == "Typed 2 characters with humanized timing"
    backspace.assert_not_awaited()


@pytest.mark.asyncio
async def test_humanized_type_typo_rate_rejects_non_ascii():
    browser_session, _ = _session()
    with pytest.raises(ValueError, match="ASCII"):
        await humanize.humanized_type(browser_session, "café", typo_rate=0.1)


@pytest.mark.asyncio
async def test_humanized_type_typo_rate_rejects_non_ascii_field_value(monkeypatch):
    browser_session, _ = _session()
    monkeypatch.setattr(humanize, "_typing_state", AsyncMock(return_value=_typing_state("café", start=4, end=4)))
    with pytest.raises(ValueError, match="ASCII field value"):
        await humanize.humanized_type(browser_session, "hi", typo_rate=0.1)


@pytest.mark.asyncio
async def test_humanized_type_rejects_lost_focus(monkeypatch):
    browser_session, _ = _session()
    state = _typing_state()
    state["focused"] = False
    monkeypatch.setattr(humanize, "_typing_state", AsyncMock(return_value=state))
    with pytest.raises(LookupError, match="lost focus"):
        await humanize.humanized_type(browser_session, "hi")
