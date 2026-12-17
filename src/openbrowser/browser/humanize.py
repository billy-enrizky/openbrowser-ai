"""Opt-in human-like pointer and keyboard input over CDP.

These helpers trade speed for behavioral realism. The default fast paths are
unchanged. Bounds are explicit: pointer paths use 6 to 16 samples at 8 to 45 ms
with every sixth gap drawn from a 90 to 500 ms tail, typing holds each key 70
to 140 ms with a lognormal gap, and optional typo recovery verifies a wrong
character and its Backspace before continuing.

Detectors such as Pixelscan bucket the intervals between delivered pointer
events and flag a session when fewer than a tenth of the intervals fall in
distinct 10 ms buckets. A uniform sub-frame stream collapses to one or two
buckets, and a uniform 8 to 50 ms stream still runs out of buckets once a
session passes about fifty events. The fixed tail keeps the share of uncommon
intervals above that threshold.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import random
import time
from typing import Any

MOUSE_STEPS = (6, 16)
MOVE_DELAY = (0.008, 0.045)
MOVE_TAIL = (0.090, 0.500)
MOVE_TAIL_EVERY = 6
MAX_POINTER_SPEED_PX_S = 3000.0
HOLD_DELAY = (0.05, 0.20)
CLICK_TRAVEL_MS = (150.0, 600.0)
CLICK_CURVE_PX = (2.0, 8.0)
CLICK_TREMOR_PX = (1.2, 2.4)
# Resting hand tremor measured from mouse cursor signals: mean 6.81 Hz,
# median 6 Hz over 19 million searchers (npj Digital Medicine 2019,
# https://www.nature.com/articles/s41746-019-0171-4).
TREMOR_HZ = (8.0, 12.0)
KEY_HOLD = (0.070, 0.140)
CHAR_DELAY = (0.035, 0.80)
TYPE_GAP_MS = (35.0, 300.0)
TYPE_PAUSE_MS = (40.0, 120.0)
TYPE_HESITATION_MS = (120.0, 350.0)
TYPE_HESITATION_EVERY = (12, 20)
TYPE_MEAN_MS = 95.0
TYPE_SIGMA = 0.50
MAX_HUMAN_TYPE_CHARS = 300
MAX_TYPO_RATE = 0.1
TYPO_NOTICE = (0.18, 0.40)
TYPO_CORRECTION = (0.05, 0.13)

TYPING_STATE_JS = """(() => {
  let element = document.activeElement;
  while (element && element.shadowRoot && element.shadowRoot.activeElement) {
    element = element.shadowRoot.activeElement;
  }
  if (!element) return {status: 'missing'};
  const tag = element.tagName ? element.tagName.toLowerCase() : '';
  const editable = tag === 'input' || tag === 'textarea' || element.isContentEditable === true;
  if (!editable) return {status: 'not_editable', tag};
  const root = typeof element.getRootNode === 'function' ? element.getRootNode() : document;
  return {
    status: 'ok',
    tag,
    editable,
    focused: Boolean(root && root.activeElement === element),
    read_only: Boolean(element.readOnly),
    disabled: Boolean(element.disabled),
    value: typeof element.value === 'string' ? element.value : null,
    selection_start: typeof element.selectionStart === 'number' ? element.selectionStart : null,
    selection_end: typeof element.selectionEnd === 'number' ? element.selectionEnd : null
  };
})()"""

_TYPO_NEIGHBORS = {
    "a": "sqwz",
    "b": "vghn",
    "c": "xdfv",
    "d": "serfc",
    "e": "wsdr",
    "f": "drtgv",
    "g": "ftyhb",
    "h": "gyujn",
    "i": "ujko",
    "j": "huikn",
    "k": "jiolm",
    "l": "kop",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "awedxz",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}
_TYPO_PUNCTUATION = {
    " ": "v",
    ".": ",",
    ",": ".",
    "-": "=",
    "=": "-",
    "/": ";",
    ";": "'",
    ":": "'",
    "'": ";",
    '"': "'",
    "[": "]",
    "]": "[",
    "\\": "/",
    "!": "@",
    "@": "!",
    "?": "/",
    "+": "=",
    "_": "-",
}

CLICK_SELECTOR_CENTER_JS = """(function(params) {
  let candidates;
  try { candidates = Array.from(document.querySelectorAll(params.selector)); }
  catch (error) { return {status: 'invalid', message: error.message}; }
  if (!candidates.length) return {status: 'missing'};
  const element = candidates.find(candidate => {
    if (candidate.hidden || candidate.disabled) return false;
    if (candidate.closest('[hidden], [aria-hidden="true"]')) return false;
    const style = getComputedStyle(candidate);
    const hiddenStyle =
      style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse';
    if (hiddenStyle) return false;
    const rect = candidate.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  });
  if (!element) return {status: 'missing'};
  const anchor = element.closest('a');
  if (anchor) {
    const opensNewTab = anchor.target.trim().toLowerCase() === '_blank';
    if (opensNewTab || anchor.hasAttribute('download')) {
      return {
        status: 'special',
        message: 'use click_selector_and_wait_for_new_tab() or wait_for_download() for this target'
      };
    }
  }
  const rect = element.getBoundingClientRect();
  const x = rect.left + rect.width / 2;
  const y = rect.top + rect.height / 2;
  if (x < 0 || y < 0 || x >= window.innerWidth || y >= window.innerHeight) return {status: 'hidden'};
  const top = document.elementFromPoint(x, y);
  if (!top || (top !== element && !element.contains(top))) return {status: 'covered'};
  const form = element.form || element.closest('form');
  const bypassValidation = element instanceof HTMLButtonElement && element.formNoValidate;
  const buttonSubmit = element instanceof HTMLButtonElement &&
    (element.type || 'submit').toLowerCase() === 'submit' && !!form;
  const inputSubmit = element instanceof HTMLInputElement &&
    (element.type || '').toLowerCase() === 'submit' && !!form;
  const isSubmit = (buttonSubmit || inputSubmit) &&
    (bypassValidation || typeof form.checkValidity !== 'function' || form.checkValidity());
  const href = anchor ? (anchor.getAttribute('href') || '').trim() : '';
  const isNavLink = !!href && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:');
  const mayNavigate = isSubmit || isNavLink;
  const navToken = mayNavigate ? (window.__obClickNavToken = (window.__obClickNavToken || 0) + 1) : null;
  return {status: 'ok', x, y, width: rect.width, height: rect.height, mayNavigate, navToken};
})"""


CLICK_TEXT_CENTER_JS = """(function(params) {
  const norm = value => String(value || '').replace(/\\s+/g, ' ').trim();
  const visible = element => {
    if (!element || element.hidden || element.disabled) return false;
    if (element.closest('[hidden], [aria-hidden="true"]')) return false;
    const style = getComputedStyle(element);
    if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') return false;
    const rect = element.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const target = norm(params.text);
  const wanted = params.exact ? target : target.toLowerCase();
  const candidates = Array.from(document.querySelectorAll(
    'button,a,label,input[type="submit"],input[type="button"],[role="button"],[role="option"],[role="radio"],[role="checkbox"],[role="tab"],[role="link"],[role="menuitem"],li'
  ));
  const labelParts = value => String(value || '')
    .split(/[\\n|;]|\\.\\s+/).map(norm).filter(Boolean);
  const names = element => {
    const values = [];
    const seen = new Set();
    const add = value => {
      const normalized = norm(value);
      if (!normalized || seen.has(normalized)) return;
      seen.add(normalized);
      values.push(normalized);
    };
    for (const value of [
      element.innerText, element.textContent, element.value,
      element.getAttribute('aria-label'), element.getAttribute('title'),
      element.getAttribute('alt')
    ]) add(value);
    const countLike = value => /^\\s*\\d[\\d,]*(?:\\s|$)/.test(String(value || ''));
    const actionSegment = value => {
      const parts = labelParts(value);
      if (parts.length < 2) return '';
      const first = parts[0];
      const last = parts[parts.length - 1];
      if (countLike(first) && !countLike(last)) return last;
      if (countLike(last) && !countLike(first)) return first;
      return '';
    };
    for (const value of [element.getAttribute('aria-label'), element.getAttribute('title')]) {
      add(actionSegment(value));
    }
    return values;
  };
  const match = candidates.find(element => {
    if (!visible(element)) return false;
    if (params.role) {
      const actual = element.getAttribute('role') || element.tagName.toLowerCase();
      if (actual !== params.role) return false;
    }
    const values = names(element);
    return params.exact ? values.includes(target) : values.some(value => value.toLowerCase().includes(wanted));
  });
  if (!match) return {status: 'missing'};
  const rect = match.getBoundingClientRect();
  return {
    status: 'matched',
    x: rect.x + rect.width / 2,
    y: rect.y + rect.height / 2,
    width: rect.width,
    height: rect.height
  };
})"""


def _validate_text(text: Any, helper: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{helper}() text must be a non-empty string")
    return text


async def _evaluate_on_session(session: Any, expression: str) -> Any:
    result = await session.cdp_client.send.Runtime.evaluate(
        params={"expression": expression, "returnByValue": True},
        session_id=session.session_id,
    )
    return result.get("result", {}).get("value")


async def _evaluate(browser_session: Any, expression: str) -> Any:
    session = await browser_session.get_or_create_cdp_session()
    return await _evaluate_on_session(session, expression)


async def _dispatch_mouse(session: Any, kind: str, x: float, y: float) -> None:
    await session.cdp_client.send.Input.dispatchMouseEvent(
        params={
            "type": kind,
            "x": x,
            "y": y,
            "button": "left",
            "clickCount": 1,
            "buttons": 1 if kind in ("mouseMoved", "mousePressed") else 0,
        },
        session_id=session.session_id,
    )


def _pointer_origin(session: Any) -> tuple[float, float]:
    """Last pointer position for this session, or the default origin."""
    origin = getattr(session, "_humanize_pointer", None)
    if isinstance(origin, tuple) and len(origin) == 2:
        return float(origin[0]), float(origin[1])
    return 10.0, 10.0


def _remember_pointer(session: Any, x: float, y: float) -> None:
    with contextlib.suppress(Exception):
        session._humanize_pointer = (x, y)


def remember_pointer_position(session: Any, x: float, y: float) -> None:
    """Record a pointer move made outside the humanized helpers."""
    _remember_pointer(session, x, y)


def _plan_move_delays(rng: random.Random, steps: int) -> list[float]:
    """Seconds to wait before each of ``steps`` pointer samples.

    Exactly ``steps // MOVE_TAIL_EVERY`` gaps are drawn from the slow tail at
    random positions, so the share of uncommon intervals cannot fall below the
    detector threshold as a session grows.
    """
    tails = set(rng.sample(range(1, steps + 1), steps // MOVE_TAIL_EVERY))
    return [rng.uniform(*MOVE_TAIL) if index in tails else rng.uniform(*MOVE_DELAY) for index in range(1, steps + 1)]


async def humanized_click_at(
    session: Any,
    x: float,
    y: float,
    *,
    rng: random.Random | None = None,
    sleep: Any = asyncio.sleep,
) -> None:
    """Move on a minimum-jerk arc with tremor, then press and release."""
    rng = rng or random.Random()
    start_x, start_y = _pointer_origin(session)
    dx = x - start_x
    dy = y - start_y
    distance = math.hypot(dx, dy)
    travel_ms = min(CLICK_TRAVEL_MS[1], max(CLICK_TRAVEL_MS[0], 150.0 + 0.7 * distance))
    travel_ms *= rng.uniform(0.9, 1.1)
    sample_ms = rng.uniform(*MOVE_DELAY)
    steps = max(MOUSE_STEPS[0], min(MOUSE_STEPS[1], round(travel_ms / (sample_ms * 1000.0))))
    curve = rng.uniform(*CLICK_CURVE_PX) * rng.choice((-1.0, 1.0))
    tremor = rng.uniform(*CLICK_TREMOR_PX)
    tremor_hz = rng.uniform(*TREMOR_HZ)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    if distance:
        perp_x, perp_y = -dy / distance, dx / distance
    else:
        perp_x = perp_y = 0.0
    delays = _plan_move_delays(rng, steps)

    def build(gaps: list[float]) -> tuple[list[tuple[float, float]], list[float]]:
        """Points and effective gaps, with tremor phase advanced by real time."""
        points: list[tuple[float, float]] = []
        effective: list[float] = []
        elapsed = 0.0
        previous = (start_x, start_y)
        for index, planned in enumerate(gaps, start=1):
            t = index / steps
            progress = 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5
            curve_offset = math.sin(math.pi * t) * curve
            angle = 2.0 * math.pi * tremor_hz * elapsed + phase
            fade = 1.0 - 0.5 * t
            point = (
                start_x + dx * progress + perp_x * curve_offset + math.sin(angle) * tremor * fade,
                start_y + dy * progress + perp_y * curve_offset + math.cos(angle) * tremor * fade,
            )
            step_distance = math.hypot(point[0] - previous[0], point[1] - previous[1])
            # The gap precedes this sample, so the speed bound applies to the
            # step it introduces.
            gap = max(planned, step_distance / MAX_POINTER_SPEED_PX_S)
            points.append(point)
            effective.append(gap)
            elapsed += gap
            previous = point
        return points, effective

    # The speed floor lengthens some gaps after the geometry is known, so a
    # second pass advances tremor phase by the effective times, not the plan.
    points, effective = build(delays)
    points, effective = build(effective)
    for point, gap in zip(points, effective, strict=True):
        await sleep(gap)
        await _dispatch_mouse(session, "mouseMoved", point[0], point[1])
    await _dispatch_mouse(session, "mousePressed", x, y)
    await sleep(rng.uniform(*HOLD_DELAY))
    await _dispatch_mouse(session, "mouseReleased", x, y)
    _remember_pointer(session, x, y)


def _human_click_offset(width: float, height: float, rng: random.Random) -> tuple[float, float]:
    bias_x = -1.0 if rng.random() < 0.5 else 1.0
    bias_y = -1.0 if rng.random() < 0.5 else 1.0
    offset_x = min(max(width * 0.12, 4.0), 12.0) * bias_x if width >= 24.0 else 0.0
    offset_y = min(max(height * 0.12, 4.0), 8.0) * bias_y if height >= 18.0 else 0.0
    return offset_x, offset_y


async def humanized_click_text(
    browser_session: Any,
    text: str,
    *,
    exact: bool = True,
    role: str | None = None,
    rng: random.Random | None = None,
    sleep: Any = asyncio.sleep,
) -> None:
    """Click the first visible element whose text or accessible name matches with a humanized pointer path."""
    _validate_text(text, "human_click_text")
    if not isinstance(exact, bool):
        raise TypeError("human_click_text() exact must be a boolean")
    if role is not None and (not isinstance(role, str) or not role.strip()):
        raise ValueError("human_click_text() role must be a non-empty string or None")
    expression = f"({CLICK_TEXT_CENTER_JS})({json.dumps({'text': text, 'exact': exact, 'role': role})})"
    result = await _evaluate(browser_session, expression)
    if not isinstance(result, dict) or result.get("status") != "matched":
        raise LookupError(
            f"No visible element with text {text!r}. Pass a distinct label, "
            "pass exact=False when the visible label is part of a longer row, "
            "retry with timeout=5.0 for late content, "
            "or call get_browser_state_summary(); use click_text() for the fast path."
        )
    x = result.get("x")
    y = result.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise RuntimeError("human_click_text() received invalid element coordinates")
    rng = rng or random.Random()
    width = float(result.get("width", 0) or 0)
    height = float(result.get("height", 0) or 0)
    offset_x, offset_y = _human_click_offset(width, height, rng)
    session = await browser_session.get_or_create_cdp_session()
    await humanized_click_at(session, float(x) + offset_x, float(y) + offset_y, rng=rng, sleep=sleep)


async def humanized_click_selector(
    browser_session: Any,
    selector: str,
    *,
    timeout: float = 5.0,  # noqa: ASYNC109 - polling owns the deadline
    rng: random.Random | None = None,
    sleep: Any = asyncio.sleep,
) -> dict[str, Any]:
    """Click a CSS selector with a humanized pointer path and return navigation state."""
    if not isinstance(selector, str) or not selector.strip():
        raise ValueError("human_click_selector() selector must be a non-empty string")
    try:
        timeout_seconds = float(timeout)
    except (TypeError, ValueError, OverflowError):
        timeout_seconds = 5.0
    if timeout_seconds != timeout_seconds or timeout_seconds == float("inf"):
        timeout_seconds = 5.0
    timeout_seconds = min(max(timeout_seconds, 0.0), 300.0)
    expression = f"({CLICK_SELECTOR_CENTER_JS})({json.dumps({'selector': selector})})"
    rng = rng or random.Random()
    session = await browser_session.get_or_create_cdp_session()
    deadline = time.monotonic() + timeout_seconds
    while True:
        result = await _evaluate_on_session(session, expression)
        status = result.get("status") if isinstance(result, dict) else None
        if status == "ok":
            x = result.get("x")
            y = result.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                raise RuntimeError("human_click_selector() received invalid element coordinates")
            width = float(result.get("width", 0) or 0)
            height = float(result.get("height", 0) or 0)
            offset_x, offset_y = _human_click_offset(width, height, rng)
            await humanized_click_at(session, float(x) + offset_x, float(y) + offset_y, rng=rng, sleep=sleep)
            return {
                "may_navigate": result.get("mayNavigate") is True,
                "nav_token": result.get("navToken"),
            }
        if status == "invalid":
            message = result.get("message") if isinstance(result, dict) else "invalid selector"
            raise ValueError(f"human_click_selector() invalid selector {selector!r}: {message}")
        if status == "special":
            message = result.get("message") if isinstance(result, dict) else "the target needs a dedicated helper"
            raise TypeError(f"human_click_selector() cannot use {selector!r}: {message}")
        if time.monotonic() >= deadline:
            raise LookupError(f"No visible element matches CSS selector {selector!r} within {timeout_seconds} seconds")
        await asyncio.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


def _validate_typo_rate(typo_rate: Any) -> float:
    if isinstance(typo_rate, bool) or not isinstance(typo_rate, (int, float)):
        raise TypeError("human_type() typo_rate must be a number between 0 and 0.1")
    rate = float(typo_rate)
    if not math.isfinite(rate) or rate < 0.0 or rate > MAX_TYPO_RATE:
        raise ValueError(f"human_type() typo_rate must be between 0 and {MAX_TYPO_RATE}")
    return rate


def _typing_key_params(character: str, event_type: str) -> dict[str, Any]:
    code = f"Key{character.upper()}" if character.isalpha() else ""
    if character.isdigit():
        code = f"Digit{character}"
    elif not code:
        code = {
            " ": "Space",
            ".": "Period",
            ",": "Comma",
            "-": "Minus",
            "_": "Minus",
            "/": "Slash",
            "?": "Slash",
            ";": "Semicolon",
            ":": "Semicolon",
            "=": "Equal",
            "+": "Equal",
            "'": "Quote",
            '"': "Quote",
            "[": "BracketLeft",
            "]": "BracketRight",
            "\\": "Backslash",
            "!": "Digit1",
            "@": "Digit2",
        }.get(character, "")
    params: dict[str, Any] = {
        "type": event_type,
        "key": character,
        "code": code,
        "modifiers": 8 if character.isupper() or character in '!@#$%^&*()_+{}|:"<>?~' else 0,
    }
    if event_type == "keyDown":
        params["text"] = character
        if character.isupper():
            params["unmodifiedText"] = character.lower()
    return params


async def _typing_state(session: Any) -> dict[str, Any]:
    result = await _evaluate_on_session(session, TYPING_STATE_JS)
    return result if isinstance(result, dict) else {}


def _require_editable_typing_state(state: dict[str, Any], typo_rate: float, *, value_only: bool = False) -> None:
    if state.get("status") != "ok" or not state.get("editable"):
        raise LookupError(
            "human_type() needs a focused input, textarea, or contenteditable element; click the field first"
        )
    if state.get("focused") is not True:
        raise LookupError("human_type() lost focus during typing")
    if state.get("read_only") or state.get("disabled"):
        raise LookupError("human_type() cannot type into a read-only or disabled field")
    if typo_rate > 0.0:
        if state.get("tag") not in {"input", "textarea"}:
            raise ValueError("human_type() typo_rate requires a focused input or textarea")
        if not isinstance(state.get("value"), str):
            raise ValueError("human_type() typo_rate requires a field that exposes a text value")
        if not value_only and (
            not isinstance(state.get("selection_start"), int) or not isinstance(state.get("selection_end"), int)
        ):
            raise ValueError("human_type() typo_rate requires a field that exposes a text selection")


def _replace_typed_selection(value: str, start: int, end: int, text: str) -> str:
    start = max(0, min(start, len(value)))
    end = max(start, min(end, len(value)))
    return value[:start] + text + value[end:]


def _wrong_character(character: str, rng: random.Random) -> str | None:
    if character.isalpha():
        neighbors = _TYPO_NEIGHBORS.get(character.lower())
        return rng.choice(neighbors) if neighbors else None
    if character.isdigit():
        return str((int(character) + rng.choice((-1, 1))) % 10)
    return _TYPO_PUNCTUATION.get(character)


async def _type_key(session: Any, character: str, rng: random.Random, sleep: Any) -> None:
    await session.cdp_client.send.Input.dispatchKeyEvent(
        params=_typing_key_params(character, "keyDown"),
        session_id=session.session_id,
    )
    await sleep(rng.uniform(*KEY_HOLD))
    await session.cdp_client.send.Input.dispatchKeyEvent(
        params=_typing_key_params(character, "keyUp"),
        session_id=session.session_id,
    )


async def _press_backspace(session: Any, rng: random.Random, sleep: Any) -> None:
    params = {
        "type": "keyDown",
        "key": "Backspace",
        "code": "Backspace",
        "windowsVirtualKeyCode": 8,
        "nativeVirtualKeyCode": 8,
    }
    await session.cdp_client.send.Input.dispatchKeyEvent(params=params, session_id=session.session_id)
    await sleep(rng.uniform(*KEY_HOLD))
    await session.cdp_client.send.Input.dispatchKeyEvent(
        params={
            "type": "keyUp",
            "key": "Backspace",
            "code": "Backspace",
            "windowsVirtualKeyCode": 8,
            "nativeVirtualKeyCode": 8,
        },
        session_id=session.session_id,
    )


async def _press_end(session: Any, rng: random.Random, sleep: Any) -> None:
    params = {
        "type": "keyDown",
        "key": "End",
        "code": "End",
        "windowsVirtualKeyCode": 35,
    }
    await session.cdp_client.send.Input.dispatchKeyEvent(params=params, session_id=session.session_id)
    await sleep(rng.uniform(*KEY_HOLD))
    await session.cdp_client.send.Input.dispatchKeyEvent(
        params={**params, "type": "keyUp"}, session_id=session.session_id
    )


async def humanized_type(
    browser_session: Any,
    text: str,
    *,
    typo_rate: float = 0.0,
    rng: random.Random | None = None,
    sleep: Any = asyncio.sleep,
) -> str:
    """Type text with jittered keys and optional checked typo recovery.

    ``typo_rate`` is the per-character probability of a wrong key and Backspace
    correction. It is limited to 0.1 and defaults to 0. When enabled, the field
    is read around each correction and the final value is verified exactly so a
    failed wrong-key insertion cannot delete earlier text.
    """
    _validate_text(text, "human_type")
    rate = _validate_typo_rate(typo_rate)
    if rate > 0.0 and not text.isascii():
        raise ValueError("human_type() typo_rate requires ASCII text")
    if len(text) > MAX_HUMAN_TYPE_CHARS:
        raise ValueError(
            f"human_type() accepts at most {MAX_HUMAN_TYPE_CHARS} characters; use send_keys() for bulk text."
        )
    rng = rng or random.Random()
    session = await browser_session.get_or_create_cdp_session()
    initial_state = await _typing_state(session)
    value_only = not isinstance(initial_state.get("selection_start"), int) or not isinstance(
        initial_state.get("selection_end"), int
    )
    _require_editable_typing_state(initial_state, rate, value_only=value_only)
    if rate > 0.0 and not initial_state["value"].isascii():
        raise ValueError("human_type() typo_rate requires an ASCII field value")
    expected_final = None
    if rate > 0.0:
        if value_only:
            if initial_state["value"]:
                await _press_end(session, rng, sleep)
            expected_final = initial_state["value"] + text
        else:
            expected_final = _replace_typed_selection(
                initial_state["value"],
                initial_state["selection_start"],
                initial_state["selection_end"],
                text,
            )
    mu = math.log(TYPE_MEAN_MS) - 0.5 * TYPE_SIGMA**2
    hesitation_every = rng.randint(*TYPE_HESITATION_EVERY)
    typo_count = 0
    for index, char in enumerate(text):
        wrong = _wrong_character(char, rng) if rate > 0.0 else None
        if wrong is not None and rng.random() < rate:
            before = await _typing_state(session)
            _require_editable_typing_state(before, rate, value_only=value_only)
            if value_only:
                expected_inserted = before["value"] + wrong
                await _type_key(session, wrong, rng, sleep)
                await sleep(rng.uniform(*TYPO_NOTICE))
                inserted = await _typing_state(session)
                _require_editable_typing_state(inserted, rate, value_only=True)
                if inserted.get("value") != expected_inserted:
                    raise RuntimeError(
                        "human_type() could not verify the wrong character; stopped to preserve the field value"
                    )
                await _press_backspace(session, rng, sleep)
                await sleep(rng.uniform(*TYPO_CORRECTION))
                restored = await _typing_state(session)
                _require_editable_typing_state(restored, rate, value_only=True)
                if restored.get("value") != before["value"]:
                    raise RuntimeError(
                        "human_type() could not restore the field value after a typo; "
                        "stopped to preserve the field value"
                    )
                typo_count += 1
            # Backspace cannot restore a replaced non-empty selection. Skip the
            # typo until the first correct character collapses the selection.
            elif before["selection_start"] == before["selection_end"]:
                expected_inserted = _replace_typed_selection(
                    before["value"],
                    before["selection_start"],
                    before["selection_end"],
                    wrong,
                )
                await _type_key(session, wrong, rng, sleep)
                await sleep(rng.uniform(*TYPO_NOTICE))
                inserted = await _typing_state(session)
                _require_editable_typing_state(inserted, rate)
                expected_caret = before["selection_start"] + 1
                if (
                    inserted.get("value") != expected_inserted
                    or inserted.get("selection_start") != expected_caret
                    or inserted.get("selection_end") != expected_caret
                ):
                    raise RuntimeError(
                        "human_type() could not verify the wrong character or caret; "
                        "stopped to preserve the field value"
                    )
                await _press_backspace(session, rng, sleep)
                await sleep(rng.uniform(*TYPO_CORRECTION))
                restored = await _typing_state(session)
                _require_editable_typing_state(restored, rate)
                if (
                    restored.get("value") != before["value"]
                    or restored.get("selection_start") != before["selection_start"]
                    or restored.get("selection_end") != before["selection_end"]
                ):
                    raise RuntimeError(
                        "human_type() could not restore the field or caret after a typo; "
                        "stopped to preserve the field value"
                    )
                typo_count += 1
        await _type_key(session, char, rng, sleep)
        gap_ms = min(TYPE_GAP_MS[1], max(TYPE_GAP_MS[0], rng.lognormvariate(mu, TYPE_SIGMA)))
        if char in " .,;:!?":
            gap_ms += rng.uniform(*TYPE_PAUSE_MS)
        if index > 0 and index % hesitation_every == 0:
            gap_ms += rng.uniform(*TYPE_HESITATION_MS)
        await sleep(gap_ms / 1000.0)
    final_state = await _typing_state(session)
    _require_editable_typing_state(final_state, rate, value_only=value_only)
    if expected_final is not None and final_state.get("value") != expected_final:
        raise RuntimeError("human_type() did not produce the expected final value; stopped without retrying")
    if typo_count:
        return f"Typed {len(text)} characters with humanized timing and corrected {typo_count} typo(s)"
    return f"Typed {len(text)} characters with humanized timing"
