"""Opt-in human-like pointer and keyboard input over CDP.

These helpers trade speed for behavioral realism. The default fast paths are
unchanged. Bounds are explicit: mouse steps 3 to 6 with 12 to 35 ms between
moves and a 50 to 110 ms press hold; typing holds each key 4 to 12 ms with 90
to 180 ms between characters.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from typing import Any

MOUSE_STEPS = (6, 40)
MOVE_DELAY = (0.008, 0.016)
HOLD_DELAY = (0.05, 0.20)
CLICK_TRAVEL_MS = (150.0, 600.0)
CLICK_CURVE_PX = (2.0, 8.0)
CLICK_TREMOR_PX = (0.4, 1.2)
KEY_HOLD = (0.004, 0.012)
CHAR_DELAY = (0.045, 0.75)
TYPE_GAP_MS = (45.0, 260.0)
TYPE_PAUSE_MS = (40.0, 120.0)
TYPE_HESITATION_MS = (120.0, 350.0)
TYPE_HESITATION_EVERY = (12, 20)
TYPE_MEAN_MS = 85.0
TYPE_SIGMA = 0.45
MAX_HUMAN_TYPE_CHARS = 300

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
  return {status: 'ok', x, y, mayNavigate, navToken};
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
  const match = candidates.find(element => {
    if (!visible(element)) return false;
    if (params.role) {
      const actual = element.getAttribute('role') || element.tagName.toLowerCase();
      if (actual !== params.role) return false;
    }
    const value = norm(element.innerText || element.textContent || element.value ||
      element.getAttribute('aria-label') || '');
    return params.exact ? value === target : value.toLowerCase().includes(wanted);
  });
  if (!match) return {status: 'missing'};
  const rect = match.getBoundingClientRect();
  return {status: 'matched', x: rect.x + rect.width / 2, y: rect.y + rect.height / 2};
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
    start_x, start_y = 10.0, 10.0
    dx = x - start_x
    dy = y - start_y
    distance = math.hypot(dx, dy)
    travel_ms = min(CLICK_TRAVEL_MS[1], max(CLICK_TRAVEL_MS[0], 150.0 + 0.7 * distance))
    travel_ms *= rng.uniform(0.9, 1.1)
    sample_ms = rng.uniform(*MOVE_DELAY)
    steps = max(MOUSE_STEPS[0], min(MOUSE_STEPS[1], round(travel_ms / (sample_ms * 1000.0))))
    curve = rng.uniform(*CLICK_CURVE_PX) * rng.choice((-1.0, 1.0))
    tremor = rng.uniform(*CLICK_TREMOR_PX)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    if distance:
        perp_x, perp_y = -dy / distance, dx / distance
    else:
        perp_x = perp_y = 0.0
    for index in range(1, steps + 1):
        t = index / steps
        progress = 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5
        base_x = start_x + dx * progress
        base_y = start_y + dy * progress
        curve_offset = math.sin(math.pi * t) * curve
        tremor_x = math.sin(2.0 * math.pi * 10.0 * t + phase) * tremor * (1.0 - 0.5 * t)
        tremor_y = math.cos(2.0 * math.pi * 10.0 * t + phase) * tremor * (1.0 - 0.5 * t)
        await _dispatch_mouse(
            session,
            "mouseMoved",
            base_x + perp_x * curve_offset + tremor_x,
            base_y + perp_y * curve_offset + tremor_y,
        )
        await sleep(rng.uniform(*MOVE_DELAY))
    await _dispatch_mouse(session, "mousePressed", x, y)
    await sleep(rng.uniform(*HOLD_DELAY))
    await _dispatch_mouse(session, "mouseReleased", x, y)


async def humanized_click_text(
    browser_session: Any,
    text: str,
    *,
    exact: bool = True,
    role: str | None = None,
    rng: random.Random | None = None,
    sleep: Any = asyncio.sleep,
) -> None:
    """Click the first visible element whose text matches with a humanized pointer path."""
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
            "call get_browser_state_summary(), "
            "or use click_text() for the fast path."
        )
    x = result.get("x")
    y = result.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise RuntimeError("human_click_text() received invalid element coordinates")
    session = await browser_session.get_or_create_cdp_session()
    await humanized_click_at(session, float(x), float(y), rng=rng, sleep=sleep)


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
            await humanized_click_at(session, float(x), float(y), rng=rng, sleep=sleep)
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


async def humanized_type(
    browser_session: Any,
    text: str,
    *,
    rng: random.Random | None = None,
    sleep: Any = asyncio.sleep,
) -> str:
    """Type text one character at a time with jittered key holds and gaps."""
    _validate_text(text, "human_type")
    if len(text) > MAX_HUMAN_TYPE_CHARS:
        raise ValueError(
            f"human_type() accepts at most {MAX_HUMAN_TYPE_CHARS} characters; use send_keys() for bulk text."
        )
    rng = rng or random.Random()
    session = await browser_session.get_or_create_cdp_session()
    mu = math.log(TYPE_MEAN_MS) - 0.5 * TYPE_SIGMA**2
    hesitation_every = rng.randint(*TYPE_HESITATION_EVERY)
    for index, char in enumerate(text):
        code = f"Key{char.upper()}" if char.isalpha() else ""
        await session.cdp_client.send.Input.dispatchKeyEvent(
            params={"type": "keyDown", "text": char, "key": char, "code": code},
            session_id=session.session_id,
        )
        await sleep(rng.uniform(*KEY_HOLD))
        await session.cdp_client.send.Input.dispatchKeyEvent(
            params={"type": "keyUp", "key": char, "code": code},
            session_id=session.session_id,
        )
        gap_ms = min(TYPE_GAP_MS[1], max(TYPE_GAP_MS[0], rng.lognormvariate(mu, TYPE_SIGMA)))
        if char in " .,;:!?":
            gap_ms += rng.uniform(*TYPE_PAUSE_MS)
        if index > 0 and index % hesitation_every == 0:
            gap_ms += rng.uniform(*TYPE_HESITATION_MS)
        await sleep(gap_ms / 1000.0)
    return f"Typed {len(text)} characters with humanized timing"
