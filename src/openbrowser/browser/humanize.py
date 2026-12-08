"""Opt-in human-like pointer and keyboard input over CDP.

These helpers trade speed for behavioral realism. The default fast paths are
unchanged. Bounds are explicit: mouse steps 3 to 6 with 12 to 35 ms between
moves and a 50 to 110 ms press hold; typing holds each key 4 to 12 ms with 90
to 180 ms between characters.
"""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any

MOUSE_STEPS = (3, 6)
MOVE_DELAY = (0.012, 0.035)
HOLD_DELAY = (0.05, 0.11)
KEY_HOLD = (0.004, 0.012)
CHAR_DELAY = (0.09, 0.18)
MAX_HUMAN_TYPE_CHARS = 300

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


async def _evaluate(browser_session: Any, expression: str) -> Any:
    session = await browser_session.get_or_create_cdp_session()
    result = await session.cdp_client.send.Runtime.evaluate(
        params={"expression": expression, "returnByValue": True},
        session_id=session.session_id,
    )
    return result.get("result", {}).get("value")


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
    """Move in a short stepped path, then press and release at the target."""
    rng = rng or random.Random()
    start_x, start_y = 10.0, 10.0
    steps = rng.randint(*MOUSE_STEPS)
    for index in range(1, steps + 1):
        await _dispatch_mouse(
            session, "mouseMoved", start_x + (x - start_x) * index / steps, start_y + (y - start_y) * index / steps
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
    for char in text:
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
        await sleep(rng.uniform(*CHAR_DELAY))
    return f"Typed {len(text)} characters with humanized timing"
