"""Detect common CAPTCHA widgets and report a typed challenge state.

Detection only. Solving stays with a human or a provider the user chooses.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

CAPTCHA_STATES = frozenset({"absent", "needs_human", "solved"})

CAPTCHA_PROBE_JS = """(() => {
  const bodyText = (document.body && document.body.innerText ? document.body.innerText : '').slice(0, 20000);
  const has = (selector) => Boolean(document.querySelector(selector));
  const token = (names) => names.some((name) => {
    const field = document.querySelector(`textarea[name="${name}"], input[name="${name}"]`);
    return Boolean(field && String(field.value || '').length > 0);
  });
  const providers = [];
  if (has('iframe[src*="challenges.cloudflare.com"]') || has('.cf-turnstile') || has('#cf-challenge-running') ||
      /verify you are human/i.test(bodyText)) {
    providers.push('turnstile');
  }
  if (has('iframe[src*="recaptcha"]') || has('.g-recaptcha') || has('textarea[name="g-recaptcha-response"]')) {
    providers.push('recaptcha');
  }
  if (has('iframe[src*="hcaptcha.com"]') || has('.h-captcha') || has('textarea[name="h-captcha-response"]')) {
    providers.push('hcaptcha');
  }
  const solved = token(['cf-turnstile-response']) || token(['g-recaptcha-response']) || token(['h-captcha-response']);
  const present = providers.length > 0 || solved;
  return {present, providers, solved};
})()"""


def captcha_state(present: bool, solved: bool) -> str:
    """Map widget presence and token state to a typed challenge state."""
    if solved:
        return "solved"
    return "needs_human" if present else "absent"


def normalize_captcha_result(result: Any) -> dict[str, Any]:
    """Normalize a probe result into the public typed shape."""
    if not isinstance(result, dict):
        return {"state": "absent", "present": False, "solved": False, "providers": []}
    present = bool(result.get("present"))
    solved = bool(result.get("solved"))
    providers = result.get("providers")
    providers = [str(value) for value in providers] if isinstance(providers, list) else []
    return {"state": captcha_state(present, solved), "present": present, "solved": solved, "providers": providers}


async def wait_for_captcha_state(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    *,
    timeout: float = 30.0,  # noqa: ASYNC109 - the deadline is owned by this polling loop
    poll: float = 0.5,
) -> dict[str, Any]:
    """Poll detection until solved, absent, or the bounded deadline expires.

    Returns the last detected state. A timeout returns ``needs_human`` so the
    caller can surface the challenge instead of guessing. The deadline is capped
    at 300 seconds and the poll interval is bounded to 0.1 through 2 seconds.
    """
    try:
        timeout_seconds = float(timeout)
    except (TypeError, ValueError, OverflowError):
        timeout_seconds = 30.0
    if timeout_seconds != timeout_seconds or timeout_seconds == float("inf"):
        timeout_seconds = 30.0
    timeout_seconds = min(max(timeout_seconds, 0.0), 300.0)
    try:
        poll_seconds = float(poll)
    except (TypeError, ValueError, OverflowError):
        poll_seconds = 0.5
    if poll_seconds != poll_seconds:
        poll_seconds = 0.5
    poll_seconds = min(max(poll_seconds, 0.1), 2.0)
    deadline = time.monotonic() + timeout_seconds
    result = await detect()
    while result.get("state") == "needs_human" and time.monotonic() < deadline:
        await asyncio.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
        result = await detect()
    return result
