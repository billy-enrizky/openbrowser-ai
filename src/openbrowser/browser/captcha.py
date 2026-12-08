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
    return Boolean(field && String(field.value || '').trim().length > 0);
  });
  const sitekey = (element) => element.getAttribute('data-sitekey') || element.getAttribute('data-site-key') || null;
  const details = [];
  const add = (provider, kind, extra = {}) => details.push({provider, kind, ...extra});
  const tokenFor = (names) => token(names);

  const turnstileElements = Array.from(document.querySelectorAll('.cf-turnstile'));
  if (turnstileElements.length) {
    for (const element of turnstileElements) {
      add('turnstile', element.getAttribute('data-size') === 'invisible' ? 'invisible' : 'managed', {
        sitekey: sitekey(element),
        token_present: tokenFor(['cf-turnstile-response']),
      });
    }
  } else if (has('iframe[src*="challenges.cloudflare.com"]') || has('#cf-challenge-running')) {
    const frame = document.querySelector('iframe[src*="challenges.cloudflare.com"]');
    add('turnstile', has('#cf-challenge-running') ? 'interstitial' : 'managed', {
      frame_url: frame ? frame.getAttribute('src') : null,
    });
  }

  const recaptchaV2 = Array.from(document.querySelectorAll('.g-recaptcha'));
  const recaptchaV2Frame = document.querySelector(
    'iframe[src*="recaptcha/api2/anchor"], iframe[src*="recaptcha/enterprise/anchor"]'
  );
  if (recaptchaV2.length) {
    for (const element of recaptchaV2) {
      add('recaptcha', element.getAttribute('data-size') === 'invisible' ? 'v2_invisible' : 'v2_checkbox', {
        sitekey: sitekey(element),
        token_present: tokenFor(['g-recaptcha-response']),
      });
    }
  } else {
    const v3Script = document.querySelector('script[src*="recaptcha"][src*="render="]');
    const v3Global = Boolean(globalThis.grecaptcha && typeof globalThis.grecaptcha.execute === 'function');
    if (v3Script || v3Global) {
      const source = v3Script ? v3Script.getAttribute('src') || '' : '';
      const match = source.match(/[?&]render=([^&]+)/);
      add('recaptcha', 'v3_score', {
        sitekey: match ? decodeURIComponent(match[1]) : null,
        token_present: tokenFor(['g-recaptcha-response']),
      });
    } else if (recaptchaV2Frame) {
      const frameUrl = recaptchaV2Frame.getAttribute('src') || '';
      add('recaptcha', /(?:[?&])size=invisible(?:&|$)/.test(frameUrl) ? 'v2_invisible' : 'v2_checkbox', {
        frame_url: frameUrl,
      });
    }
  }

  const hcaptchaElements = Array.from(document.querySelectorAll('.h-captcha'));
  if (hcaptchaElements.length) {
    for (const element of hcaptchaElements) {
      add('hcaptcha', element.getAttribute('data-size') === 'invisible' ? 'invisible' : 'checkbox', {
        sitekey: sitekey(element),
        token_present: tokenFor(['h-captcha-response']),
      });
    }
  } else if (has('iframe[src*="hcaptcha.com"]')) {
    const frame = document.querySelector('iframe[src*="hcaptcha.com"]');
    add('hcaptcha', 'checkbox', {frame_url: frame ? frame.getAttribute('src') : null});
  }

  if (!details.length && (has('#challenge-stage') || /verify you are human/i.test(bodyText))) {
    add('challenge', 'interstitial', {});
  }

  const providers = new Set(details.map((detail) => detail.provider));
  if (token(['cf-turnstile-response'])) providers.add('turnstile');
  if (token(['g-recaptcha-response'])) providers.add('recaptcha');
  if (token(['h-captcha-response'])) providers.add('hcaptcha');
  const solved = token(['cf-turnstile-response']) || token(['g-recaptcha-response']) || token(['h-captcha-response']);
  const present = details.length > 0 || solved;
  return {present, providers: [...providers], solved, details};
})()"""


def captcha_state(present: bool, solved: bool) -> str:
    """Map widget presence and token state to a typed challenge state."""
    if solved:
        return "solved"
    return "needs_human" if present else "absent"


def normalize_captcha_result(result: Any) -> dict[str, Any]:
    """Normalize a probe result into the public typed shape."""
    if not isinstance(result, dict):
        return {"state": "absent", "present": False, "solved": False, "providers": [], "details": []}
    present = bool(result.get("present"))
    solved = bool(result.get("solved"))
    providers = result.get("providers")
    providers = [str(value) for value in providers] if isinstance(providers, list) else []
    raw_details = result.get("details")
    details = [dict(value) for value in raw_details if isinstance(value, dict)] if isinstance(raw_details, list) else []
    return {
        "state": captcha_state(present, solved),
        "present": present,
        "solved": solved,
        "providers": providers,
        "details": details,
    }


async def wait_for_captcha_state(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    *,
    timeout: float = 30.0,  # noqa: ASYNC109 - the deadline is owned by this polling loop
    poll: float = 0.5,
    wait_for_present: bool = False,
) -> dict[str, Any]:
    """Poll detection until solved, absent, or the bounded deadline expires.

    Returns the last detected state. A timeout returns the last observed state,
    which is ``needs_human`` for a visible challenge and ``absent`` when none was
    found. Set ``wait_for_present=True`` to keep polling through an initially
    absent page and return as soon as a widget appears; this catches a widget
    that loads after the first probe. The deadline is capped at 300 seconds and
    the poll interval is bounded to 0.1 through 2 seconds.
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
    while True:
        state = result.get("state")
        if state == "solved":
            break
        if state == "absent" and not wait_for_present:
            break
        if state != "absent" and wait_for_present:
            break
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
        result = await detect()
    return result
