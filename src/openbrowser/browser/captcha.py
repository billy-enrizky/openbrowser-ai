"""Detect common CAPTCHA widgets and report a typed challenge state.

Detection only. Solving stays with a human or a provider the user chooses.
"""

from __future__ import annotations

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
