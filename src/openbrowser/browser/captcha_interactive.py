"""Local CAPTCHA checkbox interaction with trusted CDP input.

The interactive provider clicks the checkbox that reCAPTCHA v2, hCaptcha, and
managed Turnstile render, then waits for the provider response token. It never
creates a provider task and never reports solved without a token. A visual
challenge returns a typed result so the caller can choose the audio or provider
route.

The click runs through the same cross-origin frame chain as the reCAPTCHA audio
solver. Buster's "simulate user interactions" behavior is the reference; no
Buster source is copied.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any, cast

LOGGER = logging.getLogger(__name__)

INTERACTIVE_PROVIDER = "interactive"
AudioFallbackSolver = Callable[..., Awaitable[dict[str, Any]]]
_AUDIO_FALLBACK_CONFIG_CODES = frozenset(
    {"captcha_audio_not_configured", "captcha_audio_asr_not_configured", "captcha_audio_unavailable"}
)
INTERACTIVE_PROVIDER_ALIASES = frozenset({"interactive", "local"})
# The provider iframes can appear before the checkbox document is ready. Probe
# the candidate frames for a short, bounded window before falling back to the
# first URL match, which may be the challenge frame.
FRAME_READY_TIMEOUT = 10.0
FRAME_READY_POLL = 0.1

# Selectors are tried in order inside the widget frame. The first selector that
# yields a trusted click wins. Invisible widgets have no checkbox entry.
INTERACTIVE_SELECTORS: dict[tuple[str, str], tuple[str, ...]] = {
    ("recaptcha", "v2_checkbox"): ("#recaptcha-anchor",),
    ("hcaptcha", "checkbox"): ("#checkbox", "[role=checkbox]", "input[type=checkbox]"),
    ("turnstile", "managed"): ("input[type=checkbox]", "#cf-challenge-input", "[role=checkbox]"),
}

FRAME_MARKERS: dict[str, tuple[str, ...]] = {
    "recaptcha": ("/recaptcha/api2/anchor", "/recaptcha/enterprise/anchor"),
    "hcaptcha": ("hcaptcha.com",),
    "turnstile": ("challenges.cloudflare.com",),
}

# Same-process iframes can expose the document URL without the fragment, so a
# fragment marker is only a fallback after probing each candidate frame.
PREFERRED_FRAME_MARKERS: dict[str, tuple[str, ...]] = {
    "recaptcha": ("/anchor",),
    "hcaptcha": ("frame=checkbox",),
    "turnstile": ("turnstile",),
}

# A visual challenge opened after the checkbox click. The hCaptcha challenge
# frame exposes the accessibility menu and an image-challenge canvas. The
# reCAPTCHA bframe exposes the audio button, response input, and verify button.
CHALLENGE_SELECTORS: dict[str, tuple[str, ...]] = {
    "recaptcha": ("#recaptcha-audio-button", "#audio-response", "#recaptcha-verify-button"),
    "hcaptcha": ("#menu-info", "canvas[aria-label*='CAPTCHA challenge']"),
}

# A visual challenge opened after the checkbox click. Turnstile is excluded
# because its widget URL always contains challenge-platform.
CHALLENGE_MARKERS: dict[str, tuple[str, ...]] = {
    "recaptcha": ("/bframe",),
    "hcaptcha": ("frame=challenge",),
}

# Frame URL markers used to locate the visual challenge frame when detection
# does not surface it as a widget detail.
CHALLENGE_FRAME_MARKERS: dict[str, tuple[str, ...]] = {
    "recaptcha": ("/recaptcha/api2/bframe", "/recaptcha/enterprise/bframe"),
}

# The hCaptcha challenge menu exposes the site-enabled Accessibility Challenge.
# Opening it is a handoff to the user, never an automated solve.
HCAPTCHA_MENU_OPEN_SELECTOR = "#menu-info"
HCAPTCHA_ACCESSIBILITY_MENU_SELECTOR = "#text_challenge"
HCAPTCHA_ACCESSIBILITY_READY_SELECTORS = ("input.input-field", "#prompt-question", "#prompt-text")
HCAPTCHA_ACCESSIBILITY_MENU_TIMEOUT = 2.0
HCAPTCHA_ACCESSIBILITY_MENU_POLL = 0.1


def coordinate_fallback_allowed(provider: str, kind: str, clicked: str | None) -> bool:
    """Return True when the closed-shadow coordinate click may run.

    Only a managed Turnstile widget renders its checkbox where no selector can
    reach it. Every other provider keeps the typed click-failed result.
    """
    return clicked is None and provider == "turnstile" and kind == "managed"


def interactive_provider_selected(provider: str | None = None) -> bool:
    """Return true when the caller selected the local interactive provider."""
    value = provider
    if value is None:
        value = os.environ.get("OPENBROWSER_CAPTCHA_PROVIDER")
    return str(value or "").strip().lower() in INTERACTIVE_PROVIDER_ALIASES


def _details(detected: dict[str, Any]) -> list[dict[str, Any]]:
    raw = detected.get("details")
    if not isinstance(raw, list):
        return []
    return [detail for detail in raw if isinstance(detail, dict)]


def _select_interactive_detail(details: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        detail for detail in details if (str(detail.get("provider")), str(detail.get("kind"))) in INTERACTIVE_SELECTORS
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda detail: (
            int(detail.get("frame_depth") or 0),
            int(bool(detail.get("frame_id"))),
            int(bool(detail.get("sitekey"))),
        ),
    )


def _first_preferred_frame(candidates: list[tuple[str, dict[str, Any]]], preferred: tuple[str, ...]) -> str | None:
    for resolved, frame in candidates:
        url = str(frame.get("url") or "")
        if any(marker in url for marker in preferred):
            return resolved
    return None


async def _resolve_frame_id(
    browser_session: Any,
    detail: dict[str, Any],
    *,
    selectors: tuple[str, ...] = (),
    driver: Any = None,
) -> str | None:
    frame_id = detail.get("frame_id")
    depth = int(detail.get("frame_depth") or 0)
    if isinstance(frame_id, str) and frame_id and depth > 0:
        return frame_id
    provider = str(detail.get("provider") or "")
    markers = FRAME_MARKERS.get(provider, ())
    if not markers or browser_session is None:
        return None
    # A depth-0 detail frame is the top document. The widget checkbox always
    # lives inside a provider iframe, so the top document is never a click
    # target and never a fallback.
    top_frame_id = frame_id if isinstance(frame_id, str) and frame_id and depth == 0 else None
    probe = getattr(driver, "frame_contains", None)
    can_probe = callable(probe) and bool(selectors)
    preferred = PREFERRED_FRAME_MARKERS.get(provider, ())
    deadline = time.monotonic() + FRAME_READY_TIMEOUT
    candidates: list[tuple[str, dict[str, Any]]] = []
    while True:
        try:
            frames, _ = await browser_session.get_all_frames()
        except Exception:
            LOGGER.debug("captcha interactive frame discovery failed provider=%s", provider, exc_info=True)
            return None
        candidates = []
        for key, frame in frames.items():
            url = str(frame.get("url") or "")
            if not any(marker in url for marker in markers):
                continue
            resolved = frame.get("id") or key
            if isinstance(resolved, str) and resolved:
                candidates.append((resolved, frame))
        if can_probe:
            assert callable(probe)
            # The provider iframes can appear before the checkbox document is
            # ready, and the top document can match a provider marker. Probe
            # every candidate, preferred URL first, until the document that
            # hosts the widget appears.
            ordered = sorted(
                candidates,
                key=lambda item: 0 if any(marker in str(item[1].get("url") or "") for marker in preferred) else 1,
            )
            for selector in selectors:
                for resolved, _frame in ordered:
                    try:
                        outcome = probe(resolved, selector)
                        if inspect.isawaitable(outcome):
                            outcome = await outcome
                        if outcome:
                            return resolved
                    except Exception:
                        continue
        elif candidates:
            if len(candidates) == 1:
                return candidates[0][0]
            ready = _first_preferred_frame(candidates, preferred)
            return ready if ready is not None else candidates[0][0]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(FRAME_READY_POLL, remaining))
    ready = _first_preferred_frame(candidates, preferred)
    if ready is not None:
        # A precise widget URL marker is authoritative even when the document
        # was still loading during the probe window.
        return ready
    if can_probe:
        # Probing was available and no candidate ever contained the widget
        # control: report the missing widget frame instead of clicking a frame
        # that is known to lack it.
        return None
    fallback = [resolved for resolved, _frame in candidates if resolved != top_frame_id]
    return fallback[0] if fallback else None


def _challenge_opened(detected: dict[str, Any]) -> bool:
    for detail in _details(detected):
        markers = CHALLENGE_MARKERS.get(str(detail.get("provider") or ""), ())
        if not markers:
            continue
        url = str(detail.get("frame_document_url") or detail.get("frame_url") or "")
        if any(marker in url for marker in markers):
            return True
    return False


async def _wait_for_frame_selector(
    driver: Any,
    frame_id: str,
    selectors: tuple[str, ...],
    *,
    timeout: float,  # noqa: ASYNC109 - the bounded probe owns the wait
    poll: float,
) -> str | None:
    probe = getattr(driver, "frame_contains", None)
    if not callable(probe):
        return None
    frame_contains = cast(Callable[[str, str], Awaitable[bool]], probe)
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        for selector in selectors:
            try:
                if await frame_contains(frame_id, selector):
                    return selector
            except Exception:
                return None
        if time.monotonic() >= deadline:
            return None
        await asyncio.sleep(max(0.01, poll))


async def _resolve_challenge_frame_id(session: Any, provider: str, driver: Any, fallback: str) -> str:
    probe = getattr(driver, "frame_contains", None)
    if session is None or not callable(probe):
        return fallback
    frame_contains = cast(Callable[[str, str], Awaitable[bool]], probe)
    try:
        frames, _ = await session.get_all_frames()
    except Exception:
        return fallback
    markers = FRAME_MARKERS.get(provider, ())
    selectors = CHALLENGE_SELECTORS.get(provider, ())
    for key, frame in frames.items():
        url = str(frame.get("url") or "")
        if not any(marker in url for marker in markers):
            continue
        frame_id = frame.get("id") or key
        if not isinstance(frame_id, str) or not frame_id:
            continue
        for selector in selectors:
            try:
                if await frame_contains(frame_id, selector):
                    return frame_id
            except Exception:
                continue
    return fallback


async def _open_hcaptcha_accessibility_challenge(
    driver: Any,
    frame_id: str,
    *,
    timeout: float = HCAPTCHA_ACCESSIBILITY_MENU_TIMEOUT,  # noqa: ASYNC109 - the bounded probe owns the wait
    poll: float = HCAPTCHA_ACCESSIBILITY_MENU_POLL,
) -> dict[str, Any]:
    """Open the site-enabled hCaptcha Accessibility Challenge, or report why not."""
    click = getattr(driver, "click_frame_element", None)
    if not callable(click):
        return {"opened": False, "reason": "menu_unavailable", "ready_selector": None}
    click_frame_element = cast(Callable[[str, str], Awaitable[bool]], click)
    if not await click_frame_element(frame_id, HCAPTCHA_MENU_OPEN_SELECTOR):
        return {"opened": False, "reason": "menu_unavailable", "ready_selector": None}
    available = await _wait_for_frame_selector(
        driver,
        frame_id,
        (HCAPTCHA_ACCESSIBILITY_MENU_SELECTOR,),
        timeout=timeout,
        poll=poll,
    )
    if available is None:
        return {"opened": False, "reason": "challenge_not_enabled", "ready_selector": None}
    if not await click_frame_element(frame_id, HCAPTCHA_ACCESSIBILITY_MENU_SELECTOR):
        return {"opened": False, "reason": "challenge_click_failed", "ready_selector": None}
    ready = await _wait_for_frame_selector(
        driver,
        frame_id,
        HCAPTCHA_ACCESSIBILITY_READY_SELECTORS,
        timeout=timeout,
        poll=poll,
    )
    if ready is None:
        return {"opened": False, "reason": "challenge_not_ready", "ready_selector": None}
    return {"opened": True, "reason": None, "ready_selector": ready}


async def _challenge_frame_present(browser_session: Any, provider: str, driver: Any) -> bool:
    """Return whether a provider challenge frame is present after the click."""
    selectors = CHALLENGE_SELECTORS.get(provider, ())
    markers = CHALLENGE_FRAME_MARKERS.get(provider, FRAME_MARKERS.get(provider, ()))
    probe = getattr(driver, "frame_contains", None)
    if not selectors or not markers or browser_session is None or not callable(probe):
        return False
    try:
        frames, _ = await browser_session.get_all_frames()
    except Exception:
        return False
    for key, frame in frames.items():
        url = str(frame.get("url") or "")
        if not any(marker in url for marker in markers):
            continue
        frame_id = frame.get("id") or key
        if not isinstance(frame_id, str) or not frame_id:
            continue
        for selector in selectors:
            try:
                outcome = probe(frame_id, selector)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
                if outcome:
                    return True
            except Exception:
                continue
    return False


def _default_audio_solver() -> AudioFallbackSolver:
    from openbrowser.browser.captcha_audio import solve_recaptcha_audio

    return solve_recaptcha_audio


async def _run_audio_fallback(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    last: dict[str, Any],
    *,
    solver: AudioFallbackSolver,
    browser_session: Any,
    driver: Any,
    timeout: float,  # noqa: ASYNC109 - the audio solver owns its deadline
    poll: float,
) -> dict[str, Any]:
    """Run one audio attempt after a visual challenge opened.

    A configuration error keeps the original interactive challenge code and
    reports the audio code in ``audio_fallback_error``. Any other audio result
    is returned with ``fallback_from="interactive"`` so the caller can see the
    full recovery path.
    """
    try:
        result = await solver(
            detect,
            browser_session=browser_session,
            driver=driver,
            timeout=max(1.0, timeout),
            poll=min(max(poll, 0.05), 1.0),
        )
    except Exception as error:
        failed = _error_result(
            last,
            "captcha_interactive_audio_fallback_error",
            f"the audio fallback raised {type(error).__name__}",
        )
        failed["audio_fallback_attempted"] = True
        return failed
    result = dict(result)
    code = str((result.get("error") or {}).get("code") or "")
    if code in _AUDIO_FALLBACK_CONFIG_CODES:
        unchanged = _error_result(
            last,
            "captcha_interactive_challenge",
            "the checkbox opened a visual challenge; the audio fallback is not configured",
        )
        unchanged["audio_fallback_error"] = code
        return unchanged
    result["fallback_from"] = "interactive"
    result["interactive_clicked"] = True
    result["audio_fallback_attempted"] = True
    return result


def _error_result(
    detected: dict[str, Any],
    code: str,
    message: str,
    *,
    manual_required: bool = False,
) -> dict[str, Any]:
    result = dict(detected)
    result["provider"] = INTERACTIVE_PROVIDER
    if manual_required:
        result["manual_required"] = True
    result["error"] = {"code": code, "message": message}
    return result


async def solve_captcha_interactive(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    *,
    browser_session: Any = None,
    driver: Any = None,
    timeout: float = 30.0,  # noqa: ASYNC109 - bounded polling owns the deadline
    poll: float = 0.25,
    audio_fallback: bool = False,
    audio_timeout: float = 90.0,
    audio_poll: float = 0.5,
    audio_solver: AudioFallbackSolver | None = None,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Click one checkbox widget and wait for its response token.

    The function performs at most one trusted click. It returns the post-click
    detection state, with ``provider`` set to ``interactive``. A visual
    challenge, missing frame, or missing checkbox returns a typed
    ``captcha_interactive_*`` error. It never reports solved without the
    detection callable observing a response token.

    With ``audio_fallback=True``, a reCAPTCHA visual challenge runs one bounded
    audio attempt through the reCAPTCHA audio solver (the local Whisper backend
    by default) and returns its result with ``fallback_from="interactive"``.
    An hCaptcha visual challenge opens the site-enabled Accessibility Challenge
    for the user and returns the typed manual handoff without solving it.
    When the audio backend is not configured, the original
    ``captcha_interactive_challenge`` error is preserved and the audio code is
    reported in ``audio_fallback_error``.
    """
    started = time.perf_counter()
    detected = await detect()
    if detected.get("state") != "needs_human":
        result = dict(detected)
        result["provider"] = INTERACTIVE_PROVIDER
        result["interactive_clicked"] = False
        return result

    selected = _select_interactive_detail(_details(detected))
    if selected is None:
        found = (
            ", ".join(f"{detail.get('provider')}/{detail.get('kind')}" for detail in _details(detected))
            or "no widget detail"
        )
        return _error_result(
            detected,
            "captcha_interactive_unsupported",
            f"no local checkbox path for {found}; use the audio or provider route",
        )

    if driver is None:
        if browser_session is None:
            return _error_result(
                detected,
                "captcha_interactive_not_configured",
                "a browser session is required for the local checkbox solver",
            )
        from openbrowser.browser.captcha_audio import CdpChallengeDriver

        driver = CdpChallengeDriver(browser_session, sitekey=selected.get("sitekey"))

    session = browser_session or getattr(driver, "browser_session", None)
    provider = str(selected.get("provider"))
    kind = str(selected.get("kind"))
    frame_id = await _resolve_frame_id(
        session,
        selected,
        selectors=INTERACTIVE_SELECTORS[(provider, kind)],
        driver=driver,
    )
    if frame_id is None:
        return _error_result(
            detected,
            "captcha_interactive_frame_missing",
            (
                "the widget iframe did not appear before the frame-ready deadline; "
                "the click never happened, so wait for the widget and retry safely"
            ),
        )

    clicked: str | None = None
    click_point: dict[str, Any] | None = None
    for selector in INTERACTIVE_SELECTORS[(provider, kind)]:
        if await driver.click_frame_element(frame_id, selector):
            clicked = selector
            break
    if coordinate_fallback_allowed(provider, kind, clicked):
        # Turnstile renders its checkbox inside a closed shadow root, so no
        # selector can reach it. Click the stable checkbox corner of the
        # widget frame owner box with trusted input instead.
        offset_click = getattr(driver, "click_frame_offset", None)
        if callable(offset_click):
            outcome = offset_click(frame_id, x_fraction=0.09, y_fraction=0.5)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if isinstance(outcome, dict):
                click_point = outcome
    if clicked is None and click_point is None:
        return _error_result(
            detected,
            "captcha_interactive_click_failed",
            (
                "the widget frame had no visible checkbox; the click never happened, "
                "so wait for the widget to render and retry safely"
            ),
        )

    async def challenge_result(state: dict[str, Any]) -> dict[str, Any]:
        if provider == "hcaptcha":
            if not audio_fallback:
                return _error_result(
                    state,
                    "captcha_interactive_challenge",
                    "the checkbox opened an hCaptcha visual challenge; its menu exposes the Accessibility Cookie, "
                    "which requires a user, so hand off to the user or use a configured provider",
                    manual_required=True,
                )
            challenge_frame = await _resolve_challenge_frame_id(session, provider, driver, frame_id)
            opened = await _open_hcaptcha_accessibility_challenge(driver, challenge_frame)
            if opened["opened"]:
                result = _error_result(
                    state,
                    "captcha_interactive_challenge",
                    "the hCaptcha Accessibility Challenge is open; "
                    "complete it in the browser or use a configured provider",
                    manual_required=True,
                )
                result["accessibility_challenge_opened"] = True
                result["accessibility_ready_selector"] = opened["ready_selector"]
                return result
            result = _error_result(
                state,
                "captcha_interactive_challenge",
                "the checkbox opened an hCaptcha visual challenge; the Accessibility Challenge "
                "is not enabled on this site, and the Accessibility Cookie requires a user, "
                "so hand off to the user or use a configured provider",
                manual_required=True,
            )
            result["accessibility_challenge_opened"] = False
            result["accessibility_unavailable_reason"] = opened["reason"]
            return result
        if not audio_fallback or provider != "recaptcha":
            return _error_result(
                state,
                "captcha_interactive_challenge",
                "the checkbox opened a visual challenge; use the audio or provider route",
            )
        solver = audio_solver or _default_audio_solver()
        return await _run_audio_fallback(
            detect,
            state,
            solver=solver,
            browser_session=session,
            driver=driver,
            timeout=audio_timeout,
            poll=audio_poll,
        )

    deadline = clock() + max(1.0, timeout)
    settle_deadline = clock() + min(1.0, max(0.2, timeout / 4.0))
    last = detected
    while clock() < deadline:
        remaining = deadline - clock()
        await sleep(min(max(poll, 0.05), max(0.05, remaining)))
        last = await detect()
        if last.get("state") == "solved":
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            result = dict(last)
            result.update(
                {
                    "provider": INTERACTIVE_PROVIDER,
                    "method": "coordinate" if click_point else "checkbox",
                    "clicked_selector": clicked,
                    "click_point": click_point,
                    "interactive_clicked": True,
                    "token_present": True,
                    "solve_ms": elapsed_ms,
                }
            )
            LOGGER.info(
                "captcha interactive solved widget=%s/%s selector=%s elapsed_ms=%s",
                provider,
                kind,
                clicked,
                elapsed_ms,
            )
            return result
        if _challenge_opened(last):
            return await challenge_result(last)
        if clock() >= settle_deadline and await _challenge_frame_present(session, provider, driver):
            return await challenge_result(last)
    timed_out = _error_result(
        last,
        "captcha_interactive_timeout",
        "the checkbox did not produce a response token before the deadline",
    )
    if click_point is not None:
        timed_out["click_point"] = click_point
    return timed_out
