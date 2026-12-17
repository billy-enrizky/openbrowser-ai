"""Exact-oracle tests for the interactive to audio CAPTCHA fallback."""

from __future__ import annotations

import asyncio
import json

from openbrowser.browser import captcha_interactive as interactive


def detection(state: str = "needs_human", provider: str = "recaptcha", kind: str = "v2_checkbox", **extra):
    detail = {
        "provider": provider,
        "kind": kind,
        "frame_id": "frame-1",
        "frame_depth": 1,
        "sitekey": "site-key",
    }
    detail.update(extra)
    return {
        "state": state,
        "present": True,
        "solved": state == "solved",
        "providers": [provider],
        "details": [detail],
    }


def sequence(*items: dict):
    queue = list(items)

    async def detect() -> dict:
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        return json.loads(json.dumps(item))

    return detect


class FakeDriver:
    def __init__(self, results: list[bool] | None = None) -> None:
        self.results = list(results or [True])
        self.calls: list[tuple[str, str]] = []

    async def click_frame_element(self, frame_id: str, selector: str) -> bool:
        self.calls.append((frame_id, selector))
        return self.results.pop(0) if self.results else False


class FakeAudioSolver:
    def __init__(self, result: dict | None = None, error: Exception | None = None) -> None:
        self.result = result or {"state": "solved", "solved": True, "provider": "audio", "text": "12345"}
        self.error = error
        self.calls: list[dict] = []

    async def __call__(self, detect, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return dict(self.result)


def run(detect, **kwargs):
    return asyncio.run(interactive.solve_captcha_interactive(detect, **kwargs))


def challenge():
    return detection(frame_document_url="https://www.google.com/recaptcha/api2/bframe?k=site-key")


def test_challenge_falls_back_to_one_audio_attempt_and_reports_solved():
    solver = FakeAudioSolver()
    driver = FakeDriver()
    result = run(
        sequence(detection(), challenge()),
        driver=driver,
        timeout=1.0,
        poll=0.01,
        audio_fallback=True,
        audio_timeout=45.0,
        audio_poll=0.25,
        audio_solver=solver,
    )
    assert result["state"] == "solved"
    assert result["text"] == "12345"
    assert result["fallback_from"] == "interactive"
    assert result["interactive_clicked"] is True
    assert result["audio_fallback_attempted"] is True
    assert len(solver.calls) == 1
    assert solver.calls[0]["driver"] is driver
    assert solver.calls[0]["timeout"] == 45.0
    assert solver.calls[0]["poll"] == 0.25


def test_checkbox_solve_never_runs_the_audio_fallback():
    solver = FakeAudioSolver()
    result = run(
        sequence(detection(), detection(state="solved", token_present=True)),
        driver=FakeDriver(),
        timeout=1.0,
        poll=0.01,
        audio_fallback=True,
        audio_solver=solver,
    )
    assert result["state"] == "solved"
    assert result["method"] == "checkbox"
    assert solver.calls == []


def test_audio_config_error_keeps_the_original_challenge_code():
    solver = FakeAudioSolver(
        result={
            "state": "needs_human",
            "error": {"code": "captcha_audio_not_configured", "message": "install the captcha-audio extra"},
        }
    )
    result = run(
        sequence(detection(), challenge()),
        driver=FakeDriver(),
        timeout=1.0,
        poll=0.01,
        audio_fallback=True,
        audio_solver=solver,
    )
    assert result["error"]["code"] == "captcha_interactive_challenge"
    assert result["audio_fallback_error"] == "captcha_audio_not_configured"


def test_audio_failure_returns_the_audio_code_with_fallback_provenance():
    solver = FakeAudioSolver(
        result={"state": "needs_human", "error": {"code": "captcha_audio_timeout", "message": "deadline"}}
    )
    result = run(
        sequence(detection(), challenge()),
        driver=FakeDriver(),
        timeout=1.0,
        poll=0.01,
        audio_fallback=True,
        audio_solver=solver,
    )
    assert result["error"]["code"] == "captcha_audio_timeout"
    assert result["fallback_from"] == "interactive"
    assert result["interactive_clicked"] is True


def test_audio_fallback_disabled_keeps_the_typed_challenge():
    solver = FakeAudioSolver()
    result = run(
        sequence(detection(), challenge()),
        driver=FakeDriver(),
        timeout=1.0,
        poll=0.01,
        audio_fallback=False,
        audio_solver=solver,
    )
    assert result["error"]["code"] == "captcha_interactive_challenge"
    assert solver.calls == []


def test_audio_fallback_never_runs_for_hcaptcha():
    solver = FakeAudioSolver()
    result = run(
        sequence(
            detection(provider="hcaptcha", kind="checkbox"),
            detection(
                provider="hcaptcha",
                kind="checkbox",
                frame_document_url="https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=challenge",
            ),
        ),
        driver=FakeDriver(),
        timeout=0.2,
        poll=0.01,
        audio_fallback=True,
        audio_solver=solver,
    )
    assert result["error"]["code"] == "captcha_interactive_challenge"
    assert solver.calls == []


def test_audio_fallback_exception_is_typed():
    solver = FakeAudioSolver(error=RuntimeError("boom"))
    result = run(
        sequence(detection(), challenge()),
        driver=FakeDriver(),
        timeout=1.0,
        poll=0.01,
        audio_fallback=True,
        audio_solver=solver,
    )
    assert result["error"]["code"] == "captcha_interactive_audio_fallback_error"
    assert result["audio_fallback_attempted"] is True


class FakeFrames:
    def __init__(self, frames: dict) -> None:
        self.frames = frames

    async def get_all_frames(self):
        return self.frames, None


class ProbeDriver(FakeDriver):
    def __init__(self, contains: set[str]) -> None:
        super().__init__()
        self.contains = contains

    async def frame_contains(self, frame_id: str, selector: str) -> bool:
        return selector in self.contains


def constant(item: dict):
    async def detect() -> dict:
        return json.loads(json.dumps(item))

    return detect


def test_recaptcha_bframe_presence_triggers_fallback_without_a_detail_marker():
    frames = FakeFrames(
        {
            "bframe-1": {
                "id": "bframe-1",
                "url": "http://127.0.0.1:9/recaptcha/api2/bframe?k=site-key",
                "frameTargetId": "target-1",
            }
        }
    )
    solver = FakeAudioSolver()
    result = run(
        constant(detection()),
        browser_session=frames,
        driver=ProbeDriver({"#recaptcha-audio-button"}),
        timeout=0.5,
        poll=0.01,
        audio_fallback=True,
        audio_solver=solver,
    )
    assert result["state"] == "solved"
    assert result["fallback_from"] == "interactive"
    assert len(solver.calls) == 1
