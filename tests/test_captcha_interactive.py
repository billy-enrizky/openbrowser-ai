"""Exact-oracle tests for the local CAPTCHA checkbox solver."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from openbrowser.browser import captcha_interactive as interactive


def detection(
    state: str = "needs_human",
    provider: str = "recaptcha",
    kind: str = "v2_checkbox",
    **extra,
) -> dict:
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


def constant(item: dict):
    async def detect() -> dict:
        return json.loads(json.dumps(item))

    return detect


def sequence(*items: dict):
    queue = list(items)

    async def detect() -> dict:
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        return json.loads(json.dumps(item))

    return detect


class FakeDriver:
    def __init__(
        self,
        results: list[bool],
        contains: dict[str, set[str]] | None = None,
        offset_result: dict | None = None,
    ) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, str]] = []
        self.contains = {frame: set(selectors) for frame, selectors in (contains or {}).items()}
        self.offset_result = offset_result
        self.offset_calls: list[tuple[str, dict]] = []

    async def click_frame_element(self, frame_id: str, selector: str) -> bool:
        self.calls.append((frame_id, selector))
        return self.results.pop(0) if self.results else False

    async def click_frame_offset(self, frame_id: str, **kwargs) -> dict | None:
        self.offset_calls.append((frame_id, kwargs))
        return self.offset_result

    async def frame_contains(self, frame_id: str, selector: str) -> bool:
        return selector in self.contains.get(frame_id, set())


class FakeFrames:
    def __init__(self, frames: dict[str, dict]) -> None:
        self.frames = frames

    async def get_all_frames(self):
        return self.frames, None


def run(detect, **kwargs):
    return asyncio.run(interactive.solve_captcha_interactive(detect, **kwargs))


def test_provider_selection(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_PROVIDER", raising=False)
    assert interactive.interactive_provider_selected("interactive") is True
    assert interactive.interactive_provider_selected(" LOCAL ") is True
    assert interactive.interactive_provider_selected("2captcha") is False
    assert interactive.interactive_provider_selected(None) is False
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "interactive")
    assert interactive.interactive_provider_selected(None) is True


def test_select_detail_prefers_a_named_outer_frame():
    details = [
        {"provider": "recaptcha", "kind": "v2_checkbox", "sitekey": "s"},
        {"provider": "recaptcha", "kind": "v2_checkbox", "frame_id": "f", "frame_depth": 2},
    ]
    selected = interactive._select_interactive_detail(details)
    assert selected is not None
    assert selected["frame_id"] == "f"


def test_solve_clicks_once_and_reports_solved():
    driver = FakeDriver([True])
    result = run(
        sequence(detection(), detection(state="solved", token_present=True)),
        driver=driver,
        timeout=1.0,
        poll=0.01,
    )
    assert result["state"] == "solved"
    assert result["provider"] == "interactive"
    assert result["method"] == "checkbox"
    assert result["clicked_selector"] == "#recaptcha-anchor"
    assert result["interactive_clicked"] is True
    assert result["token_present"] is True
    assert driver.calls == [("frame-1", "#recaptcha-anchor")]


def test_solve_already_absent_does_not_click():
    driver = FakeDriver([True])
    result = run(constant(detection(state="absent", provider="turnstile", kind="invisible")), driver=driver)
    assert result["state"] == "absent"
    assert result["interactive_clicked"] is False
    assert driver.calls == []


def test_solve_unsupported_widget_is_typed():
    driver = FakeDriver([True])
    result = run(constant(detection(provider="turnstile", kind="invisible")), driver=driver)
    assert result["error"]["code"] == "captcha_interactive_unsupported"
    assert result["provider"] == "interactive"
    assert driver.calls == []


def test_solve_click_failure_is_typed_and_never_retries():
    driver = FakeDriver([False, False, False])
    result = run(constant(detection(provider="hcaptcha", kind="checkbox")), driver=driver, timeout=0.2, poll=0.01)
    assert result["error"]["code"] == "captcha_interactive_click_failed"
    message = result["error"]["message"]
    assert "click never happened" in message
    assert "retry safely" in message
    assert len(driver.calls) == 3
    assert {selector for _, selector in driver.calls} == {
        "#checkbox",
        "[role=checkbox]",
        "input[type=checkbox]",
    }


def test_solve_reports_a_visual_challenge():
    driver = FakeDriver([True])
    challenge = detection(frame_document_url="https://www.google.com/recaptcha/api2/bframe?k=site-key")
    result = run(sequence(detection(), challenge), driver=driver, timeout=1.0, poll=0.01)
    assert result["error"]["code"] == "captcha_interactive_challenge"
    assert result["state"] == "needs_human"
    assert "manual_required" not in result


def test_solve_timeout_is_typed_and_not_solved():
    driver = FakeDriver([True])
    result = run(constant(detection()), driver=driver, timeout=0.05, poll=0.01)
    assert result["error"]["code"] == "captcha_interactive_timeout"
    assert result["state"] == "needs_human"


def test_solve_resolves_a_frame_from_the_provider_marker(monkeypatch):
    monkeypatch.setattr(interactive, "FRAME_READY_TIMEOUT", 0.05)
    monkeypatch.setattr(interactive, "FRAME_READY_POLL", 0.01)
    driver = FakeDriver([True])
    frames = FakeFrames(
        {
            "frame-key": {
                "id": "frame-key",
                "url": "https://newassets.hcaptcha.com/captcha/v1/abc/static/hcaptcha.html#frame=checkbox",
            }
        }
    )
    detail = {"provider": "hcaptcha", "kind": "checkbox", "sitekey": "site-key"}
    detected = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["hcaptcha"],
        "details": [detail],
    }
    result = run(
        sequence(detected, detection(state="solved", provider="hcaptcha", kind="checkbox", token_present=True)),
        browser_session=frames,
        driver=driver,
        timeout=1.0,
        poll=0.01,
    )
    assert result["state"] == "solved"
    assert driver.calls[0][0] == "frame-key"


def test_hcaptcha_waits_for_provider_frames_after_a_top_frame_only_tree(monkeypatch):
    monkeypatch.setattr(interactive, "FRAME_READY_TIMEOUT", 0.3)
    monkeypatch.setattr(interactive, "FRAME_READY_POLL", 0.01)
    top_only = {
        "top-frame": {"id": "top-frame", "url": "https://accounts.hcaptcha.com/demo"},
    }
    full_tree = {
        "top-frame": {"id": "top-frame", "url": "https://accounts.hcaptcha.com/demo"},
        "challenge-frame": {
            "id": "challenge-frame",
            "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=challenge&sitekey=s",
        },
        "checkbox-frame": {
            "id": "checkbox-frame",
            "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=checkbox&sitekey=s",
        },
    }

    class GrowingFrames:
        def __init__(self) -> None:
            self.calls = 0

        async def get_all_frames(self):
            self.calls += 1
            if self.calls < 3:
                return top_only, None
            return full_tree, None

    detail = {
        "provider": "hcaptcha",
        "kind": "checkbox",
        "sitekey": "site-key",
        "frame_id": "top-frame",
        "frame_depth": 0,
    }
    detected = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["hcaptcha"],
        "details": [detail],
    }
    driver = FakeDriver([True], contains={"checkbox-frame": {"#checkbox"}})
    result = run(
        sequence(detected, detection(state="solved", provider="hcaptcha", kind="checkbox", token_present=True)),
        browser_session=GrowingFrames(),
        driver=driver,
        timeout=1.0,
        poll=0.01,
    )
    assert result["state"] == "solved"
    assert driver.calls[0][0] == "checkbox-frame"


def test_hcaptcha_never_clicks_the_top_frame_when_no_provider_frame_appears(monkeypatch):
    monkeypatch.setattr(interactive, "FRAME_READY_TIMEOUT", 0.1)
    monkeypatch.setattr(interactive, "FRAME_READY_POLL", 0.01)
    frames = FakeFrames(
        {
            "top-frame": {
                "id": "top-frame",
                "url": "https://accounts.hcaptcha.com/demo",
            }
        }
    )
    detail = {
        "provider": "hcaptcha",
        "kind": "checkbox",
        "sitekey": "site-key",
        "frame_id": "top-frame",
        "frame_depth": 0,
    }
    detected = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["hcaptcha"],
        "details": [detail],
    }
    driver = FakeDriver([True])
    result = run(constant(detected), browser_session=frames, driver=driver, timeout=0.5, poll=0.01)
    assert result["error"]["code"] == "captcha_interactive_frame_missing"
    message = result["error"]["message"]
    assert "frame-ready deadline" in message
    assert "retry safely" in message
    assert driver.calls == []


def test_solve_requires_a_session_without_a_frame_id():
    detail = {"provider": "turnstile", "kind": "managed", "sitekey": "site-key"}
    detected = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["turnstile"],
        "details": [detail],
    }
    driver = FakeDriver([True])
    result = run(constant(detected), driver=driver)
    assert result["error"]["code"] == "captcha_interactive_frame_missing"


def test_driver_public_click_wrapper_delegates(monkeypatch):
    from openbrowser.browser.captcha_audio import CdpChallengeDriver

    calls: list[tuple[str, str]] = []

    async def fake_click(self, frame_id, selector):
        calls.append((frame_id, selector))
        return True

    monkeypatch.setattr(CdpChallengeDriver, "_trusted_click_frame", fake_click)
    driver = CdpChallengeDriver(object())
    assert asyncio.run(driver.click_frame_element("frame", "#checkbox")) is True
    assert calls == [("frame", "#checkbox")]


def test_module_has_no_provider_transport():
    source = Path(interactive.__file__).read_text(encoding="utf-8")
    for token in ("2captcha", "capsolver", "_post_json", "urlopen", "requests."):
        assert token not in source


def test_hcaptcha_prefers_the_checkbox_frame_over_the_challenge_frame():
    driver = FakeDriver([False, True], contains={"checkbox-frame": {"[role=checkbox]"}})
    frames = FakeFrames(
        {
            "challenge-frame": {
                "id": "challenge-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=challenge&sitekey=s",
            },
            "checkbox-frame": {
                "id": "checkbox-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html#frame=checkbox&sitekey=s",
            },
        }
    )
    detail = {"provider": "hcaptcha", "kind": "checkbox", "sitekey": "site-key"}
    detected = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["hcaptcha"],
        "details": [detail],
    }
    result = run(
        sequence(detected, detection(state="solved", provider="hcaptcha", kind="checkbox", token_present=True)),
        browser_session=frames,
        driver=driver,
        timeout=1.0,
        poll=0.01,
    )
    assert result["state"] == "solved"
    assert driver.calls == [
        ("checkbox-frame", "#checkbox"),
        ("checkbox-frame", "[role=checkbox]"),
    ]


def test_hcaptcha_waits_for_a_late_checkbox_frame(monkeypatch):
    monkeypatch.setattr(interactive, "FRAME_READY_TIMEOUT", 0.2)
    monkeypatch.setattr(interactive, "FRAME_READY_POLL", 0.01)

    class LateDriver(FakeDriver):
        def __init__(self) -> None:
            super().__init__([True])
            self.probes = 0

        async def frame_contains(self, frame_id: str, selector: str) -> bool:
            if frame_id == "checkbox-frame" and selector == "[role=checkbox]":
                self.probes += 1
                return self.probes >= 3
            return False

    frames = FakeFrames(
        {
            "top-frame": {
                "id": "top-frame",
                "url": "https://accounts.hcaptcha.com/demo",
            },
            "challenge-frame": {
                "id": "challenge-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html",
            },
            "checkbox-frame": {
                "id": "checkbox-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html",
            },
        }
    )
    detail = {
        "provider": "hcaptcha",
        "kind": "checkbox",
        "sitekey": "site-key",
        "frame_id": "top-frame",
        "frame_depth": 0,
    }
    detected = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["hcaptcha"],
        "details": [detail],
    }
    driver = LateDriver()
    result = run(
        sequence(detected, detection(state="solved", provider="hcaptcha", kind="checkbox", token_present=True)),
        browser_session=frames,
        driver=driver,
        timeout=1.0,
        poll=0.01,
    )
    assert result["state"] == "solved"
    assert driver.calls[0][0] == "checkbox-frame"


def test_hcaptcha_challenge_frame_returns_typed_challenge():
    driver = FakeDriver(
        [False, True],
        contains={
            "checkbox-frame": {"[role=checkbox]"},
            "challenge-frame": {"#menu-info"},
        },
    )
    frames = FakeFrames(
        {
            "checkbox-frame": {
                "id": "checkbox-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html?kind=checkbox&sitekey=site-key",
            },
            "challenge-frame": {
                "id": "challenge-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html?kind=challenge&sitekey=site-key",
            },
        }
    )
    detail = {"provider": "hcaptcha", "kind": "checkbox", "sitekey": "site-key"}
    detected = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["hcaptcha"],
        "details": [detail],
    }
    result = run(
        constant(detected),
        browser_session=frames,
        driver=driver,
        timeout=0.5,
        poll=0.02,
    )
    assert result["error"]["code"] == "captcha_interactive_challenge"
    assert result["state"] == "needs_human"
    assert result["manual_required"] is True
    message = result["error"]["message"]
    assert "Accessibility Cookie" in message
    assert "audio" not in message
    assert driver.calls[-1] == ("checkbox-frame", "[role=checkbox]")


def test_hcaptcha_accessibility_challenge_opens_when_enabled(monkeypatch):
    monkeypatch.setattr(interactive, "HCAPTCHA_ACCESSIBILITY_MENU_TIMEOUT", 0.05)
    monkeypatch.setattr(interactive, "HCAPTCHA_ACCESSIBILITY_MENU_POLL", 0.01)
    driver = FakeDriver(
        [False, True, True, True],
        contains={
            "checkbox-frame": {"[role=checkbox]"},
            "challenge-frame": {"#menu-info", "#text_challenge", "input.input-field"},
        },
    )
    frames = FakeFrames(
        {
            "checkbox-frame": {
                "id": "checkbox-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html?kind=checkbox&sitekey=site-key",
            },
            "challenge-frame": {
                "id": "challenge-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html?kind=challenge&sitekey=site-key",
            },
        }
    )
    result = run(
        constant(detection(provider="hcaptcha", kind="checkbox")),
        browser_session=frames,
        driver=driver,
        timeout=0.5,
        poll=0.02,
        audio_fallback=True,
    )

    assert result["error"]["code"] == "captcha_interactive_challenge"
    assert result["manual_required"] is True
    assert result["accessibility_challenge_opened"] is True
    assert result["accessibility_ready_selector"] == "input.input-field"
    assert "Accessibility Challenge is open" in result["error"]["message"]
    assert ("challenge-frame", "#menu-info") in driver.calls
    assert ("challenge-frame", "#text_challenge") in driver.calls
    assert "audio_fallback_attempted" not in result


def test_hcaptcha_accessibility_challenge_reports_when_disabled(monkeypatch):
    monkeypatch.setattr(interactive, "HCAPTCHA_ACCESSIBILITY_MENU_TIMEOUT", 0.05)
    monkeypatch.setattr(interactive, "HCAPTCHA_ACCESSIBILITY_MENU_POLL", 0.01)
    driver = FakeDriver(
        [False, True, True],
        contains={
            "checkbox-frame": {"[role=checkbox]"},
            "challenge-frame": {"#menu-info"},
        },
    )
    frames = FakeFrames(
        {
            "checkbox-frame": {
                "id": "checkbox-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html?kind=checkbox&sitekey=site-key",
            },
            "challenge-frame": {
                "id": "challenge-frame",
                "url": "https://newassets.hcaptcha.com/captcha/v1/x/static/hcaptcha.html?kind=challenge&sitekey=site-key",
            },
        }
    )
    result = run(
        constant(detection(provider="hcaptcha", kind="checkbox")),
        browser_session=frames,
        driver=driver,
        timeout=0.5,
        poll=0.02,
        audio_fallback=True,
    )

    assert result["error"]["code"] == "captcha_interactive_challenge"
    assert result["manual_required"] is True
    assert result["accessibility_challenge_opened"] is False
    assert result["accessibility_unavailable_reason"] == "challenge_not_enabled"
    assert "Accessibility Cookie" in result["error"]["message"]
    assert "audio_fallback_attempted" not in result


def test_turnstile_closed_shadow_checkbox_uses_coordinate_click():
    point = {"x": 30.0, "y": 200.0, "width": 300.0, "height": 65.0}
    driver = FakeDriver([False, False, False], offset_result=point)
    result = run(
        sequence(
            detection(provider="turnstile", kind="managed"),
            detection(state="solved", provider="turnstile", kind="managed", token_present=True),
        ),
        driver=driver,
        timeout=1.0,
        poll=0.01,
    )
    assert result["state"] == "solved"
    assert result["method"] == "coordinate"
    assert result["clicked_selector"] is None
    assert result["click_point"] == point
    assert result["interactive_clicked"] is True
    assert result["token_present"] is True
    assert driver.offset_calls == [("frame-1", {"x_fraction": 0.09, "y_fraction": 0.5})]


def test_coordinate_fallback_is_turnstile_only():
    driver = FakeDriver([False], offset_result={"x": 1.0})
    result = run(constant(detection()), driver=driver)
    assert result["error"]["code"] == "captcha_interactive_click_failed"
    assert driver.offset_calls == []
