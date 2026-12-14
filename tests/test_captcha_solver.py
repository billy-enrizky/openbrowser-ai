"""Exact-oracle tests for the authorized CAPTCHA solver adapter."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from openbrowser.browser import captcha_solver as solver


def detection(provider: str = "turnstile", kind: str = "managed", sitekey: str = "site-key") -> dict:
    return {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": [provider],
        "details": [{"provider": provider, "kind": kind, "sitekey": sitekey}],
    }


def solved_detection(provider: str = "turnstile", kind: str = "managed", sitekey: str = "site-key") -> dict:
    return {
        "state": "solved",
        "present": True,
        "solved": True,
        "providers": [provider],
        "details": [{"provider": provider, "kind": kind, "sitekey": sitekey, "token_present": True}],
    }


class FakePost:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict, float]] = []

    def __call__(self, url: str, payload: dict, timeout: float) -> dict:
        self.calls.append((url, payload, timeout))
        if not self.responses:
            raise AssertionError("unexpected extra provider call")
        return self.responses.pop(0)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def run_solve(
    *,
    detected: dict,
    post: FakePost,
    inject_calls: list[tuple[str, tuple[str, ...]]] | None = None,
    monkeypatch,
    provider: str | None = "2captcha",
    timeout: float = 30.0,
    poll: float = 1.0,
    return_token: bool = False,
    clock: FakeClock | None = None,
    after_inject: dict | None = None,
):
    state = {"solved": False}

    async def detect():
        current = dict(after_inject) if state["solved"] and after_inject else dict(detected)
        current["solved"] = state["solved"]
        current["state"] = "solved" if state["solved"] else current["state"]
        return current

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        if inject_calls is not None:
            unique = set(values.values())
            recorded = next(iter(unique)) if len(unique) == 1 else values
            inject_calls.append((recorded, fields))
        state["solved"] = True
        return {"injected": ["cf-turnstile-response"], "callback_invoked": False}

    clock = clock or FakeClock()

    async def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    if provider is None:
        monkeypatch.delenv("OPENBROWSER_CAPTCHA_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", provider)
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_API_BASE", raising=False)
    return asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/login",
            provider=provider,
            timeout=timeout,
            poll=poll,
            return_token=return_token,
            post_json=post,
            sleep=sleep,
            clock=clock,
        )
    )


def test_build_task_turnstile_for_both_providers():
    detail = {"provider": "turnstile", "kind": "managed", "sitekey": "turn-key"}
    assert solver.build_task("2captcha", detail, page_url="https://example.test/") == {
        "type": "TurnstileTaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "turn-key",
    }
    assert solver.build_task("capsolver", detail, page_url="https://example.test/", action="login") == {
        "type": "AntiTurnstileTaskProxyLess",
        "websiteURL": "https://example.test/",
        "websiteKey": "turn-key",
        "metadata": {"action": "login"},
    }


def test_build_task_recaptcha_and_friendly():
    assert solver.build_task(
        "2captcha",
        {"provider": "recaptcha", "kind": "v2_invisible", "sitekey": "rc-key"},
        page_url="https://example.test/",
    ) == {
        "type": "RecaptchaV2TaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "rc-key",
        "isInvisible": True,
    }
    assert solver.build_task(
        "capsolver",
        {"provider": "friendlycaptcha", "kind": "v2", "sitekey": "fc-key"},
        page_url="https://example.test/",
    ) == {
        "type": "FriendlyCaptchaTaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "fc-key",
        "version": "v2",
    }


def test_build_task_mtcaptcha_and_prosopo():
    assert solver.build_task(
        "capsolver",
        {"provider": "mtcaptcha", "kind": "widget", "sitekey": "MTKEY"},
        page_url="https://example.test/",
    ) == {
        "type": "MtCaptchaTaskProxyLess",
        "websiteURL": "https://example.test/",
        "websiteKey": "MTKEY",
    }
    assert solver.build_task(
        "2captcha",
        {"provider": "prosopo", "kind": "widget", "sitekey": "PSKEY"},
        page_url="https://example.test/",
    ) == {
        "type": "ProsopoTaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "PSKEY",
    }


def test_build_geetest_task_v3_for_both_providers():
    detail = {
        "provider": "geetest",
        "kind": "v3",
        "sitekey": "gt-key",
        "gt": "gt-key",
        "challenge": "challenge-value",
        "geetest_api_server_subdomain": "api-na.geetest.com",
    }
    assert solver.build_task("2captcha", detail, page_url="https://example.test/") == {
        "type": "GeeTestTaskProxyless",
        "websiteURL": "https://example.test/",
        "gt": "gt-key",
        "challenge": "challenge-value",
        "geetestApiServerSubdomain": "api-na.geetest.com",
    }
    assert solver.build_task("capsolver", detail, page_url="https://example.test/") == {
        "type": "GeeTestTaskProxyLess",
        "websiteURL": "https://example.test/",
        "gt": "gt-key",
        "challenge": "challenge-value",
        "geetestApiServerSubdomain": "api-na.geetest.com",
    }


def test_build_geetest_task_v4_for_both_providers():
    detail = {"provider": "geetest", "kind": "v4", "sitekey": None, "captcha_id": "captcha-id"}
    assert solver.build_task("2captcha", detail, page_url="https://example.test/") == {
        "type": "GeeTestTaskProxyless",
        "websiteURL": "https://example.test/",
        "version": 4,
        "initParameters": {"captcha_id": "captcha-id"},
    }
    assert solver.build_task("capsolver", detail, page_url="https://example.test/") == {
        "type": "GeeTestTaskProxyLess",
        "websiteURL": "https://example.test/",
        "version": 4,
        "captchaId": "captcha-id",
    }


def test_build_geetest_task_requires_version_fields():
    assert (
        solver.build_task(
            "2captcha",
            {"provider": "geetest", "kind": "v3", "gt": "gt-only"},
            page_url="https://example.test/",
        )
        is None
    )
    assert (
        solver.build_task(
            "capsolver",
            {"provider": "geetest", "kind": "v4"},
            page_url="https://example.test/",
        )
        is None
    )


def test_geetest_solution_fields_map_for_both_providers():
    v3 = {"provider": "geetest", "kind": "v3"}
    assert solver.solution_field_values("2captcha", v3, {"challenge": "c1", "validate": "v1", "seccode": "s1"}) == {
        "geetest_challenge": "c1",
        "geetest_validate": "v1",
        "geetest_seccode": "s1",
    }
    assert solver.solution_field_values("capsolver", v3, {"challenge": "c2", "validate": "v2", "seccode": "s2"}) == {
        "geetest_challenge": "c2",
        "geetest_validate": "v2",
        "geetest_seccode": "s2",
    }
    v4 = {"provider": "geetest", "kind": "v4"}
    solution = {
        "captcha_id": "captcha-id",
        "lot_number": "lot",
        "captcha_output": "output",
        "pass_token": "pass",
        "gen_time": "123",
        "risk_type": "slide",
    }
    expected = {"lot_number": "lot", "captcha_output": "output", "pass_token": "pass", "gen_time": "123"}
    assert solver.solution_field_values("2captcha", v4, solution) == expected
    assert solver.solution_field_values("capsolver", v4, solution) == expected


def test_geetest_solution_missing_a_field_is_rejected():
    assert (
        solver.solution_field_values(
            "2captcha", {"provider": "geetest", "kind": "v3"}, {"challenge": "c", "validate": "v"}
        )
        is None
    )
    assert (
        solver.solution_field_values("capsolver", {"provider": "geetest", "kind": "v4"}, {"lot_number": "lot"}) is None
    )


def test_inject_field_values_script_writes_each_value():
    script = solver.inject_field_values_script(
        {"geetest_challenge": "c-value", "geetest_validate": "v-value", "geetest_seccode": "s-value"},
        ("geetest_challenge", "geetest_validate", "geetest_seccode"),
        page_url="https://example.test/",
        widget="geetest",
        sitekey=None,
    )
    assert '"c-value"' in script
    assert '"v-value"' in script
    assert '"s-value"' in script
    assert "params.values[name]" in script
    assert "params.token" in script
    assert "element.shadowRoot" in script
    assert "collectRoots(document)" in script
    assert "rootLimit = 128" in script
    assert "seenFields" in script
    assert "collectFields(documentRoots)" in script
    assert "candidates.length !== 1" in script
    assert "document.querySelectorAll(selector)" not in script


def test_inject_field_values_script_refuses_a_sitekey_miss():
    script = solver.inject_field_values_script(
        {"cf-turnstile-response": "token"},
        ("cf-turnstile-response",),
        page_url="https://example.test/",
        widget="turnstile",
        sitekey="missing-key",
    )
    assert "params.sitekey && widgets.length === 0" in script
    assert "else if (params.sitekey)" in script
    assert "injected: [], callback_invoked: false" in script


def _frame_injection_browser(frame_result: dict, top_result: dict):
    frame_expressions: list[str] = []
    top_expressions: list[str] = []

    class FakeRuntime:
        def __init__(self, result: dict, expressions: list[str]) -> None:
            self.result = result
            self.expressions = expressions

        async def evaluate(self, **kwargs):
            self.expressions.append(kwargs["params"]["expression"])
            return {"result": {"value": self.result}}

    class FakePage:
        async def createIsolatedWorld(self, **kwargs):
            return {"executionContextId": 11}

    class FakeSession:
        def __init__(self, result: dict, expressions: list[str]) -> None:
            self.session_id = "session"
            self.cdp_client = SimpleNamespace(
                send=SimpleNamespace(Runtime=FakeRuntime(result, expressions), Page=FakePage())
            )

    child = FakeSession(frame_result, frame_expressions)
    top = FakeSession(top_result, top_expressions)

    class Browser:
        async def get_all_frames(self):
            return (
                {
                    "child-frame": {
                        "id": "child-frame",
                        "frameTargetId": "target-child",
                        "parentFrameId": "root",
                        "url": "https://child.example/form",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            return child if target_id == "target-child" else top

    detail = {
        "provider": "turnstile",
        "sitekey": "frame-key",
        "frame_id": "child-frame",
        "frame_target_id": "target-child",
        "frame_document_url": "https://child.example/form",
    }
    return Browser(), detail, frame_expressions, top_expressions


def test_inject_captcha_solution_prefers_the_detected_frame():
    browser, detail, frame_expressions, top_expressions = _frame_injection_browser(
        {"injected": ["cf-turnstile-response"], "callback_invoked": False, "page_changed": False},
        {"injected": [], "callback_invoked": False, "page_changed": False},
    )
    result = asyncio.run(
        solver.inject_captcha_solution(
            browser,
            {"cf-turnstile-response": "token"},
            ("cf-turnstile-response",),
            detail,
            page_url="https://top.example/",
        )
    )
    assert result["injected"] == ["cf-turnstile-response"]
    assert len(frame_expressions) == 1
    assert top_expressions == []
    assert '"pageUrl": "https://child.example/form"' in frame_expressions[0]


def test_inject_captcha_solution_falls_back_to_the_top_document():
    browser, detail, frame_expressions, top_expressions = _frame_injection_browser(
        {"injected": [], "callback_invoked": False, "page_changed": False},
        {"injected": ["cf-turnstile-response"], "callback_invoked": False, "page_changed": False},
    )
    result = asyncio.run(
        solver.inject_captcha_solution(
            browser,
            {"cf-turnstile-response": "token"},
            ("cf-turnstile-response",),
            detail,
            page_url="https://top.example/",
        )
    )
    assert result["injected"] == ["cf-turnstile-response"]
    assert len(frame_expressions) == 1
    assert len(top_expressions) == 1
    assert '"pageUrl": "https://top.example/"' in top_expressions[0]


def test_inject_captcha_solution_stops_after_a_frame_callback():
    browser, detail, _frame_expressions, top_expressions = _frame_injection_browser(
        {"injected": [], "callback_invoked": True, "page_changed": False},
        {"injected": ["cf-turnstile-response"], "callback_invoked": False, "page_changed": False},
    )
    result = asyncio.run(
        solver.inject_captcha_solution(
            browser,
            {"cf-turnstile-response": "token"},
            ("cf-turnstile-response",),
            detail,
            page_url="https://top.example/",
        )
    )
    assert result["callback_invoked"] is True
    assert top_expressions == []


def test_inject_captcha_solution_raises_on_frame_page_change():
    browser, detail, _frame_expressions, _top_expressions = _frame_injection_browser(
        {"injected": [], "callback_invoked": False, "page_changed": True, "current_url": "https://child.example/next"},
        {"injected": [], "callback_invoked": False, "page_changed": False},
    )
    with pytest.raises(solver.CaptchaPageChangedError):
        asyncio.run(
            solver.inject_captcha_solution(
                browser,
                {"cf-turnstile-response": "token"},
                ("cf-turnstile-response",),
                detail,
                page_url="https://top.example/",
            )
        )


def test_geetest_solve_injects_multi_field_values(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "geetest-task"},
            {
                "errorId": 0,
                "status": "ready",
                "solution": {"challenge": "c1", "validate": "v1", "seccode": "s1"},
            },
        ]
    )
    injected = []

    async def detect():
        if injected:
            return {
                "state": "solved",
                "solved": True,
                "present": True,
                "providers": ["geetest"],
                "details": [],
            }
        return {
            "state": "needs_human",
            "solved": False,
            "present": True,
            "providers": ["geetest"],
            "details": [{"provider": "geetest", "kind": "v3", "gt": "gt-key", "challenge": "challenge"}],
        }

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        injected.append(values)
        return {"injected": list(values), "callback_invoked": False}

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            post_json=post,
            return_token=True,
        )
    )
    assert result["state"] == "solved"
    assert result["widget"] == "geetest"
    assert injected == [{"geetest_challenge": "c1", "geetest_validate": "v1", "geetest_seccode": "s1"}]
    assert result["tokens"] == {"geetest_challenge": "c1", "geetest_validate": "v1", "geetest_seccode": "s1"}
    assert post.calls[0][1]["task"] == {
        "type": "GeeTestTaskProxyless",
        "websiteURL": "https://example.test/",
        "gt": "gt-key",
        "challenge": "challenge",
    }


def test_build_aws_waf_task_for_both_providers():
    detail = {
        "provider": "aws_waf",
        "kind": "challenge",
        "website_key": "waf-key",
        "iv": "waf-iv",
        "context": "waf-context",
        "challenge_script": "https://x.captcha.awswaf.com/waf-key/waf-iv/waf-context/challenge.js",
        "captcha_script": "https://x.captcha.awswaf.com/waf-key/waf-iv/waf-context/captcha.js",
    }
    assert solver.build_task("2captcha", detail, page_url="https://example.test/") == {
        "type": "AmazonTaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "waf-key",
        "iv": "waf-iv",
        "context": "waf-context",
        "challengeScript": detail["challenge_script"],
        "captchaScript": detail["captcha_script"],
    }
    assert solver.build_task("capsolver", detail, page_url="https://example.test/") == {
        "type": "AntiAwsWafTaskProxyLess",
        "websiteURL": "https://example.test/",
        "awsKey": "waf-key",
        "awsIv": "waf-iv",
        "awsContext": "waf-context",
        "awsChallengeJS": detail["challenge_script"],
    }


def test_build_aws_waf_task_requires_key_fields_and_capsolver_script():
    base = {"provider": "aws_waf", "kind": "challenge", "website_key": "k", "iv": "i", "context": "c"}
    assert solver.build_task("2captcha", base, page_url="https://example.test/") == {
        "type": "AmazonTaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "k",
        "iv": "i",
        "context": "c",
    }
    assert solver.build_task("capsolver", base, page_url="https://example.test/") is None
    assert (
        solver.build_task(
            "2captcha",
            {"provider": "aws_waf", "kind": "challenge", "website_key": "k"},
            page_url="https://example.test/",
        )
        is None
    )


def test_aws_waf_solution_fields():
    detail = {"provider": "aws_waf", "kind": "challenge"}
    assert solver.solution_field_values(
        "2captcha", detail, {"captcha_voucher": "voucher", "existing_token": "token-value"}
    ) == {"aws-waf-token": "token-value"}
    assert solver.solution_field_values("capsolver", detail, {"cookie": "cookie-value"}) == {
        "aws-waf-token": "cookie-value"
    }
    assert solver.solution_field_values("2captcha", detail, {"captcha_voucher": "voucher"}) is None


def test_aws_waf_inject_script_sets_the_cookie():
    script = solver.inject_field_values_script(
        {"aws-waf-token": "token value"},
        ("aws-waf-token",),
        page_url="https://example.test/",
        widget="aws_waf",
        sitekey=None,
    )
    assert "document.cookie" in script
    assert "aws-waf-token=" in script
    assert "encodeURIComponent(value)" in script
    assert "SameSite=Lax" in script
    assert '"token value"' in script


def test_aws_waf_solve_injects_the_existing_token(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "waf-task"},
            {
                "errorId": 0,
                "status": "ready",
                "solution": {"captcha_voucher": "voucher", "existing_token": "waf-token"},
            },
        ]
    )
    injected = []

    async def detect():
        if injected:
            return {"state": "solved", "solved": True, "present": True, "providers": ["aws_waf"], "details": []}
        return {
            "state": "needs_human",
            "solved": False,
            "present": True,
            "providers": ["aws_waf"],
            "details": [
                {
                    "provider": "aws_waf",
                    "kind": "challenge",
                    "website_key": "waf-key",
                    "iv": "waf-iv",
                    "context": "waf-context",
                }
            ],
        }

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        injected.append(values)
        return {"injected": list(values), "callback_invoked": False}

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            post_json=post,
            return_token=True,
        )
    )
    assert result["state"] == "solved"
    assert result["widget"] == "aws_waf"
    assert injected == [{"aws-waf-token": "waf-token"}]
    assert result["token"] == "waf-token"
    assert post.calls[0][1]["task"] == {
        "type": "AmazonTaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "waf-key",
        "iv": "waf-iv",
        "context": "waf-context",
    }


def test_build_recaptcha_v3_for_both_providers():
    detail = {"provider": "recaptcha", "kind": "v3_score", "sitekey": "v3-key", "action": "login"}
    assert solver.build_task("2captcha", detail, page_url="https://example.test/") == {
        "type": "RecaptchaV3TaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "v3-key",
        "pageAction": "login",
        "minScore": 0.7,
    }
    assert solver.build_task("capsolver", detail, page_url="https://example.test/") == {
        "type": "ReCaptchaV3TaskProxyLess",
        "websiteURL": "https://example.test/",
        "websiteKey": "v3-key",
        "pageAction": "login",
    }


def test_recaptcha_v3_solution_fields():
    assert solver.solution_field_values(
        "2captcha",
        {"provider": "recaptcha", "kind": "v3_score"},
        {"gRecaptchaResponse": "v3-token", "token": "v3-token"},
    ) == {"g-recaptcha-response": "v3-token"}
    assert solver.solution_field_values(
        "capsolver",
        {"provider": "recaptcha", "kind": "v3_score"},
        {"gRecaptchaResponse": "v3-token"},
    ) == {"g-recaptcha-response": "v3-token"}


def test_recaptcha_v3_returns_a_token_without_a_field(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "v3-task"},
            {"errorId": 0, "status": "ready", "solution": {"gRecaptchaResponse": "v3-token"}},
        ]
    )
    injected = []

    async def detect():
        return {
            "state": "needs_human",
            "solved": False,
            "present": True,
            "providers": ["recaptcha"],
            "details": [{"provider": "recaptcha", "kind": "v3_score", "sitekey": "v3-key", "action": "login"}],
        }

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        injected.append(values)
        return {"injected": [], "callback_invoked": False}

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            post_json=post,
        )
    )
    assert result["state"] == "solved"
    assert result["solved"] is True
    assert result["token"] == "v3-token"
    assert result["token_only"] is True
    assert injected == [{"g-recaptcha-response": "v3-token"}]
    assert post.calls[0][1]["task"] == {
        "type": "RecaptchaV3TaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "v3-key",
        "pageAction": "login",
        "minScore": 0.7,
    }


def test_unsupported_challenge_sends_no_request(monkeypatch):
    post = FakePost([])
    result = run_solve(
        detected=detection("recaptcha", "v4_score"),
        post=post,
        monkeypatch=monkeypatch,
        provider="capsolver",
    )
    assert result["state"] == "needs_human"
    assert result["error"]["code"] == "captcha_challenge_unsupported"
    assert "reCAPTCHA v2" in result["error"]["message"]
    assert post.calls == []


def test_missing_key_sends_no_request(monkeypatch):
    post = FakePost([])
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_API_KEY", raising=False)

    async def detect():
        return detection()

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        raise AssertionError("must not inject")

    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            provider="2captcha",
            post_json=post,
        )
    )
    assert result["error"]["code"] == "captcha_solver_not_configured"
    assert post.calls == []


def test_success_flow_creates_one_task_and_injects(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-1"},
            {"errorId": 0, "status": "processing"},
            {"errorId": 0, "status": "ready", "solution": {"token": "solved-token"}, "cost": "0.00145"},
        ]
    )
    inject_calls: list[tuple[str, tuple[str, ...]]] = []
    result = run_solve(
        detected=detection(),
        post=post,
        inject_calls=inject_calls,
        monkeypatch=monkeypatch,
        after_inject=solved_detection(),
    )
    assert result["state"] == "solved"
    assert result["solved"] is True
    assert result["provider"] == "2captcha"
    assert result["widget"] == "turnstile"
    assert result["task_id"] == "task-1"
    assert result["injected_fields"] == ["cf-turnstile-response"]
    assert result["token_present"] is True
    assert "token" not in result
    assert result["cost"] == "0.00145"
    assert [call[0] for call in post.calls] == [
        "https://api.2captcha.com/createTask",
        "https://api.2captcha.com/getTaskResult",
        "https://api.2captcha.com/getTaskResult",
    ]
    assert post.calls[0][1] == {
        "clientKey": "test-key",
        "task": {
            "type": "TurnstileTaskProxyless",
            "websiteURL": "https://example.test/login",
            "websiteKey": "site-key",
        },
    }
    assert post.calls[1][1] == {"clientKey": "test-key", "taskId": "task-1"}
    assert inject_calls == [("solved-token", ("cf-turnstile-response", "g-recaptcha-response"))]


def test_return_token_is_opt_in(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-2"},
            {"errorId": 0, "status": "ready", "solution": {"token": "secret-token"}},
        ]
    )
    result = run_solve(
        detected=detection(),
        post=post,
        monkeypatch=monkeypatch,
        return_token=True,
        after_inject=solved_detection(),
    )
    assert result["token"] == "secret-token"


def test_provider_error_redacts_key(monkeypatch):
    key = "test-key"
    post = FakePost([{"errorId": 1, "errorCode": "ERROR_KEY_DENIED", "errorDescription": f"bad key {key}"}])
    result = run_solve(detected=detection(), post=post, monkeypatch=monkeypatch)
    assert result["error"]["code"] == "captcha_provider_error"
    assert result["error"]["provider_code"] == "ERROR_KEY_DENIED"
    assert key not in json.dumps(result)
    assert "[redacted]" in result["error"]["message"]


def test_timeout_is_bounded_and_never_injects(monkeypatch):
    responses = [{"errorId": 0, "taskId": "task-3"}] + [{"errorId": 0, "status": "processing"} for _ in range(20)]
    post = FakePost(responses)
    clock = FakeClock()
    inject_calls: list[tuple[str, tuple[str, ...]]] = []
    result = run_solve(
        detected=detection(),
        post=post,
        inject_calls=inject_calls,
        monkeypatch=monkeypatch,
        timeout=3.0,
        poll=1.0,
        clock=clock,
    )
    assert result["error"]["code"] == "captcha_provider_timeout"
    assert inject_calls == []
    assert sum(1 for url, _, _ in post.calls if url.endswith("/createTask")) == 1
    assert sum(1 for url, _, _ in post.calls if url.endswith("/getTaskResult")) == 3


def test_extract_token_variants():
    assert solver.extract_token({"token": "a"}) == "a"
    assert solver.extract_token({"gRecaptchaResponse": "b"}) == "b"
    assert solver.extract_token({"frc-captcha-solution": "c"}) == "c"
    assert solver.extract_token({"value": "  "}) is None
    assert solver.extract_token("bad") is None


def test_inject_script_scopes_to_the_selected_widget_and_checks_the_page():
    script = solver.inject_token_script(
        'tok"en',
        ("g-recaptcha-response",),
        page_url="https://example.test/",
        widget="recaptcha",
        sitekey="rc-key",
    )
    assert "new URL(location.href).href" in script
    assert "page_changed: true" in script
    assert ".g-recaptcha" in script
    assert "data-sitekey" in script
    assert "closest('form')" in script
    assert "querySelectorAll('input, textarea')" in script
    assert "new Event('input'" in script
    assert "new Event('change'" in script
    assert "params.callback" in script
    assert "typeof target === 'function'" in script
    assert "target(params.token)" in script
    assert "callback_invoked" in script
    assert 'tok\\"en' in script


def test_real_http_provider_shape(monkeypatch):
    calls: list[tuple[str, dict]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            return

        def do_POST(self):
            length = int(self.headers.get("content-length", "0"))
            payload = json.loads(self.rfile.read(length))
            calls.append((self.path, payload))
            if self.path == "/createTask":
                response = {"errorId": 0, "taskId": "http-task"}
            else:
                response = {
                    "errorId": 0,
                    "status": "ready",
                    "solution": {"token": "http-token"},
                    "cost": "0.001",
                }
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "capsolver")
        monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "http-key")
        monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_BASE", f"http://127.0.0.1:{server.server_address[1]}")
        state = {"solved": False}

        async def detect():
            current = solved_detection() if state["solved"] else detection()
            return current

        async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
            state["solved"] = True
            return {"injected": list(fields), "callback_invoked": False}

        result = asyncio.run(
            solver.solve_captcha_state(
                detect,
                inject,
                page_url="https://example.test/",
                timeout=10.0,
                poll=0.05,
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["state"] == "solved"
    assert result["provider"] == "capsolver"
    assert calls[0] == (
        "/createTask",
        {
            "clientKey": "http-key",
            "task": {
                "type": "AntiTurnstileTaskProxyLess",
                "websiteURL": "https://example.test/",
                "websiteKey": "site-key",
            },
        },
    )
    assert calls[1] == ("/getTaskResult", {"clientKey": "http-key", "taskId": "http-task"})


def test_empty_injection_returns_a_typed_error(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-4"},
            {"errorId": 0, "status": "ready", "solution": {"token": "tok"}},
        ]
    )

    async def detect():
        return detection()

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        return {"injected": [], "callback_invoked": False}

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            provider="2captcha",
            post_json=post,
        )
    )
    assert result["error"]["code"] == "captcha_injection_failed"
    assert result["state"] == "needs_human"


def test_numeric_task_id_is_preserved(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": 12345},
            {"errorId": 0, "status": "ready", "solution": {"token": "numeric-token"}},
        ]
    )
    result = run_solve(
        detected=detection(),
        post=post,
        monkeypatch=monkeypatch,
        after_inject=solved_detection(),
    )
    assert result["task_id"] == 12345
    assert post.calls[1][1] == {"clientKey": "test-key", "taskId": 12345}


def test_page_change_returns_a_typed_error(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-5"},
            {"errorId": 0, "status": "ready", "solution": {"token": "tok"}},
        ]
    )

    async def detect():
        return detection()

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        raise solver.CaptchaPageChangedError("focused page changed")

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            provider="2captcha",
            post_json=post,
        )
    )
    assert result["error"]["code"] == "captcha_page_changed"
    assert result["state"] == "needs_human"


def test_callback_invocation_succeeds_without_a_response_field(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-cb"},
            {"errorId": 0, "status": "ready", "solution": {"token": "callback-token"}},
        ]
    )

    async def detect():
        return detection()

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        return {"injected": [], "callback_invoked": True}

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            provider="2captcha",
            post_json=post,
        )
    )
    assert result["callback_invoked"] is True
    assert result["state"] == "needs_human"
    assert "error" not in result


def test_callback_failure_returns_a_typed_error(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-cb-fail"},
            {"errorId": 0, "status": "ready", "solution": {"token": "callback-token"}},
        ]
    )

    async def detect():
        return detection()

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        return {"injected": [], "callback_invoked": False, "callback_error": "callback exploded"}

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", "test-key")
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://example.test/",
            provider="2captcha",
            post_json=post,
        )
    )
    assert result["error"]["code"] == "captcha_callback_failed"
    assert "callback exploded" in result["error"]["message"]


def test_build_task_hcaptcha_for_both_providers():
    detail = {"provider": "hcaptcha", "kind": "checkbox", "sitekey": "hc-key"}
    assert solver.build_task("2captcha", detail, page_url="https://example.test/") == {
        "type": "HCaptchaTaskProxyless",
        "websiteURL": "https://example.test/",
        "websiteKey": "hc-key",
    }
    assert solver.build_task("capsolver", detail, page_url="https://example.test/") == {
        "type": "HCaptchaTaskProxyLess",
        "websiteURL": "https://example.test/",
        "websiteKey": "hc-key",
    }
    invisible = {"provider": "hcaptcha", "kind": "invisible", "sitekey": "hc-key"}
    assert solver.build_task("2captcha", invisible, page_url="https://example.test/")["isInvisible"] is True
    assert solver.build_task("capsolver", invisible, page_url="https://example.test/")["isInvisible"] is True


def test_hcaptcha_token_fields_include_both_response_names():
    assert solver.token_fields({"provider": "hcaptcha"}) == (
        "h-captcha-response",
        "g-recaptcha-response",
    )


def test_hcaptcha_success_flow_injects_the_provider_token(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-hc"},
            {"errorId": 0, "status": "ready", "solution": {"gRecaptchaResponse": "hc-token"}},
        ]
    )
    inject_calls: list[tuple[str, tuple[str, ...]]] = []
    result = run_solve(
        detected=detection("hcaptcha", "checkbox", "hc-site-key"),
        post=post,
        inject_calls=inject_calls,
        monkeypatch=monkeypatch,
        after_inject=solved_detection("hcaptcha", "checkbox", "hc-site-key"),
    )

    assert result["state"] == "solved"
    assert result["widget"] == "hcaptcha"
    assert post.calls[0][1]["task"]["type"] == "HCaptchaTaskProxyless"
    assert inject_calls == [("hc-token", ("h-captcha-response", "g-recaptcha-response"))]


def test_build_task_arkose_for_both_providers():
    detail = {"provider": "arkose", "kind": "funcaptcha", "sitekey": "arkose-key"}
    assert solver.build_task("2captcha", detail, page_url="https://example.test/") == {
        "type": "FunCaptchaTaskProxyless",
        "websiteURL": "https://example.test/",
        "websitePublicKey": "arkose-key",
    }
    assert solver.build_task("capsolver", detail, page_url="https://example.test/") == {
        "type": "FunCaptchaTaskProxyLess",
        "websiteURL": "https://example.test/",
        "websitePublicKey": "arkose-key",
    }


def test_arkose_token_fields_cover_the_common_names():
    assert solver.token_fields({"provider": "arkose"}) == (
        "fc-token",
        "funcaptcha-token",
        "arkose-token",
    )


def test_arkose_success_flow_injects_the_provider_token(monkeypatch):
    post = FakePost(
        [
            {"errorId": 0, "taskId": "task-arkose"},
            {"errorId": 0, "status": "ready", "solution": {"token": "arkose-token"}},
        ]
    )
    inject_calls: list[tuple[str, tuple[str, ...]]] = []
    result = run_solve(
        detected=detection("arkose", "funcaptcha", "arkose-key"),
        post=post,
        inject_calls=inject_calls,
        monkeypatch=monkeypatch,
        after_inject=solved_detection("arkose", "funcaptcha", "arkose-key"),
    )

    assert result["state"] == "solved"
    assert result["widget"] == "arkose"
    assert post.calls[0][1]["task"]["type"] == "FunCaptchaTaskProxyless"
    assert inject_calls == [("arkose-token", ("fc-token", "funcaptcha-token", "arkose-token"))]


def test_solve_waits_for_a_late_sitekey_before_provider_selection(monkeypatch):
    incomplete = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["friendlycaptcha"],
        "details": [
            {
                "provider": "friendlycaptcha",
                "kind": "widget",
                "sitekey": None,
                "solution_field": None,
                "token_present": False,
            }
        ],
    }
    complete = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["friendlycaptcha"],
        "details": [
            {
                "provider": "friendlycaptcha",
                "kind": "v2",
                "sitekey": "FCMTROQPGU36Q253",
                "solution_field": None,
                "token_present": False,
            }
        ],
    }
    calls = {"count": 0}

    async def detect():
        index = min(calls["count"], 1)
        calls["count"] += 1
        source = incomplete if index == 0 else complete
        return {**source, "details": [dict(item) for item in source["details"]]}

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        raise AssertionError("must not inject without a key")

    clock = FakeClock()

    async def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "capsolver")
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_API_KEY", raising=False)
    post = FakePost([])
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://friendlycaptcha.com/demo/",
            provider="capsolver",
            post_json=post,
            sleep=sleep,
            clock=clock,
        )
    )

    assert result["error"]["code"] == "captcha_solver_not_configured"
    assert calls["count"] >= 2
    assert post.calls == []


def test_solve_returns_page_solved_during_discovery(monkeypatch):
    incomplete = {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["friendlycaptcha"],
        "details": [{"provider": "friendlycaptcha", "kind": "widget", "sitekey": None}],
    }
    calls = {"count": 0}

    async def detect():
        calls["count"] += 1
        if calls["count"] == 1:
            return incomplete
        return solved_detection("friendlycaptcha", "v2", "FCMTROQPGU36Q253")

    async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict) -> dict:
        raise AssertionError("must not inject after the page solved itself")

    clock = FakeClock()

    async def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "capsolver")
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_API_KEY", raising=False)
    post = FakePost([])
    result = asyncio.run(
        solver.solve_captcha_state(
            detect,
            inject,
            page_url="https://friendlycaptcha.com/demo/",
            provider="capsolver",
            post_json=post,
            sleep=sleep,
            clock=clock,
        )
    )

    assert result["state"] == "solved"
    assert result["solved"] is True
    assert calls["count"] == 2
    assert post.calls == []
