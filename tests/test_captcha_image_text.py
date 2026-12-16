"""Exact-oracle tests for the image-to-text CAPTCHA provider path."""

from __future__ import annotations

import asyncio
import base64
import logging

import pytest

from openbrowser.browser import captcha_solver as solver

IMAGE_BYTES = b"fake-png-bytes"
IMAGE_BASE64 = base64.b64encode(IMAGE_BYTES).decode()
DATA_URL = f"data:image/png;base64,{IMAGE_BASE64}"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakePost:
    def __init__(self, responses: list[dict], default: dict | None = None) -> None:
        self.responses = list(responses)
        self.default = default if default is not None else {"status": "processing"}
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, payload: dict, timeout: float) -> dict:
        self.calls.append((url, payload))
        if self.responses:
            return self.responses.pop(0)
        return self.default


def configure(monkeypatch, provider: str | None = "2captcha", key: str | None = "test-key") -> None:
    if provider is None:
        monkeypatch.delenv("OPENBROWSER_CAPTCHA_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", provider)
    if key is None:
        monkeypatch.delenv("OPENBROWSER_CAPTCHA_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENBROWSER_CAPTCHA_API_KEY", key)
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_API_BASE", raising=False)


def run_solve(post: FakePost, *, timeout: float = 5.0, poll: float = 1.0) -> dict:
    clock = FakeClock()

    async def sleep(seconds: float) -> None:
        clock.now += seconds

    return asyncio.run(
        solver.solve_image_text(
            DATA_URL,
            timeout=timeout,
            poll=poll,
            post_json=post,
            sleep=sleep,
            clock=clock,
        )
    )


@pytest.mark.parametrize("value", [IMAGE_BASE64, DATA_URL, f"  {DATA_URL}\n"])
def test_normalize_image_body_accepts_base64_and_data_url(value: str) -> None:
    assert solver.normalize_image_body(value) == IMAGE_BASE64


def test_normalize_image_body_rejects_a_non_base64_data_url() -> None:
    with pytest.raises(solver.CaptchaProviderError) as raised:
        solver.normalize_image_body("data:image/png,notbase64")
    assert raised.value.code == "captcha_image_invalid"


def test_normalize_image_body_rejects_empty_input() -> None:
    with pytest.raises(solver.CaptchaProviderError) as raised:
        solver.normalize_image_body("   ")
    assert raised.value.code == "captcha_image_invalid"


def test_normalize_image_body_rejects_invalid_base64() -> None:
    with pytest.raises(solver.CaptchaProviderError) as raised:
        solver.normalize_image_body("!!!!notbase64!!!!")
    assert raised.value.code == "captcha_image_invalid"


def test_normalize_image_body_rejects_an_oversized_body() -> None:
    oversized = "A" * (solver.MAX_IMAGE_BASE64_CHARS + 4)
    with pytest.raises(solver.CaptchaProviderError) as raised:
        solver.normalize_image_body(oversized)
    assert raised.value.code == "captcha_image_too_large"


@pytest.mark.parametrize("provider", ["2captcha", "capsolver"])
def test_build_image_task_uses_the_provider_image_task_type(provider: str) -> None:
    assert solver.build_image_task(provider, DATA_URL) == {
        "type": "ImageToTextTask",
        "body": IMAGE_BASE64,
    }


def test_build_image_task_rejects_an_unsupported_provider() -> None:
    with pytest.raises(solver.CaptchaProviderError) as raised:
        solver.build_image_task("unknown", DATA_URL)
    assert raised.value.code == "captcha_provider_unsupported"


@pytest.mark.parametrize(
    ("solution", "expected"),
    [
        ({"text": "AB12"}, "AB12"),
        ({"text": "  AB12  "}, "AB12"),
        ({"text": ""}, None),
        ({"text": None}, None),
        ({}, None),
        (None, None),
    ],
)
def test_extract_image_text(solution, expected) -> None:
    assert solver.extract_image_text(solution) == expected


def test_solve_image_text_returns_the_recognized_text(monkeypatch) -> None:
    configure(monkeypatch)
    post = FakePost(
        [
            {"errorId": 0, "taskId": 321},
            {"errorId": 0, "status": "ready", "solution": {"text": "AB12"}, "cost": "0.001"},
        ]
    )
    result = run_solve(post)
    assert result["state"] == "solved"
    assert result["solved"] is True
    assert result["text"] == "AB12"
    assert result["provider"] == "2captcha"
    assert result["task_id"] == 321
    assert result["cost"] == "0.001"
    assert len(post.calls) == 2
    assert post.calls[0][0].endswith("/createTask")
    assert post.calls[0][1]["task"] == {"type": "ImageToTextTask", "body": IMAGE_BASE64}


def test_solve_image_text_without_a_provider_sends_nothing(monkeypatch) -> None:
    configure(monkeypatch, provider=None)
    post = FakePost([])
    result = run_solve(post)
    assert result["error"]["code"] == "captcha_solver_not_configured"
    assert post.calls == []


def test_solve_image_text_without_a_key_sends_nothing(monkeypatch) -> None:
    configure(monkeypatch, key=None)
    post = FakePost([])
    result = run_solve(post)
    assert result["error"]["code"] == "captcha_solver_not_configured"
    assert post.calls == []


def test_solve_image_text_does_not_retry_a_failed_create(monkeypatch) -> None:
    configure(monkeypatch)
    post = FakePost([{"errorId": 1, "errorCode": "ERROR_ZERO_BALANCE", "errorDescription": "no balance"}])
    result = run_solve(post)
    assert result["error"]["code"] == "captcha_provider_error"
    assert result["error"]["provider_code"] == "ERROR_ZERO_BALANCE"
    assert len(post.calls) == 1


def test_solve_image_text_reports_missing_text(monkeypatch) -> None:
    configure(monkeypatch)
    post = FakePost(
        [
            {"errorId": 0, "taskId": 1},
            {"errorId": 0, "status": "ready", "solution": {}},
        ]
    )
    result = run_solve(post)
    assert result["error"]["code"] == "captcha_text_missing"
    assert result["solved"] is False


def test_solve_image_text_times_out_with_a_typed_error(monkeypatch) -> None:
    configure(monkeypatch)
    post = FakePost([{"errorId": 0, "taskId": 1}], default={"status": "processing"})
    result = run_solve(post, timeout=3.0, poll=1.0)
    assert result["error"]["code"] == "captcha_provider_timeout"


def test_solve_image_text_redacts_the_key_from_provider_errors(monkeypatch) -> None:
    configure(monkeypatch, key="super-secret-key")
    post = FakePost(
        [
            {
                "errorId": 1,
                "errorCode": "ERROR_KEY_DENIED_ACCESS",
                "errorDescription": "key super-secret-key is denied",
            }
        ]
    )
    result = run_solve(post)
    assert "super-secret-key" not in result["error"]["message"]
    assert "[redacted]" in result["error"]["message"]


def test_solve_image_text_never_logs_the_image_body(monkeypatch) -> None:
    configure(monkeypatch)
    post = FakePost(
        [
            {"errorId": 0, "taskId": 1},
            {"errorId": 0, "status": "ready", "solution": {"text": "AB12"}},
        ]
    )
    messages: list[str] = []
    handler = logging.Handler()
    handler.setLevel(logging.DEBUG)
    handler.emit = lambda record: messages.append(record.getMessage())
    previous_level = solver.LOGGER.level
    previous_disable = logging.root.manager.disable
    solver.LOGGER.setLevel(logging.INFO)
    solver.LOGGER.addHandler(handler)
    logging.disable(logging.NOTSET)
    try:
        run_solve(post)
    finally:
        logging.disable(previous_disable)
        solver.LOGGER.removeHandler(handler)
        solver.LOGGER.setLevel(previous_level)
    joined = " ".join(messages)
    assert IMAGE_BASE64 not in joined
    assert "chars=4" in joined


def test_solve_image_text_rejects_an_oversized_image_without_a_request(monkeypatch) -> None:
    configure(monkeypatch)
    post = FakePost([])
    oversized = "A" * (solver.MAX_IMAGE_BASE64_CHARS + 4)
    result = asyncio.run(solver.solve_image_text(oversized, post_json=post))
    assert result["error"]["code"] == "captcha_image_too_large"
    assert post.calls == []


def _namespace(monkeypatch, fake):
    from unittest.mock import MagicMock

    import openbrowser.code_use.namespace as ns_mod
    from openbrowser.browser import captcha_solver

    monkeypatch.setattr(captcha_solver, "solve_image_text", fake)
    session = MagicMock()
    session.browser_profile.downloads_path = None
    tools = MagicMock()
    tools.registry.registry.actions = {}
    return ns_mod.create_namespace(session, tools=tools)


def test_namespace_solve_image_text_delegates_with_the_default_deadline(monkeypatch) -> None:
    calls: dict = {}

    async def fake(image, *, provider=None, timeout=120.0, poll=2.0):  # noqa: ASYNC109
        calls.update(image=image, provider=provider, timeout=timeout, poll=poll)
        return {"state": "solved", "text": "AB12"}

    namespace = _namespace(monkeypatch, fake)
    result = asyncio.run(namespace["solve_image_text"](DATA_URL, provider="capsolver"))
    assert result == {"state": "solved", "text": "AB12"}
    assert calls == {"image": DATA_URL, "provider": "capsolver", "timeout": 120.0, "poll": 2.0}


def test_namespace_solve_image_text_passes_an_explicit_deadline(monkeypatch) -> None:
    calls: dict = {}

    async def fake(image, *, provider=None, timeout=120.0, poll=2.0):  # noqa: ASYNC109
        calls.update(image=image, provider=provider, timeout=timeout, poll=poll)
        return {"state": "failed", "error": {"code": "captcha_provider_timeout"}}

    namespace = _namespace(monkeypatch, fake)
    result = asyncio.run(namespace["solve_image_text"](DATA_URL, timeout=7.5, poll=0.5))
    assert result["error"]["code"] == "captcha_provider_timeout"
    assert calls == {"image": DATA_URL, "provider": None, "timeout": 7.5, "poll": 0.5}
