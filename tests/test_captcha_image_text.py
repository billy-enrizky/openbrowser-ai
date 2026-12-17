"""Exact-oracle tests for the image-to-text CAPTCHA provider path."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import sys
import types
from typing import ClassVar

import pytest
from PIL import Image, ImageDraw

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


class FakeDdddOcr:
    output = "A1B2C"
    error: Exception | None = None
    instances = 0
    calls: ClassVar[list[bytes]] = []

    def __init__(self, *, show_ad: bool = True) -> None:
        assert show_ad is False
        type(self).instances += 1

    def classification(self, data: bytes) -> str:
        type(self).calls.append(data)
        if type(self).error is not None:
            raise type(self).error
        return type(self).output


@pytest.fixture
def local_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "ddddocr", types.SimpleNamespace(DdddOcr=FakeDdddOcr))
    solver._LOCAL_OCR_ENGINE = None
    FakeDdddOcr.output = "A1B2C"
    FakeDdddOcr.error = None
    FakeDdddOcr.instances = 0
    FakeDdddOcr.calls = []
    yield FakeDdddOcr
    solver._LOCAL_OCR_ENGINE = None


def test_solve_image_text_local_needs_no_key(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)
    result = asyncio.run(solver.solve_image_text(DATA_URL))
    assert result["state"] == "solved"
    assert result["solved"] is True
    assert result["text"] == "A1B2C"
    assert result["provider"] == "local"
    assert result["task_id"] is None
    assert local_backend.calls == [IMAGE_BYTES]


def test_solve_image_text_local_accepts_the_ddddocr_alias(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="ddddocr"))
    assert result["provider"] == "local"
    assert result["text"] == "A1B2C"


def test_solve_image_text_local_missing_backend_is_typed(monkeypatch) -> None:
    configure(monkeypatch, provider="local", key=None)
    monkeypatch.setitem(sys.modules, "ddddocr", None)
    monkeypatch.setattr(solver, "_LOCAL_OCR_ENGINE", None)
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="local"))
    assert result["solved"] is False
    assert result["error"]["code"] == "captcha_local_backend_missing"
    assert "pip install ddddocr" in result["error"]["message"]


def test_solve_image_text_local_empty_text_is_typed(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)
    local_backend.output = "   "
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="local"))
    assert result["error"]["code"] == "captcha_text_missing"


def test_solve_image_text_local_backend_error_is_typed(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)
    local_backend.error = RuntimeError("boom")
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="local"))
    assert result["error"]["code"] == "captcha_local_ocr_error"
    assert "RuntimeError" in result["error"]["message"]
    assert IMAGE_BASE64 not in result["error"]["message"]


def test_solve_image_text_local_invalid_image_does_not_start_the_backend(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)
    result = asyncio.run(solver.solve_image_text("data:image/png,notbase64", provider="local"))
    assert result["error"]["code"] == "captcha_image_invalid"
    assert local_backend.instances == 0


def test_solve_image_text_local_never_logs_the_image_body(monkeypatch, local_backend, caplog) -> None:
    configure(monkeypatch, provider="local", key=None)
    with caplog.at_level(logging.DEBUG):
        result = asyncio.run(solver.solve_image_text(DATA_URL, provider="local"))
    assert result["text"] == "A1B2C"
    assert IMAGE_BASE64 not in caplog.text


def test_solve_image_text_local_does_not_call_a_provider(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)
    post = FakePost([])
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="local", post_json=post))
    assert result["text"] == "A1B2C"
    assert post.calls == []


def test_preprocess_local_image_returns_doubled_grayscale_png() -> None:
    image = Image.new("RGB", (40, 20), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    prepared = solver._preprocess_local_image(buffer.getvalue())
    assert prepared.startswith(b"\x89PNG")
    with Image.open(io.BytesIO(prepared)) as result:
        assert result.mode == "L"
        assert result.size == (80, 40)


def test_preprocess_local_image_keeps_both_tones_on_a_bimodal_image() -> None:
    image = Image.new("L", (40, 20), 0)
    for x in range(20, 40):
        for y in range(20):
            image.putpixel((x, y), 255)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    prepared = solver._preprocess_local_image(buffer.getvalue())
    with Image.open(io.BytesIO(prepared)) as result:
        tones = set(result.getdata())
    assert 0 in tones
    assert 255 in tones


def test_solve_image_text_local_preprocesses_a_real_image(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)
    image = Image.new("RGB", (40, 20), "white")
    ImageDraw.Draw(image).rectangle((5, 5, 15, 15), fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    result = asyncio.run(solver.solve_image_text(data_url, provider="local"))
    assert result["text"] == "A1B2C"
    assert len(local_backend.calls) == 1
    with Image.open(io.BytesIO(local_backend.calls[0])) as prepared:
        assert prepared.size == (80, 40)


def test_solve_image_text_local_falls_back_when_preprocessing_fails(monkeypatch, local_backend) -> None:
    configure(monkeypatch, provider="local", key=None)

    def fail_preprocessing(data: bytes) -> bytes:
        raise RuntimeError("preprocess failed")

    monkeypatch.setattr(solver, "_preprocess_local_image", fail_preprocessing)
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="local"))
    assert result["text"] == "A1B2C"
    assert local_backend.calls == [IMAGE_BYTES]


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


def make_tesseract_stub(tmp_path, output: str, exit_code: int = 0):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "tesseract"
    script.write_text(f"#!/bin/sh\necho '{output}'\nexit {exit_code}\n")
    script.chmod(0o755)
    return bin_dir


def test_solve_image_text_tesseract_solves_through_the_binary(monkeypatch, tmp_path) -> None:
    bin_dir = make_tesseract_stub(tmp_path, "Abcd123")
    monkeypatch.setenv("PATH", str(bin_dir))
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="tesseract"))
    assert result["state"] == "solved"
    assert result["solved"] is True
    assert result["provider"] == "tesseract"
    assert result["text"] == "Abcd123"
    assert result["task_id"] is None


def test_solve_image_text_tesseract_missing_binary_is_typed(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="tesseract"))
    assert result["state"] == "failed"
    assert result["provider"] == "tesseract"
    assert result["error"]["code"] == "captcha_tesseract_missing"


def test_solve_image_text_tesseract_failure_is_typed(monkeypatch, tmp_path) -> None:
    bin_dir = make_tesseract_stub(tmp_path, "boom", exit_code=1)
    monkeypatch.setenv("PATH", str(bin_dir))
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="tesseract"))
    assert result["error"]["code"] == "captcha_tesseract_error"
    assert IMAGE_BASE64 not in result["error"]["message"]


def test_solve_image_text_tesseract_invalid_image_is_typed(monkeypatch, tmp_path) -> None:
    bin_dir = make_tesseract_stub(tmp_path, "Abcd123")
    monkeypatch.setenv("PATH", str(bin_dir))
    result = asyncio.run(solver.solve_image_text("data:image/png,notbase64", provider="tesseract"))
    assert result["error"]["code"] == "captcha_image_invalid"


def test_repair_tesseract_text_repairs_a_mixed_suffix() -> None:
    assert solver._repair_tesseract_text("GeraldS37") == "Gerald537"
    assert solver._repair_tesseract_text("excallz00\n") == "excall200"


def test_repair_tesseract_text_keeps_a_letter_suffix() -> None:
    assert solver._repair_tesseract_text("PASSOS") == "PASSOS"
    assert solver._repair_tesseract_text("AbcdEfg") == "AbcdEfg"


def test_repair_tesseract_text_keeps_clean_and_short_values() -> None:
    assert solver._repair_tesseract_text("Desc240") == "Desc240"
    assert solver._repair_tesseract_text(" a1 ") == "a1"


def test_blueness_mask_png_isolates_blue_text() -> None:
    image = Image.new("RGB", (160, 60), "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 30), "gray noise", fill=(120, 120, 120))
    draw.text((20, 10), "Blue123", fill=(20, 40, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    prepared = solver._blueness_mask_png(buffer.getvalue())
    assert prepared is not None
    mask = Image.open(io.BytesIO(prepared))
    assert mask.width == 160 * 6 + 40
    dark = sum(1 for value in mask.getdata() if value < 128)
    assert 0 < dark < mask.width * mask.height


def test_blueness_mask_png_returns_none_without_blue_text() -> None:
    image = Image.new("RGB", (80, 40), "white")
    ImageDraw.Draw(image).text((6, 10), "gray", fill=(90, 90, 90))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    assert solver._blueness_mask_png(buffer.getvalue()) is None


def make_blue_image() -> str:
    image = Image.new("RGB", (200, 60), "white")
    ImageDraw.Draw(image).text((12, 12), "Abcd123", fill=(20, 40, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_choose_auto_text_prefers_stable_long_tesseract() -> None:
    assert solver._choose_auto_text("A1B2C", ["Abcd123", "Abcd123", "Abcd123"]) == (
        "Abcd123",
        "tesseract",
    )


def test_choose_auto_text_rejects_unstable_tesseract() -> None:
    assert solver._choose_auto_text("A1B2C", ["Abcd123", "ab1", ""]) == ("A1B2C", "local")
    assert solver._choose_auto_text("A1B2C", ["abcdef", "abcde", "abcdefg"]) == (
        "A1B2C",
        "local",
    )


def test_choose_auto_text_uses_tesseract_when_local_is_empty() -> None:
    assert solver._choose_auto_text("", ["Abcd123", "", ""]) == ("Abcd123", "tesseract")
    assert solver._choose_auto_text("", []) == ("", "local")


def test_solve_image_text_auto_picks_tesseract_when_stable(monkeypatch, tmp_path, local_backend) -> None:
    bin_dir = make_tesseract_stub(tmp_path, "Abcd123")
    monkeypatch.setenv("PATH", str(bin_dir))
    result = asyncio.run(solver.solve_image_text(make_blue_image(), provider="auto"))
    assert result["state"] == "solved"
    assert result["provider"] == "auto"
    assert result["engine"] == "tesseract"
    assert result["text"] == "Abcd123"
    assert result["task_id"] is None


def test_solve_image_text_auto_picks_local_without_tesseract(monkeypatch, tmp_path, local_backend) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="auto"))
    assert result["state"] == "solved"
    assert result["provider"] == "auto"
    assert result["engine"] == "local"
    assert result["text"] == "A1B2C"


def test_solve_image_text_auto_picks_tesseract_without_local(monkeypatch, tmp_path) -> None:
    bin_dir = make_tesseract_stub(tmp_path, "Abcd123")
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setitem(sys.modules, "ddddocr", None)
    result = asyncio.run(solver.solve_image_text(make_blue_image(), provider="auto"))
    assert result["state"] == "solved"
    assert result["provider"] == "auto"
    assert result["engine"] == "tesseract"
    assert result["text"] == "Abcd123"


def test_solve_image_text_auto_reports_both_backends_unavailable(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setitem(sys.modules, "ddddocr", None)
    monkeypatch.setattr(solver, "_LOCAL_OCR_ENGINE", None)
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="auto"))
    assert result["state"] == "failed"
    assert result["provider"] == "auto"
    assert result["error"]["code"] == "captcha_auto_backends_unavailable"


def test_solve_image_text_auto_empty_text_is_typed(monkeypatch, tmp_path, local_backend) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    local_backend.output = "   "
    result = asyncio.run(solver.solve_image_text(DATA_URL, provider="auto"))
    assert result["error"]["code"] == "captcha_text_missing"


def test_solve_image_text_auto_invalid_image_is_typed(monkeypatch, tmp_path, local_backend) -> None:
    bin_dir = make_tesseract_stub(tmp_path, "Abcd123")
    monkeypatch.setenv("PATH", str(bin_dir))
    result = asyncio.run(solver.solve_image_text("data:image/png,notbase64", provider="auto"))
    assert result["error"]["code"] == "captcha_image_invalid"


def test_solve_image_text_auto_never_logs_the_image_body(monkeypatch, tmp_path, local_backend, caplog) -> None:
    bin_dir = make_tesseract_stub(tmp_path, "Abcd123")
    monkeypatch.setenv("PATH", str(bin_dir))
    with caplog.at_level(logging.DEBUG):
        result = asyncio.run(solver.solve_image_text(DATA_URL, provider="auto"))
    assert result["state"] == "solved"
    assert IMAGE_BASE64 not in caplog.text
