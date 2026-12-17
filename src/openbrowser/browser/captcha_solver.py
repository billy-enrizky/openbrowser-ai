"""Authorized CAPTCHA solving through a configured provider.

Detection stays local in ``openbrowser.browser.captcha``. This module sends a
provider task only when the caller explicitly invokes ``solve_captcha`` and
configures a provider key. It creates at most one task per call, never retries a
failed create, never logs the key or token, and injects the returned token into
the page response field.

Supported provider task types are pinned from the published docs:

- 2Captcha: ``TurnstileTaskProxyless``, ``RecaptchaV2TaskProxyless``,
  ``HCaptchaTaskProxyless``, ``FunCaptchaTaskProxyless``,
  ``FriendlyCaptchaTaskProxyless``.
- CapSolver: ``AntiTurnstileTaskProxyLess``, ``ReCaptchaV2TaskProxyLess``,
  ``HCaptchaTaskProxyLess``, ``FunCaptchaTaskProxyLess``,
  ``FriendlyCaptchaTaskProxyless``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LOGGER = logging.getLogger(__name__)

CAPTCHA_SOLVE_PROVIDERS = ("2captcha", "capsolver")

DEFAULT_API_BASES = {
    "2captcha": "https://api.2captcha.com",
    "capsolver": "https://api.capsolver.com",
}

_TASK_TYPES: dict[tuple[str, str, str], str] = {
    ("2captcha", "turnstile", "managed"): "TurnstileTaskProxyless",
    ("2captcha", "turnstile", "invisible"): "TurnstileTaskProxyless",
    ("2captcha", "recaptcha", "v2_checkbox"): "RecaptchaV2TaskProxyless",
    ("2captcha", "recaptcha", "v2_invisible"): "RecaptchaV2TaskProxyless",
    ("2captcha", "recaptcha", "v3_score"): "RecaptchaV3TaskProxyless",
    ("2captcha", "hcaptcha", "checkbox"): "HCaptchaTaskProxyless",
    ("2captcha", "hcaptcha", "invisible"): "HCaptchaTaskProxyless",
    ("2captcha", "arkose", "funcaptcha"): "FunCaptchaTaskProxyless",
    ("2captcha", "geetest", "v3"): "GeeTestTaskProxyless",
    ("2captcha", "geetest", "v4"): "GeeTestTaskProxyless",
    ("2captcha", "geetest", "widget"): "GeeTestTaskProxyless",
    ("2captcha", "aws_waf", "captcha"): "AmazonTaskProxyless",
    ("2captcha", "aws_waf", "challenge"): "AmazonTaskProxyless",
    ("2captcha", "friendlycaptcha", "v1"): "FriendlyCaptchaTaskProxyless",
    ("2captcha", "friendlycaptcha", "v2"): "FriendlyCaptchaTaskProxyless",
    ("2captcha", "friendlycaptcha", "widget"): "FriendlyCaptchaTaskProxyless",
    ("capsolver", "turnstile", "managed"): "AntiTurnstileTaskProxyLess",
    ("capsolver", "turnstile", "invisible"): "AntiTurnstileTaskProxyLess",
    ("capsolver", "recaptcha", "v2_checkbox"): "ReCaptchaV2TaskProxyLess",
    ("capsolver", "recaptcha", "v2_invisible"): "ReCaptchaV2TaskProxyLess",
    ("capsolver", "recaptcha", "v3_score"): "ReCaptchaV3TaskProxyLess",
    ("capsolver", "hcaptcha", "checkbox"): "HCaptchaTaskProxyLess",
    ("capsolver", "hcaptcha", "invisible"): "HCaptchaTaskProxyLess",
    ("capsolver", "arkose", "funcaptcha"): "FunCaptchaTaskProxyLess",
    ("capsolver", "geetest", "v3"): "GeeTestTaskProxyLess",
    ("capsolver", "geetest", "v4"): "GeeTestTaskProxyLess",
    ("capsolver", "geetest", "widget"): "GeeTestTaskProxyLess",
    ("capsolver", "aws_waf", "captcha"): "AntiAwsWafTaskProxyLess",
    ("capsolver", "aws_waf", "challenge"): "AntiAwsWafTaskProxyLess",
    ("capsolver", "friendlycaptcha", "v1"): "FriendlyCaptchaTaskProxyless",
    ("capsolver", "friendlycaptcha", "v2"): "FriendlyCaptchaTaskProxyless",
    ("capsolver", "friendlycaptcha", "widget"): "FriendlyCaptchaTaskProxyless",
    ("capsolver", "mtcaptcha", "widget"): "MtCaptchaTaskProxyLess",
    ("2captcha", "prosopo", "widget"): "ProsopoTaskProxyless",
}

_TOKEN_FIELDS: dict[str, tuple[str, ...]] = {
    "turnstile": ("cf-turnstile-response", "g-recaptcha-response"),
    "recaptcha": ("g-recaptcha-response",),
    "hcaptcha": ("h-captcha-response", "g-recaptcha-response"),
    "arkose": ("fc-token", "funcaptcha-token", "arkose-token"),
    "friendlycaptcha": ("frc-captcha-solution", "frc-captcha-response"),
    "mtcaptcha": ("mtcaptcha-verifiedtoken",),
    "prosopo": ("procaptcha-response",),
    "geetest": (
        "lot_number",
        "captcha_output",
        "pass_token",
        "gen_time",
        "geetest_challenge",
        "geetest_validate",
        "geetest_seccode",
    ),
    "aws_waf": ("aws-waf-token",),
}

# WAF solution names per provider: 2Captcha returns existing_token, CapSolver
# returns the cookie value directly.
_AWS_WAF_SOLUTION_SOURCES = {
    "2captcha": "existing_token",
    "capsolver": "cookie",
}

# Provider result names per page field. Both providers return unprefixed
# challenge/validate/seccode for GeeTest v3, and the four v4 fields directly.
_GEETEST_FIELD_SOURCES: dict[tuple[str, str], dict[str, str]] = {
    ("2captcha", "v3"): {
        "geetest_challenge": "challenge",
        "geetest_validate": "validate",
        "geetest_seccode": "seccode",
    },
    ("capsolver", "v3"): {
        "geetest_challenge": "challenge",
        "geetest_validate": "validate",
        "geetest_seccode": "seccode",
    },
    ("2captcha", "v4"): {
        "lot_number": "lot_number",
        "captcha_output": "captcha_output",
        "pass_token": "pass_token",
        "gen_time": "gen_time",
    },
    ("capsolver", "v4"): {
        "lot_number": "lot_number",
        "captcha_output": "captcha_output",
        "pass_token": "pass_token",
        "gen_time": "gen_time",
    },
}

_PROVIDER_ALIASES = {
    "2captcha": "2captcha",
    "twocaptcha": "2captcha",
    "two-captcha": "2captcha",
    "capsolver": "capsolver",
    "cap-solver": "capsolver",
}

SUPPORTED_CHALLENGES = (
    "Turnstile (managed or invisible)",
    "reCAPTCHA v2 (checkbox or invisible)",
    "reCAPTCHA v3 score",
    "hCaptcha (checkbox or invisible)",
    "Arkose FunCaptcha (2Captcha or CapSolver)",
    "Friendly Captcha (v1 or v2)",
    "MTCaptcha (CapSolver)",
    "Prosopo Procaptcha (2Captcha)",
    "GeeTest v3 or v4 (2Captcha or CapSolver)",
    "AWS WAF (2Captcha or CapSolver)",
)


class CaptchaPageChangedError(Exception):
    """The focused document changed before the token could be injected."""


class CaptchaProviderError(Exception):
    """A typed provider failure that is safe to return to the caller."""

    def __init__(self, code: str, message: str, *, provider_code: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.provider_code = provider_code


def resolve_provider(provider: str | None = None) -> str | None:
    """Return the configured provider name, or None when unset or unknown."""
    raw = provider if provider is not None else os.environ.get("OPENBROWSER_CAPTCHA_PROVIDER", "")
    name = str(raw).strip().lower()
    return _PROVIDER_ALIASES.get(name)


def resolve_api_key() -> str | None:
    """Return the configured provider key without logging it."""
    key = os.environ.get("OPENBROWSER_CAPTCHA_API_KEY", "").strip()
    return key or None


def resolve_api_base(provider: str) -> str:
    """Return the provider API base, allowing a local test base override."""
    override = os.environ.get("OPENBROWSER_CAPTCHA_API_BASE", "").strip()
    return (override or DEFAULT_API_BASES[provider]).rstrip("/")


def redact(value: str, secret: str | None) -> str:
    """Remove a configured secret from a message before returning or logging it."""
    if secret and secret in value:
        return value.replace(secret, "[redacted]")
    return value


def _build_geetest_task(
    provider: str,
    task_type: str,
    kind: str,
    detail: dict[str, Any],
    *,
    page_url: str,
) -> dict[str, Any] | None:
    """Build one GeeTest task; v3 needs gt and challenge, v4 needs captcha_id."""
    gt = detail.get("gt")
    challenge = detail.get("challenge")
    captcha_id = detail.get("captcha_id")
    gt = gt.strip() if isinstance(gt, str) and gt.strip() else None
    challenge = challenge.strip() if isinstance(challenge, str) and challenge.strip() else None
    captcha_id = captcha_id.strip() if isinstance(captcha_id, str) and captcha_id.strip() else None
    if kind == "v4":
        version = 4
    elif kind == "v3":
        version = 3
    else:
        version = 3 if gt and challenge else 4
    task: dict[str, Any] = {"type": task_type, "websiteURL": page_url}
    if version == 4:
        if captcha_id is None:
            return None
        task["version"] = 4
        if provider == "2captcha":
            task["initParameters"] = {"captcha_id": captcha_id}
        else:
            task["captchaId"] = captcha_id
        return task
    if gt is None or challenge is None:
        return None
    task["gt"] = gt
    task["challenge"] = challenge
    api_server = detail.get("geetest_api_server_subdomain")
    if isinstance(api_server, str) and api_server.strip():
        task["geetestApiServerSubdomain"] = api_server.strip()
    return task


def _build_aws_waf_task(
    provider: str,
    task_type: str,
    detail: dict[str, Any],
    *,
    page_url: str,
) -> dict[str, Any] | None:
    """Build one AWS WAF task from the page key, iv, context, and scripts."""
    key = detail.get("website_key")
    iv = detail.get("iv")
    context = detail.get("context")
    key = key.strip() if isinstance(key, str) and key.strip() else None
    iv = iv.strip() if isinstance(iv, str) and iv.strip() else None
    context = context.strip() if isinstance(context, str) and context.strip() else None
    if key is None or iv is None or context is None:
        return None
    task: dict[str, Any] = {"type": task_type, "websiteURL": page_url}
    if provider == "2captcha":
        task["websiteKey"] = key
        task["iv"] = iv
        task["context"] = context
        challenge_script = detail.get("challenge_script")
        captcha_script = detail.get("captcha_script")
        if isinstance(challenge_script, str) and challenge_script.strip():
            task["challengeScript"] = challenge_script.strip()
        if isinstance(captcha_script, str) and captcha_script.strip():
            task["captchaScript"] = captcha_script.strip()
        return task
    challenge_script = detail.get("challenge_script")
    if not isinstance(challenge_script, str) or not challenge_script.strip():
        return None
    task["awsKey"] = key
    task["awsIv"] = iv
    task["awsContext"] = context
    task["awsChallengeJS"] = challenge_script.strip()
    return task


def build_task(
    provider: str,
    detail: dict[str, Any],
    *,
    page_url: str,
    action: str | None = None,
) -> dict[str, Any] | None:
    """Build one provider task from a detected widget detail.

    Returns None when the widget kind is not supported for this provider.
    """
    widget = str(detail.get("provider") or "")
    kind = str(detail.get("kind") or "")
    sitekey = detail.get("sitekey")
    task_type = _TASK_TYPES.get((provider, widget, kind))
    if task_type is None:
        return None
    if widget == "geetest":
        return _build_geetest_task(provider, task_type, kind, detail, page_url=page_url)
    if widget == "aws_waf":
        return _build_aws_waf_task(provider, task_type, detail, page_url=page_url)
    if not isinstance(sitekey, str) or not sitekey.strip():
        return None
    task: dict[str, Any] = {
        "type": task_type,
        "websiteURL": page_url,
    }
    if widget == "arkose":
        task["websitePublicKey"] = sitekey.strip()
    else:
        task["websiteKey"] = sitekey.strip()
    if widget == "turnstile" and action:
        if provider == "capsolver":
            task["metadata"] = {"action": action}
        else:
            task["action"] = action
    elif widget == "recaptcha" and kind == "v3_score":
        page_action = detail.get("action") or action
        if isinstance(page_action, str) and page_action.strip():
            task["pageAction"] = page_action.strip()
        if provider == "2captcha":
            task["minScore"] = 0.7
    elif (widget == "recaptcha" and kind == "v2_invisible" and provider == "2captcha") or (
        widget == "hcaptcha" and kind == "invisible"
    ):
        task["isInvisible"] = True
    elif widget == "friendlycaptcha":
        version = kind if kind in ("v1", "v2") else None
        if version:
            task["version"] = version
    return task


def token_fields(detail: dict[str, Any]) -> tuple[str, ...]:
    """Return the page response fields for a detected widget."""
    widget = str(detail.get("provider") or "")
    fields = list(_TOKEN_FIELDS.get(widget, ()))
    solution_field = detail.get("solution_field")
    if isinstance(solution_field, str) and solution_field and solution_field not in fields:
        fields.insert(0, solution_field)
    return tuple(fields)


def extract_token(solution: Any) -> str | None:
    """Return the first provider token-like value in a solution object."""
    if not isinstance(solution, dict):
        return None
    for name in (
        "token",
        "gRecaptchaResponse",
        "frc-captcha-solution",
        "frc-captcha-response",
        "respKey",
        "value",
    ):
        value = solution.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def solution_field_values(provider: str, detail: dict[str, Any], solution: Any) -> dict[str, str] | None:
    """Return page field names mapped to their own provider solution values."""
    if not isinstance(solution, dict):
        return None
    widget = str(detail.get("provider") or "")
    kind = str(detail.get("kind") or "")
    if widget == "aws_waf":
        source = _AWS_WAF_SOLUTION_SOURCES.get(provider)
        if source is None:
            return None
        value = solution.get(source)
        if not isinstance(value, str) or not value.strip():
            return None
        return {"aws-waf-token": value.strip()}
    if widget == "geetest":
        version = "v4" if kind == "v4" or "pass_token" in solution or "captcha_output" in solution else "v3"
        sources = _GEETEST_FIELD_SOURCES.get((provider, version))
        if sources is None:
            return None
        values: dict[str, str] = {}
        for field, source in sources.items():
            value = solution.get(source)
            if not isinstance(value, str) or not value.strip():
                return None
            values[field] = value.strip()
        return values
    token = extract_token(solution)
    if token is None:
        return None
    return {name: token for name in token_fields(detail)}


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST one JSON document with stdlib urllib and return the JSON response."""
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "openbrowser-captcha-solver/1",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        parsed = _parse_json(raw)
        if parsed is None:
            raise CaptchaProviderError(
                "captcha_provider_error",
                f"provider HTTP {error.code}",
                provider_code=str(error.code),
            ) from None
        return parsed
    except (URLError, TimeoutError, OSError) as error:
        raise CaptchaProviderError(
            "captcha_provider_unreachable",
            f"provider request failed: {type(error).__name__}",
        ) from None
    parsed = _parse_json(raw)
    if parsed is None:
        raise CaptchaProviderError(
            "captcha_provider_invalid_response",
            "provider returned a non-JSON response",
        )
    return parsed


IMAGE_TASK_TYPES = {
    "2captcha": "ImageToTextTask",
    "capsolver": "ImageToTextTask",
}

MAX_IMAGE_BASE64_CHARS = 1_400_000
_DATA_URL_MARKER = ";base64,"

LOCAL_IMAGE_TEXT_PROVIDERS = ("local", "ddddocr")
TESSERACT_IMAGE_TEXT_PROVIDERS = ("tesseract",)
AUTO_IMAGE_TEXT_PROVIDERS = ("auto",)
# Measured Tesseract stability variants: threshold, scale, psm.
_AUTO_TESSERACT_VARIANTS = ((30, 6, "6"), (25, 5, "6"), (35, 4, "7"))
# A mixed letter-digit suffix can repair common OCR confusions. A suffix that is
# already all letters is left untouched so words such as PASSOS never become
# numbers.
_TESSERACT_DIGIT_MAP = {
    "O": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
    "T": "7",
}
_LOCAL_OCR_LOCK = threading.Lock()
_LOCAL_OCR_ENGINE: Any | None = None


def normalize_image_body(image: str) -> str:
    """Return validated base64 image bytes without a data URL prefix."""
    body = image.strip()
    if body[:5].lower() == "data:":
        marker = body.find(_DATA_URL_MARKER)
        if marker == -1:
            raise CaptchaProviderError(
                "captcha_image_invalid",
                "image data URL is not base64 encoded",
            )
        body = body[marker + len(_DATA_URL_MARKER) :]
    body = "".join(body.split())
    if not body:
        raise CaptchaProviderError("captcha_image_invalid", "image body is empty")
    if len(body) > MAX_IMAGE_BASE64_CHARS:
        raise CaptchaProviderError(
            "captcha_image_too_large",
            f"image body exceeds {MAX_IMAGE_BASE64_CHARS} base64 characters",
        )
    try:
        base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        raise CaptchaProviderError(
            "captcha_image_invalid",
            "image body is not valid base64",
        ) from None
    return body


def build_image_task(provider: str, image: str) -> dict[str, Any]:
    """Build one provider image-to-text task from a base64 image or data URL."""
    task_type = IMAGE_TASK_TYPES.get(provider)
    if task_type is None:
        raise CaptchaProviderError(
            "captcha_provider_unsupported",
            f"{provider} does not support image-to-text tasks",
            provider_code=provider,
        )
    return {"type": task_type, "body": normalize_image_body(image)}


def extract_image_text(solution: Any) -> str | None:
    """Return the recognized text from an image-to-text solution object."""
    if not isinstance(solution, dict):
        return None
    value = solution.get("text")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _otsu_threshold(values: Any) -> int:
    """Return the Otsu threshold for a grayscale pixel array."""
    import numpy as np

    pixels = np.asarray(values, dtype=np.uint8)
    hist, _ = np.histogram(pixels, bins=256, range=(0, 256))
    total = pixels.size
    sum_all = float(np.dot(np.arange(256), hist))
    sum_background = 0.0
    weight_background = 0
    best_threshold = 127
    best_variance = 0.0
    for threshold in range(256):
        weight_background += int(hist[threshold])
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += threshold * int(hist[threshold])
        mean_background = sum_background / weight_background
        mean_foreground = (sum_all - sum_background) / weight_foreground
        variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold
    return best_threshold


def _preprocess_local_image(data: bytes) -> bytes:
    """Return a thresholded, doubled PNG for the local OCR backend.

    Otsu thresholding plus a 2x upscale and a median filter raised exact
    accuracy on 60 harder fixtures from 48.3 percent to 70.0 percent with a
    2.4 ms p95 cost. The caller falls back to the raw bytes when PIL or numpy
    cannot open the image.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    with Image.open(io.BytesIO(data)) as source:
        gray = source.convert("L")
    threshold = _otsu_threshold(np.asarray(gray, dtype=np.uint8))
    lookup = [0 if value <= threshold else 255 for value in range(256)]
    prepared = gray.point(lookup)
    prepared = prepared.resize((prepared.width * 2, prepared.height * 2), Image.Resampling.LANCZOS)
    prepared = prepared.filter(ImageFilter.MedianFilter(3))
    buffer = io.BytesIO()
    prepared.save(buffer, format="PNG")
    return buffer.getvalue()


def _prepare_and_classify_local_image(data: bytes) -> str:
    """Preprocess one image and run one local OCR classification."""
    try:
        prepared = _preprocess_local_image(data)
    except Exception:
        prepared = data
    return _classify_local_image(prepared)


def _classify_local_image(data: bytes) -> str:
    """Run one local OCR classification, importing the optional backend lazily."""
    global _LOCAL_OCR_ENGINE
    with _LOCAL_OCR_LOCK:
        engine = _LOCAL_OCR_ENGINE
        if engine is None:
            import ddddocr  # pyright: ignore[reportMissingImports]

            engine = ddddocr.DdddOcr(show_ad=False)
            _LOCAL_OCR_ENGINE = engine
        return str(engine.classification(data))


def _blueness_mask_png_at(data: bytes, *, threshold: int, scale: int, median: int) -> bytes | None:
    """Return a scaled, median-filtered mask of blue text, or None when absent."""
    import numpy as np
    from PIL import Image, ImageFilter

    with Image.open(io.BytesIO(data)) as source:
        rgb = source.convert("RGB")
    pixels = np.asarray(rgb).astype(np.int16)
    blueness = pixels[:, :, 2] - (pixels[:, :, 0] + pixels[:, :, 1]) // 2
    selected = blueness > threshold
    if selected.mean() < 0.005:
        return None
    mask = Image.fromarray(np.where(selected, 0, 255).astype(np.uint8))
    mask = mask.resize((mask.width * scale, mask.height * scale), Image.Resampling.LANCZOS)
    mask = mask.filter(ImageFilter.MedianFilter(median))
    canvas = Image.new("L", (mask.width + 40, mask.height + 40), 255)
    canvas.paste(mask, (20, 20))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def _blueness_mask_png(data: bytes) -> bytes | None:
    """Return a scaled, median-filtered mask of blue text, or None when absent.

    The demo captcha family renders a saturated word plus digits over gray
    code text. Isolating the blue channel separation and scaling the mask to
    six times its size was the best of 48 measured Tesseract configurations.
    """
    return _blueness_mask_png_at(data, threshold=30, scale=6, median=3)


def _tesseract_prepare_image(data: bytes) -> bytes:
    """Return the best available Tesseract input, falling back to raw bytes."""
    try:
        prepared = _blueness_mask_png(data)
    except Exception:
        prepared = None
    if prepared is None:
        try:
            prepared = _preprocess_local_image(data)
        except Exception:
            prepared = data
    return prepared


def _run_tesseract(data: bytes, psm: str = "6") -> str:
    """Run one Tesseract CLI classification and return its raw text."""
    import shutil
    import subprocess
    import tempfile

    binary = shutil.which("tesseract")
    if binary is None:
        raise FileNotFoundError("tesseract")
    with tempfile.NamedTemporaryFile(suffix=".png") as handle:
        handle.write(data)
        handle.flush()
        completed = subprocess.run(
            [
                binary,
                handle.name,
                "-",
                "--psm",
                psm,
                "--oem",
                "1",
                "-c",
                "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"tesseract exited with {completed.returncode}")
    return completed.stdout


def _repair_tesseract_text(text: str) -> str:
    """Strip separators and repair a mixed letter-digit suffix."""
    value = "".join(char for char in text if char.isalnum())
    if len(value) < 4:
        return value
    head, tail = value[:-3], value[-3:]
    if not any(char.isdigit() for char in tail):
        return value
    repaired = "".join(_TESSERACT_DIGIT_MAP.get(char.upper(), char) for char in tail)
    if all(char.isdigit() for char in repaired):
        return head + repaired
    return value


def _prepare_and_run_tesseract(data: bytes) -> str:
    """Prepare one image and run one Tesseract classification."""
    return _run_tesseract(_tesseract_prepare_image(data))


def _tesseract_variant_texts(data: bytes) -> list[str]:
    """Return repaired Tesseract text for each measured stability variant.

    A variant with no blue text yields an empty string instead of a Tesseract
    run, matching the measured auto rule on non-blue captcha families.
    """
    import shutil

    if shutil.which("tesseract") is None:
        raise FileNotFoundError("tesseract")
    texts: list[str] = []
    for threshold, scale, psm in _AUTO_TESSERACT_VARIANTS:
        try:
            prepared = _blueness_mask_png_at(data, threshold=threshold, scale=scale, median=3)
        except Exception:
            prepared = None
        if prepared is None:
            texts.append("")
            continue
        texts.append(_repair_tesseract_text(_run_tesseract(prepared, psm=psm)))
    return texts


def _choose_auto_text(local_text: str, tess_texts: list[str]) -> tuple[str, str]:
    """Pick the measured auto candidate and return (text, engine).

    Tesseract wins only when every variant is nonempty, at least six
    characters long, and within two characters of the others. Otherwise the
    local ddddocr candidate wins. On 29 labeled images from two families this
    rule scored 13 exact against 10 for local alone and 4 for Tesseract alone.
    """
    local = (local_text or "").strip()
    texts = [text.strip() for text in tess_texts]
    if not local:
        for text in texts:
            if text:
                return text, "tesseract"
        return "", "local"
    lengths = [len(text) for text in texts]
    if lengths and min(lengths) >= 6 and max(lengths) - min(lengths) <= 2 and texts[0]:
        return texts[0], "tesseract"
    return local, "local"


async def _solve_image_text_auto(image: str, started: float) -> dict[str, Any]:
    """Solve one image through both local engines and the measured picker."""
    body = normalize_image_body(image)
    try:
        data = base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        raise CaptchaProviderError("captcha_image_invalid", "image body is not valid base64") from None
    local_text = ""
    local_error: str | None = None
    try:
        local_text = await asyncio.to_thread(_prepare_and_classify_local_image, data)
    except ImportError:
        local_error = "captcha_local_backend_missing"
    except Exception:
        local_error = "captcha_local_ocr_error"
    tess_texts: list[str] | None = None
    tess_error: str | None = None
    try:
        tess_texts = await asyncio.to_thread(_tesseract_variant_texts, data)
    except FileNotFoundError:
        tess_error = "captcha_tesseract_missing"
    except Exception:
        tess_error = "captcha_tesseract_error"
    if local_error and tess_error:
        raise CaptchaProviderError(
            "captcha_auto_backends_unavailable",
            "install an auto backend: pip install ddddocr, or install tesseract",
        )
    text, engine = _choose_auto_text(local_text, tess_texts or [])
    if not text:
        raise CaptchaProviderError("captcha_text_missing", "auto OCR returned no text")
    return {
        "state": "solved",
        "solved": True,
        "provider": "auto",
        "engine": engine,
        "task_id": None,
        "text": text,
        "solve_ms": round((time.perf_counter() - started) * 1000, 2),
    }


async def _solve_image_text_tesseract(image: str, started: float) -> dict[str, Any]:
    """Solve one image locally through the Tesseract CLI backend."""
    body = normalize_image_body(image)
    try:
        data = base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        raise CaptchaProviderError("captcha_image_invalid", "image body is not valid base64") from None
    try:
        text = await asyncio.to_thread(_prepare_and_run_tesseract, data)
    except FileNotFoundError:
        raise CaptchaProviderError(
            "captcha_tesseract_missing",
            "install tesseract: brew install tesseract, or apt-get install tesseract-ocr",
        ) from None
    except Exception as error:
        raise CaptchaProviderError(
            "captcha_tesseract_error",
            f"tesseract OCR failed: {type(error).__name__}",
        ) from error
    text = _repair_tesseract_text(text)
    if not text:
        raise CaptchaProviderError("captcha_text_missing", "tesseract OCR returned no text")
    return {
        "state": "solved",
        "solved": True,
        "provider": "tesseract",
        "task_id": None,
        "text": text,
        "solve_ms": round((time.perf_counter() - started) * 1000, 2),
    }


async def _solve_image_text_local(image: str, started: float) -> dict[str, Any]:
    """Solve one image locally through the optional ddddocr backend."""
    body = normalize_image_body(image)
    try:
        data = base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        raise CaptchaProviderError("captcha_image_invalid", "image body is not valid base64") from None
    try:
        text = await asyncio.to_thread(_prepare_and_classify_local_image, data)
    except ImportError:
        raise CaptchaProviderError(
            "captcha_local_backend_missing",
            "install the optional local OCR backend: pip install ddddocr",
        ) from None
    except Exception as error:
        raise CaptchaProviderError(
            "captcha_local_ocr_error",
            f"local OCR failed: {type(error).__name__}",
        ) from error
    text = (text or "").strip()
    if not text:
        raise CaptchaProviderError("captcha_text_missing", "local OCR returned no text")
    return {
        "state": "solved",
        "solved": True,
        "provider": "local",
        "task_id": None,
        "text": text,
        "solve_ms": round((time.perf_counter() - started) * 1000, 2),
    }


async def solve_image_text(
    image: str,
    *,
    provider: str | None = None,
    timeout: float = 120.0,  # noqa: ASYNC109 - bounded polling owns the deadline
    poll: float = 2.0,
    post_json: Callable[[str, dict[str, Any], float], dict[str, Any]] = _post_json,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Solve one image-to-text challenge through one explicit provider task.

    The caller supplies the image as base64 or as a base64 data URL. The
    function creates at most one provider task per call, never retries a failed
    create, and never logs the body. ``provider="local"`` runs the optional
    ddddocr backend in-process without an API key. ``provider="tesseract"``
    runs the Tesseract CLI on a blueness-isolated mask and needs the binary,
    not a Python package. ``provider="auto"`` runs both engines and returns
    the measured picker's candidate with its engine name. Expected failures
    return a typed error instead of raising, matching ``solve_captcha_state``.
    """
    started = time.perf_counter()
    requested = (
        str(provider if provider is not None else os.environ.get("OPENBROWSER_CAPTCHA_PROVIDER", "")).strip().lower()
    )
    if requested in LOCAL_IMAGE_TEXT_PROVIDERS:
        try:
            result = await _solve_image_text_local(image, started)
        except CaptchaProviderError as error:
            LOGGER.info("captcha image solve failed provider=local code=%s", error.code)
            return {
                "state": "failed",
                "solved": False,
                "provider": "local",
                "error": {"code": error.code, "message": error.message},
            }
        LOGGER.info(
            "captcha image solved provider=local chars=%d elapsed_ms=%s",
            len(result["text"]),
            result["solve_ms"],
        )
        return result

    if requested in AUTO_IMAGE_TEXT_PROVIDERS:
        try:
            result = await _solve_image_text_auto(image, started)
        except CaptchaProviderError as error:
            LOGGER.info("captcha image solve failed provider=auto code=%s", error.code)
            return {
                "state": "failed",
                "solved": False,
                "provider": "auto",
                "error": {"code": error.code, "message": error.message},
            }
        LOGGER.info(
            "captcha image solved provider=auto engine=%s chars=%d elapsed_ms=%s",
            result["engine"],
            len(result["text"]),
            result["solve_ms"],
        )
        return result

    if requested in TESSERACT_IMAGE_TEXT_PROVIDERS:
        try:
            result = await _solve_image_text_tesseract(image, started)
        except CaptchaProviderError as error:
            LOGGER.info("captcha image solve failed provider=tesseract code=%s", error.code)
            return {
                "state": "failed",
                "solved": False,
                "provider": "tesseract",
                "error": {"code": error.code, "message": error.message},
            }
        LOGGER.info(
            "captcha image solved provider=tesseract chars=%d elapsed_ms=%s",
            len(result["text"]),
            result["solve_ms"],
        )
        return result

    provider_name = resolve_provider(provider)
    if provider_name is None:
        return {
            "state": "failed",
            "solved": False,
            "provider": None,
            "error": {
                "code": "captcha_solver_not_configured",
                "message": "set OPENBROWSER_CAPTCHA_PROVIDER to 2captcha, capsolver, local, tesseract, or auto",
            },
        }
    api_key = resolve_api_key()
    if api_key is None:
        return {
            "state": "failed",
            "solved": False,
            "provider": provider_name,
            "error": {
                "code": "captcha_solver_not_configured",
                "message": "set OPENBROWSER_CAPTCHA_API_KEY to an authorized provider key",
            },
        }

    task_id: str | int | None = None
    try:
        task = build_image_task(provider_name, image)
        api_base = resolve_api_base(provider_name)
        task_id = await asyncio.to_thread(
            create_task,
            provider_name,
            api_base,
            api_key,
            task,
            timeout=min(20.0, max(1.0, timeout)),
            post_json=post_json,
        )
        response = await _wait_for_solution(
            provider_name,
            api_base,
            api_key,
            task_id,
            timeout=timeout,
            poll=poll,
            post_json=post_json,
            sleep=sleep,
            clock=clock,
        )
        text = extract_image_text(response.get("solution"))
        if text is None:
            raise CaptchaProviderError(
                "captcha_text_missing",
                "provider returned ready without recognized text",
            )
    except CaptchaProviderError as error:
        LOGGER.info(
            "captcha image solve failed provider=%s code=%s",
            provider_name,
            error.code,
        )
        result: dict[str, Any] = {
            "state": "failed",
            "solved": False,
            "provider": provider_name,
            "error": {
                "code": error.code,
                "message": redact(error.message, api_key),
            },
        }
        if error.provider_code is not None:
            result["error"]["provider_code"] = error.provider_code
        if task_id is not None:
            result["task_id"] = task_id
        return result

    result = {
        "state": "solved",
        "solved": True,
        "provider": provider_name,
        "task_id": task_id,
        "text": text,
        "solve_ms": round((time.perf_counter() - started) * 1000, 2),
    }
    cost = response.get("cost")
    if cost is not None:
        result["cost"] = str(cost)
    LOGGER.info(
        "captcha image solved provider=%s chars=%d elapsed_ms=%s",
        provider_name,
        len(text),
        result["solve_ms"],
    )
    return result


def _parse_json(raw: str) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _check_error(response: dict[str, Any], api_key: str | None) -> None:
    """Raise a typed provider error when the response reports one."""
    try:
        error_id = int(response.get("errorId", 0))
    except (TypeError, ValueError):
        error_id = 0
    if not error_id:
        return
    provider_code = str(response.get("errorCode") or error_id)
    description = str(response.get("errorDescription") or "provider rejected the task")
    raise CaptchaProviderError(
        "captcha_provider_error",
        redact(description, api_key),
        provider_code=provider_code,
    )


def create_task(
    provider: str,
    api_base: str,
    api_key: str,
    task: dict[str, Any],
    *,
    timeout: float = 20.0,
    post_json: Callable[[str, dict[str, Any], float], dict[str, Any]] = _post_json,
) -> str | int:
    """Create exactly one provider task and return its id."""
    response = post_json(
        f"{api_base}/createTask",
        {"clientKey": api_key, "task": task},
        timeout,
    )
    _check_error(response, api_key)
    task_id = response.get("taskId")
    if isinstance(task_id, bool) or not isinstance(task_id, (str, int)):
        raise CaptchaProviderError(
            "captcha_provider_invalid_response",
            "provider response did not include a taskId",
        )
    if isinstance(task_id, str):
        if not task_id.strip():
            raise CaptchaProviderError(
                "captcha_provider_invalid_response",
                "provider response did not include a taskId",
            )
        return task_id.strip()
    if task_id <= 0:
        raise CaptchaProviderError(
            "captcha_provider_invalid_response",
            "provider returned a non-positive taskId",
        )
    return task_id


def get_task_result(
    provider: str,
    api_base: str,
    api_key: str,
    task_id: str | int,
    *,
    timeout: float = 20.0,
    post_json: Callable[[str, dict[str, Any], float], dict[str, Any]] = _post_json,
) -> dict[str, Any]:
    """Poll one provider task exactly once."""
    response = post_json(
        f"{api_base}/getTaskResult",
        {"clientKey": api_key, "taskId": task_id},
        timeout,
    )
    _check_error(response, api_key)
    return response


async def _wait_for_solution(
    provider: str,
    api_base: str,
    api_key: str,
    task_id: str | int,
    *,
    timeout: float,  # noqa: ASYNC109 - bounded polling owns the deadline
    poll: float,
    post_json: Callable[[str, dict[str, Any], float], dict[str, Any]],
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Poll until ready or the deadline, then return the last response."""
    deadline = clock() + timeout
    response = await asyncio.to_thread(
        get_task_result,
        provider,
        api_base,
        api_key,
        task_id,
        timeout=min(20.0, max(1.0, timeout)),
        post_json=post_json,
    )
    while True:
        status = str(response.get("status") or "").lower()
        if status == "ready":
            return response
        remaining = deadline - clock()
        if remaining <= 0:
            raise CaptchaProviderError(
                "captcha_provider_timeout",
                f"provider did not finish within {timeout:g} seconds",
            )
        await sleep(min(poll, remaining))
        remaining = deadline - clock()
        if remaining <= 0:
            raise CaptchaProviderError(
                "captcha_provider_timeout",
                f"provider did not finish within {timeout:g} seconds",
            )
        response = await asyncio.to_thread(
            get_task_result,
            provider,
            api_base,
            api_key,
            task_id,
            timeout=min(20.0, max(0.1, remaining)),
            post_json=post_json,
        )


def _error_result(
    detected: dict[str, Any],
    code: str,
    message: str,
    *,
    provider: str | None = None,
    provider_code: str | None = None,
    task_id: str | int | None = None,
) -> dict[str, Any]:
    result = dict(detected)
    error: dict[str, Any] = {"code": code, "message": message}
    if provider_code is not None:
        error["provider_code"] = provider_code
    result["error"] = error
    result["provider"] = provider
    if task_id is not None:
        result["task_id"] = task_id
    return result


_DISCOVERY_TIMEOUT_SECONDS = 5.0
_DISCOVERY_POLL_SECONDS = 0.25


def _select_solvable_detail(
    provider_name: str,
    details: list[Any],
    *,
    page_url: str,
    action: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    for detail in details:
        if not isinstance(detail, dict):
            continue
        task = build_task(provider_name, detail, page_url=page_url, action=action)
        if task is not None:
            return detail, task
    return None, None


async def solve_captcha_state(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    inject: Callable[[dict[str, str], tuple[str, ...], dict[str, Any]], Awaitable[dict[str, Any]]],
    *,
    page_url: str,
    provider: str | None = None,
    timeout: float = 120.0,  # noqa: ASYNC109 - bounded polling owns the deadline
    poll: float = 2.0,
    action: str | None = None,
    return_token: bool = False,
    post_json: Callable[[str, dict[str, Any], float], dict[str, Any]] = _post_json,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Detect, solve through one authorized provider task, and inject the token.

    The function is a no-op with a typed error when no provider or key is
    configured. It creates at most one provider task per call.
    """
    started = time.perf_counter()
    detected = await detect()
    if detected.get("state") != "needs_human":
        return detected

    raw_details = detected.get("details")
    details: list[Any] = raw_details if isinstance(raw_details, list) else []
    provider_name = resolve_provider(provider)
    if provider_name is None:
        return _error_result(
            detected,
            "captcha_solver_not_configured",
            "set OPENBROWSER_CAPTCHA_PROVIDER to 2captcha or capsolver and "
            "OPENBROWSER_CAPTCHA_API_KEY to an authorized key",
        )
    selected, selected_task = _select_solvable_detail(provider_name, details, page_url=page_url, action=action)
    if selected_task is None:
        discovery_timeout = min(_DISCOVERY_TIMEOUT_SECONDS, max(1.0, timeout))
        deadline = clock() + discovery_timeout
        polls = max(1, int(discovery_timeout / _DISCOVERY_POLL_SECONDS) + 1)
        for _ in range(polls):
            remaining = deadline - clock()
            if remaining <= 0:
                break
            await sleep(min(_DISCOVERY_POLL_SECONDS, remaining))
            detected = await detect()
            if detected.get("state") != "needs_human":
                return detected
            raw_details = detected.get("details")
            details = raw_details if isinstance(raw_details, list) else []
            selected, selected_task = _select_solvable_detail(provider_name, details, page_url=page_url, action=action)
            if selected_task is not None:
                break
    if selected_task is None or selected is None:
        found = (
            ", ".join(
                f"{detail.get('provider')}/{detail.get('kind')}" for detail in details if isinstance(detail, dict)
            )
            or "no widget detail"
        )
        return _error_result(
            detected,
            "captcha_challenge_unsupported",
            f"{provider_name} adapter supports {', '.join(SUPPORTED_CHALLENGES)}; detected {found}",
            provider=provider_name,
        )

    api_key = resolve_api_key()
    if api_key is None:
        return _error_result(
            detected,
            "captcha_solver_not_configured",
            "set OPENBROWSER_CAPTCHA_API_KEY to an authorized provider key",
            provider=provider_name,
        )
    api_base = resolve_api_base(provider_name)
    task_id: str | int | None = None

    try:
        task_id = await asyncio.to_thread(
            create_task,
            provider_name,
            api_base,
            api_key,
            selected_task,
            timeout=min(20.0, max(1.0, timeout)),
            post_json=post_json,
        )
        response = await _wait_for_solution(
            provider_name,
            api_base,
            api_key,
            task_id,
            timeout=timeout,
            poll=poll,
            post_json=post_json,
            sleep=sleep,
            clock=clock,
        )
        values = solution_field_values(provider_name, selected, response.get("solution"))
        if values is None:
            raise CaptchaProviderError(
                "captcha_token_missing",
                "provider returned ready without a token",
            )
    except CaptchaProviderError as error:
        LOGGER.info(
            "captcha solve failed provider=%s widget=%s kind=%s code=%s",
            provider_name,
            selected.get("provider"),
            selected.get("kind"),
            error.code,
        )
        return _error_result(
            detected,
            error.code,
            redact(error.message, api_key),
            provider=provider_name,
            provider_code=error.provider_code,
            task_id=task_id,
        )

    fields = token_fields(selected)
    token_only = selected.get("provider") == "recaptcha" and selected.get("kind") == "v3_score"
    token_value = next(iter(values.values()), None) if len(set(values.values())) == 1 else None
    try:
        injection = await inject(values, fields, selected)
    except CaptchaPageChangedError as error:
        LOGGER.info("captcha page changed provider=%s widget=%s", provider_name, selected.get("provider"))
        return _error_result(
            detected,
            "captcha_page_changed",
            str(error) or "the focused document changed before token injection",
            provider=provider_name,
            task_id=task_id,
        )
    injected = [str(value) for value in injection.get("injected", [])] if isinstance(injection, dict) else []
    callback_invoked = bool(injection.get("callback_invoked")) if isinstance(injection, dict) else False
    callback_error = injection.get("callback_error") if isinstance(injection, dict) else None
    if not injected and not callback_invoked and not token_only:
        if callback_error:
            return _error_result(
                detected,
                "captcha_callback_failed",
                redact(str(callback_error), api_key),
                provider=provider_name,
                task_id=task_id,
            )
        LOGGER.info(
            "captcha injection failed provider=%s widget=%s kind=%s",
            provider_name,
            selected.get("provider"),
            selected.get("kind"),
        )
        return _error_result(
            detected,
            "captcha_injection_failed",
            "no response field or callback matched " + ", ".join(fields),
            provider=provider_name,
            task_id=task_id,
        )
    solved = await detect()
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    LOGGER.info(
        "captcha solved provider=%s widget=%s kind=%s fields=%s callback=%s elapsed_ms=%s",
        provider_name,
        selected.get("provider"),
        selected.get("kind"),
        len(injected),
        callback_invoked,
        elapsed_ms,
    )
    result = dict(solved)
    if token_only:
        result["state"] = "solved"
        result["solved"] = True
    result.update(
        {
            "provider": provider_name,
            "widget": selected.get("provider"),
            "kind": selected.get("kind"),
            "task_id": task_id,
            "solve_ms": elapsed_ms,
            "injected_fields": injected,
            "callback_invoked": callback_invoked,
        }
    )
    cost = response.get("cost")
    if cost is not None:
        result["cost"] = str(cost)
    if token_only:
        result["token"] = token_value
        result["token_only"] = True
        result["token_present"] = True
    elif return_token:
        unique = set(values.values())
        if len(unique) == 1:
            result["token"] = next(iter(unique))
        else:
            result["tokens"] = values
    else:
        result["token_present"] = True
    return result


def _inject_values_script(
    values: dict[str, str],
    fields: tuple[str, ...],
    *,
    page_url: str,
    widget: str,
    sitekey: str | None,
    callback: str | None = None,
) -> str:
    """Return one IIFE that delivers each field its own value.

    It writes every selected response field, including fields inside open
    shadow roots, and invokes the widget's ``data-callback`` function when
    present and one single token is shared. It refuses to act when the
    focused document no longer matches ``page_url``.
    """
    selected = {name: values[name] for name in fields if isinstance(values.get(name), str)}
    unique = set(selected.values())
    params = json.dumps(
        {
            "token": next(iter(unique)) if len(unique) == 1 else None,
            "values": selected,
            "fields": list(fields),
            "pageUrl": page_url,
            "widget": widget,
            "sitekey": sitekey or None,
            "callback": callback or None,
        }
    )
    return f"""(function() {{
  const params = {params};
  const current = new URL(location.href).href;
  if (params.pageUrl && current !== params.pageUrl) {{
    return {{injected: [], page_changed: true, current_url: current}};
  }}
  const selector = params.widget === 'turnstile'
    ? '.cf-turnstile'
    : params.widget === 'recaptcha'
      ? '.g-recaptcha'
      : params.widget === 'friendlycaptcha'
        ? '.frc-captcha'
        : null;
  const rootLimit = 128;
  const collectRoots = (start) => {{
    const roots = [start];
    const seen = new Set(roots);
    const walk = (root) => {{
      for (const element of root.querySelectorAll('*')) {{
        const shadow = element.shadowRoot;
        if (!shadow || seen.has(shadow) || roots.length >= rootLimit) continue;
        seen.add(shadow);
        roots.push(shadow);
        walk(shadow);
      }}
    }};
    walk(start);
    return roots;
  }};
  const documentRoots = collectRoots(document);
  const queryAll = (query) => {{
    const found = [];
    const seen = new Set();
    for (const root of documentRoots) {{
      for (const element of root.querySelectorAll(query)) {{
        if (seen.has(element)) continue;
        seen.add(element);
        found.push(element);
      }}
    }}
    return found;
  }};
  const collectFields = (roots) => {{
    const found = [];
    const seen = new Set();
    for (const root of roots) {{
      for (const element of root.querySelectorAll('input, textarea')) {{
        if (seen.has(element)) continue;
        seen.add(element);
        if (params.fields.includes(element.getAttribute('name'))) found.push(element);
      }}
    }}
    return found;
  }};
  let roots = documentRoots;
  if (selector) {{
    const widgets = queryAll(selector).filter(
      (element) => !params.sitekey || element.getAttribute('data-sitekey') === params.sitekey
    );
    if (params.sitekey && widgets.length === 0) {{
      // A frame-resolved widget can leave its response field in the top
      // document. Accept exactly one matching field; multiple fields are
      // ambiguous and stay untouched.
      const candidates = collectFields(documentRoots);
      if (candidates.length !== 1) {{
        return {{injected: [], callback_invoked: false, callback_error: null, page_changed: false}};
      }}
      roots = [candidates[0].getRootNode()];
    }} else {{
      const containers = widgets
        .map((element) => element.closest('form') || element.parentElement || element.getRootNode())
        .filter(Boolean);
      if (containers.length) {{
        roots = containers.flatMap((container) => collectRoots(container));
      }} else if (params.sitekey) {{
        return {{injected: [], callback_invoked: false, callback_error: null, page_changed: false}};
      }}
    }}
  }}
  const injected = [];
  if (params.widget === 'aws_waf') {{
    const value = params.values['aws-waf-token'];
    if (typeof value === 'string') {{
      const secure = location.protocol === 'https:' ? '; Secure' : '';
      document.cookie = 'aws-waf-token=' + encodeURIComponent(value) + '; Path=/' + secure + '; SameSite=Lax';
      injected.push('aws-waf-token');
    }}
  }}
  const seenFields = new Set();
  for (const root of new Set(roots)) {{
    for (const name of params.fields) {{
      const value = params.values[name];
      if (typeof value !== 'string') continue;
      const nodes = Array.from(root.querySelectorAll('input, textarea')).filter(
        (element) => !seenFields.has(element) && element.getAttribute('name') === name
      );
      for (const element of nodes) {{
        seenFields.add(element);
        const proto = element instanceof HTMLTextAreaElement
          ? HTMLTextAreaElement.prototype
          : HTMLInputElement.prototype;
        const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
        if (setter) setter.call(element, value);
        else element.value = value;
        element.dispatchEvent(new Event('input', {{bubbles: true}}));
        element.dispatchEvent(new Event('change', {{bubbles: true}}));
        injected.push(name);
      }}
    }}
  }}
  let callbackInvoked = false;
  let callbackError = null;
  if (params.callback && params.token !== null) {{
    let target = window;
    for (const part of String(params.callback).split('.')) {{
      if (!part || part === '__proto__' || part === 'prototype' || part === 'constructor') {{
        target = null;
        break;
      }}
      target = target ? target[part] : null;
    }}
    if (typeof target === 'function') {{
      try {{
        target(params.token);
        callbackInvoked = true;
      }} catch (error) {{
        callbackError = String(error && error.message ? error.message : error);
      }}
    }} else {{
      callbackError = 'callback is not a function';
    }}
  }}
  return {{
    injected: Array.from(new Set(injected)),
    callback_invoked: callbackInvoked,
    callback_error: callbackError,
    page_changed: false,
  }};
}})()"""


def inject_field_values_script(
    values: dict[str, str],
    fields: tuple[str, ...],
    *,
    page_url: str,
    widget: str,
    sitekey: str | None,
    callback: str | None = None,
) -> str:
    """Return one IIFE that writes each field its own value."""
    return _inject_values_script(values, fields, page_url=page_url, widget=widget, sitekey=sitekey, callback=callback)


async def _resolve_captcha_frame(
    browser_session: Any,
    frame_target_id: Any,
    frame_id: Any,
) -> dict[str, Any] | None:
    """Resolve the detected widget frame against the live frame tree."""
    target = str(frame_target_id) if frame_target_id else ""
    frame_key = str(frame_id) if frame_id else ""
    if not target and not frame_key:
        return None
    try:
        frames, _ = await browser_session.get_all_frames()
    except Exception:
        LOGGER.debug("captcha frame resolution failed", exc_info=True)
        return None
    if not isinstance(frames, dict):
        return None
    if frame_key:
        frame = frames.get(frame_key)
        if isinstance(frame, dict):
            value = dict(frame)
            value.setdefault("id", frame_key)
            return value
    if target:
        for key, frame in frames.items():
            if isinstance(frame, dict) and frame.get("frameTargetId") == target:
                value = dict(frame)
                value.setdefault("id", key)
                return value
    return None


async def _evaluate_in_session(session: Any, expression: str, context_id: int | None = None) -> Any:
    params: dict[str, Any] = {"expression": expression, "returnByValue": True}
    if context_id is not None:
        params["contextId"] = context_id
    result = await session.cdp_client.send.Runtime.evaluate(
        params=params,
        session_id=session.session_id,
    )
    return result.get("result", {}).get("value") if isinstance(result, dict) else None


async def _evaluate_in_frame(browser_session: Any, frame: dict[str, Any], expression: str) -> Any:
    target_id = frame.get("frameTargetId")
    frame_key = frame.get("id")
    if not isinstance(target_id, str) or not target_id:
        return None
    session = await browser_session.get_or_create_cdp_session(target_id, focus=False)
    context_id = None
    if frame.get("parentFrameId") and isinstance(frame_key, str) and frame_key:
        world = await session.cdp_client.send.Page.createIsolatedWorld(
            params={
                "frameId": frame_key,
                "worldName": "openbrowser-captcha-inject",
                "grantUniveralAccess": True,
            },
            session_id=session.session_id,
        )
        context_id = world.get("executionContextId") if isinstance(world, dict) else None
        if not isinstance(context_id, int):
            return None
    return await _evaluate_in_session(session, expression, context_id)


def _normalize_injection_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {"injected": [], "callback_invoked": False}
    injected = result.get("injected")
    return {
        "injected": [str(value) for value in injected] if isinstance(injected, list) else [],
        "callback_invoked": bool(result.get("callback_invoked")),
        "callback_error": result.get("callback_error"),
    }


async def inject_captcha_solution(
    browser_session: Any,
    values: dict[str, str],
    fields: tuple[str, ...],
    detail: dict[str, Any],
    *,
    page_url: str,
) -> dict[str, Any]:
    """Deliver a provider token to the selected widget's frame or top document.

    The detected widget frame is tried first with frame-local navigation
    checking. A frame result that injects a field or invokes a callback is
    final. Otherwise the top document is tried, which covers top-level token
    fields beside a frame-hosted widget and the single-field sitekey fallback.
    """
    sitekey = str(detail["sitekey"]) if detail.get("sitekey") else None
    callback = str(detail["callback"]) if detail.get("callback") else None
    widget = str(detail.get("provider") or "")
    frame = await _resolve_captcha_frame(
        browser_session,
        detail.get("frame_target_id"),
        detail.get("frame_id"),
    )
    if frame is not None and frame.get("parentFrameId"):
        frame_url = str(frame.get("url") or detail.get("frame_document_url") or "")
        if frame_url:
            frame_script = inject_field_values_script(
                values,
                fields,
                page_url=frame_url,
                widget=widget,
                sitekey=sitekey,
                callback=callback,
            )
            try:
                frame_result = await _evaluate_in_frame(browser_session, frame, frame_script)
            except Exception:
                LOGGER.debug("captcha frame injection failed", exc_info=True)
                frame_result = None
            if isinstance(frame_result, dict):
                if frame_result.get("page_changed"):
                    raise CaptchaPageChangedError(
                        f"focused frame changed to {frame_result.get('current_url')} before token injection"
                    )
                normalized = _normalize_injection_result(frame_result)
                if normalized["injected"] or normalized["callback_invoked"]:
                    return normalized
    top_script = inject_field_values_script(
        values,
        fields,
        page_url=page_url,
        widget=widget,
        sitekey=sitekey,
        callback=callback,
    )
    top_session = await browser_session.get_or_create_cdp_session(focus=False)
    top_result = await _evaluate_in_session(top_session, top_script)
    if isinstance(top_result, dict) and top_result.get("page_changed"):
        raise CaptchaPageChangedError(f"focused page changed to {top_result.get('current_url')} before token injection")
    return _normalize_injection_result(top_result)


def inject_token_script(
    token: str,
    fields: tuple[str, ...],
    *,
    page_url: str,
    widget: str,
    sitekey: str | None,
    callback: str | None = None,
) -> str:
    """Return one IIFE that writes one token into every selected field."""
    return _inject_values_script(
        {name: token for name in fields},
        fields,
        page_url=page_url,
        widget=widget,
        sitekey=sitekey,
        callback=callback,
    )
