"""The MCP execute_code description must name every image-text provider."""

from __future__ import annotations

import pytest

from openbrowser.browser.captcha_solver import (
    _PROVIDER_ALIASES,
    AUTO_IMAGE_TEXT_PROVIDERS,
    TESSERACT_IMAGE_TEXT_PROVIDERS,
)
from openbrowser.code_use.descriptions import (
    EXECUTE_CODE_DESCRIPTION,
    EXECUTE_CODE_DESCRIPTION_COMPACT,
)

IMAGE_TEXT_BULLET = "- `await solve_image_text("


def _bullet(description: str) -> str:
    line = next((line for line in description.splitlines() if line.startswith(IMAGE_TEXT_BULLET)), None)
    assert line is not None, "solve_image_text bullet missing"
    return line


def _canonical_image_text_providers() -> set[str]:
    return {"local", *AUTO_IMAGE_TEXT_PROVIDERS, *TESSERACT_IMAGE_TEXT_PROVIDERS, *_PROVIDER_ALIASES.values()}


@pytest.mark.parametrize(
    "description",
    (EXECUTE_CODE_DESCRIPTION, EXECUTE_CODE_DESCRIPTION_COMPACT),
    ids=("full", "compact"),
)
def test_execute_description_names_every_image_text_provider(description: str) -> None:
    bullet = _bullet(description)
    missing = sorted(name for name in _canonical_image_text_providers() if name not in bullet)
    assert not missing, f"solve_image_text bullet omits providers: {missing}"


def test_canonical_provider_set_matches_the_shipped_contract() -> None:
    assert _canonical_image_text_providers() == {"local", "tesseract", "auto", "2captcha", "capsolver"}


def test_guard_detects_a_missing_provider() -> None:
    broken = _bullet(EXECUTE_CODE_DESCRIPTION).replace("`tesseract` (Tesseract CLI), ", "")
    missing = sorted(name for name in _canonical_image_text_providers() if name not in broken)
    assert missing == ["tesseract"]
