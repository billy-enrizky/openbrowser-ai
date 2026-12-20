"""The execute_code description must name the action error suffix."""

from __future__ import annotations

import pytest

from openbrowser.code_use.descriptions import (
    EXECUTE_CODE_DESCRIPTION,
    EXECUTE_CODE_DESCRIPTION_COMPACT,
)

SUFFIX = "[code=... retryable=... category=...]"


@pytest.mark.parametrize(
    "description",
    (EXECUTE_CODE_DESCRIPTION, EXECUTE_CODE_DESCRIPTION_COMPACT),
    ids=("full", "compact"),
)
def test_description_names_the_action_error_suffix(description: str) -> None:
    assert SUFFIX in description


def test_guard_detects_a_missing_suffix() -> None:
    broken = EXECUTE_CODE_DESCRIPTION.replace(
        f" A failed action ends with `{SUFFIX}`; user-code exceptions do not.", ""
    )
    assert SUFFIX not in broken
