"""Shared timeout normalization for broker-owned agent runs and terminals."""

from __future__ import annotations

import math
from typing import Any

MIN_POSITIVE_TIMEOUT_SECONDS = 0.1
MAX_TIMEOUT_SECONDS = 3600.0


def normalize_timeout_seconds(raw: Any) -> float:
    """Return 0 for no automatic timeout, or clamp a positive explicit timeout."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("timeout_seconds must be a finite number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("timeout_seconds must be a finite number")
    if value < 0:
        raise ValueError("timeout_seconds must be zero or a positive finite number")
    if value == 0:
        return 0.0
    return min(max(value, MIN_POSITIVE_TIMEOUT_SECONDS), MAX_TIMEOUT_SECONDS)
