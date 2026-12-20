"""Resolve the Chrome executable shared by the benchmark adapters and preflight."""

from __future__ import annotations

import os

DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def matched_chrome() -> str:
    """Return the declared browser path or the adapter default without probing."""
    value = os.environ.get("CHROME_BIN")
    if value is None:
        return DEFAULT_CHROME
    if not value.strip():
        raise ValueError("CHROME_BIN must name a browser executable")
    return value
