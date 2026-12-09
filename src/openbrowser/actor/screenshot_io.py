"""Write base64 screenshot data to a caller-provided path."""

from __future__ import annotations

import base64
from pathlib import Path


def write_screenshot_data(data: str, path: str | Path | None) -> None:
    """Decode base64 screenshot data and write it to ``path`` when given."""
    if path is None:
        return
    Path(path).expanduser().write_bytes(base64.b64decode(data))
