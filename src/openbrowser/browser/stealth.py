"""Shared headless stealth geometry helpers.

The Python session and the native launch-spec emitter must describe the same
desktop geometry. Keep the calculation here so a native launch can apply the
same native CDP overrides without silently diverging from the Python path.
"""

from __future__ import annotations


def stealth_window_geometry(viewport_width: int, viewport_height: int) -> tuple[int, int, int, int]:
    """Return plausible outer-window and display bounds for a headless viewport."""
    viewport_width = max(int(viewport_width), 1)
    viewport_height = max(int(viewport_height), 1)
    screen_width = max(viewport_width, 1920)
    screen_height = max(viewport_height + 120, screen_width * 10 // 16, 1200)
    window_width = viewport_width
    window_height = min(viewport_height + 60, screen_height - 60)
    return window_width, window_height, screen_width, screen_height
