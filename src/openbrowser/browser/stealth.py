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


_GREASE_CHARS = (" ", "(", ":", "-", ".", "/", ")", ";", "=", "?", "_")
_GREASE_VERSIONS = ("8", "99", "24")
# GetRandomOrder for three entries, from Chromium user_agent_utils.cc.
_GREASE_ORDERS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def chrome_brand_version_lists(major: int, full_version: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return the low- and full-entropy brand lists Chrome derives from one major version.

    Mirrors GenerateBrandVersionList and GetGreasedUserAgentBrandVersion in
    Chromium components/embedder_support/user_agent_utils.cc, including the
    stable three-entry shuffle seeded by the major version.
    """
    seed = max(int(major), 0)
    grease_brand = f"Not{_GREASE_CHARS[seed % 11]}A{_GREASE_CHARS[(seed + 1) % 11]}Brand"
    grease_version = _GREASE_VERSIONS[seed % 3]
    low_items = [
        {"brand": grease_brand, "version": grease_version},
        {"brand": "Chromium", "version": str(seed)},
        {"brand": "Google Chrome", "version": str(seed)},
    ]
    full_items = [
        {"brand": grease_brand, "version": f"{grease_version}.0.0.0"},
        {"brand": "Chromium", "version": full_version},
        {"brand": "Google Chrome", "version": full_version},
    ]
    order = _GREASE_ORDERS[seed % 6]
    low: list[dict[str, str]] = [{} for _ in range(3)]
    full: list[dict[str, str]] = [{} for _ in range(3)]
    for index, position in enumerate(order):
        low[position] = low_items[index]
        full[position] = full_items[index]
    return low, full
