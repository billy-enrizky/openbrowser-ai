"""Read the installed distribution version without importing importlib.metadata.

``importlib.metadata`` imports ``email``, ``zipfile``, ``inspect`` and other
stdlib modules, which costs about 30 to 50 ms on Python 3.12. The CLI
``--version`` path and the lean MCP handshake run on every process start, so
they scan the ``.dist-info`` metadata already on ``sys.path`` first and fall
back to ``importlib.metadata`` for layouts the scan does not cover, such as a
zipimport or an egg install.
"""

from __future__ import annotations

import os
import sys

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final

_DISTRIBUTION: Final = "openbrowser-ai"
_DIST_INFO_PREFIXES: Final = ("openbrowser_ai-", "openbrowser-ai-")


def _from_dist_info() -> str | None:
    """Return the ``Version:`` header of the installed ``.dist-info``, if any."""
    for entry in sys.path:
        if not entry:
            continue
        try:
            names = os.listdir(entry)
        except OSError:
            continue
        for name in names:
            if not name.endswith(".dist-info") or not name.startswith(_DIST_INFO_PREFIXES):
                continue
            metadata = os.path.join(entry, name, "METADATA")
            try:
                with open(metadata, encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        if not line.strip():
                            break
                        if line.startswith("Version:"):
                            value = line.partition(":")[2].strip()
                            if value:
                                return value
            except OSError:
                continue
    return None


def installed_version() -> str:
    """Return the installed ``openbrowser-ai`` version.

    Raises ``importlib.metadata.PackageNotFoundError`` when the distribution is
    not installed, exactly like ``importlib.metadata.version``.
    """
    value = _from_dist_info()
    if value is not None:
        return value
    from importlib.metadata import version

    return version(_DISTRIBUTION)
