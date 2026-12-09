"""Shared argument classification for the CLI fast paths.

The ``-c`` fast path runs before Click. It must not treat a help flag as Python
code, or ``openbrowser-ai -c --help`` executes the flag and prints a traceback.
"""

from __future__ import annotations

EXECUTE_CODE_HELP_FLAGS = frozenset({"--help", "-h"})


def wants_execute_code_reference(token: str | None) -> bool:
    """Return True when the token after ``-c`` asks for the reference."""
    return token in EXECUTE_CODE_HELP_FLAGS
