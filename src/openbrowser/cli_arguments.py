"""Shared argument classification for the CLI fast paths.

The ``-c`` fast path runs before Click. It must not treat a help flag as Python
code, or ``openbrowser-ai -c --help`` executes the flag and prints a traceback.
"""

from __future__ import annotations

EXECUTE_CODE_HELP_FLAGS = frozenset({"--help", "-h"})


def wants_execute_code_reference(token: str | None) -> bool:
    """Return True when the token after ``-c`` asks for the reference."""
    return token in EXECUTE_CODE_HELP_FLAGS


PROMPT_HELP_FLAGS = EXECUTE_CODE_HELP_FLAGS


def wants_prompt_reference(token: str | None) -> bool:
    """Return True when the token after ``-p`` asks for the reference."""
    return token in PROMPT_HELP_FLAGS


def execute_code_trailing_error(trailing: list[str]) -> str:
    """Return the guidance for options placed after ``-c CODE``."""
    lines = [
        f"Error: unexpected arguments after -c CODE: {' '.join(trailing)}",
        "Only --reset-before is accepted after -c CODE.",
    ]
    for token in trailing:
        if token.split("=", 1)[0] == "--headless":
            lines.append(
                "  --headless is a daemon browser setting. Restart the daemon with "
                "OPENBROWSER_HEADLESS=true (for example "
                "`OPENBROWSER_HEADLESS=true openbrowser-ai daemon restart`) "
                "and rerun -c without the flag."
            )
            break
    lines.append(
        "Run `openbrowser-ai -c --help` for the execute-code reference and `openbrowser-ai --help` for global options."
    )
    return "\n".join(lines) + "\n"
