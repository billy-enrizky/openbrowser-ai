"""Explicit CLI modes selected before Click loads heavy dependencies."""

from __future__ import annotations

from enum import StrEnum


class CliMode(StrEnum):
    """Explicit CLI modes with a fast path around Click."""

    MCP = "mcp"
    EXECUTE_CODE = "execute_code"
    VERSION = "version"
    WEB_SEARCH = "web_search"
    SCRAPE = "scrape"
    CONFIG = "config"
    DAEMON = "daemon"
    WARM = "warm"
    INSTALL = "install"
    INIT = "init"
    TEMPLATE = "template"
    HELP = "help"


def classify_warm_args(args: list[str]) -> str:
    """Classify the tail after ``warm`` as ``run``, ``help``, or ``error``."""
    if not args:
        return "run"
    if any(token in ("-h", "--help") for token in args):
        return "help"
    return "error"


def _is_explicit_http_scrape(args: list[str]) -> bool:
    """Return True when a scrape command asks for the HTTP-only path."""
    if any(arg == "--no-browser" for arg in args):
        return True
    explicit_http = False
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            break
        if arg == "--engine" and index + 1 < len(args):
            explicit_http = args[index + 1] == "http"
            index += 1
        elif arg.startswith("--engine="):
            explicit_http = arg.split("=", 1)[1] == "http"
        index += 1
    return explicit_http


def select_cli_mode(args: list[str]) -> CliMode | None:
    """Return the explicit fast-path mode for argv, or None for Click."""
    prompt_values = {i + 1 for i, arg in enumerate(args[:-1]) if arg in ("-p", "--prompt")}

    def has_flag(flag: str) -> bool:
        return any(arg == flag and index not in prompt_values for index, arg in enumerate(args))

    if has_flag("--mcp"):
        return CliMode.MCP
    if has_flag("-c"):
        return CliMode.EXECUTE_CODE
    if has_flag("--version"):
        return CliMode.VERSION
    if any(arg in ("-p", "--prompt") or arg.startswith("--prompt=") for arg in args):
        # Prompt mode owns its value. "openbrowser-ai -p init" and
        # "openbrowser-ai -p --mcp" are prompts, not modes.
        return None
    if args and args[0] == "config":
        return CliMode.CONFIG
    if args and args[0] == "daemon":
        return CliMode.DAEMON
    if args and args[0] == "warm":
        return CliMode.WARM
    if args and args[0] in ("web-search", "search"):
        return CliMode.WEB_SEARCH
    if args and args[0] == "scrape" and _is_explicit_http_scrape(args[1:]):
        return CliMode.SCRAPE
    if args and args[0] == "install":
        return CliMode.INSTALL
    if args and args[0] == "init":
        return CliMode.INIT
    if has_flag("--template"):
        return CliMode.TEMPLATE
    if has_flag("--help") or has_flag("-h"):
        return CliMode.HELP
    return None
