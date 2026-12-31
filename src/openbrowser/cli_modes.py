"""Explicit CLI modes selected before Click loads heavy dependencies."""

from __future__ import annotations


class CliMode(str):
    """Explicit CLI modes with a fast path around Click.

    A tiny ``str`` subclass with pre-built singletons instead of
    ``enum.StrEnum``: the CLI fast paths run before Click loads, so they do not
    pay for the ``enum`` import (about 4 ms per invocation). Members keep the
    enum surface used by the CLI: ``name``, ``value``, ``str()``, string
    equality, hashing, and identity comparisons.
    """

    __slots__ = ()

    MCP: CliMode
    EXECUTE_CODE: CliMode
    VERSION: CliMode
    WEB_SEARCH: CliMode
    SCRAPE: CliMode
    CONFIG: CliMode
    DAEMON: CliMode
    WARM: CliMode
    INSTALL: CliMode
    INIT: CliMode
    TEMPLATE: CliMode
    HELP: CliMode

    @property
    def value(self) -> str:
        return str(self)

    @property
    def name(self) -> str:
        return self.upper()

    def __repr__(self) -> str:
        return f"<CliMode.{self.upper()}: {str(self)!r}>"


CliMode.MCP = CliMode("mcp")
CliMode.EXECUTE_CODE = CliMode("execute_code")
CliMode.VERSION = CliMode("version")
CliMode.WEB_SEARCH = CliMode("web_search")
CliMode.SCRAPE = CliMode("scrape")
CliMode.CONFIG = CliMode("config")
CliMode.DAEMON = CliMode("daemon")
CliMode.WARM = CliMode("warm")
CliMode.INSTALL = CliMode("install")
CliMode.INIT = CliMode("init")
CliMode.TEMPLATE = CliMode("template")
CliMode.HELP = CliMode("help")


def classify_warm_args(args: list[str]) -> str:
    """Classify the tail after ``warm`` as ``run``, ``help``, or ``error``."""
    if not args:
        return "run"
    if any(token in ("-h", "--help") for token in args):
        return "help"
    return "error"


_DAEMON_COMMANDS: tuple[tuple[str, str], ...] = (
    ("start", "Start the daemon if it is not already running."),
    ("ensure", "Ensure a daemon with the requested configuration is running."),
    ("warm", "Start the daemon and browser, then print the current URL as JSON."),
    ("stop", "Stop the daemon."),
    ("force-stop", "Force-stop the daemon and its browser."),
    ("status", "Print daemon status."),
    ("reset", "Reset the browser session."),
    ("restart", "Restart the daemon."),
    ("list", "List daemon sockets and processes."),
    ("reap", "Reap orphaned daemon processes."),
    ("doctor", "Diagnose daemon connectivity and cleanup."),
)
_DAEMON_HELP_FLAGS = frozenset({"--help", "-h"})
_CONFIG_HELP_FLAGS = frozenset({"--help", "-h"})
_CONFIG_HELP = (
    "Usage: openbrowser-ai config [status]\n"
    "\n"
    "Print the resolved OpenBrowser configuration.\n"
    "\n"
    "Commands:\n"
    "  status   Print the resolved configuration as JSON.\n"
)


def config_help_text(args: list[str]) -> str | None:
    """Return static config help for a config help invocation, or None."""
    if len(args) < 2 or args[0] != "config" or args[1] not in _CONFIG_HELP_FLAGS:
        return None
    return _CONFIG_HELP


def daemon_help_text(args: list[str]) -> str | None:
    """Return daemon help for a help-only argv tail, or None."""
    if not args or args[0] != "daemon":
        return None
    tail = args[1:]
    if not tail:
        return None
    if tail[0] in _DAEMON_HELP_FLAGS:
        lines = ["Usage: openbrowser-ai daemon <command>", "", "Commands:"]
        for command, description in _DAEMON_COMMANDS:
            lines.append(f"  {command:<11} {description}")
        lines.extend(
            [
                "",
                "Run `openbrowser-ai daemon <command> --help` for command-specific help.",
            ]
        )
        return "\n".join(lines) + "\n"
    command = tail[0]
    descriptions = dict(_DAEMON_COMMANDS)
    if command not in descriptions:
        return None
    if not any(token in _DAEMON_HELP_FLAGS for token in tail[1:]):
        return None
    lines = [f"Usage: openbrowser-ai daemon {command}", "", descriptions[command]]
    if command == "reset":
        lines.extend(["", "Options:", "  --prewarm  Prepare the browser session after reset."])
    return "\n".join(lines) + "\n"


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
    if not args:
        # A bare invocation prints the root help (Click `invoke_without_command`
        # with no subcommand), which the static help fast path owns.
        return CliMode.HELP
    if args[0] == "attach":
        # `attach` owns its -c code option and runs in-process against an
        # existing CDP browser. Do not route it through the daemon fast path.
        # The canonical `attach --help` shape still uses the static help path.
        if args == ["attach", "--help"]:
            return CliMode.HELP
        return None
    prompt_values = {i + 1 for i, arg in enumerate(args[:-1]) if arg in ("-p", "--prompt")}
    template_values = {i + 1 for i, arg in enumerate(args[:-1]) if arg == "--template" and i not in prompt_values}

    def has_flag(flag: str) -> bool:
        return any(
            arg == flag and index not in prompt_values and index not in template_values
            for index, arg in enumerate(args)
        )

    help_requested = has_flag("--help") or has_flag("-h")

    # Click consumes the token after `--template` as its value. Route the two
    # help-token values to Click so `--template --help` reports the normal
    # invalid-choice error instead of opening interactive template selection.
    for index, arg in enumerate(args[:-1]):
        if arg == "--template" and index not in prompt_values and args[index + 1] in ("--help", "-h"):
            return None

    if has_flag("--mcp"):
        if help_requested:
            return CliMode.HELP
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
        if help_requested:
            return CliMode.HELP
        return CliMode.INSTALL
    if args and args[0] == "init":
        return CliMode.INIT
    if help_requested:
        return CliMode.HELP
    if has_flag("--template"):
        return CliMode.TEMPLATE
    return None


_MCP_COMMAND_HINT = (
    "Error: `openbrowser-ai mcp` is not a command. "
    "Start the MCP server with `openbrowser-ai --mcp`. "
    "Run `openbrowser-ai --mcp --help` for the transport options.\n"
)


def mcp_command_hint(args: list[str]) -> str | None:
    """Return the hint for a bare ``mcp`` token, or None.

    ``openbrowser-ai mcp`` is the first thing a new MCP user types, but the
    supported surface is the ``--mcp`` flag. Click would answer with
    ``No such command 'mcp'. Did you mean 'map'?``, which is worse than a
    direct hint.
    """
    if args and args[0] == "mcp":
        return _MCP_COMMAND_HINT
    return None
