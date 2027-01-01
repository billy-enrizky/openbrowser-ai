"""Console entry point for openbrowser.

The CLI keeps its fast paths before heavy imports so `--mcp`, `-c`, HTTP-only
scrapes, `map`/`crawl`, and daemon commands do not load the agent stack. This wrapper executes
`openbrowser.cli` as `__main__`, preserving that ordering without making a
normal library import of `openbrowser.cli` execute a command.
"""

from __future__ import annotations

import sys

from openbrowser.cli_help_text import (
    installed_static_help_text,
    mcp_help_text,
    unknown_command_text,
    unknown_option_text,
)
from openbrowser.cli_modes import CliMode, config_help_text, daemon_help_text, mcp_command_hint, select_cli_mode

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path
    from typing import NoReturn


class _LazyRunpy:
    """Resolve ``runpy`` only when a path that needs it runs."""

    def run_module(self, *args, **kwargs):
        """Import ``runpy`` and delegate to ``run_module``."""
        import runpy

        return runpy.run_module(*args, **kwargs)


def run_http_scrape_sync(*args, **kwargs):
    """Resolve the HTTP scrape runner on first use."""
    from openbrowser.scrape.http import run_http_scrape_sync as implementation

    return implementation(*args, **kwargs)


def emit_scrape_payload(*args, **kwargs):
    """Resolve the scrape payload writer on first use."""
    from openbrowser.scrape.output import emit_scrape_payload as implementation

    return implementation(*args, **kwargs)


def read_scrape_urls_file(*args, **kwargs):
    """Resolve the URL file reader on first use."""
    from openbrowser.scrape.output import read_scrape_urls_file as implementation

    return implementation(*args, **kwargs)


runpy = _LazyRunpy()

_SCRAPE_VALUE_OPTIONS = {
    "--format",
    "--selector",
    "--engine",
    "--wait-for",
    "--wait-until",
    "--timeout-ms",
    "--max-chars",
    "--concurrency",
    "--output",
    "--output-format",
    "--urls-file",
    "--url",
    "--urls",
    "--render-mode",
    "--include-tag",
    "--exclude-tag",
}
_SCRAPE_FLAG_OPTIONS = {
    "--extract-links",
    "--lightweight",
    "--jsonl",
    "--json",
    "--only-main-content",
    "--text-only",
    "--no-css",
    "--css",
    "--no-images",
    "--images",
    "--no-fonts",
    "--fonts",
    "--no-media",
    "--media",
    "--no-browser",
}
_FORMATS = {"markdown", "text", "html", "links", "json"}
_OUTPUT_FORMATS = {"json", "jsonl"}
_DAEMON_STATUS_REQUEST = b'{"id": 1, "action": "status"}\n'


def _exit_cancelled() -> NoReturn:
    """Exit cleanly after a local Ctrl+C instead of printing a traceback."""
    sys.stderr.write("Cancelled. Run `openbrowser-ai daemon status` before retrying.\n")
    raise SystemExit(130)


def _run_async(operation):
    """Run an async CLI operation with a clean cancellation boundary."""
    import asyncio

    try:
        return asyncio.run(operation())
    except KeyboardInterrupt:
        _exit_cancelled()
    except BaseException as error:
        if isinstance(error, asyncio.CancelledError):
            _exit_cancelled()
        raise


def _json_string(value: str) -> str:
    """Encode one JSON string with ``json.dumps`` defaults (ASCII escaping)."""
    out = ['"']
    for char in value:
        code = ord(char)
        if code == 34:
            out.append('\\"')
        elif code == 92:
            out.append('\\\\')
        elif code < 0x20:
            if code == 8:
                out.append('\\b')
            elif code == 9:
                out.append('\\t')
            elif code == 10:
                out.append('\\n')
            elif code == 12:
                out.append('\\f')
            elif code == 13:
                out.append('\\r')
            else:
                out.append(f'\\u{code:04x}')
        elif code <= 0x7E:
            out.append(char)
        elif code <= 0xFFFF:
            out.append(f'\\u{code:04x}')
        else:
            code -= 0x10000
            out.append(f'\\u{0xD800 + (code >> 10):04x}\\u{0xDC00 + (code & 0x3FF):04x}')
    out.append('"')
    return ''.join(out)


def _daemon_json_dumps(value: object, level: int = 0) -> str:
    """Render daemon reports exactly like ``json.dumps(value, indent=2)``.

    The daemon list and doctor fast paths only use JSON objects, arrays,
    strings, integers, floats, booleans, and null. Keeping this renderer in
    ``cli_entry`` avoids importing ``json`` (and through it ``re`` and
    ``enum``) on the no-daemon path.
    """
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return _json_string(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value == float("inf"):
            return "Infinity"
        if value == float("-inf"):
            return "-Infinity"
        return repr(value)
    pad = "  " * (level + 1)
    close = "  " * level
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        return "[\n" + ",\n".join(pad + _daemon_json_dumps(item, level + 1) for item in value) + "\n" + close + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("daemon report keys must be strings")
            items.append(pad + _json_string(key) + ": " + _daemon_json_dumps(item, level + 1))
        return "{\n" + ",\n".join(items) + "\n" + close + "}"
    raise TypeError(f"unsupported daemon report value: {type(value).__name__}")


def _version_fast_path(argv: list[str]) -> bool:
    """Print the package version without importing the Click tree."""
    if len(argv) != 2 or argv[1] != "--version":
        return False
    from openbrowser._dist_version import installed_version

    print(installed_version())
    return True


def _mcp_fast_path(argv: list[str]) -> bool:
    """Start the lean MCP server without importing runpy or openbrowser.cli."""
    if select_cli_mode(argv[1:]) is not CliMode.MCP:
        return False
    import os

    transport = os.environ.get("OPENBROWSER_MCP_TRANSPORT", "lean").strip().lower()
    if transport != "lean":
        return False
    os.environ["OPENBROWSER_LOGGING_LEVEL"] = "critical"
    os.environ["OPENBROWSER_SETUP_LOGGING"] = "false"
    from openbrowser.mcp.lean_prelude import run_lean_stdio

    run_lean_stdio()
    return True


def _config_help_fast_path(argv: list[str]) -> bool:
    """Print config help without importing dotenv, pydantic, or openbrowser.config."""
    args = argv[1:]
    if select_cli_mode(args) is not CliMode.CONFIG:
        return False
    help_text = config_help_text(args)
    if help_text is None:
        return False
    import os

    os.environ["OPENBROWSER_SETUP_LOGGING"] = "false"
    sys.stdout.write(help_text)
    return True


_CONFIG_USAGE = "Usage: openbrowser-ai config status\n"


def _config_status_fast_path(argv: list[str]) -> bool:
    """Answer `config [status]` without importing the Click tree.

    `config` and `config status` print the same resolved configuration JSON as
    the module path. Any other first argument prints the same usage error on
    stderr and exits 2 before dotenv or the config models load.
    """
    args = argv[1:]
    if select_cli_mode(args) is not CliMode.CONFIG:
        return False
    if config_help_text(args) is not None:
        return False
    import os

    os.environ["OPENBROWSER_SETUP_LOGGING"] = "false"
    sub = args[1] if len(args) > 1 else "status"
    if sub != "status":
        sys.stderr.write(_CONFIG_USAGE)
        sys.stderr.flush()
        raise SystemExit(2)
    import json

    fallback = False
    try:
        from openbrowser.config_status import (
            ConfigStatusNeedsFallback,
            load_status_environment,
            load_status_result,
            resolve_status_config_path_str,
        )

        cwd_env_exists = load_status_environment()
        config_path = resolve_status_config_path_str(cwd_env_exists)
        result = load_status_result(config_path)
    except ConfigStatusNeedsFallback:
        fallback = True
    if fallback:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        from openbrowser.config import CONFIG

        result = CONFIG.load_result()
    print(json.dumps(result.snapshot.to_dict(), indent=2))
    return True


_INIT_LIST_SHAPES = frozenset({("init", "--list"), ("init", "-l")})

_INIT_LIST_LAYOUT_ENV = frozenset(
    {"COLUMNS", "FORCE_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE", "JUPYTER_COLUMNS"}
)


def _init_list_fast_path(argv: list[str]) -> bool:
    """Print the bundled `init --list` text without importing Rich or Click.

    Rich wraps and colors the list when the output is a terminal or when the
    layout environment forces those modes. Any other shape falls through to
    Click, which keeps its own parsing and error text.
    """
    if tuple(argv[1:]) not in _INIT_LIST_SHAPES:
        return False
    if sys.stdout.isatty():
        return False
    import os

    if any(name in os.environ for name in _INIT_LIST_LAYOUT_ENV):
        return False
    import json
    from pathlib import Path

    bundle_path = Path(__file__).with_name("cli_templates") / "bundled_templates.json"
    try:
        templates = json.loads(bundle_path.read_text(encoding="utf-8"))["templates"]
        if not isinstance(templates, dict):
            return False
        lines = ["\nAvailable templates:\n\n"]
        for name, info in templates.items():
            description = info.get("description") if isinstance(info, dict) else None
            if not isinstance(description, str):
                return False
            lines.append(f"  {name:12} - {description}\n")
        lines.append("\n")
    except (OSError, KeyError, TypeError, ValueError):
        return False
    sys.stdout.write("".join(lines))
    sys.stdout.flush()
    return True


def _static_help_fast_path(argv: list[str]) -> bool:
    """Print static Click help without importing Click or openbrowser.cli."""
    help_text = installed_static_help_text(argv[1:])
    if help_text is None:
        return False
    sys.stdout.write(help_text)
    sys.stdout.flush()
    return True


def _mcp_help_fast_path(argv: list[str]) -> bool:
    """Print MCP transport help without importing or starting the MCP server."""
    help_text = mcp_help_text(argv[1:])
    if help_text is None:
        return False
    sys.stdout.write(help_text)
    sys.stdout.flush()
    return True


def _daemon_read_timeout() -> float:
    """Return the reset read timeout, matching DaemonClient._read_timeout."""
    import os

    raw = os.environ.get("OPENBROWSER_READ_TIMEOUT", "")
    try:
        return max(1.0, float(raw)) if raw else _DAEMON_RESET_TIMEOUT
    except ValueError:
        return _DAEMON_RESET_TIMEOUT


def _daemon_command_request(request: dict, timeout: float) -> dict:
    """Send one daemon request over a fresh socket without importing asyncio.

    Mirrors DaemonClient._send: connect timeout 10 s, one JSON line, one JSON
    response line. Prints a failure response and exits 1 on every transport,
    timeout, or parse error; returns the payload dict on success.
    """
    import os

    if os.name == "nt":
        address: str | tuple[str, int] = ("127.0.0.1", _DAEMON_WINDOWS_PORT)
    else:
        address = _daemon_socket_path()
        if not os.path.exists(address):
            _print_daemon_response_failure("", "Daemon not running", "daemon_not_running", None)
    import _socket as socket

    sock = None
    try:
        if os.name == "nt":
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        else:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_DAEMON_CONNECT_TIMEOUT)
        sock.connect(address)
    except OSError:
        if sock is not None:
            sock.close()
        _print_daemon_response_failure("", "Daemon not running", "daemon_not_running", None)
    try:
        import json

        sock.settimeout(timeout)
        sock.sendall(json.dumps(request).encode() + b"\n")
        raw = _read_daemon_status_line(sock, timeout)
        if not raw:
            raise ConnectionResetError("Daemon closed the connection without responding")
    except TimeoutError:
        _print_daemon_response_failure(
            "",
            f"Daemon did not respond within {timeout:g}s",
            "daemon_timeout",
            "Run `openbrowser-ai daemon status` or `openbrowser-ai daemon doctor`.",
        )
    except OSError as error:
        _print_daemon_response_failure(
            "",
            f"Daemon connection lost: {error}",
            "daemon_connection_lost",
            "The request may have started. Check `openbrowser-ai daemon status` before retrying.",
        )
    finally:
        sock.close()
    try:
        payload = json.loads(raw.decode())
    except ValueError as error:
        _print_daemon_response_failure(
            "", f"Invalid daemon response: {error}", "daemon_invalid_response", None
        )
    if not isinstance(payload, dict):
        _print_daemon_response_failure(
            "",
            "Invalid daemon response: Daemon returned a non-object response",
            "daemon_invalid_response",
            None,
        )
    return payload


def _daemon_stop_fast_path(argv: list[str]) -> bool:
    """Stop, force-stop, or reset the daemon without importing the Click tree."""
    if select_cli_mode(argv[1:]) is not CliMode.DAEMON:
        return False
    args = argv[1:]
    prewarm = len(args) == 3 and args[1] == "reset" and args[2] == "--prewarm"
    if len(args) != 2 and not prewarm:
        return False
    if not prewarm and args[1] not in {"stop", "force-stop", "reset"}:
        return False

    if args[1] in {"stop", "reset"}:
        keys = _DAEMON_RESULT_DOTENV_KEYS if args[1] == "stop" else _DAEMON_CONTROL_DOTENV_KEYS
        _load_dotenv_if_present(keys)
        if args[1] == "stop":
            request = {"id": 1, "action": "stop"}
            timeout = _DAEMON_STATUS_TIMEOUT
            default_output = "Daemon stopped"
        elif prewarm:
            request = {"id": 1, "action": "reset", "prewarm": True}
            timeout = _daemon_read_timeout()
            default_output = "Session reset"
        else:
            request = {"id": 1, "action": "reset"}
            timeout = _daemon_read_timeout()
            default_output = "Session reset"
        payload = _daemon_command_request(request, timeout)
        if not payload.get("success", False):
            _print_daemon_response_failure(
                str(payload.get("output") or ""),
                payload.get("error"),
                payload.get("error_code"),
                payload.get("hint"),
            )
        print(payload.get("output") or default_output)
        return True

    from openbrowser.daemon.client import DaemonClient

    client = DaemonClient()
    response = _run_async(client.force_stop)
    if not response.success:
        print(response.output or response.error, file=sys.stderr)
        if response.error_code:
            print(f"Error code: {response.error_code}", file=sys.stderr)
        if response.hint:
            print(f"Hint: {response.hint}", file=sys.stderr)
        raise SystemExit(1)
    print(response.output or "Daemon force-stopped")
    return True


class _DaemonStatusReply:
    """Minimal DaemonResponse shape for the daemon config-match helpers."""

    __slots__ = ("output", "success")

    def __init__(self, payload: dict) -> None:
        self.success = bool(payload.get("success", False))
        self.output = str(payload.get("output") or "")


def _daemon_status_probe() -> _DaemonStatusReply | None:
    """Return a daemon status response, or None when no daemon answered.

    Mirrors DaemonClient.status(): connect 10 s, one JSON line, one response
    line, status timeout 5 s. Returns None instead of raising on every
    transport, timeout, or parse failure so ensure falls back to the client.
    """
    import os

    if os.name == "nt":
        address: str | tuple[str, int] = ("127.0.0.1", _DAEMON_WINDOWS_PORT)
    else:
        address = _daemon_socket_path()
        if not os.path.exists(address):
            return None
    import _socket as socket

    sock = None
    raw = b""
    try:
        if os.name == "nt":
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        else:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_DAEMON_CONNECT_TIMEOUT)
        sock.connect(address)
        sock.settimeout(_DAEMON_STATUS_TIMEOUT)
        sock.sendall(_DAEMON_STATUS_REQUEST)
        raw = _read_daemon_status_line(sock, _DAEMON_STATUS_TIMEOUT)
    except (OSError, TimeoutError):
        return None
    finally:
        if sock is not None:
            sock.close()
    if not raw:
        return None
    import json

    try:
        payload = json.loads(raw.decode())
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    return _DaemonStatusReply(payload)


def _daemon_ensure_fast_path(argv: list[str]) -> bool:
    """Ensure a matching daemon without importing asyncio when it matches."""
    if argv[1:] != ["daemon", "ensure"]:
        return False

    from openbrowser.daemon.config_match import headed_daemon_notice, status_matches_request

    _load_dotenv_if_present(_DAEMON_ENSURE_DOTENV_KEYS)
    status = _daemon_status_probe()
    if status is not None and status.success and status_matches_request(status):
        print("Daemon already matches the requested configuration")
        notice = headed_daemon_notice(status)
        if notice:
            print(f"Warning: {notice}", file=sys.stderr)
        return True

    # The probe only needs the socket and config-match keys. The client can
    # start a daemon with the full environment, so load every .env entry first.
    _load_dotenv_if_present()
    from openbrowser.daemon.client import DaemonClient
    from openbrowser.daemon.warm import print_daemon_error

    client = DaemonClient()

    async def _ensure() -> None:
        current = await client.status()
        if current.success and status_matches_request(current):
            print("Daemon already matches the requested configuration")
            notice = headed_daemon_notice(current)
            if notice:
                print(f"Warning: {notice}", file=sys.stderr)
            return
        if current.success:
            print("Daemon configuration differs; restarting")
            stop = await client.force_stop()
            if not stop.success:
                print_daemon_error(stop)
                raise SystemExit(1)
        try:
            await client._start_daemon()
        except (TimeoutError, OSError) as error:
            print(f"Daemon failed to start: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        print("Daemon started")
        try:
            started = await client.status()
        except (TimeoutError, OSError, ValueError):
            return
        notice = headed_daemon_notice(started)
        if notice:
            print(f"Warning: {notice}", file=sys.stderr)

    _run_async(_ensure)
    return True


def _daemon_help_fast_path(argv: list[str]) -> bool:
    """Print daemon help without importing the Click command tree."""
    help_text = daemon_help_text(argv[1:])
    if help_text is None:
        return False
    sys.stdout.write(help_text)
    sys.stdout.flush()
    return True


_DAEMON_CONNECT_TIMEOUT = 10.0
_DAEMON_STATUS_TIMEOUT = 5.0
_DAEMON_RESET_TIMEOUT = 140.0
_DAEMON_WINDOWS_PORT = 19222
_DAEMON_UNIX_SOCKET_LIMIT = 100
_DAEMON_RESULT_DOTENV_KEYS = ("OPENBROWSER_SOCKET", "HOME", "TMPDIR", "TEMP", "TMP")
_DAEMON_CONTROL_DOTENV_KEYS = (*_DAEMON_RESULT_DOTENV_KEYS, "OPENBROWSER_READ_TIMEOUT")
_DAEMON_ENSURE_DOTENV_KEYS = (
    *_DAEMON_RESULT_DOTENV_KEYS,
    "OPENBROWSER_HEADLESS",
    "OPENBROWSER_USER_DATA_DIR",
    "OPENBROWSER_DAEMON_PROFILE_DIR",
    "OPENBROWSER_DAEMON_PROFILE_ISOLATION",
)


def _daemon_socket_path() -> str:
    """Return the daemon socket path without importing the daemon package."""
    import os

    override = os.environ.get("OPENBROWSER_SOCKET")
    if override:
        return os.path.expanduser(override)
    path = os.path.join(os.path.expanduser("~"), ".openbrowser", "daemon.sock")
    if len(path.encode("utf-8")) <= _DAEMON_UNIX_SOCKET_LIMIT:
        return path
    import hashlib
    import tempfile

    digest = hashlib.sha256(path.encode("utf-8")).hexdigest()[:12]
    getuid = getattr(os, "getuid", None)
    uid = str(getuid()) if callable(getuid) else "user"
    roots: list[str] = []
    for base in (tempfile.gettempdir(), "/tmp"):
        root = os.path.join(base, f"openbrowser-{uid}")
        if root not in roots:
            roots.append(root)
    candidates = [os.path.join(root, f"{digest}.sock") for root in roots]
    for candidate in candidates:
        if len(candidate.encode("utf-8")) <= _DAEMON_UNIX_SOCKET_LIMIT:
            return candidate
    return candidates[-1]


def _read_daemon_status_line(sock, timeout: float) -> bytes:
    """Read one newline-terminated daemon response, or return empty on EOF."""
    import time

    deadline = time.monotonic() + timeout
    buffer = bytearray()
    while not buffer.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        sock.settimeout(remaining)
        chunk = sock.recv(65536)
        if not chunk:
            return bytes(buffer)
        buffer.extend(chunk)
    return bytes(buffer)


def read_log_tail(path: str, lines: int = 15, chunk_size: int = 8192) -> str:
    """Return the last ``lines`` lines of a text file without reading it whole.

    Reads backward from the end in ``chunk_size`` blocks until enough newline
    bytes have been seen, then decodes the collected suffix. An unreadable path
    returns an empty string. The result matches
    ``"\n".join(text.splitlines()[-lines:])`` over the complete file.
    """
    import os

    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            position = handle.tell()
            chunks: list[bytes] = []
            newlines = 0
            while position > 0 and newlines <= lines:
                size = min(chunk_size, position)
                position -= size
                handle.seek(position)
                chunk = handle.read(size)
                chunks.append(chunk)
                newlines += chunk.count(b"\n")
            data = b"".join(reversed(chunks))
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-lines:])


def _print_daemon_response_failure(
    output: str,
    error: str | None,
    error_code: str | None,
    hint: str | None,
) -> NoReturn:
    print(output or error, file=sys.stderr)
    if error_code:
        print(f"Error code: {error_code}", file=sys.stderr)
    if hint:
        print(f"Hint: {hint}", file=sys.stderr)
    raise SystemExit(1)


def _daemon_status_fast_path(argv: list[str]) -> bool:
    """Print daemon status without importing asyncio or the Click tree."""
    if argv[1:] not in (["daemon"], ["daemon", "status"]):
        return False
    _load_dotenv_if_present(_DAEMON_RESULT_DOTENV_KEYS)
    import os

    if os.name == "nt":
        address: str | tuple[str, int] = ("127.0.0.1", _DAEMON_WINDOWS_PORT)
    else:
        address = _daemon_socket_path()
        if not os.path.exists(address):
            _print_daemon_response_failure("", "Daemon not running", "daemon_not_running", None)
    import _socket as socket

    if os.name == "nt":
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    else:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(_DAEMON_CONNECT_TIMEOUT)
    try:
        sock.connect(address)
    except OSError:
        sock.close()
        _print_daemon_response_failure("", "Daemon not running", "daemon_not_running", None)
    request = _DAEMON_STATUS_REQUEST
    try:
        sock.settimeout(_DAEMON_STATUS_TIMEOUT)
        sock.sendall(request)
        raw = _read_daemon_status_line(sock, _DAEMON_STATUS_TIMEOUT)
        if not raw:
            raise ConnectionResetError("Daemon closed the connection without responding")
    except TimeoutError:
        _print_daemon_response_failure(
            "",
            f"Daemon did not respond within {_DAEMON_STATUS_TIMEOUT:g}s",
            "daemon_timeout",
            "Run `openbrowser-ai daemon status` or `openbrowser-ai daemon doctor`.",
        )
    except OSError as error:
        _print_daemon_response_failure(
            "",
            f"Daemon connection lost: {error}",
            "daemon_connection_lost",
            "The request may have started. Check `openbrowser-ai daemon status` before retrying.",
        )
    finally:
        sock.close()
    import json

    try:
        payload = json.loads(raw.decode())
    except ValueError as error:
        _print_daemon_response_failure("", f"Invalid daemon response: {error}", "daemon_invalid_response", None)
    if not isinstance(payload, dict):
        _print_daemon_response_failure(
            "",
            "Invalid daemon response: Daemon returned a non-object response",
            "daemon_invalid_response",
            None,
        )
    if not payload.get("success", False):
        _print_daemon_response_failure(
            str(payload.get("output") or ""),
            payload.get("error"),
            payload.get("error_code"),
            payload.get("hint"),
        )
    print(str(payload.get("output") or ""))
    return True


class _DaemonStatusResult:
    """Structured DaemonClient.status() outcome for stdlib fast paths."""

    __slots__ = ("error", "error_code", "hint", "output", "success")

    def __init__(
        self,
        success: bool,
        output: str = "",
        error: str | None = None,
        error_code: str | None = None,
        hint: str | None = None,
    ) -> None:
        self.success = success
        self.output = output
        self.error = error
        self.error_code = error_code
        self.hint = hint


def _daemon_status_result() -> _DaemonStatusResult:
    """Query daemon status over a fresh socket, matching DaemonClient.status()."""
    import os

    if os.name == "nt":
        address: str | tuple[str, int] = ("127.0.0.1", _DAEMON_WINDOWS_PORT)
    else:
        address = _daemon_socket_path()
        if not os.path.exists(address):
            return _DaemonStatusResult(False, "", "Daemon not running", "daemon_not_running")
    import _socket as socket

    sock = None
    try:
        if os.name == "nt":
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        else:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_DAEMON_CONNECT_TIMEOUT)
        sock.connect(address)
    except OSError:
        if sock is not None:
            sock.close()
        return _DaemonStatusResult(False, "", "Daemon not running", "daemon_not_running")

    try:
        sock.settimeout(_DAEMON_STATUS_TIMEOUT)
        sock.sendall(_DAEMON_STATUS_REQUEST)
        raw = _read_daemon_status_line(sock, _DAEMON_STATUS_TIMEOUT)
        if not raw:
            raise ConnectionResetError("Daemon closed the connection without responding")
    except TimeoutError:
        return _DaemonStatusResult(
            False,
            "",
            f"Daemon did not respond within {_DAEMON_STATUS_TIMEOUT:g}s",
            "daemon_timeout",
            "Run `openbrowser-ai daemon status` or `openbrowser-ai daemon doctor`.",
        )
    except OSError as error:
        return _DaemonStatusResult(
            False,
            "",
            f"Daemon connection lost: {error}",
            "daemon_connection_lost",
            "The request may have started. Check `openbrowser-ai daemon status` before retrying.",
        )
    finally:
        sock.close()

    import json

    try:
        payload = json.loads(raw.decode())
    except ValueError as error:
        return _DaemonStatusResult(False, "", f"Invalid daemon response: {error}", "daemon_invalid_response")
    if not isinstance(payload, dict):
        return _DaemonStatusResult(
            False,
            "",
            "Invalid daemon response: Daemon returned a non-object response",
            "daemon_invalid_response",
        )
    return _DaemonStatusResult(
        bool(payload.get("success", False)),
        str(payload.get("output") or ""),
        payload.get("error"),
        payload.get("error_code"),
        payload.get("hint"),
    )


def _daemon_socket_candidates() -> list[str]:
    """Return the current socket plus owned daemon sockets, matching socket_candidates()."""
    import os

    current = os.path.normpath(_daemon_socket_path())
    home = os.path.expanduser("~")
    daemon_dir = os.path.join(home, ".openbrowser")
    default_socket = os.path.join(daemon_dir, "daemon.sock")
    sockets = {current}
    for directory in {daemon_dir, os.path.dirname(current)}:
        try:
            entries = os.scandir(directory or ".")
        except OSError:
            continue
        with entries:
            for entry in entries:
                if not entry.name.endswith(".sock"):
                    continue
                path = os.path.join(directory, entry.name)
                stem = os.path.splitext(entry.name)[0]
                if path == default_socket or os.path.exists(os.path.join(directory, stem + ".pid")):
                    sockets.add(path)
    return sorted(sockets, key=lambda path: tuple(path.split(os.sep)))


def _daemon_doctor_fast_path(argv: list[str]) -> bool:
    """Diagnose daemon connectivity without importing asyncio, dotenv, or psutil on POSIX."""
    if argv[1:] != ["daemon", "doctor"]:
        return False
    import os

    if os.name == "nt":
        return False

    _load_dotenv_if_present(_DAEMON_RESULT_DOTENV_KEYS)

    status = _daemon_status_result()
    payload = None
    if status.success:
        import json

        try:
            payload = json.loads(status.output)
        except json.JSONDecodeError:
            payload = {"raw": status.output}

    socket_path = os.path.normpath(_daemon_socket_path())
    parent = os.path.dirname(socket_path)
    stem = os.path.splitext(os.path.basename(socket_path))[0]
    pid_path = os.path.join(parent, stem + ".pid")
    home = os.path.expanduser("~")
    if socket_path == os.path.join(home, ".openbrowser", "daemon.sock"):
        log_path = os.path.join(home, ".openbrowser", "daemon.log")
    else:
        log_path = os.path.join(parent, stem + ".log")

    pid = None
    if os.path.exists(pid_path):
        try:
            with open(pid_path, encoding="utf-8") as handle:
                pid = int(handle.read().strip())
        except (OSError, ValueError):
            pid = None
    log_tail = ""
    if os.path.exists(log_path):
        log_tail = read_log_tail(log_path, 15)

    healthy = bool(status.success and payload and payload.get("state") == "ready")
    report = {
        "healthy": healthy,
        "status": payload,
        "status_error": status.error,
        "error_code": status.error_code,
        "hint": status.hint,
        "socket": {
            "transport": "unix",
            "path": socket_path,
            "exists": os.path.exists(socket_path),
        },
        "pid_file": {"path": pid_path, "exists": os.path.exists(pid_path), "pid": pid},
        "log": {"path": log_path, "tail": log_tail},
    }
    print(_daemon_json_dumps(report))
    if not healthy:
        raise SystemExit(1)
    return True


def _daemon_list_fast_path(argv: list[str]) -> bool:
    """List daemon sockets and processes without importing asyncio or dotenv."""
    if argv[1:] != ["daemon", "list"]:
        return False
    import os

    if os.name == "nt":
        return False

    _load_dotenv_if_present(_DAEMON_RESULT_DOTENV_KEYS)

    original_socket = os.environ.get("OPENBROWSER_SOCKET")
    results = []
    try:
        for socket_path in _daemon_socket_candidates():
            os.environ["OPENBROWSER_SOCKET"] = socket_path
            status = _daemon_status_result()
            payload = None
            if status.success:
                import json

                try:
                    payload = json.loads(status.output)
                except (TypeError, json.JSONDecodeError):
                    payload = {"raw": status.output}
            results.append(
                {
                    "socket": socket_path,
                    "running": status.success,
                    "status": payload,
                    "error": status.error,
                    "error_code": status.error_code,
                }
            )
    finally:
        if original_socket is None:
            os.environ.pop("OPENBROWSER_SOCKET", None)
        else:
            os.environ["OPENBROWSER_SOCKET"] = original_socket
    processes = None
    linux_candidates = None
    if sys.platform.startswith("linux"):
        from openbrowser.daemon_scan import linux_daemon_candidates

        linux_candidates = linux_daemon_candidates()
        if linux_candidates == []:
            processes = []
    elif sys.platform == "darwin":
        from openbrowser.daemon_scan import macos_daemon_process_rows

        processes = macos_daemon_process_rows()
    if processes is None:
        from openbrowser.daemon.diagnostics import daemon_processes

        processes = (
            daemon_processes(linux_candidates) if linux_candidates is not None else daemon_processes()
        )
    print(_daemon_json_dumps({"sockets": results, "processes": processes}))
    return True


def _warm_fast_path(argv: list[str]) -> bool:
    """Warm the daemon without importing the Click command tree."""
    args = argv[1:]
    if args in (["warm", "--help"], ["warm", "-h"]):
        print("Usage: openbrowser-ai warm")
        print()
        print("Start the daemon and browser, then print the current URL as JSON.")
        return True
    if args not in (["warm"], ["daemon", "warm"]):
        return False

    from openbrowser.daemon.warm import warm_daemon

    _load_dotenv_if_present()
    _run_async(warm_daemon)
    return True


def _execute_code_fast_path(argv: list[str]) -> bool:
    """Run `-c` against a warm daemon without importing the Click tree."""
    if select_cli_mode(argv[1:]) is not CliMode.EXECUTE_CODE:
        return False
    try:
        code_index = argv.index("-c")
    except ValueError:
        return False
    from openbrowser.cli_arguments import wants_execute_code_reference

    code = argv[code_index + 1] if code_index + 1 < len(argv) else None
    if code is None or wants_execute_code_reference(code):
        # No code, or a help flag asking for the execute-code reference.
        return False
    prefix = argv[1:code_index]
    if "--reset-before" in prefix:
        sys.stderr.write("Error: --reset-before must follow -c CODE\n")
        raise SystemExit(2)
    if prefix:
        # Browser, model, and config options change the execution target. The
        # daemon path cannot apply them, so let the full CLI validate and reject.
        return False
    trailing = argv[code_index + 2 :]
    if trailing not in ([], ["--reset-before"]):
        return False
    reset_before = trailing == ["--reset-before"]
    if code == "-":
        code = sys.stdin.read().strip()

    from openbrowser.daemon import thin_client

    try:
        response = thin_client.execute_code_sync(code, reset_before=reset_before)
        if response is None:
            import os

            if os.path.isfile(".env"):
                try:
                    from dotenv import load_dotenv

                    load_dotenv(dotenv_path=".env")
                except ImportError:
                    pass
            if thin_client.execute_code_sync is thin_client._DEFAULT_EXECUTE_CODE_SYNC:
                response = thin_client.start_and_execute_sync(code, reset_before=reset_before)
        if response is None:
            # Stale files, lock contention, Windows, or early startup error: fall
            # back to the full async client without loading the Click command tree.
            from openbrowser.daemon.client import execute_code_via_daemon

            response = _run_async(lambda: execute_code_via_daemon(code, reset_before=reset_before))
    except KeyboardInterrupt:
        _exit_cancelled()
    except BaseException as error:
        import asyncio

        if isinstance(error, asyncio.CancelledError):
            _exit_cancelled()
        raise
    if response.success:
        if response.output:
            print(response.output)
        return True
    print(response.output or response.error, file=sys.stderr)
    if response.error_code:
        print(f"Error code: {response.error_code}", file=sys.stderr)
    if response.hint:
        print(f"Hint: {response.hint}", file=sys.stderr)
    raise SystemExit(1)


_ATTACH_VALUE_OPTIONS = {
    "--cdp-url": "cdp_url",
    "--code": "code",
    "--timeout": "timeout",
    "--max-output": "max_output",
}


def _parse_attach_args(args: list[str]) -> dict | None:
    """Parse a complete `attach` invocation, or return None for Click.

    The fast path accepts only canonical value options in any order. Unknown
    options, positional arguments, help, missing required options, duplicate
    options, and invalid values return None so Click owns validation and its
    exact error text.
    """
    values: dict[str, str] = {}
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "-c":
            key = "code"
            if index + 1 >= len(args):
                return None
            value = args[index + 1]
            index += 2
        elif arg.startswith("-c") and not arg.startswith("--"):
            # Click's short option consumes the rest of the token, keeping a
            # leading '=' as part of the value (`-c=x` means code `=x`).
            key = "code"
            value = arg[2:]
            index += 1
        elif arg.startswith("--"):
            name, separator, inline_value = arg.partition("=")
            key = _ATTACH_VALUE_OPTIONS.get(name)
            if key is None:
                return None
            if separator:
                value = inline_value
                index += 1
            else:
                if index + 1 >= len(args):
                    return None
                value = args[index + 1]
                index += 2
        else:
            return None
        if key in values:
            return None
        values[key] = value
    if "cdp_url" not in values or "code" not in values:
        return None
    try:
        timeout = float(values.get("timeout", "110.0"))
    except ValueError:
        return None
    max_output: int | None = None
    if "max_output" in values:
        try:
            max_output = int(values["max_output"])
        except ValueError:
            return None
        if max_output < 0:
            return None
    return {
        "cdp_url": values["cdp_url"],
        "code": values["code"],
        "timeout": timeout,
        "max_output": max_output,
    }


def _attach_fast_path(argv: list[str]) -> bool:
    """Run `attach` against an external CDP browser without importing Click."""
    args = argv[1:]
    if not args or args[0] != "attach":
        return False
    parsed = _parse_attach_args(args[1:])
    if parsed is None:
        return False
    _load_dotenv_if_present()
    import asyncio

    from openbrowser.code_use.attach import run_attach_code, write_result

    result = asyncio.run(
        run_attach_code(
            parsed["cdp_url"],
            parsed["code"],
            deadline=parsed["timeout"],
            max_output_chars=parsed["max_output"],
        )
    )
    raise SystemExit(write_result(result))


def _parse_http_scrape_args(args: list[str]) -> dict | None:
    """Parse the documented HTTP scrape flags, or return None to use Click.

    The fast path only accepts flags it understands. Any unknown or malformed
    option returns None so the full Click command owns validation and help.
    """
    from pathlib import Path

    values: dict[str, object] = {}
    tag_values: dict[str, list[str]] = {"--include-tag": [], "--exclude-tag": []}
    url_values: list[str] = []
    urls: list[str] = []
    positional_only = False
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            positional_only = True
            index += 1
            continue
        if not positional_only and arg.startswith("-"):
            name, separator, inline_value = arg.partition("=")
            if name == "-o":
                name = "--output"
            if separator:
                if name not in _SCRAPE_VALUE_OPTIONS:
                    return None
                if name in ("--url", "--urls"):
                    url_values.append(inline_value)
                elif name in tag_values:
                    tag_values[name].append(inline_value)
                else:
                    values[name] = inline_value
                index += 1
                continue
            if arg in _SCRAPE_FLAG_OPTIONS:
                values[arg] = True
                index += 1
                continue
            if name in _SCRAPE_VALUE_OPTIONS:
                if index + 1 >= len(args):
                    return None
                if name in ("--url", "--urls"):
                    url_values.append(args[index + 1])
                elif name in tag_values:
                    tag_values[name].append(args[index + 1])
                else:
                    values[name] = args[index + 1]
                index += 2
                continue
            return None
        urls.append(arg)
        index += 1

    engine = values.get("--engine")
    if engine not in (None, "http", "auto"):
        return None
    wait_until = values.get("--wait-until")
    if wait_until is not None and wait_until not in _SCRAPE_WAIT_UNTIL:
        return None
    render_mode = values.get("--render-mode")
    if render_mode is not None and render_mode not in _SCRAPE_RENDER_MODES:
        return None
    if values.get("--no-browser"):
        engine = "http"
    urls_file = values.get("--urls-file")
    if "--urls-file" in values and (not str(urls_file).strip() or not Path(str(urls_file)).is_file()):
        return None
    urls.extend(url_values)
    if urls_file:
        try:
            urls.extend(read_scrape_urls_file(Path(str(urls_file))))
        except ValueError:
            return None
    urls = [url.strip() for url in urls if url.strip()]
    if not urls:
        return None
    if engine != "http" and (len(urls) > 1 or urls_file):
        # Batch scraping over HTTP only exists for the explicit engine. Fall
        # back to the Click command, which owns the browser batch path.
        return None
    output_format = "markdown"
    if "--format" in values:
        output_format = str(values["--format"])
    if output_format not in _FORMATS:
        return None
    batch_output_format = values.get("--output-format")
    if batch_output_format is not None and batch_output_format not in _OUTPUT_FORMATS:
        return None
    try:
        concurrency = int(str(values["--concurrency"])) if "--concurrency" in values else 4
        timeout_ms = int(str(values["--timeout-ms"])) if "--timeout-ms" in values else None
        max_chars = int(str(values["--max-chars"])) if "--max-chars" in values else None
    except (TypeError, ValueError):
        return None
    if concurrency < 1 or (timeout_ms is not None and timeout_ms < 1) or (max_chars is not None and max_chars < 0):
        return None
    return {
        "urls": urls,
        "batch_mode": len(urls) > 1 or bool(urls_file),
        "output_format": output_format,
        "selector": values.get("--selector"),
        "extract_links": bool(values.get("--extract-links")),
        "timeout_ms": timeout_ms,
        "max_chars": max_chars,
        "concurrency": concurrency,
        "jsonl": bool(values.get("--jsonl")),
        "batch_output_format": batch_output_format,
        "output": values.get("--output"),
        "as_json": bool(values.get("--json")),
        "engine": str(engine or "auto"),
        "only_main_content": bool(values.get("--only-main-content")),
        "include_tags": list(tag_values["--include-tag"]),
        "exclude_tags": list(tag_values["--exclude-tag"]),
    }


def _execute_scrape_fast_path(argv: list[str]) -> bool:
    """Run an explicit HTTP-only scrape without importing the Click tree."""
    if not argv or argv[0] != "scrape":
        return False
    parsed = _parse_http_scrape_args(argv[1:])
    if parsed is None:
        return False
    _load_dotenv_if_present()
    try:
        payload = run_http_scrape_sync(
            parsed["urls"],
            batch_mode=parsed["batch_mode"],
            output_format=parsed["output_format"],
            selector=parsed["selector"],
            extract_links=parsed["extract_links"],
            timeout_ms=parsed["timeout_ms"],
            max_chars=parsed["max_chars"],
            concurrency=parsed["concurrency"],
            engine=parsed["engine"],
            only_main_content=parsed["only_main_content"],
            include_tags=parsed["include_tags"] or None,
            exclude_tags=parsed["exclude_tags"] or None,
        )
        if payload is None:
            # The page needs a browser. The full command owns that path.
            return False
        emit_scrape_payload(
            payload,
            batch_mode=parsed["batch_mode"],
            jsonl=parsed["jsonl"],
            batch_output_format=parsed["batch_output_format"],
            output=parsed["output"],
            as_json=parsed["as_json"],
        )
    except SystemExit:
        raise
    except Exception as error:
        print(f"Scrape failed: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    return True


_MAP_VALUE_OPTIONS = {
    "--max-urls": "max_urls",
    "--include": "include",
    "--exclude": "exclude",
    "--timeout-ms": "timeout_ms",
    "--output": "output",
}
_CRAWL_VALUE_OPTIONS = {
    "--max-pages": "max_pages",
    "--max-depth": "max_depth",
    "--format": "output_format",
    "--selector": "selector",
    "--include": "include",
    "--exclude": "exclude",
    "--concurrency": "concurrency",
    "--timeout-ms": "timeout_ms",
    "--output": "output",
}
_CRAWL_FORMATS = {"markdown", "text", "html", "links"}


def _parse_map_crawl_value(
    args: list[str],
    index: int,
    separator: bool,
    inline_value: str,
) -> tuple[str, int] | None:
    """Consume one value option shared by the map and crawl parsers."""
    if separator:
        return inline_value, index + 1
    if index + 1 >= len(args):
        return None
    return args[index + 1], index + 2


def _parse_map_args(args: list[str]) -> dict | None:
    """Parse a complete `map` invocation, or return None for Click.

    Only canonical long options, `-o` attached or separated values, and one
    positional URL are accepted. Help, unknown or malformed options, duplicate
    value options, missing or extra positionals, and out-of-range integers
    return None so Click owns validation and its exact error text.
    """
    values: dict[str, str] = {}
    url: str | None = None
    no_sitemap = False
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return None
        if arg.startswith("-") and arg != "-":
            if arg == "-o":
                parsed = _parse_map_crawl_value(args, index, False, "")
                if parsed is None:
                    return None
                value, index = parsed
                if "output" in values:
                    return None
                values["output"] = value
                continue
            if arg.startswith("-o") and not arg.startswith("--"):
                # Click's short option consumes the rest of the token and keeps
                # a leading '=' in the value (`-o=x` means output `=x`).
                if "output" in values:
                    return None
                values["output"] = arg[2:]
                index += 1
                continue
            name, separator, inline_value = arg.partition("=")
            if name in _MAP_VALUE_OPTIONS:
                parsed = _parse_map_crawl_value(args, index, bool(separator), inline_value)
                if parsed is None:
                    return None
                value, index = parsed
                key = _MAP_VALUE_OPTIONS[name]
                if key in values:
                    return None
                values[key] = value
                continue
            if arg == "--no-sitemap":
                no_sitemap = True
                index += 1
                continue
            return None
        if url is not None:
            return None
        url = arg
        index += 1
    if url is None:
        return None
    try:
        max_urls = int(values.get("max_urls", "100"))
        timeout_ms = int(values["timeout_ms"]) if "timeout_ms" in values else None
    except (TypeError, ValueError):
        return None
    if max_urls < 1:
        return None
    return {
        "url": url,
        "max_urls": max_urls,
        "include": values.get("include"),
        "exclude": values.get("exclude"),
        "use_sitemap": not no_sitemap,
        "timeout_ms": timeout_ms,
        "output": values.get("output"),
    }


def _parse_crawl_args(args: list[str]) -> dict | None:
    """Parse a complete `crawl` invocation, or return None for Click.

    The accepted surface mirrors `openbrowser-ai crawl`; any form outside the
    canonical subset falls back to Click unchanged.
    """
    values: dict[str, str] = {}
    url: str | None = None
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return None
        if arg.startswith("-") and arg != "-":
            if arg == "-o":
                parsed = _parse_map_crawl_value(args, index, False, "")
                if parsed is None:
                    return None
                value, index = parsed
                if "output" in values:
                    return None
                values["output"] = value
                continue
            if arg.startswith("-o") and not arg.startswith("--"):
                if "output" in values:
                    return None
                values["output"] = arg[2:]
                index += 1
                continue
            name, separator, inline_value = arg.partition("=")
            if name in _CRAWL_VALUE_OPTIONS:
                parsed = _parse_map_crawl_value(args, index, bool(separator), inline_value)
                if parsed is None:
                    return None
                value, index = parsed
                key = _CRAWL_VALUE_OPTIONS[name]
                if key in values:
                    return None
                values[key] = value
                continue
            return None
        if url is not None:
            return None
        url = arg
        index += 1
    if url is None:
        return None
    output_format = values.get("output_format", "markdown")
    if output_format not in _CRAWL_FORMATS:
        return None
    try:
        max_pages = int(values.get("max_pages", "10"))
        max_depth = int(values.get("max_depth", "2"))
        concurrency = int(values.get("concurrency", "4"))
        timeout_ms = int(values["timeout_ms"]) if "timeout_ms" in values else None
    except (TypeError, ValueError):
        return None
    if max_pages < 1 or max_depth < 0 or concurrency < 1:
        return None
    return {
        "url": url,
        "max_pages": max_pages,
        "max_depth": max_depth,
        "format": output_format,
        "selector": values.get("selector"),
        "include": values.get("include"),
        "exclude": values.get("exclude"),
        "concurrency": concurrency,
        "timeout_ms": timeout_ms,
        "output": values.get("output"),
    }


def _map_crawl_fast_path(argv: list[str]) -> bool:
    """Run `map` or `crawl` without importing the Click command tree."""
    if not argv or argv[0] not in {"map", "crawl"}:
        return False
    command = argv[0]
    parsed = _parse_map_args(argv[1:]) if command == "map" else _parse_crawl_args(argv[1:])
    if parsed is None:
        return False
    _load_dotenv_if_present()
    import asyncio
    import json

    if command == "map":
        from openbrowser.scrape.crawl import map_urls

        try:
            result = asyncio.run(
                map_urls(
                    parsed["url"],
                    max_urls=parsed["max_urls"],
                    include=parsed["include"],
                    exclude=parsed["exclude"],
                    use_sitemap=parsed["use_sitemap"],
                    timeout_ms=parsed["timeout_ms"],
                )
            )
        except Exception as error:
            _emit_text(f"Map failed: {type(error).__name__}: {error}", err=True)
            raise SystemExit(1) from error
    else:
        from openbrowser.scrape.crawl import crawl_site

        try:
            result = asyncio.run(
                crawl_site(
                    parsed["url"],
                    max_pages=parsed["max_pages"],
                    max_depth=parsed["max_depth"],
                    format=parsed["format"],
                    selector=parsed["selector"],
                    include=parsed["include"],
                    exclude=parsed["exclude"],
                    concurrency=parsed["concurrency"],
                    timeout_ms=parsed["timeout_ms"],
                )
            )
        except Exception as error:
            _emit_text(f"Crawl failed: {type(error).__name__}: {error}", err=True)
            raise SystemExit(1) from error
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    output = parsed["output"]
    if output:
        from pathlib import Path

        Path(output).write_text(rendered + "\n", encoding="utf-8")
        _emit_text(f"Wrote {command} output to {output}", err=True)
    else:
        _emit_text(rendered)
    return True


_WEB_SEARCH_VALUE_OPTIONS = {
    "--output",
    "--max-results",
    "--backend",
    "--region",
    "--safe-search",
    "--timelimit",
}
_WEB_SEARCH_FLAG_OPTIONS = {"--json", "--urls-only"}
_SCRAPE_WAIT_UNTIL = {"load", "domcontentloaded", "networkidle", "commit"}
_SCRAPE_RENDER_MODES = {"full", "lightweight", "no-render"}


def _find_dotenv_path() -> str | None:
    """Find a .env in the working directory or its parents without importing dotenv."""
    import os

    directory = os.getcwd()
    while True:
        candidate = os.path.join(directory, ".env")
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(directory)
        if parent == directory:
            return None
        directory = parent


def _load_dotenv_if_present(keys: tuple[str, ...] | None = None) -> None:
    """Load a local .env without importing dotenv when no file exists.

    When ``keys`` is given, dotenv loads only if the file names one of them;
    any other variable cannot change the command's output.
    """
    path = _find_dotenv_path()
    if path is None:
        return
    if keys is not None:
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError:
            return
        if not any(key.encode("utf-8") in data for key in keys):
            return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=path, override=False)
    except ImportError:
        pass


def _emit_text(text: str, *, err: bool = False) -> None:
    """Write UTF-8 text to stdout or stderr without a console encoding failure."""
    stream = sys.stderr if err else sys.stdout
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(text.encode("utf-8", "replace") + b"\n")
        buffer.flush()
    else:
        print(text, file=stream)


def _parse_web_search_args(args: list[str]) -> dict | None:
    """Parse the documented web-search forms, or return None for Click."""
    values: dict[str, object] = {}
    query: str | None = None
    positional_only = False
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            positional_only = True
            index += 1
            continue
        if not positional_only and arg.startswith("-"):
            name, separator, inline_value = arg.partition("=")
            if separator:
                if name not in _WEB_SEARCH_VALUE_OPTIONS:
                    return None
                values[name] = inline_value
                index += 1
                continue
            if arg in _WEB_SEARCH_FLAG_OPTIONS:
                values[arg] = True
                index += 1
                continue
            if arg in _WEB_SEARCH_VALUE_OPTIONS:
                if index + 1 >= len(args):
                    return None
                values[arg] = args[index + 1]
                index += 2
                continue
            return None
        if query is not None:
            return None
        query = arg
        index += 1

    if query is None:
        return None
    as_json = bool(values.get("--json"))
    urls_only = bool(values.get("--urls-only"))
    if as_json and urls_only:
        raise ValueError("--json and --urls-only cannot be used together.")
    max_results = 5
    if "--max-results" in values:
        raw_max = str(values["--max-results"]).strip()
        if not raw_max:
            raise ValueError("--max-results must be an integer.")
        try:
            max_results = int(raw_max)
        except ValueError as error:
            raise ValueError("--max-results must be an integer.") from error
    if max_results < 1:
        raise ValueError("--max-results must be a positive integer.")
    for name in ("--backend", "--region", "--safe-search"):
        if name in values and not str(values[name]).strip():
            raise ValueError(f"{name} must not be empty.")
    safe_search = str(values.get("--safe-search", "moderate"))
    if safe_search not in {"on", "moderate", "off"}:
        raise ValueError("--safe-search must be one of on, moderate, or off.")
    output = str(values["--output"]) if "--output" in values else None
    if output is not None and not output.strip():
        output = None
    if output is not None:
        from pathlib import Path

        if Path(output).is_dir():
            raise ValueError("--output must be a file path.")
    return {
        "query": query,
        "max_results": max_results,
        "backend": str(values.get("--backend", "auto")),
        "region": str(values.get("--region", "us-en")),
        "safe_search": safe_search,
        "timelimit": str(values["--timelimit"]) if "--timelimit" in values else None,
        "as_json": as_json,
        "urls_only": urls_only,
        "output": output,
    }


def _execute_web_search_fast_path(argv: list[str]) -> bool:
    """Run web search without importing the Click tree."""
    if len(argv) < 2 or argv[1] not in {"web-search", "search"}:
        return False
    try:
        parsed = _parse_web_search_args(argv[2:])
    except ValueError as error:
        _emit_text(f"Error: {error}", err=True)
        raise SystemExit(2) from error
    if parsed is None:
        return False

    import json
    import logging
    from pathlib import Path

    handler = logging.StreamHandler(sys.stderr)
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.CRITICAL)
    for name in list(logging.root.manager.loggerDict):
        named = logging.getLogger(name)
        named.handlers = [handler]
        named.setLevel(logging.CRITICAL)
        named.propagate = False

    _load_dotenv_if_present()

    from openbrowser.web_search import WebSearchError, web_search

    try:
        results = web_search(
            parsed["query"],
            max_results=parsed["max_results"],
            backend=parsed["backend"],
            region=parsed["region"],
            safe_search=parsed["safe_search"],
            timelimit=parsed["timelimit"],
        )
    except WebSearchError as error:
        _emit_text(f"Error: {error}", err=True)
        raise SystemExit(1) from error
    except (TypeError, ValueError) as error:
        _emit_text(f"Error: {error}", err=True)
        raise SystemExit(2) from error

    if parsed["as_json"]:
        rendered = json.dumps([result.as_dict() for result in results], indent=2, ensure_ascii=False)
    elif parsed["urls_only"]:
        rendered = "\n".join(result.url for result in results)
    else:
        if results:
            from openbrowser.web_search_render import render_web_search_table

            rendered = render_web_search_table(results)
        else:
            rendered = "No OpenBrowser web search results."
    output = parsed["output"]
    if output:
        path = Path(output)
        try:
            path.write_text(rendered + ("" if not rendered or rendered.endswith("\n") else "\n"), encoding="utf-8")
        except OSError as error:
            _emit_text(f"Error: Could not write OpenBrowser web search output to {path}: {error}", err=True)
            raise SystemExit(1) from error
        _emit_text(f"Wrote OpenBrowser web search output to {path}", err=True)
    elif rendered:
        _emit_text(rendered)
    return True


def _help_cache_path(argv: list[str]) -> Path | None:
    """Cache path for a static help invocation, or None when it is stateful."""
    args = argv[1:]
    if not any(arg in ("--help", "-h") for arg in args):
        return None
    if "-c" in args:
        # The execute-code reference depends on daemon state and can start a daemon.
        return None
    try:
        import hashlib
        import os
        import shutil
        from pathlib import Path

        sources = [Path(__file__).with_name("cli.py"), Path(__file__).with_name("init_cmd.py")]
        digest = hashlib.sha256(
            b"".join(hashlib.sha256(source.read_bytes()).digest() for source in sources if source.is_file())
        ).hexdigest()[:16]
        width = shutil.get_terminal_size(fallback=(80, 24)).columns
        cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
        material = "|".join(
            [
                argv[0],
                repr(args),
                str(width),
                digest,
                os.environ.get("FORCE_COLOR", ""),
                os.environ.get("NO_COLOR", ""),
            ]
        )
        key = hashlib.sha256(material.encode()).hexdigest()[:24]
        return cache_root / "openbrowser" / "help" / f"{key}.txt"
    except OSError:
        return None


def _store_help_output(path: Path, output: str) -> None:
    """Publish help text atomically so a reader never sees a partial file."""
    import contextlib
    import os

    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(output, encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        with contextlib.suppress(OSError):
            temporary.unlink()


def _help_cache_fast_path(argv: list[str]) -> bool:
    """Print cached Click help without importing the Click tree."""
    path = _help_cache_path(argv)
    if path is None or not path.is_file():
        return False
    try:
        sys.stdout.write(path.read_text(encoding="utf-8"))
        sys.stdout.flush()
    except OSError:
        return False
    return True


def _unknown_command_fast_path(argv: list[str]) -> bool:
    """Print Click's unknown-root-command error without importing Click.

    Click's root group stops option parsing at the first positional token and
    resolves it as a command, so a plain unknown first token fails with exit
    code 2 whatever follows it. Every other mode keeps its own fast path.
    """
    args = argv[1:]
    if select_cli_mode(args) not in (None, CliMode.HELP):
        return False
    error_text = unknown_command_text(args)
    if error_text is None:
        return False
    sys.stderr.write(error_text)
    sys.stderr.flush()
    raise SystemExit(2)


def _unknown_option_fast_path(argv: list[str]) -> bool:
    """Print Click's unknown-root-option error without importing Click.

    The root parser raises ``NoSuchOption`` for the first unknown character in
    a short-option token before it reads later arguments. Long options, known
    options, value-taking options, and every explicit mode keep their own
    paths.
    """
    args = argv[1:]
    if select_cli_mode(args) not in (None, CliMode.HELP):
        return False
    error_text = unknown_option_text(args)
    if error_text is None:
        return False
    sys.stderr.write(error_text)
    sys.stderr.flush()
    raise SystemExit(2)


def cli() -> None:
    if sys.argv:
        program = sys.argv[0]
        name = program.replace("\\", "/").rsplit("/", 1)[-1]
        if name in {"openbrowser-ai-py", "openbrowser-ai-py.exe"}:
            prefix, suffix = program.rsplit("openbrowser-ai-py", 1)
            sys.argv[0] = prefix + "openbrowser-ai" + suffix
    if _version_fast_path(sys.argv):
        return
    mcp_hint = mcp_command_hint(sys.argv[1:])
    if mcp_hint is not None:
        sys.stderr.write(mcp_hint)
        raise SystemExit(2)
    if _config_help_fast_path(sys.argv):
        return
    if _config_status_fast_path(sys.argv):
        return
    if _init_list_fast_path(sys.argv):
        return
    if _static_help_fast_path(sys.argv):
        return
    if _mcp_help_fast_path(sys.argv):
        return
    if _execute_web_search_fast_path(sys.argv):
        return
    if _mcp_fast_path(sys.argv):
        return
    if _daemon_help_fast_path(sys.argv):
        return
    if _daemon_status_fast_path(sys.argv):
        return
    if _daemon_list_fast_path(sys.argv):
        return
    if _daemon_doctor_fast_path(sys.argv):
        return
    if _daemon_stop_fast_path(sys.argv):
        return
    if _daemon_ensure_fast_path(sys.argv):
        return
    if _warm_fast_path(sys.argv):
        return
    if _execute_code_fast_path(sys.argv):
        return
    if _attach_fast_path(sys.argv):
        return
    if _execute_scrape_fast_path(sys.argv[1:]):
        return
    if _map_crawl_fast_path(sys.argv[1:]):
        return
    if _unknown_command_fast_path(sys.argv):
        return
    if _unknown_option_fast_path(sys.argv):
        return
    if _help_cache_fast_path(sys.argv):
        return
    help_path = _help_cache_path(sys.argv)
    if help_path is not None:
        import contextlib
        import io

        buffer = io.StringIO()
        success = False
        try:
            with contextlib.redirect_stdout(buffer):
                runpy.run_module("openbrowser.cli", run_name="__main__", alter_sys=False)
            success = True
        except SystemExit as error:
            success = int(error.code or 0) == 0
            raise
        finally:
            output = buffer.getvalue()
            if output:
                if success:
                    _store_help_output(help_path, output)
                sys.stdout.write(output)
                sys.stdout.flush()
        return
    runpy.run_module("openbrowser.cli", run_name="__main__", alter_sys=False)


if __name__ == "__main__":
    cli()
