"""Read-only discovery and import of local agent harness state.

The importer never executes harness configuration and never reads credential
stores. JSONL session history is streamed with byte cursors so multi-GB
rollouts do not enter memory. OpenCode sessions are read from SQLite with row
cursors and read-only connections. Imported messages are redacted, chunked to
the thread event budget, and written through deterministic ids so a repeated
run cannot duplicate history.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import heapq
import json
import math
import os
import re
import shlex
import sqlite3
import stat
import sys
import tomllib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import unquote, urlsplit, urlunsplit

from .protocol import canonical, now_ms
from .store import ensure_private_dir, read_versioned, write_versioned

IMPORT_STATE_SCHEMA = 1
MAX_CONFIG_BYTES = 1024 * 1024
MAX_SETTINGS_BYTES = 4 * 1024
MAX_MCP_SERVERS = 15
MAX_MCP_PARSE_SERVERS = 1000
MAX_KNOWN_SESSIONS = 20
MAX_SKILLS = 100
MAX_JSONL_LINE_BYTES = 8 * 1024 * 1024
MAX_SKILL_BYTES = 512 * 1024
MAX_CACHE_BYTES = 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
MAX_ANTIGRAVITY_META_BYTES = 4 * 1024 * 1024
MAX_METADATA_READ_BYTES = 4 * 1024 * 1024
MAX_CURSOR_META_ENTRIES = 5000
MAX_CURSOR_META_CACHE_ENTRIES = 5000
MAX_CURSOR_META_WORKSPACES = 2000
ARCHIVE_FINGERPRINT_MIN_BYTES = 8 * 1024 * 1024
FINGERPRINT_BLOCK_BYTES = 256 * 1024
FINGERPRINT_CACHE_SCHEMA = 1
FINGERPRINT_CACHE_MAX_ENTRIES = 32
ALIAS_PENDING: Literal["pending"] = "pending"
ALIAS_MATCH: Literal["match"] = "match"
_UNSET = object()
IMPORT_LIFECYCLE_RESERVE_BYTES = 16 * 1024
MAX_SESSION_FILES = 10_000
MAX_SESSION_SCAN_ENTRIES = 100_000
MAX_OPENCODE_PART_ROWS = 10_000
MAX_IMPORT_CHARS = 200_000
MAX_IMPORT_BYTES = 200_000
MAX_IMPORT_JSON_BYTES = 256 * 1024
MAX_SESSION_MESSAGES = 20_000
DEFAULT_RUN_BYTES = 16 * 1024 * 1024
DEFAULT_RUN_MESSAGES = 2_000
DEFAULT_IMPORT_JOURNAL_BYTES = 512 * 1024 * 1024
JOURNAL_RESERVE_BYTES = 64 * 1024 * 1024
AUTO_IMPORT_INTERVAL_SECONDS = 900
AUTO_IMPORT_CONTINUE_SECONDS = 45
DEFAULT_INCOMPLETE_GRACE_MS = 60 * 60 * 1000
MAX_IMPORT_FILE_RETRIES = 5
MAX_IMPORT_RETRY_BACKOFF_MS = 60 * 60 * 1000
CHECKPOINT_INTERVAL_MS = 250
OPENCODE_DENIED_TABLES = frozenset({"account", "credential", "control_account", "session_share"})
OPENCODE_SESSION_TABLES = ("session", "message", "part", "session_message")
OPENCODE_REQUIRED_COLUMNS = {
    "session": {
        "id",
        "parent_id",
        "title",
        "directory",
        "model",
        "time_created",
        "time_updated",
    },
    "message": {"id", "session_id", "time_created", "time_updated", "data"},
    "part": {
        "id",
        "message_id",
        "session_id",
        "time_created",
        "time_updated",
        "data",
    },
    "session_message": {
        "id",
        "session_id",
        "type",
        "seq",
        "time_created",
        "time_updated",
        "data",
    },
}
SECRET_KEY = re.compile(
    r"(api[_-]?key|access[_-]?key|token|secret|password|credential|signature|authorization|cookie|"
    r"private[_-]?key|bearer|session[_-]?key|(^|[_-])(key|auth)($|[_-]))",
    re.IGNORECASE,
)
SENSITIVE_NAME = re.compile(
    r"(?:^|[^a-z])(?:auth|tokens?|credentials?|secrets?|passwords?|passwds?|passphrases?|private|apikey|keychain|oauth|authorization)(?:[^a-z]|$)"
    r"|(?:^|[^a-z])private[_-]?keys?(?:[^a-z]|$)"
    r"|(?:^|[_-])keys?(?:[_-]|\.|$)"
    r"|id[_-]?(?:rsa|ed25519|dsa|ecdsa)(?:[^a-z]|$)"
    r"|\.env",
    re.IGNORECASE,
)
STATE_TOP_LEVEL = {
    "schema",
    "auto_import",
    "harnesses",
    "suppressed",
    "pending_tombstones",
    "files",
    "last_run",
    "active_run",
    "metadata_scans",
}


def _valid_migration_suppressed(value: Any) -> bool:
    if isinstance(value, list):
        return all(isinstance(item, str) for item in value)
    if not isinstance(value, dict):
        return False
    for key, entry in value.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            return False
        if not isinstance(entry.get("fingerprint", ""), str) or not isinstance(entry.get("mode", ""), str):
            return False
        if "counted" in entry and not isinstance(entry["counted"], bool):
            return False
    return True


def _normalize_migration_suppressed(value: Any) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    if isinstance(value, dict):
        for key, entry in value.items():
            if not isinstance(key, str):
                continue
            if isinstance(entry, dict):
                normalized[key] = {
                    "fingerprint": str(entry.get("fingerprint") or ""),
                    "mode": str(entry.get("mode") or ""),
                    "counted": bool(entry.get("counted", False)),
                }
            else:
                normalized[key] = {"fingerprint": "", "mode": "", "counted": False}
    elif isinstance(value, list):
        for key in value:
            if isinstance(key, str):
                normalized[key] = {"fingerprint": "", "mode": "", "counted": False}
    return normalized


def _valid_metadata_scans(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for harness_id, scan in value.items():
        if not isinstance(harness_id, str) or not isinstance(scan, dict):
            return False
        if set(scan) - {"position", "warmed", "entries"}:
            return False
        if not isinstance(scan.get("position", ""), str):
            return False
        if not isinstance(scan.get("warmed", False), bool):
            return False
        entries = scan.get("entries", {})
        if not isinstance(entries, dict):
            return False
        for key, cached in entries.items():
            if not isinstance(key, str) or not isinstance(cached, dict):
                return False
            if set(cached) - {"mtime_ns", "size", "entry"}:
                return False
            if not isinstance(cached.get("mtime_ns"), int) or isinstance(cached.get("mtime_ns"), bool):
                return False
            if not isinstance(cached.get("size"), int) or isinstance(cached.get("size"), bool):
                return False
            if not isinstance(cached.get("entry"), dict):
                return False
    return True


STATE_FILE_FIELDS = {
    "source",
    "session_id",
    "group_id",
    "source_file",
    "thread_id",
    "path",
    "project",
    "branch",
    "model",
    "title",
    "source_ts",
    "offset",
    "size",
    "mtime_ms",
    "mtime_ns",
    "ctime_ns",
    "offset_sha256",
    "messages",
    "parts",
    "skipped",
    "complete",
    "truncated",
    "incomplete_since_ms",
    "abandoned",
    "skip_line",
    "skip_dispatch",
    "updated_at_ms",
    "error",
    "retry_after_ms",
    "retry_count",
    "first_error_ms",
    "source_revision",
    "scan_excluded",
    "source_mode",
    "scan_offset",
    "migration_from",
    "migration_fingerprints",
    "migration_suppressed",
    "message_cap",
    "scan_importable",
    "scan_malformed",
    "scan_error_skips",
    "import_importable",
}
STATE_FILE_REQUIRED = {
    "source",
    "session_id",
    "group_id",
    "source_file",
    "thread_id",
    "path",
    "project",
    "branch",
    "model",
    "title",
    "source_ts",
    "offset",
    "size",
    "mtime_ms",
    "messages",
    "parts",
    "skipped",
    "complete",
    "truncated",
    "incomplete_since_ms",
    "abandoned",
    "updated_at_ms",
    "scan_importable",
    "scan_malformed",
    "scan_error_skips",
    "import_importable",
}
STATE_LAST_RUN_FIELDS = {
    "status",
    "trigger",
    "started_at_ms",
    "finished_at_ms",
    "duration_ms",
    "configs",
    "sessions",
    "journal_bytes",
    "journal_bytes_added",
    "auto_import",
    "has_more",
    "budget_blocked",
    "error",
    "audit_error",
    "next_retry_at_ms",
    "pending_harnesses",
}
VALUE_CONTAINER_KEYS = {"env", "environment", "headers", "http_headers", "env_http_headers"}


def _clean_json(value: Any) -> Any:
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_clean_json(item) for item in value]
    if isinstance(value, dict):
        return {_clean_json(key): _clean_json(item) for key, item in value.items()}
    return value


def _strip_jsonc(text: str) -> str:
    """Remove JSONC comments and trailing commas without touching strings."""
    without_comments: list[str] = []
    index = 0
    in_string = False
    escape = False
    while index < len(text):
        char = text[index]
        if in_string:
            without_comments.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            without_comments.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < len(text) and text[index + 1] == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        if char == "/" and index + 1 < len(text) and text[index + 1] == "*":
            index += 2
            while index + 1 < len(text) and text[index : index + 2] != "*/":
                index += 1
            index = min(len(text), index + 2)
            continue
        without_comments.append(char)
        index += 1
    result: list[str] = []
    index = 0
    in_string = False
    escape = False
    while index < len(without_comments):
        char = without_comments[index]
        if in_string:
            result.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == ",":
            lookahead = index + 1
            while lookahead < len(without_comments) and without_comments[lookahead].isspace():
                lookahead += 1
            if lookahead < len(without_comments) and without_comments[lookahead] in "}]":
                index += 1
                continue
        result.append(char)
        index += 1
    return "".join(result)


def _loads_json_config(raw: bytes, *, jsonc: bool) -> Any:
    text = raw.decode("utf-8", errors="replace")
    return json.loads(_strip_jsonc(text) if jsonc else text)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identity_hash(text: str) -> str:
    return _sha256(text.encode("utf-8", "surrogatepass"))


def _bounded_id(raw: Any, limit: int = 200) -> str:
    text = str(raw)
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        return f"sha256-{_identity_hash(text)}"
    if len(text) <= limit:
        return text
    return f"sha256-{_sha256(encoded)}"


def _sha256_file(path: Path, limit: int = MAX_CONFIG_BYTES) -> str | None:
    digest = hashlib.sha256()
    remaining = limit
    try:
        with path.open("rb") as handle:
            while remaining > 0:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                digest.update(chunk)
                remaining -= len(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _is_plain_file(path: Path) -> bool:
    """Accept a regular file, rejecting a symlink at the file itself."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        return path.resolve() == path.parent.resolve() / path.name
    except OSError:
        return False


def _looks_sensitive_name(name: str) -> bool:
    return bool(SENSITIVE_NAME.search(name))


def _windows_change_time_token(path: Path) -> int | None:
    """Return the NTFS change time, or None when it is unavailable."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes
    except (ImportError, OSError):
        return None
    if not hasattr(ctypes, "WinDLL"):
        return None

    class FileBasicInfo(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_longlong),
            ("LastAccessTime", ctypes.c_longlong),
            ("LastWriteTime", ctypes.c_longlong),
            ("ChangeTime", ctypes.c_longlong),
            ("FileAttributes", wintypes.DWORD),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_information = kernel32.GetFileInformationByHandleEx
        get_information.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        get_information.restype = wintypes.BOOL
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            handle = msvcrt.get_osfhandle(descriptor)
            info = FileBasicInfo()
            if not get_information(handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
                return None
        finally:
            os.close(descriptor)
    except (OSError, ValueError, ctypes.ArgumentError):
        return None
    token = int(info.ChangeTime)
    return token if token > 0 else None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _read_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as handle:
        return handle.read(limit)


def _safe_child(path: Path, root: Path) -> bool:
    """Return True when path resolves inside root and is a regular file."""
    try:
        if not path.is_file():
            return False
        resolved = path.resolve()
        root_resolved = root.resolve()
    except OSError:
        return False
    return resolved == root_resolved or root_resolved in resolved.parents


def _safe_dir(path: Path, root: Path) -> bool:
    try:
        if not path.is_dir():
            return False
        resolved = path.resolve()
        root_resolved = root.resolve()
    except OSError:
        return False
    return resolved == root_resolved or root_resolved in resolved.parents


def _bounded_dir_entries(path: Path, limit: int, after: str = "", inclusive: bool = False) -> list[Path]:
    if limit <= 0:
        return []
    try:
        with os.scandir(path) as entries:
            selected = heapq.nsmallest(
                limit,
                (
                    (entry.name, entry.path)
                    for entry in entries
                    if entry.name > after or (inclusive and entry.name == after)
                ),
                key=lambda item: item[0],
            )
    except OSError:
        return []
    return [Path(item[1]) for item in selected]


def _frontmatter(path: Path) -> dict[str, str]:
    try:
        text = _read_bounded(path, MAX_SKILL_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return {}
    if not text.startswith("---"):
        return {}
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}
    result: dict[str, str] = {}
    for line in parts[1].splitlines():
        match = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if match:
            result[match.group(1)] = match.group(2).strip().strip('"')
    return result


def _safe_url(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https", "ws", "wss"):
        return None
    host = parts.hostname or ""
    try:
        port = parts.port
    except ValueError:
        port = None
    if port:
        host = f"{host}:{port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _redact_command_string(raw: str, redactor) -> str:
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()
    return shlex.join(_redact_args(tokens, redactor)) if tokens else ""


def _sanitize(value: Any, redactor, key: str = "") -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for raw_key, item in value.items():
            name = str(raw_key)
            lowered = name.lower()
            if lowered in VALUE_CONTAINER_KEYS and isinstance(item, dict):
                result[name] = sorted(str(child) for child in item)
            elif lowered in {"args", "command"} and isinstance(item, list):
                result[name] = _redact_args([str(child) for child in item[:64]], redactor)
            elif lowered in {"args", "command"} and isinstance(item, str):
                result[name] = _clean_json(_redact_command_string(item, redactor))
            elif SECRET_KEY.search(lowered):
                result[name] = "[REDACTED]"
            else:
                result[name] = _sanitize(item, redactor, lowered)
        return result
    if isinstance(value, list):
        return [_sanitize(item, redactor, key) for item in value[:200]]
    if isinstance(value, str):
        text = str(redactor.text(value))
        if text.startswith(("http://", "https://", "ws://", "wss://")):
            safe = _safe_url(text)
            if safe:
                return _clean_json(safe[:4000])
        return _clean_json(text[:4000])
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:200]


def _redact_args(args: list[str], redactor) -> list[str]:
    result: list[str] = []
    redact_next = False
    flag = re.compile(
        r"--?[A-Za-z0-9_-]*(?:api[_-]?key|key|token|secret|password|credential|auth|sig|signature|cookie|bearer)"
        r"[A-Za-z0-9_-]*",
        re.IGNORECASE,
    )
    assignment = re.compile(
        r"^(--?[A-Za-z0-9_-]*(?:api[_-]?key|key|token|secret|password|credential|auth|sig|signature|cookie|bearer)"
        r"[A-Za-z0-9_-]*=)(.*)$",
        re.IGNORECASE,
    )
    for raw in args:
        text = str(redactor.text(raw))[:300]
        if redact_next:
            result.append("[REDACTED]")
            redact_next = False
            continue
        if flag.fullmatch(text):
            result.append(text)
            redact_next = True
            continue
        match = assignment.match(text)
        if match:
            result.append(f"{match.group(1)}[REDACTED]")
            continue
        result.append(text)
    return result


def _cap_settings(value: Any) -> Any:
    encoded = canonical(value)
    if len(encoded.encode("utf-8")) <= MAX_SETTINGS_BYTES:
        return value
    digest = _sha256(encoded.encode("utf-8"))
    keys = sorted(str(key)[:200] for key in value)[:100] if isinstance(value, dict) else []
    result = {"truncated": True, "sha256": digest, "keys": keys}
    while keys and len(canonical(result).encode("utf-8")) > MAX_SETTINGS_BYTES:
        keys = keys[: max(0, len(keys) // 2)]
        result["keys"] = keys
    if len(canonical(result).encode("utf-8")) > MAX_SETTINGS_BYTES:
        return {"truncated": True, "sha256": digest}
    return result


def _safe_settings(value: Any, redactor) -> Any:
    try:
        return _cap_settings(_sanitize(value, redactor))
    except (RecursionError, ValueError, TypeError):
        return {"parse_error": "unsupported settings structure"}


def _mcp_server(name: str, raw: Any, source: Path, redactor) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    command = raw.get("command")
    if isinstance(command, list):
        argv = [str(part) for part in command[:64]]
        command_text = argv[0] if argv else ""
        args = argv[1:]
    else:
        command_text = ""
        if isinstance(command, str) and command:
            command_text = _redact_command_string(command, redactor)
        args = [str(part) for part in raw.get("args", [])[:64]] if isinstance(raw.get("args"), list) else []
    url = _safe_url(raw.get("url") or raw.get("serverUrl") or raw.get("httpUrl"))
    env = raw.get("env") if isinstance(raw.get("env"), dict) else raw.get("environment")
    headers = raw.get("headers") if isinstance(raw.get("headers"), dict) else raw.get("http_headers")
    transport = "stdio" if command_text else "http" if url else "unknown"
    return {
        "name": _clean_json(str(name)[:200]),
        "source": _clean_json(str(source)[:500]),
        "transport": transport,
        "command": _clean_json(str(redactor.text(command_text))[:500]),
        "args": _clean_json(_redact_args([str(part) for part in args[:8]], redactor)),
        "url": _clean_json(str(redactor.text(url))[:1000]) if url else None,
        "env_keys": sorted(_clean_json(str(key))[:100] for key in env)[:20] if isinstance(env, dict) else [],
        "header_keys": sorted(_clean_json(str(key))[:100] for key in headers)[:20] if isinstance(headers, dict) else [],
        "disabled": bool(raw.get("disabled", False)),
    }


def _mcp_servers(
    raw: Any,
    source: Path,
    redactor,
    limit: int = MAX_MCP_PARSE_SERVERS,
) -> tuple[list[dict[str, Any]], int, int]:
    if not isinstance(raw, dict):
        return [], 0, 0
    servers = raw.get("mcpServers")
    if not isinstance(servers, dict):
        servers = raw.get("mcp_servers")
    if not isinstance(servers, dict):
        servers = raw.get("mcp")
    if not isinstance(servers, dict):
        return [], 0, 0
    items = list(servers.items())
    examined = min(len(items), max(0, limit))
    result = []
    for name, config in items[:examined]:
        entry = _mcp_server(str(name), config, source, redactor)
        if entry is not None:
            result.append(entry)
    return result, examined, len(items) - examined


def _json_char_bytes(char: str) -> int:
    code = ord(char)
    if char in ('"', "\\"):
        return 2
    if code < 0x20:
        return 2 if char in "\b\t\n\f\r" else 6
    return len(char.encode("utf-8"))


def _chunk_text(text: str) -> list[str]:
    """Split text without breaking code points or the serialized thread budget."""
    chunks: list[str] = []
    buffer: list[str] = []
    chars = 0
    encoded_bytes = 0
    json_bytes = 0
    for char in text:
        size = len(char.encode("utf-8"))
        json_size = _json_char_bytes(char)
        if buffer and (
            chars + 1 > MAX_IMPORT_CHARS
            or encoded_bytes + size > MAX_IMPORT_BYTES
            or json_bytes + json_size > MAX_IMPORT_JSON_BYTES
        ):
            chunks.append("".join(buffer))
            buffer = []
            chars = 0
            encoded_bytes = 0
            json_bytes = 0
        buffer.append(char)
        chars += 1
        encoded_bytes += size
        json_bytes += json_size
    if buffer:
        chunks.append("".join(buffer))
    return chunks


def _parse_timestamp(raw: Any) -> int | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if raw != raw or raw in (float("inf"), float("-inf")):
            return None
        value = int(raw)
        value = value if value > 10_000_000_000 else value * 1000
        return max(0, value)
    if isinstance(raw, str) and raw:
        text = raw.strip()
        try:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            from datetime import datetime

            return max(0, int(datetime.fromisoformat(text).timestamp() * 1000))
        except (ValueError, OverflowError, OSError):
            return None
    return None


def _timestamp_ms(raw: Any, fallback: int) -> int:
    value = _parse_timestamp(raw)
    return max(0, int(fallback)) if value is None else value


@dataclass(frozen=True)
class HarnessSpec:
    id: str
    name: str
    roots: tuple[str, ...]
    session_globs: tuple[str, ...] = ()
    config_files: tuple[str, ...] = ()
    skill_roots: tuple[str, ...] = ()
    instruction_files: tuple[str, ...] = ()
    sessions_supported: bool = False
    session_note: str = ""
    session_cache: str = ""
    session_db: str = ""


class HarnessImportManager:
    def __init__(
        self,
        *,
        data_dir: Path,
        home: Path,
        thread_store,
        events,
        redactor,
        emit,
        auto_import: bool = True,
        auto_import_ready=None,
        run_budget_bytes: int | None = None,
        run_budget_messages: int | None = None,
        journal_budget_bytes: int | None = None,
        max_session_messages: int | None = None,
        incomplete_grace_ms: int | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.home = home
        self.thread_store = thread_store
        self.events = events
        self.redactor = redactor
        self.emit = emit
        self.auto_import_ready = auto_import_ready
        self.state_path = data_dir / "state.json"
        self.suppression_path = data_dir / "suppression.json"
        self.inventory_path = data_dir / "inventory.json"
        self.fingerprint_cache_path = data_dir / "fingerprints.json"
        self.checkpoint_interval_ms = CHECKPOINT_INTERVAL_MS
        self._last_checkpoint_ms = 0
        self._last_session_scan_complete: dict[str, bool] = {}
        self._last_session_scan_truncated: dict[str, bool] = {}
        self._last_session_scan_limited: dict[str, bool] = {}
        self._last_session_scan_security_excluded: dict[str, bool] = {}
        self._fingerprint_blocks = self._load_fingerprint_blocks()
        ensure_private_dir(data_dir)
        self.run_budget_bytes = (
            run_budget_bytes
            if run_budget_bytes is not None
            else self._env_int("OPENBROWSER_BROKER_IMPORT_RUN_BYTES", DEFAULT_RUN_BYTES)
        )
        self.run_budget_messages = (
            run_budget_messages
            if run_budget_messages is not None
            else self._env_int("OPENBROWSER_BROKER_IMPORT_RUN_MESSAGES", DEFAULT_RUN_MESSAGES)
        )
        self.journal_budget_bytes = (
            journal_budget_bytes
            if journal_budget_bytes is not None
            else self._env_int("OPENBROWSER_BROKER_IMPORT_MAX_JOURNAL_BYTES", DEFAULT_IMPORT_JOURNAL_BYTES)
        )
        self.max_session_messages = (
            max_session_messages
            if max_session_messages is not None
            else self._env_int("OPENBROWSER_BROKER_IMPORT_MAX_SESSION_MESSAGES", MAX_SESSION_MESSAGES)
        )
        self.incomplete_grace_ms = (
            incomplete_grace_ms
            if incomplete_grace_ms is not None
            else self._env_int("OPENBROWSER_BROKER_IMPORT_INCOMPLETE_GRACE_MS", DEFAULT_INCOMPLETE_GRACE_MS)
        )
        self._lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.running = False
        self.last_error: str | None = None
        self.state_error: str | None = None
        self.state = self._load_state(auto_import)
        self._run_started_bytes = 0
        self._run_messages = 0
        self._run_bytes = 0
        self._run_read_bytes = 0
        self._run_metadata_bytes = 0
        self._metadata_deferred = False
        self._has_more = False
        self._budget_blocked = False
        self._antigravity_meta_cache: dict[str, tuple[dict[str, dict[str, str]], int]] = {}
        self._cursor_meta_cache: dict[str, dict[str, Any]] | None = None

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            return default
        return max(0, value)

    @staticmethod
    def _env_auto_value(value: bool) -> bool:
        raw = os.environ.get("OPENBROWSER_BROKER_AUTO_IMPORT")
        if raw is None:
            return value
        return raw.strip().lower() not in ("0", "false", "no")

    def _fail_closed_state(
        self,
        suppressed: dict[str, int] | None = None,
        pending_tombstones: list[str] | None = None,
    ) -> dict[str, Any]:
        recovered_suppressed = {spec.id: now_ms() for spec in self.specs()}
        for key, value in (suppressed or {}).items():
            recovered_suppressed[key] = max(int(value), int(recovered_suppressed.get(key, 0)))
        return {
            "schema": IMPORT_STATE_SCHEMA,
            "auto_import": False,
            "harnesses": {},
            "suppressed": recovered_suppressed,
            "pending_tombstones": list(pending_tombstones or []),
            "files": {},
            "last_run": None,
            "active_run": None,
            "metadata_scans": {},
        }

    def _read_suppression(self) -> tuple[dict[str, int], list[str], str | None]:
        if not self.suppression_path.exists():
            return {}, [], None
        try:
            _, data = read_versioned(self.suppression_path)
            if not isinstance(data, dict):
                raise ValueError("suppression state is not an object")
            suppressed = data.get("suppressed")
            pending = data.get("pending_tombstones")
            if not isinstance(suppressed, dict) or not isinstance(pending, list):
                raise ValueError("suppression state is invalid")
            clean_suppressed: dict[str, int] = {}
            for key, value in suppressed.items():
                if not isinstance(key, str) or not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError("suppression entry is invalid")
                clean_suppressed[key] = int(value)
            if any(not isinstance(value, str) for value in pending):
                raise ValueError("suppression tombstone is invalid")
            return clean_suppressed, list(pending), None
        except Exception as error:
            return {}, [], str(error)[:500]

    def _save_suppression(self) -> None:
        write_versioned(
            self.suppression_path,
            {
                "suppressed": self.state["suppressed"],
                "pending_tombstones": self.state["pending_tombstones"],
            },
        )

    def _save_purge_suppression(self, targets: set[str], pending: set[str]) -> None:
        suppressed_file, pending_file, error = self._read_suppression()
        stamp = now_ms()
        if error is not None:
            suppressed_file = {spec.id: int(self.state["suppressed"].get(spec.id) or stamp) for spec in self.specs()}
            pending_file = list(self.state["pending_tombstones"])
        merged = dict(suppressed_file)
        for source in targets:
            merged[source] = int(self.state["suppressed"].get(source) or stamp)
        preserved_pending = set(pending_file) - set(targets)
        write_versioned(
            self.suppression_path,
            {
                "suppressed": merged,
                "pending_tombstones": sorted(set(pending) | preserved_pending),
            },
        )

    def _state_error_text(self, error: object) -> str:
        return _clean_json(str(self.redactor.text(str(error)))[:500])

    def _load_state(self, auto_import: bool) -> dict[str, Any]:
        suppressed_file, pending_file, suppression_error = self._read_suppression()
        if suppression_error is not None:
            self.state_error = self._state_error_text(f"suppression state is unavailable: {suppression_error}")
            return self._fail_closed_state()
        exists = self.state_path.exists()
        try:
            _, data = read_versioned(self.state_path)
            if not exists:
                if suppressed_file or pending_file:
                    return {
                        "schema": IMPORT_STATE_SCHEMA,
                        "auto_import": self._env_auto_value(False),
                        "harnesses": {},
                        "suppressed": suppressed_file,
                        "pending_tombstones": pending_file,
                        "files": {},
                        "last_run": None,
                        "active_run": None,
                        "metadata_scans": {},
                    }
                return {
                    "schema": IMPORT_STATE_SCHEMA,
                    "auto_import": self._env_auto_value(bool(auto_import)),
                    "harnesses": {},
                    "suppressed": {},
                    "pending_tombstones": [],
                    "files": {},
                    "last_run": None,
                    "active_run": None,
                    "metadata_scans": {},
                }
            if not isinstance(data, dict):
                raise ValueError("import state is not an object")
            unknown = set(data) - STATE_TOP_LEVEL
            if unknown:
                raise ValueError(f"import state has unknown field {sorted(unknown)[0]}")
            required = {
                "schema",
                "auto_import",
                "harnesses",
                "suppressed",
                "pending_tombstones",
                "files",
                "last_run",
                "active_run",
            }
            missing = required - set(data)
            if missing:
                raise ValueError(f"import state is missing field {sorted(missing)[0]}")
            schema = data.get("schema")
            if not isinstance(schema, int) or isinstance(schema, bool) or schema != IMPORT_STATE_SCHEMA:
                raise ValueError("import state schema is invalid")
            for key in ("files", "harnesses", "suppressed"):
                if not isinstance(data[key], dict):
                    raise ValueError(f"import state field {key} is invalid")
            if not isinstance(data["pending_tombstones"], list):
                raise ValueError("import state field pending_tombstones is invalid")
            if not isinstance(data["auto_import"], bool):
                raise ValueError("import state field auto_import is invalid")
            if data["last_run"] is not None and not isinstance(data["last_run"], dict):
                raise ValueError("import state field last_run is invalid")
            if not _valid_metadata_scans(data.get("metadata_scans", {})):
                raise ValueError("import state field metadata_scans is invalid")
            active_run = data["active_run"]
            if active_run is not None:
                if not isinstance(active_run, dict) or set(active_run) != {"started_at_ms", "trigger"}:
                    raise ValueError("import state active_run is invalid")
                if (
                    not isinstance(active_run["started_at_ms"], int)
                    or isinstance(active_run["started_at_ms"], bool)
                    or active_run["started_at_ms"] < 0
                    or not isinstance(active_run["trigger"], str)
                ):
                    raise ValueError("import state active_run is invalid")
            for key, value in data["files"].items():
                if not isinstance(key, str) or not isinstance(value, dict):
                    raise ValueError("import state file record is invalid")
                unknown = set(value) - STATE_FILE_FIELDS
                if unknown:
                    raise ValueError(f"import state file has unknown field {sorted(unknown)[0]}")
                missing_file = STATE_FILE_REQUIRED - set(value)
                if missing_file:
                    raise ValueError(f"import state file is missing field {sorted(missing_file)[0]}")
                for field in (
                    "offset",
                    "size",
                    "messages",
                    "parts",
                    "skipped",
                    "updated_at_ms",
                    "mtime_ms",
                    "mtime_ns",
                    "ctime_ns",
                    "retry_count",
                ):
                    if field in value and (
                        not isinstance(value[field], int) or isinstance(value[field], bool) or value[field] < 0
                    ):
                        raise ValueError(f"import state file {field} is invalid")
                if (
                    "offset_sha256" in value
                    and value["offset_sha256"] is not None
                    and not isinstance(value["offset_sha256"], str)
                ):
                    raise ValueError("import state file offset_sha256 is invalid")
                for field in ("source_ts", "retry_after_ms", "first_error_ms"):
                    if (
                        field in value
                        and value[field] is not None
                        and (not isinstance(value[field], int) or isinstance(value[field], bool) or value[field] < 0)
                    ):
                        raise ValueError(f"import state file {field} is invalid")
                for field in (
                    "source",
                    "session_id",
                    "group_id",
                    "source_file",
                    "path",
                    "project",
                    "branch",
                    "model",
                    "title",
                ):
                    if not isinstance(value[field], str):
                        raise ValueError(f"import state file {field} is invalid")
                if value["thread_id"] is not None and not isinstance(value["thread_id"], str):
                    raise ValueError("import state file thread_id is invalid")
                if (
                    "source_revision" in value
                    and value["source_revision"] is not None
                    and not isinstance(value["source_revision"], str)
                ):
                    raise ValueError("import state file source_revision is invalid")
                if (
                    "source_mode" in value
                    and value["source_mode"] is not None
                    and not isinstance(value["source_mode"], str)
                ):
                    raise ValueError("import state file source_mode is invalid")
                if "scan_offset" in value and (
                    not isinstance(value["scan_offset"], int)
                    or isinstance(value["scan_offset"], bool)
                    or value["scan_offset"] < 0
                ):
                    raise ValueError("import state file scan_offset is invalid")
                for field in ("scan_importable", "scan_malformed", "scan_error_skips", "import_importable"):
                    if field in value and (
                        not isinstance(value[field], int) or isinstance(value[field], bool) or value[field] < 0
                    ):
                        raise ValueError(f"import state file {field} is invalid")
                if "migration_from" in value and not isinstance(value["migration_from"], str):
                    raise ValueError("import state file migration_from is invalid")
                if "migration_fingerprints" in value and (
                    not isinstance(value["migration_fingerprints"], dict)
                    or any(
                        not isinstance(key, str) or not isinstance(count, int) or isinstance(count, bool) or count < 0
                        for key, count in value["migration_fingerprints"].items()
                    )
                ):
                    raise ValueError("import state file migration_fingerprints is invalid")
                if "migration_suppressed" in value and not _valid_migration_suppressed(value["migration_suppressed"]):
                    raise ValueError("import state file migration_suppressed is invalid")
                if (
                    "message_cap" in value
                    and value["message_cap"] is not None
                    and (
                        not isinstance(value["message_cap"], int)
                        or isinstance(value["message_cap"], bool)
                        or value["message_cap"] < 0
                    )
                ):
                    raise ValueError("import state file message_cap is invalid")
                for field in ("complete", "truncated", "abandoned", "skip_line", "skip_dispatch", "scan_excluded"):
                    if field in value and not isinstance(value[field], bool):
                        raise ValueError(f"import state file {field} is invalid")
                if value["incomplete_since_ms"] is not None and (
                    not isinstance(value["incomplete_since_ms"], int)
                    or isinstance(value["incomplete_since_ms"], bool)
                    or value["incomplete_since_ms"] < 0
                ):
                    raise ValueError("import state file incomplete_since_ms is invalid")
            for key, value in data["harnesses"].items():
                if not isinstance(key, str) or not isinstance(value, bool):
                    raise ValueError("import state harness entry is invalid")
            for key, value in data["suppressed"].items():
                if not isinstance(key, str) or not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError("import state suppression entry is invalid")
            for value in data["pending_tombstones"]:
                if not isinstance(value, str):
                    raise ValueError("import state tombstone entry is invalid")
            last_run = data["last_run"]
            if isinstance(last_run, dict):
                unknown = set(last_run) - STATE_LAST_RUN_FIELDS
                if unknown:
                    raise ValueError(f"import state last_run has unknown field {sorted(unknown)[0]}")
                for field in ("status", "trigger", "started_at_ms"):
                    if field not in last_run:
                        raise ValueError(f"import state last_run is missing {field}")
                if last_run["status"] not in {"completed", "paused_budget", "checkpointed", "failed"}:
                    raise ValueError("import state last_run status is invalid")
                if not isinstance(last_run["trigger"], str):
                    raise ValueError("import state last_run trigger is invalid")
                for field in (
                    "started_at_ms",
                    "finished_at_ms",
                    "duration_ms",
                    "journal_bytes",
                    "journal_bytes_added",
                ):
                    if field in last_run and (
                        not isinstance(last_run[field], int) or isinstance(last_run[field], bool) or last_run[field] < 0
                    ):
                        raise ValueError(f"import state last_run {field} is invalid")
                if last_run.get("next_retry_at_ms") is not None and (
                    not isinstance(last_run["next_retry_at_ms"], int)
                    or isinstance(last_run["next_retry_at_ms"], bool)
                    or last_run["next_retry_at_ms"] < 0
                ):
                    raise ValueError("import state last_run next_retry_at_ms is invalid")
                for field in ("auto_import", "has_more", "budget_blocked"):
                    if field in last_run and not isinstance(last_run[field], bool):
                        raise ValueError(f"import state last_run {field} is invalid")
                for field in ("error", "audit_error"):
                    if field in last_run and not isinstance(last_run[field], str):
                        raise ValueError(f"import state last_run {field} is invalid")
                for field in ("sessions", "configs"):
                    if field in last_run and not isinstance(last_run[field], dict):
                        raise ValueError(f"import state last_run {field} is invalid")
                if "pending_harnesses" in last_run and (
                    not isinstance(last_run["pending_harnesses"], list)
                    or any(not isinstance(value, str) for value in last_run["pending_harnesses"])
                ):
                    raise ValueError("import state last_run pending_harnesses is invalid")
            suppressed = dict(data["suppressed"])
            for key, value in suppressed_file.items():
                suppressed[key] = max(int(value), int(suppressed.get(key, 0)))
            pending = sorted(set(data["pending_tombstones"]) | set(pending_file))
            result = {
                "schema": IMPORT_STATE_SCHEMA,
                "auto_import": bool(data["auto_import"]),
                "harnesses": {str(key): bool(value) for key, value in data["harnesses"].items()},
                "suppressed": {str(key): int(value) for key, value in suppressed.items() if isinstance(value, int)},
                "pending_tombstones": pending,
                "files": {str(key): value for key, value in data["files"].items() if isinstance(value, dict)},
                "last_run": last_run,
                "active_run": active_run,
                "metadata_scans": data.get("metadata_scans", {}),
            }
            if active_run is not None:
                result["last_run"] = {
                    "status": "failed",
                    "trigger": active_run["trigger"],
                    "started_at_ms": active_run["started_at_ms"],
                    "finished_at_ms": now_ms(),
                    "error": "import interrupted",
                }
            all_harnesses = {spec.id for spec in self.specs()}
            if all_harnesses and all_harnesses <= set(suppressed_file):
                result["auto_import"] = False
            else:
                result["auto_import"] = self._env_auto_value(bool(result["auto_import"]))
            return result
        except Exception as error:
            self.state_error = self._state_error_text(error)
            return self._fail_closed_state(suppressed_file, pending_file)

    def _ensure_state_writable(self) -> None:
        if self.state_error is not None:
            raise RuntimeError(f"import state is unavailable: {self.state_error}")

    def _save_state(self) -> None:
        write_versioned(
            self.state_path,
            {
                "schema": IMPORT_STATE_SCHEMA,
                "auto_import": self.state["auto_import"],
                "harnesses": self.state["harnesses"],
                "suppressed": self.state["suppressed"],
                "pending_tombstones": self.state["pending_tombstones"],
                "files": self.state["files"],
                "last_run": self.state["last_run"],
                "active_run": self.state.get("active_run"),
                "metadata_scans": self.state.get("metadata_scans", {}),
            },
        )

    def _checkpoint(self, *, force: bool = False) -> None:
        current = now_ms()
        if force or current - self._last_checkpoint_ms >= self.checkpoint_interval_ms:
            self._save_state()
            self._last_checkpoint_ms = current

    def specs(self) -> list[HarnessSpec]:
        return [
            HarnessSpec(
                id="codex",
                name="Codex",
                roots=(".codex",),
                session_globs=(".codex/sessions/**/*.jsonl", ".codex/archived_sessions/**/*.jsonl"),
                config_files=(".codex/config.toml",),
                skill_roots=(".codex/skills",),
                instruction_files=(".codex/AGENTS.md",),
                sessions_supported=True,
            ),
            HarnessSpec(
                id="claude-code",
                name="Claude Code",
                roots=(".claude", ".claude.json"),
                session_globs=(".claude/projects/**/*.jsonl",),
                config_files=(".claude.json", ".claude/settings.json", ".claude/settings.local.json"),
                skill_roots=(".claude/skills",),
                instruction_files=(".claude/CLAUDE.md",),
                sessions_supported=True,
            ),
            HarnessSpec(
                id="antigravity",
                name="Antigravity",
                roots=(".gemini/config", ".gemini/antigravity-cli", ".gemini/antigravity", ".gemini/antigravity-ide"),
                session_globs=(
                    ".gemini/antigravity-cli/brain/**/*.jsonl",
                    ".gemini/antigravity-ide/brain/**/*.jsonl",
                    ".gemini/antigravity/brain/**/*.jsonl",
                ),
                config_files=(
                    ".gemini/config/mcp_config.json",
                    ".gemini/antigravity-cli/settings.json",
                    ".gemini/settings.json",
                ),
                skill_roots=(".gemini/config/skills",),
                instruction_files=(".gemini/GEMINI.md",),
                sessions_supported=True,
                session_note=(
                    "Imports local Antigravity transcript_full.jsonl or transcript.jsonl sessions. "
                    "Chunk-only transcripts are not imported."
                ),
                session_cache=".gemini/antigravity-cli/cache/last_conversations.json",
            ),
            HarnessSpec(
                id="cursor",
                name="Cursor",
                roots=(".cursor",),
                session_globs=(".cursor/projects/**/*.jsonl",),
                config_files=(".cursor/mcp.json", ".cursor/cli-config.json"),
                skill_roots=(".cursor/skills",),
                sessions_supported=True,
                session_note=(
                    "Imports local Cursor agent-transcripts JSONL sessions. "
                    "Cursor ACP store.db conversations are not imported."
                ),
            ),
            HarnessSpec(
                id="opencode",
                name="OpenCode",
                roots=(".config/opencode", ".local/share/opencode"),
                config_files=(
                    ".config/opencode/opencode.json",
                    ".config/opencode/opencode.jsonc",
                ),
                skill_roots=(".config/opencode/skills", ".config/opencode/skill"),
                sessions_supported=True,
                session_note="Imports sessions from the local OpenCode database.",
                session_db=".local/share/opencode/opencode.db",
            ),
        ]

    def _path(self, relative: str) -> Path:
        return self.home / relative

    def _stable_id(self, value: Any) -> str:
        text = str(value)
        try:
            encoded = text.encode("utf-8")
        except UnicodeEncodeError:
            return f"sha256-{_identity_hash(text)}"
        if self.redactor.text(text) == text:
            return text
        return f"sha256-{_sha256(encoded)}"

    def _file_key(self, spec: HarnessSpec, path: Path) -> str:
        return f"{spec.id}:{self._stable_id(_bounded_id(str(path)))}"

    @staticmethod
    def _offset_fingerprint(path: Path, offset: int, window: int = 65536) -> tuple[str | None, int]:
        if offset <= 0:
            return _sha256(b""), 0
        try:
            with path.open("rb") as handle:
                if offset <= window * 2:
                    data = handle.read(offset)
                    return _sha256(data), len(data)
                head = handle.read(window)
                handle.seek(offset - window)
                tail = handle.read(window)
                payload = head + b"\0" + tail + b"\0" + str(offset).encode("ascii")
                return _sha256(payload), len(head) + len(tail)
        except OSError:
            return None, 0

    def _load_fingerprint_blocks(self) -> dict[str, dict[str, Any]]:
        try:
            _, data = read_versioned(self.fingerprint_cache_path)
        except (OSError, RuntimeError, ValueError):
            return {}
        if not isinstance(data, dict) or data.get("schema") != FINGERPRINT_CACHE_SCHEMA:
            return {}
        entries = data.get("entries")
        if not isinstance(entries, dict):
            return {}
        loaded: dict[str, dict[str, Any]] = {}
        for key, value in entries.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            signature = value.get("signature")
            blocks = value.get("blocks")
            partial = value.get("partial", "")
            complete = value.get("complete")
            digest = value.get("digest")
            if (
                not isinstance(signature, list)
                or len(signature) != 3
                or any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in signature)
                or not isinstance(blocks, list)
                or any(not isinstance(item, str) for item in blocks)
                or not isinstance(partial, str)
                or not isinstance(complete, bool)
                or (digest is not None and not isinstance(digest, str))
            ):
                continue
            try:
                bytes.fromhex(partial)
                for block in blocks:
                    bytes.fromhex(block)
            except ValueError:
                continue
            loaded[key] = {
                "signature": signature,
                "blocks": blocks,
                "partial": partial,
                "complete": complete,
                "digest": digest,
            }
        return loaded

    def _save_fingerprint_blocks(self) -> None:
        entries = dict(list(self._fingerprint_blocks.items())[-FINGERPRINT_CACHE_MAX_ENTRIES:])
        self._fingerprint_blocks = entries
        try:
            write_versioned(
                self.fingerprint_cache_path,
                {"schema": FINGERPRINT_CACHE_SCHEMA, "entries": entries},
            )
        except (OSError, RuntimeError, ValueError):
            return

    @staticmethod
    def _fingerprint_change_token(path: Path, stat_result) -> tuple[int, bool]:
        if os.name != "nt":
            return max(0, int(stat_result.st_ctime_ns)), True
        token = _windows_change_time_token(path)
        if token is None:
            return 0, False
        return token, True

    def _fingerprint_resumable(self, path: Path, allowance: int) -> tuple[str | None, int, bool]:
        """Hash a file in bounded blocks, persisting progress across runs."""
        try:
            before = path.stat()
        except OSError:
            return None, 0, True
        size = int(before.st_size)
        change_token, cacheable = self._fingerprint_change_token(path, before)
        signature = [size, max(0, int(before.st_mtime_ns)), change_token]
        key = str(path)
        entry = self._fingerprint_blocks.get(key) if cacheable else None
        if entry is None or entry.get("signature") != signature:
            entry = {"signature": signature, "blocks": [], "partial": "", "complete": False, "digest": None}
            if cacheable:
                self._fingerprint_blocks[key] = entry
        if entry.get("complete"):
            return entry.get("digest"), 0, True
        blocks = list(entry.get("blocks") or [])
        partial = bytes.fromhex(str(entry.get("partial") or ""))
        offset = len(blocks) * FINGERPRINT_BLOCK_BYTES + len(partial)
        bytes_read = 0
        try:
            with path.open("rb") as handle:
                handle.seek(offset)
                while offset < size and bytes_read < allowance:
                    needed = FINGERPRINT_BLOCK_BYTES - len(partial)
                    chunk = handle.read(min(needed, allowance - bytes_read))
                    if not chunk:
                        break
                    partial += chunk
                    offset += len(chunk)
                    bytes_read += len(chunk)
                    if len(partial) == FINGERPRINT_BLOCK_BYTES:
                        blocks.append(hashlib.sha256(partial).hexdigest())
                        partial = b""
                after = os.fstat(handle.fileno())
            after_token, after_cacheable = self._fingerprint_change_token(path, after)
            if (
                after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns
                or after_token != change_token
                or after_cacheable != cacheable
            ):
                if cacheable:
                    self._fingerprint_blocks.pop(key, None)
                    self._save_fingerprint_blocks()
                return None, bytes_read, True
            complete = offset >= size
            if complete and partial:
                blocks.append(hashlib.sha256(partial).hexdigest())
                partial = b""
            entry = {
                "signature": signature,
                "blocks": blocks,
                "partial": partial.hex(),
                "complete": complete,
                "digest": None,
            }
            if complete:
                digest = hashlib.sha256()
                digest.update(b"openbrowser-block-fingerprint-v1")
                digest.update(size.to_bytes(8, "big"))
                for block in blocks:
                    digest.update(bytes.fromhex(block))
                entry["digest"] = digest.hexdigest()
            if cacheable:
                self._fingerprint_blocks[key] = entry
                self._save_fingerprint_blocks()
            return entry["digest"], bytes_read, complete
        except OSError:
            return None, bytes_read, True

    def _plain_in_status(self, path: Path, root: Path) -> str:
        try:
            info = path.lstat()
        except OSError:
            return "error"
        if path.is_symlink() or not stat.S_ISREG(info.st_mode):
            return "excluded"
        try:
            resolved = path.resolve()
            home = self.home.resolve()
            base = Path(root).resolve()
        except OSError:
            return "error"
        in_home = resolved == home or home in resolved.parents
        in_root = resolved == base or base in resolved.parents
        return "ok" if in_home and in_root else "excluded"

    def _plain_in(self, path: Path, root: Path) -> bool:
        return self._plain_in_status(path, root) == "ok"

    def _alias_path(self, spec: HarnessSpec, path: Path) -> Path | None:
        if spec.id != "codex":
            return None
        try:
            relative = path.resolve().relative_to(self._path(".codex").resolve())
        except (OSError, ValueError):
            return None
        if not relative.parts:
            return None
        if relative.parts[0] == "sessions":
            other = Path("archived_sessions") / Path(*relative.parts[1:])
        elif relative.parts[0] == "archived_sessions":
            other = Path("sessions") / Path(*relative.parts[1:])
        else:
            return None
        return self._path(".codex") / other

    def _alias_probe(self, spec: HarnessSpec, path: Path) -> dict[str, Any] | Literal["pending", "match"] | None:
        other_path = self._alias_path(spec, path)
        if other_path is None or not self._plain_in(other_path, other_path.parent):
            return None
        try:
            if path.stat().st_size != other_path.stat().st_size:
                return None
        except OSError:
            return None
        budget = self.run_budget_bytes if self.run_budget_bytes is not None else DEFAULT_RUN_BYTES
        remaining = max(0, budget - self._run_read_bytes)
        fingerprint, first_bytes, first_complete = self._fingerprint_resumable(path, remaining)
        self._run_read_bytes += first_bytes
        remaining = max(0, budget - self._run_read_bytes)
        other_fingerprint, other_bytes, other_complete = self._fingerprint_resumable(other_path, remaining)
        self._run_read_bytes += other_bytes
        if not first_complete or not other_complete:
            self._has_more = True
            return ALIAS_PENDING
        if fingerprint is None or fingerprint != other_fingerprint:
            return None
        other_record = self.state["files"].get(self._file_key(spec, other_path))
        return other_record if other_record else ALIAS_MATCH

    def _alias_record(self, spec: HarnessSpec, path: Path) -> dict[str, Any] | Literal["pending"] | None:
        alias = self._alias_probe(spec, path)
        return None if alias == ALIAS_MATCH else alias

    def _break_alias_record(self, spec: HarnessSpec, path: Path, metadata: dict[str, Any]) -> None:
        other_path = self._alias_path(spec, path)
        if other_path is None or not self._plain_in(other_path, other_path.parent):
            return
        current = self.state["files"].get(self._file_key(spec, path))
        other = self.state["files"].get(self._file_key(spec, other_path))
        if not other or other.get("scan_excluded"):
            return
        old_session = (current or {}).get("session_id") or metadata.get("session_id")
        if not old_session or other.get("session_id") != old_session:
            return
        other_metadata, bytes_read = self._codex_metadata(other_path)
        self._run_read_bytes += bytes_read
        if other_metadata.get("session_id") == old_session:
            return
        other["session_id"] = other_metadata["session_id"]
        other["group_id"] = other_metadata.get("group_id") or other_metadata["session_id"]
        other["thread_id"] = None
        other["offset"] = 0
        other["messages"] = 0
        other["parts"] = 0
        other["complete"] = False
        other["truncated"] = False
        other["incomplete_since_ms"] = None
        other["skip_line"] = False
        other["abandoned"] = False
        other["skipped"] = 0
        other["error"] = None
        other["retry_after_ms"] = 0
        other["retry_count"] = 0
        other["first_error_ms"] = None
        other["updated_at_ms"] = now_ms()
        self._has_more = True

    def _installed(self, spec: HarnessSpec) -> bool:
        return any(self._path(root).exists() for root in spec.roots)

    @staticmethod
    def _open_session_db(path: Path) -> sqlite3.Connection:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")

        def authorize(action, arg1, _arg2, _dbname, _source):
            if action == sqlite3.SQLITE_READ and isinstance(arg1, str) and arg1.lower() in OPENCODE_DENIED_TABLES:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorize)
        return connection

    def _opencode_schema(self, path: Path) -> dict[str, Any]:
        connection = self._open_session_db(path)
        try:
            user_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            rows = connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name IN (?, ?, ?, ?) ORDER BY name",
                OPENCODE_SESSION_TABLES,
            ).fetchall()
        finally:
            connection.close()
        tables = [str(row["name"]) for row in rows]
        payload = canonical(
            {
                "user_version": user_version,
                "tables": [{"name": str(row["name"]), "sql": str(row["sql"] or "")} for row in rows],
            }
        )
        return {
            "kind": "sqlite",
            "user_version": user_version,
            "tables": tables,
            "sha256": _sha256(payload.encode("utf-8")),
        }

    def _session_db_file(self, spec: HarnessSpec) -> Path | None:
        if not spec.session_db:
            return None
        path = self._path(spec.session_db)
        return path if self._plain_in(path, path.parent) else None

    def _session_db_summary(self, spec: HarnessSpec) -> tuple[int, int, bool]:
        """Return session count, database bytes, and truncation for a DB store."""
        path = self._session_db_file(spec)
        if path is None:
            return 0, 0, False
        try:
            size = int(path.stat().st_size)
            connection = self._open_session_db(path)
            try:
                count = int(connection.execute("SELECT count(*) FROM session").fetchone()[0])
            finally:
                connection.close()
        except (OSError, sqlite3.Error, RecursionError, TypeError, ValueError):
            return 0, 0, False
        return min(count, MAX_SESSION_FILES), size, count > MAX_SESSION_FILES

    def _session_path_allowed(self, spec: HarnessSpec, path: Path) -> bool:
        if spec.id == "antigravity":
            parts = path.parts
            if len(parts) < 3 or parts[-2] != "logs" or parts[-3] != ".system_generated":
                return False
            if path.name == "transcript_full.jsonl":
                return True
            if path.name == "transcript.jsonl":
                return not (path.parent / "transcript_full.jsonl").exists()
            return False
        if spec.id == "cursor":
            return path.suffix == ".jsonl" and "agent-transcripts" in path.parts
        return True

    def _session_files(self, spec: HarnessSpec) -> list[Path]:
        if spec.session_db:
            _, _, truncated = self._session_db_summary(spec)
            self._last_session_scan_complete[spec.id] = True
            self._last_session_scan_truncated[spec.id] = truncated
            self._last_session_scan_limited[spec.id] = False
            self._last_session_scan_security_excluded[spec.id] = False
            return []
        if not spec.sessions_supported:
            self._last_session_scan_complete[spec.id] = True
            self._last_session_scan_limited[spec.id] = False
            self._last_session_scan_security_excluded[spec.id] = False
            return []
        found: dict[str, Path] = {}
        newest: list[tuple[float, str]] = []
        complete = True
        truncated = False
        limited = False
        security_excluded = False
        for pattern in spec.session_globs:
            base_relative = pattern.split("**/")[0].rstrip("/")
            suffix = pattern.split("**/")[-1].lstrip("*")
            base = self._path(base_relative)
            try:
                base.lstat()
            except FileNotFoundError:
                continue
            except OSError:
                complete = False
                continue
            try:
                resolved_base = base.resolve()
                resolved_home = self.home.resolve()
            except OSError:
                complete = False
                continue
            if resolved_base != resolved_home and resolved_home not in resolved_base.parents:
                security_excluded = True
                continue

            def onerror(_error):
                nonlocal complete
                complete = False

            scanned = 0
            for root, dirs, files in os.walk(base, onerror=onerror):
                scanned += len(dirs)
                if scanned > MAX_SESSION_SCAN_ENTRIES:
                    complete = False
                    limited = True
                    break
                for name in list(dirs):
                    if (Path(root) / name).is_symlink():
                        security_excluded = True
                        dirs.remove(name)
                for name in files:
                    scanned += 1
                    if scanned > MAX_SESSION_SCAN_ENTRIES:
                        complete = False
                        limited = True
                        break
                    if suffix and not name.endswith(suffix):
                        continue
                    path = Path(root) / name
                    if not self._session_path_allowed(spec, path):
                        continue
                    status = self._plain_in_status(path, base)
                    if status == "error":
                        complete = False
                        continue
                    if status == "excluded" or _looks_sensitive_name(path.name):
                        security_excluded = True
                        continue
                    if status != "ok":
                        continue
                    key = str(path)
                    if key in found:
                        continue
                    try:
                        mtime = path.stat().st_mtime
                    except OSError:
                        complete = False
                        continue
                    if len(found) < MAX_SESSION_FILES:
                        found[key] = path
                        heapq.heappush(newest, (mtime, key))
                    else:
                        truncated = True
                        if newest and mtime > newest[0][0]:
                            _, oldest = heapq.heapreplace(newest, (mtime, key))
                            found.pop(oldest, None)
                            found[key] = path
        self._last_session_scan_complete[spec.id] = complete
        self._last_session_scan_truncated[spec.id] = truncated
        self._last_session_scan_limited[spec.id] = limited
        self._last_session_scan_security_excluded[spec.id] = security_excluded
        return sorted(found.values(), key=_mtime, reverse=True)

    def _skills(self, spec: HarnessSpec) -> tuple[list[dict[str, Any]], bool]:
        skills: dict[str, dict[str, Any]] = {}
        truncated = False
        for relative in spec.skill_roots:
            root = self._path(relative)
            if not _safe_dir(root, self.home):
                continue
            for path in root.glob("*/SKILL.md"):
                if len(skills) >= MAX_SKILLS:
                    truncated = True
                    break
                if not self._plain_in(path, root):
                    continue
                meta = _frontmatter(path)
                try:
                    digest = _sha256(_read_bounded(path, MAX_SKILL_BYTES))
                except OSError:
                    continue
                skills[str(path)] = {
                    "name": _clean_json(str(meta.get("name") or path.parent.name)[:200]),
                    "path": _clean_json(str(path)[:500]),
                    "valid": bool(meta.get("name") and meta.get("description")),
                    "sha256": digest,
                }
            if truncated:
                break
        return list(skills.values()), truncated

    def _config_inventory(
        self, spec: HarnessSpec
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], bool]:
        files: list[dict[str, Any]] = []
        servers: list[dict[str, Any]] = []
        settings: dict[str, Any] = {}
        truncated = False
        for relative in spec.config_files:
            path = self._path(relative)
            entry: dict[str, Any] = {"path": str(path), "exists": path.exists()}
            files.append(entry)
            if not self._plain_in(path, path.parent):
                if path.exists() or path.is_symlink():
                    entry["skipped"] = "not a regular file"
                continue
            try:
                if path.stat().st_size > MAX_CONFIG_BYTES:
                    entry["skipped"] = "larger than 1 MiB"
                    continue
                raw_bytes = _read_bounded(path, MAX_CONFIG_BYTES)
            except OSError as error:
                entry["error"] = str(error)[:200]
                continue
            entry["bytes"] = len(raw_bytes)
            entry["sha256"] = _sha256(raw_bytes)
            parsed: Any = None
            try:
                if path.suffix == ".toml":
                    parsed = tomllib.loads(raw_bytes.decode("utf-8", errors="replace"))
                else:
                    jsonc = path.suffix == ".jsonc" or relative.startswith(".config/opencode/")
                    parsed = _loads_json_config(raw_bytes, jsonc=jsonc)
            except (ValueError, tomllib.TOMLDecodeError, RecursionError):
                entry["parse_error"] = "invalid configuration"
                continue
            if relative == ".claude.json" and isinstance(parsed, dict):
                parse_remaining = MAX_MCP_PARSE_SERVERS
                try:
                    found, examined, parse_omitted = _mcp_servers(
                        parsed,
                        path,
                        self.redactor,
                        limit=parse_remaining,
                    )
                    parse_remaining -= examined
                    if parse_omitted or len(servers) + len(found) > MAX_MCP_SERVERS:
                        truncated = True
                    servers.extend(found[: max(0, MAX_MCP_SERVERS - len(servers))])
                    projects = parsed.get("projects")
                    if isinstance(projects, dict):
                        if len(projects) > 100:
                            truncated = True

                        def project_servers(projects=projects, path=path):
                            nonlocal parse_remaining, truncated
                            for project_path, project in list(projects.items())[:100]:
                                if not isinstance(project, dict):
                                    continue
                                found, examined, parse_omitted = _mcp_servers(
                                    project,
                                    path,
                                    self.redactor,
                                    limit=parse_remaining,
                                )
                                parse_remaining -= examined
                                if parse_omitted:
                                    truncated = True
                                for server in found:
                                    server["project"] = str(project_path)[:1000]
                                    yield server

                        for server in project_servers():
                            if len(servers) >= MAX_MCP_SERVERS:
                                truncated = True
                                break
                            servers.append(server)
                except (RecursionError, ValueError, TypeError):
                    entry["parse_error"] = "unsupported MCP structure"
                settings[relative] = _safe_settings(
                    {
                        key: parsed.get(key)
                        for key in ("autoUpdates", "installMethod", "hasCompletedOnboarding")
                        if key in parsed
                    },
                    self.redactor,
                )
                continue
            if relative == ".cursor/cli-config.json" and isinstance(parsed, dict):
                settings[relative] = _safe_settings(
                    {key: parsed.get(key) for key in ("version", "editor", "permissions") if key in parsed},
                    self.redactor,
                )
                continue
            try:
                found, _examined, parse_omitted = _mcp_servers(parsed, path, self.redactor)
                if parse_omitted or len(servers) + len(found) > MAX_MCP_SERVERS:
                    truncated = True
                servers.extend(found[: max(0, MAX_MCP_SERVERS - len(servers))])
            except (RecursionError, ValueError, TypeError):
                entry["parse_error"] = "unsupported MCP structure"
            settings[relative] = _safe_settings(parsed, self.redactor)
        return files, servers[:MAX_MCP_SERVERS], settings, truncated

    def _instruction_files(self, spec: HarnessSpec) -> list[dict[str, Any]]:
        files = []
        for relative in spec.instruction_files:
            path = self._path(relative)
            if not self._plain_in(path, path.parent):
                continue
            try:
                size = path.stat().st_size
                if size > MAX_CONFIG_BYTES:
                    files.append(
                        {
                            "path": _clean_json(str(path)[:500]),
                            "bytes": int(size),
                            "skipped": True,
                            "reason": "too_large",
                        }
                    )
                    continue
                raw = _read_bounded(path, MAX_CONFIG_BYTES)
            except OSError:
                continue
            files.append({"path": str(path), "bytes": len(raw), "sha256": _sha256(raw)})
        return files

    def _known_sessions(self, spec: HarnessSpec) -> tuple[list[dict[str, Any]], bool]:
        if not spec.session_cache:
            return [], False
        path = self._path(spec.session_cache)
        if not self._plain_in(path, path.parent):
            return [], False
        try:
            if path.stat().st_size > MAX_CACHE_BYTES:
                return [], True
            raw = json.loads(_read_bounded(path, MAX_CACHE_BYTES).decode("utf-8", errors="replace"))
        except (OSError, ValueError, RecursionError):
            return [], False
        if not isinstance(raw, dict):
            return [], False
        sessions = []
        truncated = len(raw) > MAX_KNOWN_SESSIONS
        for workspace, conversation_id in list(raw.items())[:MAX_KNOWN_SESSIONS]:
            if isinstance(workspace, str) and isinstance(conversation_id, str):
                sessions.append(
                    {
                        "workspace": _clean_json(workspace[:500]),
                        "conversation_id": _clean_json(conversation_id[:100]),
                        "source": _clean_json(str(path)[:500]),
                    }
                )
        return sessions, truncated

    def _last_import(self, harness_id: str) -> dict[str, Any] | None:
        try:
            records = [
                value
                for value in list(self.state["files"].values())
                if value.get("source") == harness_id and value.get("thread_id")
            ]
            if not records:
                return None
            latest = max(records, key=lambda item: int(item.get("updated_at_ms", 0)))
            thread_ids = {str(value["thread_id"]) for value in records}
            return {
                "sessions": len(thread_ids),
                "messages": sum(len(self.thread_store.messages.get(thread_id, [])) for thread_id in thread_ids),
                "updated_at_ms": latest.get("updated_at_ms"),
            }
        except RuntimeError:
            return None

    def discover_harness(self, spec: HarnessSpec) -> dict[str, Any]:
        installed = self._installed(spec)
        session_files = self._session_files(spec) if installed else []
        session_bytes = 0
        session_store = None
        if installed and spec.session_db:
            session_count, session_bytes, _ = self._session_db_summary(spec)
            db_path = self._session_db_file(spec)
            if db_path is not None:
                try:
                    session_store = self._opencode_schema(db_path)
                except (OSError, sqlite3.Error, RecursionError, TypeError, ValueError):
                    session_store = {"kind": "sqlite", "error": "unavailable"}
        else:
            session_count = len(session_files)
            for path in session_files:
                try:
                    session_bytes += path.stat().st_size
                except OSError:
                    continue
        config_files, mcp_servers, settings, mcp_truncated = (
            self._config_inventory(spec) if installed else ([], [], {}, False)
        )
        skills, skills_truncated = self._skills(spec) if installed else ([], False)
        known_sessions, known_sessions_truncated = self._known_sessions(spec) if installed else ([], False)
        return {
            "id": spec.id,
            "name": spec.name,
            "installed": installed,
            "roots": [str(self._path(root)) for root in spec.roots],
            "sessions_supported": spec.sessions_supported,
            "session_note": spec.session_note,
            "session_files": session_count,
            "session_files_truncated": bool(self._last_session_scan_truncated.get(spec.id, False)),
            "session_bytes": session_bytes,
            "session_store": session_store,
            "enabled": bool(self.state["harnesses"].get(spec.id, True)),
            "suppressed": bool(self.state["suppressed"].get(spec.id)),
            "config_files": config_files,
            "instruction_files": self._instruction_files(spec) if installed else [],
            "mcp_servers": mcp_servers,
            "mcp_servers_truncated": mcp_truncated,
            "skills": skills,
            "skills_truncated": skills_truncated,
            "settings": settings,
            "settings_truncated": False,
            "known_sessions": known_sessions,
            "known_sessions_truncated": known_sessions_truncated,
            "last_import": self._last_import(spec.id),
        }

    @staticmethod
    def _fit_discovery(
        harnesses: list[dict[str, Any]],
        response_extra: dict[str, Any],
    ) -> list[dict[str, Any]]:
        def response() -> dict[str, Any]:
            return {**response_extra, "harnesses": harnesses}

        def size() -> int:
            return len(canonical(response()).encode("utf-8"))

        if size() <= 900_000:
            return harnesses
        for harness in harnesses:
            if len(harness.get("skills", [])) > 50:
                harness["skills"] = harness["skills"][:50]
                harness["skills_truncated"] = True
            if len(harness.get("mcp_servers", [])) > 10:
                harness["mcp_servers"] = harness["mcp_servers"][:10]
                harness["mcp_servers_truncated"] = True
            if len(harness.get("known_sessions", [])) > 10:
                harness["known_sessions"] = harness["known_sessions"][:10]
                harness["known_sessions_truncated"] = True
            if harness.get("settings"):
                harness["settings"] = {}
                harness["settings_truncated"] = True
        while size() > 900_000:
            changed = False
            for harness in harnesses:
                for key, flag in (
                    ("skills", "skills_truncated"),
                    ("mcp_servers", "mcp_servers_truncated"),
                    ("known_sessions", "known_sessions_truncated"),
                ):
                    values = harness.get(key, [])
                    if values:
                        harness[key] = values[: max(0, len(values) // 2)]
                        harness[flag] = True
                        changed = True
                if len(harness.get("config_files", [])) > 1:
                    harness["config_files"] = harness["config_files"][:1]
                    changed = True
                if len(harness.get("instruction_files", [])) > 1:
                    harness["instruction_files"] = harness["instruction_files"][:1]
                    changed = True
            if not changed:
                if response_extra.get("last_run") is not None:
                    response_extra["last_run"] = None
                    continue
                for harness in harnesses:
                    for key, empty in (
                        ("settings", {}),
                        ("config_files", []),
                        ("instruction_files", []),
                    ):
                        if harness.get(key):
                            harness[key] = empty
                            changed = True
                if not changed:
                    break
        return harnesses

    def discover(
        self,
        harness_ids: set[str] | None = None,
        enabled_only: bool = False,
        skip_suppressed: bool = False,
    ) -> dict[str, Any]:
        specs = self.specs()
        if harness_ids is not None:
            specs = [spec for spec in specs if spec.id in harness_ids]
        if enabled_only:
            specs = [spec for spec in specs if self.state["harnesses"].get(spec.id, True)]
        if skip_suppressed:
            specs = [spec for spec in specs if not self.state["suppressed"].get(spec.id)]
        payload = self.redactor.value(
            {
                "home": _clean_json(str(self.redactor.text(str(self.home)))),
                "auto_import": bool(self.state["auto_import"]),
                "last_run": _clean_json(self.state.get("last_run")),
                "harnesses": _clean_json([self.discover_harness(spec) for spec in specs]),
            }
        )
        response_extra = {key: value for key, value in payload.items() if key != "harnesses"}
        harnesses = self._fit_discovery(payload["harnesses"], response_extra)
        return {**response_extra, "harnesses": harnesses}

    def settings_summary(self) -> dict[str, Any]:
        return {
            "auto_import": bool(self.state["auto_import"]),
            "home": str(self.home),
            "harnesses": [spec.id for spec in self.specs()],
            "last_run": self.state.get("last_run"),
        }

    def _state_name(self) -> str:
        if self.state_error is not None:
            return "failed"
        if self.running:
            return "importing"
        last = self.state.get("last_run") or {}
        if last.get("status") == "failed":
            return "failed"
        if last.get("budget_blocked"):
            return "paused_budget"
        if last.get("has_more"):
            return "checkpointed"
        if last:
            return "completed"
        return "idle"

    def status(self) -> dict[str, Any]:
        records = [value for value in self.state["files"].values() if value.get("thread_id")]
        last = self.state.get("last_run") or {}
        active = self.running
        current_time = now_ms()
        specs = {spec.id: spec for spec in self.specs()}
        enabled_installed = {
            spec_id
            for spec_id, spec in specs.items()
            if self.state["harnesses"].get(spec_id, True) and self._installed(spec)
        }
        pending_files = []
        abandoned_files = []
        next_retry_at_ms = None
        for value in self.state["files"].values():
            if value.get("source") not in enabled_installed or value.get("scan_excluded"):
                continue
            retry_after = int(value.get("retry_after_ms") or 0)
            entry = {
                "path": _clean_json(str(self.redactor.text(str(value.get("path") or "")))[:500]),
                "error": _clean_json(str(self.redactor.text(str(value.get("error") or "")))[:500]),
                "retry_after_ms": retry_after or None,
            }
            if value.get("abandoned") and not value.get("complete"):
                abandoned_files.append(entry)
                continue
            if not value.get("error") and retry_after <= current_time:
                continue
            pending_files.append(entry)
            if retry_after > current_time:
                next_retry_at_ms = retry_after if next_retry_at_ms is None else min(next_retry_at_ms, retry_after)
        pending_files.sort(key=lambda item: (item["retry_after_ms"] or 0, item["path"]))
        abandoned_files.sort(key=lambda item: item["path"])
        pending_total = len(pending_files)
        abandoned_total = len(abandoned_files)
        pending_files = pending_files[:20]
        abandoned_files = abandoned_files[:20]
        pending_error = pending_files[0]["error"] if pending_files else None
        last_pending = set(last.get("pending_harnesses") or [])
        last_has_more = bool(last.get("has_more"))
        has_more = (
            self._has_more
            if active
            else bool(pending_files)
            or bool(last_pending & enabled_installed)
            or (last_has_more and not last_pending and bool(enabled_installed))
        )
        state_name = self._state_name()
        if state_name == "checkpointed" and not has_more and not active:
            state_name = "completed"
        last_error = self.state_error or self.last_error or pending_error
        if last_error is None and (not last_pending or last_pending & enabled_installed):
            last_error = last.get("error")
        return {
            "auto_import": bool(self.state["auto_import"]),
            "state": state_name,
            "enabled_harnesses": {spec.id: bool(self.state["harnesses"].get(spec.id, True)) for spec in self.specs()},
            "suppressed_harnesses": {spec.id: bool(self.state["suppressed"].get(spec.id)) for spec in self.specs()},
            "pending_tombstones": list(self.state["pending_tombstones"]),
            "state_error": self.state_error,
            "running": self.running,
            "last_error": last_error,
            "pending_files": pending_files,
            "pending_files_total": pending_total,
            "abandoned_files": abandoned_files,
            "abandoned_files_total": abandoned_total,
            "next_retry_at_ms": next_retry_at_ms,
            "last_run": self.state.get("last_run"),
            "files_tracked": len(self.state["files"]),
            "sessions_imported": len({str(value["thread_id"]) for value in records}),
            "messages_imported": sum(
                len(self.thread_store.messages.get(str(value["thread_id"]), []))
                for value in {str(item["thread_id"]): item for item in records}.values()
            ),
            "journal_bytes": int(getattr(self.events, "byte_size", 0)),
            "journal_quota_bytes": getattr(self.events, "max_bytes", None),
            "import_journal_budget_bytes": self.journal_budget_bytes,
            "has_more": has_more,
            "budget_blocked": self._budget_blocked if active else bool(last.get("budget_blocked")),
        }

    @staticmethod
    def _public_session_record(record: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in record.items()
            if key not in {"migration_fingerprints", "migration_suppressed", "skip_dispatch"}
        }

    def sessions(self, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        grouped: dict[str, dict[str, Any]] = {}
        for value in self.state["files"].values():
            thread_id = value.get("thread_id")
            if not thread_id:
                continue
            current = grouped.get(str(thread_id))
            if current is None or int(value.get("updated_at_ms", 0)) > int(current.get("updated_at_ms", 0)):
                grouped[str(thread_id)] = value
        records = list(grouped.values())
        records.sort(key=lambda item: (-int(item.get("updated_at_ms", 0)), str(item.get("thread_id", ""))))
        limit = min(max(int(limit), 1), 500)
        offset = max(int(offset), 0)
        page: list[dict[str, Any]] = []
        encoded_bytes = 0
        for record in records[offset:]:
            if len(page) >= limit:
                break
            public = self._public_session_record(record)
            size = len(canonical(public).encode("utf-8"))
            if page and encoded_bytes + size > 512 * 1024:
                break
            if not page and size > 512 * 1024:
                raise ValueError("session record exceeds the page budget")
            normalized = dict(public)
            normalized["source_revision"] = str(record.get("source_revision") or "")
            page.append(normalized)
            encoded_bytes += size
        next_offset = offset + len(page)
        return _clean_json(
            {
                "sessions": [self.redactor.value(record) for record in page],
                "next_offset": next_offset,
                "has_more": next_offset < len(records),
            }
        )

    def _remove_inventory_sources(self, sources: set[str]) -> None:
        if not self.inventory_path.exists():
            return
        try:
            _, inventory = read_versioned(self.inventory_path)
        except RuntimeError:
            return
        if not isinstance(inventory, dict) or not isinstance(inventory.get("harnesses"), list):
            return
        inventory["harnesses"] = [
            item for item in inventory["harnesses"] if not isinstance(item, dict) or item.get("id") not in sources
        ]
        write_versioned(self.inventory_path, inventory)

    def _drop_imported_projection(self, source: str) -> int:
        targets = self.thread_store.imported_threads(source)
        for thread in targets:
            thread_id = str(thread["thread_id"])
            self.thread_store.threads.pop(thread_id, None)
            self.thread_store.messages.pop(thread_id, None)
        self.thread_store._rebuild_import_keys()
        return len(targets)

    async def _reconcile_suppressed(self) -> None:
        async with self._lock:
            await self._reconcile_suppressed_unlocked()

    async def _reconcile_suppressed_unlocked(self) -> None:
        if self.state_error is not None:
            suppressed_file, pending_file, error = self._read_suppression()
            if error is not None:
                return
            pending = set(pending_file)
            changed = False
            for source in sorted(set(suppressed_file) | pending):
                try:
                    result = await self.thread_store.delete_imported(source)
                    if result["deleted"]:
                        changed = True
                    if source in pending:
                        pending.discard(source)
                        changed = True
                except Exception:
                    if source not in pending:
                        pending.add(source)
                        changed = True
            if changed or pending != set(pending_file):
                write_versioned(
                    self.suppression_path,
                    {
                        "suppressed": suppressed_file,
                        "pending_tombstones": sorted(pending),
                    },
                )
                self.state["pending_tombstones"] = sorted(pending)
            return
        pending = set(self.state["pending_tombstones"])
        changed = False
        for source in sorted(set(self.state["suppressed"]) | pending):
            try:
                result = await self.thread_store.delete_imported(source)
                if result["deleted"]:
                    changed = True
                if source in pending:
                    pending.discard(source)
                    changed = True
            except Exception:
                if source not in pending:
                    pending.add(source)
                    changed = True
        valid_threads = set(self.thread_store.threads)
        ghosts = [
            key
            for key, value in self.state["files"].items()
            if value.get("thread_id") and value.get("thread_id") not in valid_threads
        ]
        for key in ghosts:
            self.state["files"].pop(key, None)
            changed = True
        if changed or pending != set(self.state["pending_tombstones"]):
            self.state["pending_tombstones"] = sorted(pending)
            self._save_state()
            self._save_suppression()

    async def purge(self, harness_ids: list[str] | None = None) -> dict[str, Any]:
        recovery = self.state_error is not None
        if not recovery:
            self._ensure_state_writable()
        async with self._lock:
            selected = set(harness_ids) if harness_ids is not None else None
            if selected is not None:
                unknown = selected - {spec.id for spec in self.specs()}
                if unknown:
                    raise ValueError(f"unknown harness: {sorted(unknown)[0]}")
            targets = selected if selected is not None else {spec.id for spec in self.specs()}
            pending = set(self.state["pending_tombstones"])
            for source in targets:
                self.state["suppressed"][source] = now_ms()
            if not recovery:
                self.state["files"] = {
                    key: value for key, value in self.state["files"].items() if value.get("source") not in targets
                }
                self.state["metadata_scans"] = {
                    key: value for key, value in self.state.get("metadata_scans", {}).items() if key not in targets
                }
                last = self.state.get("last_run")
                if isinstance(last, dict):
                    remaining = (
                        set(last.get("pending_harnesses") or set()) - targets
                    ) | self._pending_session_harnesses()
                    last["pending_harnesses"] = sorted(remaining)
                    last["has_more"] = bool(remaining) or bool(last.get("budget_blocked"))
                    if not last["has_more"] and last.get("status") == "checkpointed":
                        last["status"] = "completed"
                    if isinstance(last.get("sessions"), dict):
                        last["sessions"]["has_more"] = last["has_more"]
                        last["sessions"]["pending_harnesses"] = sorted(remaining)
                        truncated = False
                        scan_limited = False
                        eligible_sources = set()
                        for spec in self.specs():
                            if (
                                spec.sessions_supported
                                and self._installed(spec)
                                and self.state["harnesses"].get(spec.id, True)
                                and not self.state["suppressed"].get(spec.id)
                            ):
                                eligible_sources.add(spec.id)
                                self._session_files(spec)
                                if self._last_session_scan_truncated.get(spec.id, False):
                                    truncated = True
                                if self._last_session_scan_limited.get(spec.id, False):
                                    scan_limited = True
                        last["sessions"]["session_files_truncated"] = truncated
                        last["sessions"]["session_scan_truncated"] = scan_limited
                        last["sessions"]["abandoned_files"] = sum(
                            1
                            for value in self.state["files"].values()
                            if value.get("source") in eligible_sources
                            and not value.get("scan_excluded")
                            and value.get("abandoned")
                            and not value.get("complete")
                        )
                    self.state["last_run"] = last
                self.last_error = None
                self._save_state()
            if recovery:
                self._save_purge_suppression(targets, pending)
            else:
                self._save_suppression()
            deleted = 0
            for source in sorted(targets):
                before_count = len(self.thread_store.imported_threads(source))
                try:
                    result = await self.thread_store.delete_imported(source)
                    deleted += int(result["deleted"])
                    pending.discard(source)
                except Exception:
                    self._drop_imported_projection(source)
                    deleted += before_count
                    pending.add(source)
            self.state["pending_tombstones"] = sorted(pending)
            if not recovery:
                self._save_state()
            if recovery:
                self._save_purge_suppression(targets, pending)
            else:
                self._save_suppression()
            self._remove_inventory_sources(targets)
            with contextlib.suppress(Exception):
                await self.emit(
                    "imports.purged",
                    {"harnesses": sorted(targets), "deleted": deleted},
                )
            return {
                "deleted": deleted,
                "harnesses": sorted(targets),
                "pending_tombstones": sorted(pending),
            }

    def set_auto_import(self, enabled: bool) -> dict[str, Any]:
        self._ensure_state_writable()
        self.state["auto_import"] = bool(enabled)
        self._save_state()
        return {"auto_import": bool(enabled)}

    def set_harness_enabled(self, harness_id: str, enabled: bool) -> dict[str, Any]:
        self._ensure_state_writable()
        if harness_id not in {spec.id for spec in self.specs()}:
            raise ValueError("unknown harness")
        self.state["harnesses"][harness_id] = bool(enabled)
        self._save_state()
        return {"harness_id": harness_id, "enabled": bool(enabled)}

    def _journal_allows(
        self,
        estimated_bytes: int,
        *,
        include_run_budget: bool = True,
        reserve_lifecycle: bool = True,
    ) -> bool:
        current = int(getattr(self.events, "byte_size", 0))
        quota = getattr(self.events, "max_bytes", None)
        if quota is not None:
            reserve = min(JOURNAL_RESERVE_BYTES, int(quota) // 10)
            if current + estimated_bytes > int(quota) - reserve:
                self._budget_blocked = True
                return False
        lifecycle = IMPORT_LIFECYCLE_RESERVE_BYTES if reserve_lifecycle else 0
        if self.journal_budget_bytes is not None and current + estimated_bytes + lifecycle > self.journal_budget_bytes:
            self._budget_blocked = True
            return False
        if (
            include_run_budget
            and self.run_budget_messages is not None
            and self._run_messages >= self.run_budget_messages
        ):
            self._has_more = True
            return False
        return True

    @staticmethod
    def _read_jsonl_batch(
        path: Path,
        offset: int,
        max_bytes: int,
        max_records: int,
        skip_line: bool = False,
    ) -> tuple[
        list[tuple[int, int, dict[str, Any]]],
        int,
        int,
        int,
        bool,
        int,
        list[int],
        bool,
    ]:
        """Read complete JSONL records from a byte offset.

        Returns records, next offset, oversized lines, malformed lines, whether
        an incomplete trailing line was left for the next run, bytes read, the
        end offsets of skipped lines, and whether an oversized line is still
        being discarded. A run that already read a record stops before a record
        that would cross ``max_bytes``; the first record is always allowed so a
        small budget can make forward progress.
        """
        records: list[tuple[int, int, dict[str, Any]]] = []
        oversized = 0
        malformed = 0
        incomplete = False
        skipped_offsets: list[int] = []
        skip_line_out = bool(skip_line)
        next_offset = offset
        consumed = 0
        with path.open("rb") as handle:
            handle.seek(offset)
            end_offset = path.stat().st_size
            while skip_line_out:
                if handle.tell() >= end_offset:
                    incomplete = True
                    next_offset = handle.tell()
                    break
                if consumed >= max_bytes or (consumed and consumed + MAX_JSONL_LINE_BYTES + 1 > max_bytes):
                    break
                raw = handle.readline(MAX_JSONL_LINE_BYTES + 1)
                if not raw:
                    incomplete = True
                    next_offset = handle.tell()
                    break
                next_offset = handle.tell()
                consumed = next_offset - offset
                if raw.endswith(b"\n"):
                    skip_line_out = False
                    oversized += 1
                    skipped_offsets.append(next_offset)
                    break
                if consumed >= max_bytes:
                    break
            if skip_line_out:
                bytes_read = handle.tell() - offset
                return (
                    records,
                    next_offset,
                    oversized,
                    malformed,
                    incomplete,
                    bytes_read,
                    skipped_offsets,
                    True,
                )
            if consumed >= max_bytes:
                bytes_read = handle.tell() - offset
                return (
                    records,
                    next_offset,
                    oversized,
                    malformed,
                    incomplete,
                    bytes_read,
                    skipped_offsets,
                    False,
                )
            while len(records) < max_records:
                start = handle.tell()
                raw = handle.readline(MAX_JSONL_LINE_BYTES + 1)
                if not raw:
                    break
                if records and len(raw) <= max_bytes and consumed + len(raw) > max_bytes:
                    next_offset = start
                    break
                if len(raw) > MAX_JSONL_LINE_BYTES:
                    next_offset = handle.tell()
                    consumed = next_offset - offset
                    if raw.endswith(b"\n"):
                        oversized += 1
                        skipped_offsets.append(next_offset)
                        if consumed >= max_bytes:
                            break
                        continue
                    skip_line_out = True
                    while skip_line_out:
                        if consumed >= max_bytes or (consumed and consumed + MAX_JSONL_LINE_BYTES + 1 > max_bytes):
                            break
                        chunk = handle.readline(MAX_JSONL_LINE_BYTES + 1)
                        if not chunk:
                            incomplete = True
                            next_offset = handle.tell()
                            break
                        next_offset = handle.tell()
                        consumed = next_offset - offset
                        if chunk.endswith(b"\n"):
                            skip_line_out = False
                            oversized += 1
                            skipped_offsets.append(next_offset)
                            break
                        if consumed >= max_bytes:
                            break
                    if skip_line_out or consumed >= max_bytes:
                        break
                    continue
                if not raw.endswith(b"\n"):
                    try:
                        json.loads(raw)
                    except (ValueError, RecursionError):
                        incomplete = True
                        break
                try:
                    record = json.loads(raw)
                except (ValueError, RecursionError):
                    malformed += 1
                    next_offset = handle.tell()
                    skipped_offsets.append(next_offset)
                    consumed = next_offset - offset
                    if consumed >= max_bytes:
                        break
                    continue
                if not isinstance(record, dict):
                    malformed += 1
                    next_offset = handle.tell()
                    skipped_offsets.append(next_offset)
                    consumed = next_offset - offset
                    if consumed >= max_bytes:
                        break
                    continue
                next_offset = handle.tell()
                records.append((start, next_offset, record))
                consumed = next_offset - offset
                if consumed >= max_bytes:
                    break
            bytes_read = handle.tell() - offset
        return (
            records,
            next_offset,
            oversized,
            malformed,
            incomplete,
            bytes_read,
            skipped_offsets,
            skip_line_out,
        )

    def _read_metadata_records(self, path: Path, limit: int = 40) -> tuple[list[dict[str, Any]], int]:
        records: list[dict[str, Any]] = []
        try:
            total_size = path.stat().st_size
        except OSError:
            return records, 0
        cap = min(MAX_METADATA_BYTES, self._metadata_allowance(), total_size)
        if total_size > 0 and cap <= 0:
            self._metadata_deferred = True
            return records, 0
        truncated_by_budget = False
        try:
            with path.open("rb") as handle:
                for _ in range(limit):
                    start = handle.tell()
                    if start >= cap:
                        if start < total_size:
                            truncated_by_budget = True
                        break
                    raw = handle.readline(cap - start + 1)
                    if not raw:
                        break
                    if len(raw) > cap - start or (not raw.endswith(b"\n") and start + len(raw) < total_size):
                        truncated_by_budget = True
                        break
                    try:
                        record = json.loads(raw)
                    except (ValueError, RecursionError):
                        continue
                    if isinstance(record, dict):
                        records.append(record)
                bytes_read = handle.tell()
                if truncated_by_budget and not records:
                    self._metadata_deferred = True
                return records, bytes_read
        except OSError:
            return records, 0

    def _codex_metadata(self, path: Path) -> tuple[dict[str, Any], int]:
        records, bytes_read = self._read_metadata_records(path)
        first: dict[str, Any] = records[0] if records and isinstance(records[0], dict) else {}
        payload_value = first.get("payload")
        payload: dict[str, Any] = payload_value if isinstance(payload_value, dict) else {}
        git_value = payload.get("git")
        git: dict[str, Any] = git_value if isinstance(git_value, dict) else {}
        cwd = _clean_json(str(payload.get("cwd") or ""))
        model = ""
        for record in records:
            if record.get("type") != "turn_context":
                continue
            context_value = record.get("payload")
            context: dict[str, Any] = context_value if isinstance(context_value, dict) else {}
            cwd = _clean_json(str(context.get("cwd") or cwd))
            model = _clean_json(str(context.get("model") or model))
        try:
            fallback_ts = max(0, int(path.stat().st_mtime * 1000))
        except OSError:
            fallback_ts = 0
        group_id = self._stable_id(_bounded_id(payload.get("session_id") or payload.get("id") or path.stem))
        try:
            relative_path = path.resolve().relative_to(self._path(".codex").resolve())
        except (OSError, ValueError):
            relative_path = Path(path.name)
        relative = relative_path.with_suffix("").as_posix()
        canonical_relative = relative
        if relative.startswith("archived_sessions/"):
            with contextlib.suppress(ValueError):
                canonical_relative = (
                    (Path("sessions") / relative_path.relative_to("archived_sessions")).with_suffix("").as_posix()
                )
        identity = payload.get("id") or group_id
        session_key = self._stable_id(_bounded_id(f"{identity}:{relative}"))
        canonical_session_id = self._stable_id(_bounded_id(f"{identity}:{canonical_relative}"))
        return (
            {
                "session_id": session_key,
                "canonical_session_id": canonical_session_id,
                "group_id": group_id,
                "cwd": cwd,
                "branch": _clean_json(str(git.get("branch") or "")),
                "model": model,
                "timestamp": _timestamp_ms(payload.get("timestamp"), fallback_ts),
            },
            bytes_read,
        )

    def _claude_metadata(self, path: Path) -> tuple[dict[str, Any], int]:
        session_id = path.stem
        cwd = ""
        branch = ""
        title = ""
        model = ""
        try:
            fallback_ts = max(0, int(path.stat().st_mtime * 1000))
        except OSError:
            fallback_ts = 0
        timestamp = fallback_ts
        timestamp_set = False
        records, bytes_read = self._read_metadata_records(path)
        for record in records:
            session_id = str(record.get("sessionId") or session_id)
            cwd = _clean_json(str(record.get("cwd") or cwd))
            branch = _clean_json(str(record.get("gitBranch") or branch))
            if record.get("type") == "ai-title" and isinstance(record.get("aiTitle"), str):
                title = _clean_json(record["aiTitle"])
            if record.get("type") == "assistant" and isinstance(record.get("message"), dict):
                model = _clean_json(str(record["message"].get("model") or model))
            if not timestamp_set:
                parsed_timestamp = _parse_timestamp(record.get("timestamp"))
                if parsed_timestamp is not None:
                    timestamp = parsed_timestamp
                    timestamp_set = True
        group_id = self._stable_id(_bounded_id(session_id))
        try:
            relative = path.resolve().relative_to(self._path(".claude/projects").resolve()).with_suffix("").as_posix()
        except (OSError, ValueError):
            relative = path.stem
        session_key = self._stable_id(_bounded_id(relative))
        return (
            {
                "session_id": session_key,
                "group_id": group_id,
                "cwd": cwd,
                "branch": branch,
                "model": model,
                "title": title,
                "timestamp": timestamp,
            },
            bytes_read,
        )

    @staticmethod
    def _file_uri_path(value: Any) -> str:
        if not isinstance(value, str) or not value:
            return ""
        parsed = urlsplit(value)
        if parsed.scheme != "file":
            return ""
        raw_path = unquote(parsed.path)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            raw_path = f"//{parsed.netloc}{raw_path}"
        if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[1].isalpha() and raw_path[2] == ":":
            raw_path = raw_path[1:]
        return _clean_json(raw_path[:4096])

    @staticmethod
    def _antigravity_conversation_info(path: Path) -> tuple[Path, str] | None:
        parts = path.parts
        try:
            brain_index = parts.index("brain")
        except ValueError:
            return None
        if brain_index + 1 >= len(parts):
            return None
        session_id = parts[brain_index + 1]
        if not session_id:
            return None
        home_root = Path(*parts[:brain_index]) if brain_index > 0 else Path("/")
        return home_root, session_id

    def _antigravity_meta_for(self, home_root: Path, session_id: str) -> tuple[dict[str, str], int]:
        cache_key = str(home_root)
        bytes_read = 0
        if cache_key not in self._antigravity_meta_cache:
            entries: dict[str, dict[str, str]] = {}
            project_paths: dict[str, str] = {}
            deferred = False
            projects_path = home_root / "projects.json"
            if self._plain_in_status(projects_path, home_root) == "ok":
                try:
                    size = projects_path.stat().st_size
                    allowance = self._metadata_allowance() - bytes_read
                    if size > MAX_ANTIGRAVITY_META_BYTES:
                        pass
                    elif size > allowance:
                        deferred = True
                    else:
                        raw = _read_bounded(projects_path, MAX_ANTIGRAVITY_META_BYTES)
                        bytes_read += len(raw)
                        parsed_projects = json.loads(raw.decode("utf-8", errors="replace"))
                        if isinstance(parsed_projects, dict):
                            for key, value in list(parsed_projects.items())[:MAX_CURSOR_META_ENTRIES]:
                                if isinstance(key, str) and isinstance(value, str):
                                    if key.startswith("/") or (len(key) > 2 and key[1] == ":"):
                                        project_paths[value] = _clean_json(key[:4096])
                                    elif value.startswith("/") or (len(value) > 2 and value[1] == ":"):
                                        project_paths[key] = _clean_json(value[:4096])
                except (OSError, ValueError, RecursionError):
                    pass
            metadata_path = home_root / "cache" / "conversation_metadata.json"
            if not deferred and self._plain_in_status(metadata_path, home_root) == "ok":
                try:
                    size = metadata_path.stat().st_size
                    allowance = self._metadata_allowance() - bytes_read
                    if size > MAX_ANTIGRAVITY_META_BYTES:
                        pass
                    elif size > allowance:
                        deferred = True
                    else:
                        raw = _read_bounded(metadata_path, MAX_ANTIGRAVITY_META_BYTES)
                        bytes_read += len(raw)
                        parsed_metadata = json.loads(raw.decode("utf-8", errors="replace"))
                        conversations = (
                            parsed_metadata.get("conversations") if isinstance(parsed_metadata, dict) else None
                        )
                        if isinstance(conversations, dict):
                            for conversation_id, value in list(conversations.items())[:MAX_CURSOR_META_ENTRIES]:
                                if not isinstance(conversation_id, str) or not isinstance(value, dict):
                                    continue
                                summary = value.get("summary")
                                if not isinstance(summary, dict):
                                    continue
                                title = summary.get("Title")
                                clean_title = _clean_json(title[:200]) if isinstance(title, str) else ""
                                cwd = ""
                                project_id = summary.get("ProjectID")
                                if isinstance(project_id, str):
                                    cwd = project_paths.get(project_id, "")
                                uris = summary.get("WorkspaceURIs")
                                if not cwd and isinstance(uris, list):
                                    for uri in uris[:16]:
                                        cwd = self._file_uri_path(uri)
                                        if cwd:
                                            break
                                entries[conversation_id] = {"title": clean_title, "cwd": cwd}
                except (OSError, ValueError, RecursionError):
                    pass
            if deferred:
                self._metadata_deferred = True
                return {}, 0
            self._antigravity_meta_cache[cache_key] = (entries, bytes_read)
        entries, first_bytes = self._antigravity_meta_cache[cache_key]
        return entries.get(session_id, {}), first_bytes if bytes_read else 0

    def _antigravity_metadata(self, path: Path) -> tuple[dict[str, Any], int]:
        info = self._antigravity_conversation_info(path)
        meta_bytes = 0
        if info is not None:
            home_root, conversation_id = info
            meta, meta_bytes = self._antigravity_meta_for(home_root, conversation_id)
        else:
            conversation_id = path.stem
            meta = {}
        try:
            fallback_ts = max(0, int(path.stat().st_mtime * 1000))
        except OSError:
            fallback_ts = 0
        records, records_bytes = self._read_metadata_records(path)
        timestamp = fallback_ts
        timestamp_set = False
        model = ""
        for record in records:
            if not timestamp_set:
                parsed_ts = _parse_timestamp(record.get("created_at"))
                if parsed_ts is not None:
                    timestamp = parsed_ts
                    timestamp_set = True
            if isinstance(record.get("model"), str) and record["model"].strip():
                model = _clean_json(record["model"].strip()[:200])
        session_key = self._stable_id(_bounded_id(conversation_id))
        return (
            {
                "session_id": session_key,
                "group_id": session_key,
                "cwd": meta.get("cwd", ""),
                "branch": "",
                "model": model,
                "title": meta.get("title", ""),
                "timestamp": timestamp,
            },
            records_bytes + meta_bytes,
        )

    def _metadata_allowance(self) -> int:
        cap = MAX_METADATA_READ_BYTES - self._run_metadata_bytes
        if self.run_budget_bytes is not None:
            cap = min(cap, self.run_budget_bytes - self._run_read_bytes)
        if self._run_metadata_bytes == 0:
            # Guarantee one bounded metadata unit per run so a tiny run budget
            # cannot starve forward progress. The aggregate metadata cap still
            # applies because the floor only exists while nothing is charged.
            cap = max(cap, MAX_METADATA_READ_BYTES)
        return max(0, cap)

    def _charge_metadata(self, bytes_read: int) -> None:
        amount = max(0, int(bytes_read))
        self._run_metadata_bytes += amount
        self._run_read_bytes += amount

    def _metadata_scan_state(self, name: str) -> dict[str, Any]:
        scans = self.state.setdefault("metadata_scans", {})
        if not isinstance(scans, dict):
            scans = {}
            self.state["metadata_scans"] = scans
        scan = scans.get(name)
        if not isinstance(scan, dict):
            scan = {"position": "", "warmed": False, "entries": {}}
            scans[name] = scan
        else:
            scan.setdefault("position", "")
            scan.setdefault("warmed", False)
            if not isinstance(scan.get("entries"), dict):
                scan["entries"] = {}
        return scan

    @staticmethod
    def _cursor_meta_entry(parsed: dict[str, Any]) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        title = parsed.get("title")
        cwd = parsed.get("cwd")
        model = parsed.get("model")
        if isinstance(title, str) and title.strip():
            entry["title"] = _clean_json(title.strip()[:200])
        if isinstance(cwd, str) and cwd.strip():
            entry["cwd"] = _clean_json(cwd.strip()[:1024])
        if isinstance(model, str) and model.strip():
            entry["model"] = _clean_json(model.strip()[:200])
        for field in ("createdAtMs", "updatedAtMs"):
            value = parsed.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                entry[field] = int(value)
        return entry

    def _cursor_meta_index(self) -> dict[str, dict[str, Any]]:
        """Build the Cursor chat metadata index with a resumable, budgeted scan.

        A deterministic ``workspace/chat`` cursor survives across runs. Each run
        revalidates cached entries by mtime and size, charges every meta.json read
        to the run metadata allowance, and stops at the cursor when the aggregate
        metadata cap is reached so the next run continues forward instead of
        rescanning the same early entries.
        """
        if self._cursor_meta_cache is not None:
            return self._cursor_meta_cache
        scan = self._metadata_scan_state("cursor")
        cache: dict[str, Any] = scan["entries"]
        position = str(scan.get("position") or "")
        warmed = bool(scan.get("warmed"))
        pos_workspace, _, pos_chat = position.partition("/")
        root = self._path(".cursor/chats")
        stopped = False
        last_done = position
        if _safe_dir(root, self.home):
            raw_workspaces = _bounded_dir_entries(
                root,
                MAX_CURSOR_META_WORKSPACES + 1,
                after=pos_workspace,
                inclusive=bool(pos_workspace),
            )
            more_workspaces = len(raw_workspaces) > MAX_CURSOR_META_WORKSPACES
            workspace_entries = raw_workspaces[:MAX_CURSOR_META_WORKSPACES]
            attempts = 0
            for workspace in workspace_entries:
                if stopped:
                    break
                if not workspace.is_dir() or workspace.is_symlink():
                    continue
                workspace_name = workspace.name
                if pos_workspace and not pos_chat and workspace_name == pos_workspace:
                    continue
                chat_after = pos_chat if workspace_name == pos_workspace else ""
                remaining = MAX_CURSOR_META_ENTRIES - attempts
                if remaining <= 0:
                    stopped = True
                    break
                raw_chats = _bounded_dir_entries(workspace, remaining + 1, after=chat_after)
                more_chats = len(raw_chats) > remaining
                chats = raw_chats[:remaining]
                for chat in chats:
                    if attempts >= MAX_CURSOR_META_ENTRIES:
                        stopped = True
                        break
                    key = f"{workspace_name}/{chat.name}"
                    if not chat.is_dir() or chat.is_symlink():
                        attempts += 1
                        last_done = key
                        continue
                    meta_path = chat / "meta.json"
                    if self._plain_in_status(meta_path, chat) != "ok":
                        attempts += 1
                        last_done = key
                        continue
                    try:
                        meta_stat = meta_path.stat()
                    except OSError:
                        attempts += 1
                        last_done = key
                        continue
                    mtime_ns = max(0, int(meta_stat.st_mtime_ns))
                    size = int(meta_stat.st_size)
                    cached = cache.get(key)
                    if isinstance(cached, dict) and cached.get("mtime_ns") == mtime_ns and cached.get("size") == size:
                        attempts += 1
                        last_done = key
                        continue
                    if size > MAX_CONFIG_BYTES:
                        attempts += 1
                        last_done = key
                        continue
                    if size > self._metadata_allowance():
                        stopped = True
                        break
                    try:
                        raw = _read_bounded(meta_path, MAX_CONFIG_BYTES)
                    except OSError:
                        attempts += 1
                        last_done = key
                        continue
                    self._charge_metadata(len(raw))
                    attempts += 1
                    try:
                        parsed = json.loads(raw.decode("utf-8", errors="replace"))
                    except (ValueError, RecursionError):
                        cache.pop(key, None)
                        last_done = key
                        continue
                    if not isinstance(parsed, dict):
                        cache.pop(key, None)
                        last_done = key
                        continue
                    cache[key] = {
                        "mtime_ns": mtime_ns,
                        "size": size,
                        "entry": self._cursor_meta_entry(parsed),
                    }
                    last_done = key
                if stopped:
                    break
                if more_chats or attempts >= MAX_CURSOR_META_ENTRIES:
                    stopped = True
                    break
            if not stopped and more_workspaces and workspace_entries:
                stopped = True
                last_done = f"{workspace_entries[-1].name}/"
            while len(cache) > MAX_CURSOR_META_CACHE_ENTRIES:
                cache.pop(next(iter(cache)))
        if stopped:
            scan["position"] = last_done
            self._checkpoint(force=True)
            if not warmed:
                self._has_more = True
        else:
            scan["position"] = ""
            scan["warmed"] = True
            self._checkpoint(force=True)
        self._cursor_meta_cache = {
            key.split("/", 1)[-1]: dict(value["entry"])
            for key, value in cache.items()
            if isinstance(value, dict) and isinstance(value.get("entry"), dict)
        }
        return self._cursor_meta_cache

    def _cursor_metadata(self, path: Path) -> tuple[dict[str, Any], int]:
        session_id = path.stem
        parts = path.parts
        group_id = session_id
        if len(parts) >= 4 and parts[-2] == "subagents":
            group_id = parts[-3]
        meta = self._cursor_meta_index().get(session_id, {})
        try:
            fallback_ts = max(0, int(path.stat().st_mtime * 1000))
        except OSError:
            fallback_ts = 0
        records, bytes_read = self._read_metadata_records(path)
        timestamp = _timestamp_ms(meta.get("createdAtMs"), fallback_ts)
        timestamp_set = "createdAtMs" in meta
        for record in records:
            if not timestamp_set:
                parsed_ts = _parse_timestamp(record.get("timestamp") or record.get("createdAt"))
                if parsed_ts is not None:
                    timestamp = parsed_ts
                    timestamp_set = True
            if isinstance(record.get("model"), str) and record["model"].strip() and not meta.get("model"):
                meta = {**meta, "model": _clean_json(record["model"].strip()[:200])}
        session_key = self._stable_id(_bounded_id(session_id))
        group_key = self._stable_id(_bounded_id(group_id))
        return (
            {
                "session_id": session_key,
                "group_id": group_key,
                "cwd": str(meta.get("cwd") or ""),
                "branch": "",
                "model": str(meta.get("model") or ""),
                "title": str(meta.get("title") or ""),
                "timestamp": timestamp,
            },
            bytes_read,
        )

    @staticmethod
    def _text_from_blocks(content: Any, text_types: set[str]) -> tuple[str, list[str], int]:
        if isinstance(content, str):
            return content, [], 0
        if not isinstance(content, list):
            return "", [], 0
        texts: list[str] = []
        tools: list[str] = []
        skipped = 0
        for block in content:
            if not isinstance(block, dict):
                skipped += 1
                continue
            kind = block.get("type")
            if kind in text_types and isinstance(block.get("text"), str):
                texts.append(block["text"])
            elif kind == "tool_use" and isinstance(block.get("name"), str):
                tools.append(str(block["name"])[:200])
            else:
                skipped += 1
        return "\n".join(texts), tools, skipped

    def _codex_messages(
        self, records: Iterable[tuple[int, int, dict[str, Any]]], fallback_ts: int
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for _, record_end, record in records:
            if record.get("type") == "turn_context" and isinstance(record.get("payload"), dict):
                continue
            if record.get("type") != "response_item":
                continue
            payload = record.get("payload")
            if not isinstance(payload, dict) or payload.get("type") != "message":
                continue
            role = payload.get("role")
            if role not in ("user", "assistant"):
                continue
            text, _, _ = self._text_from_blocks(payload.get("content"), {"input_text", "output_text", "text"})
            if not text.strip():
                continue
            stripped = text.lstrip()
            if role == "user" and stripped.startswith(
                (
                    "# AGENTS.md instructions",
                    "<skills_instructions>",
                    "<environment_context>",
                    "<permissions instructions>",
                    "<INSTRUCTIONS>",
                )
            ):
                continue
            source_id = _bounded_id(payload.get("id") or f"offset-{record_end}")
            messages.append(
                {
                    "key": source_id,
                    "role": str(role),
                    "kind": "chat",
                    "content": text,
                    "ts": _timestamp_ms(record.get("timestamp"), fallback_ts),
                    "metadata": {},
                    "offset": record_end,
                }
            )
        return messages

    def _claude_messages(
        self, records: Iterable[tuple[int, int, dict[str, Any]]], fallback_ts: int
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for _, record_end, record in records:
            kind = record.get("type")
            if kind not in ("user", "assistant"):
                continue
            if record.get("isMeta"):
                continue
            message = record.get("message")
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role not in ("user", "assistant"):
                continue
            text, tools, skipped = self._text_from_blocks(message.get("content"), {"text", "input_text", "output_text"})
            content = text
            message_kind = "chat"
            if not content.strip() and tools:
                content = "Tool call: " + ", ".join(tools[:10])
                message_kind = "tool"
            if not content.strip():
                continue
            source_id = _bounded_id(record.get("uuid") or record.get("messageId") or f"offset-{record_end}")
            metadata: dict[str, Any] = {}
            if record.get("isSidechain"):
                metadata["sidechain"] = True
            if skipped:
                metadata["skipped_blocks"] = skipped
            if tools:
                metadata["tools"] = tools[:10]
            if kind == "assistant" and isinstance(message.get("model"), str):
                metadata["model"] = message["model"][:200]
            messages.append(
                {
                    "key": source_id,
                    "role": str(role),
                    "kind": message_kind,
                    "content": content,
                    "ts": _timestamp_ms(record.get("timestamp"), fallback_ts),
                    "metadata": metadata,
                    "offset": record_end,
                }
            )
        return messages

    @staticmethod
    def _strip_antigravity_user_text(content: str) -> str:
        text = content.strip()
        opener = "<USER_REQUEST>"
        start = text.find(opener)
        if start != -1:
            body_start = start + len(opener)
            closer = text.rfind("</USER_REQUEST>")
            text = text[body_start : closer if closer >= body_start else None]
        text = re.sub(r"^\s*<timestamp>[\s\S]*?</timestamp>\s*", "", text, flags=re.IGNORECASE)
        while True:
            wrapper = re.match(r"(?is)^\s*<orca_context>[\s\S]*?</orca_context>\s*", text)
            if wrapper is None:
                break
            text = text[wrapper.end() :]
        text = text.strip()
        if text.startswith("[Orca:") and text.endswith("]"):
            return ""
        return text

    @staticmethod
    def _strip_antigravity_assistant_text(content: str) -> str:
        text = content.strip()
        echo = re.search(r"(?ims)(?:^|\n)user\s*\n*\s*<USER_REQUEST>", text)
        if echo is not None:
            text = text[: echo.start()].rstrip()
        text = re.sub(r"(?is)\s*<ADDITIONAL_METADATA>[\s\S]*?</ADDITIONAL_METADATA>\s*$", "", text)
        return text.strip()

    def _antigravity_messages(
        self, records: Iterable[tuple[int, int, dict[str, Any]]], fallback_ts: int
    ) -> tuple[list[dict[str, Any]], bool]:
        messages: list[dict[str, Any]] = []
        first_record: dict[str, Any] | None = None
        saw_user = False
        for _, record_end, record in records:
            if first_record is None:
                first_record = record
            source = str(record.get("source") or "")
            kind = str(record.get("type") or "")
            content = record.get("content")
            if not isinstance(content, str):
                continue
            role: str | None = None
            text = ""
            if source in ("USER_EXPLICIT", "USER") and kind in ("USER_INPUT", "REQUEST"):
                text = self._strip_antigravity_user_text(content)
                role = "user"
            elif source == "MODEL" and kind == "PLANNER_RESPONSE":
                text = self._strip_antigravity_assistant_text(content)
                role = "assistant"
            if role is None or not text:
                continue
            if role == "user":
                saw_user = True
            metadata: dict[str, Any] = {}
            if isinstance(record.get("step_index"), int) and not isinstance(record.get("step_index"), bool):
                metadata["step_index"] = record["step_index"]
            source_id = _bounded_id(record.get("id") or f"{record.get('step_index', 'step')}:{record_end}")
            messages.append(
                {
                    "key": source_id,
                    "role": role,
                    "kind": "chat",
                    "content": text,
                    "ts": _timestamp_ms(record.get("created_at"), fallback_ts),
                    "metadata": metadata,
                    "offset": record_end,
                }
            )
        if (
            not saw_user
            and first_record is not None
            and first_record.get("step_index") == 0
            and first_record.get("source") == "SYSTEM"
        ):
            return [], True
        return messages, False

    @staticmethod
    def _strip_cursor_user_text(text: str) -> str:
        value = text.strip()
        value = re.sub(r"^\s*<timestamp>[\s\S]*?</timestamp>\s*", "", value, flags=re.IGNORECASE)
        opener = "<user_query>"
        start = value.lower().find(opener)
        if start != -1:
            body_start = start + len(opener)
            closer = value.lower().find("</user_query>", body_start)
            value = value[body_start : closer if closer != -1 else None]
        stripped = value.strip()
        if stripped.lower().startswith("<user_info>") and "<user_query>" not in stripped.lower():
            return ""
        return stripped

    def _cursor_messages(
        self, records: Iterable[tuple[int, int, dict[str, Any]]], fallback_ts: int
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for _, record_end, record in records:
            role = record.get("role")
            if role not in ("user", "assistant"):
                continue
            synthetic_reason = record.get("synthetic_reason")
            if role == "user" and isinstance(synthetic_reason, str) and synthetic_reason.strip():
                continue
            message = record.get("message")
            raw_content = message.get("content") if isinstance(message, dict) else record.get("content")
            if raw_content is None and isinstance(message, dict):
                raw_content = record.get("content")
            text, tools, skipped = self._text_from_blocks(raw_content, {"text", "input_text", "output_text"})
            if role == "user":
                text = self._strip_cursor_user_text(text)
            message_kind = "chat"
            if not text.strip() and tools:
                text = "Tool call: " + ", ".join(tools[:10])
                message_kind = "tool"
            if not text.strip():
                continue
            metadata: dict[str, Any] = {}
            if skipped:
                metadata["skipped_blocks"] = skipped
            if tools:
                metadata["tools"] = tools[:10]
            if role == "assistant" and isinstance(message, dict) and isinstance(message.get("model"), str):
                metadata["model"] = message["model"][:200]
            source_id = _bounded_id(record.get("id") or record.get("uuid") or f"offset-{record_end}")
            messages.append(
                {
                    "key": source_id,
                    "role": str(role),
                    "kind": message_kind,
                    "content": text,
                    "ts": _timestamp_ms(record.get("timestamp") or record.get("createdAt"), fallback_ts),
                    "metadata": metadata,
                    "offset": record_end,
                }
            )
        return messages

    @staticmethod
    def _opencode_model(raw: Any) -> str:
        parsed = raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except (RecursionError, ValueError):
                return raw[:200]
        if isinstance(parsed, dict):
            return str(parsed.get("id") or parsed.get("modelID") or "")[:200]
        return ""

    @staticmethod
    def _opencode_validate_schema(connection: sqlite3.Connection) -> set[str]:
        tables = {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "session" not in tables:
            raise sqlite3.DatabaseError("OpenCode session table is missing")
        if "message" not in tables and "session_message" not in tables:
            raise sqlite3.DatabaseError("OpenCode message tables are missing")
        if "message" in tables and "part" not in tables:
            raise sqlite3.DatabaseError("OpenCode part table is missing")
        for table in OPENCODE_SESSION_TABLES:
            if table not in tables:
                continue
            columns = {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}
            missing = OPENCODE_REQUIRED_COLUMNS[table] - columns
            if missing:
                raise sqlite3.DatabaseError(f"OpenCode {table} columns are missing: {sorted(missing)[0]}")
        return tables

    def _opencode_sessions(self, path: Path) -> tuple[list[dict[str, Any]], int]:
        connection = self._open_session_db(path)
        try:
            connection.execute("BEGIN")
            tables = self._opencode_validate_schema(connection)

            def latest(table: str) -> str:
                if table not in tables:
                    return "0"
                return f"COALESCE((SELECT MAX(time_updated) FROM {table} WHERE session_id = s.id), 0)"

            def row_stat(table: str, function: str) -> str:
                if table not in tables:
                    return "0"
                return f"COALESCE((SELECT {function}(rowid) FROM {table} WHERE session_id = s.id), 0)"

            effective = (
                f"MAX(COALESCE(s.time_updated, 0), {latest('message')}, {latest('part')}, {latest('session_message')})"
            )
            total = int(connection.execute("SELECT count(*) FROM session").fetchone()[0])
            rows = connection.execute(
                "SELECT s.id, s.parent_id, s.title, s.directory, s.model, "
                "s.time_created, s.time_updated, "
                f"{effective} AS effective_updated, "
                f"{row_stat('message', 'COUNT')} AS message_count, "
                f"{row_stat('message', 'MAX')} AS message_rowid, "
                f"{row_stat('part', 'COUNT')} AS part_count, "
                f"{row_stat('part', 'MAX')} AS part_rowid, "
                f"{row_stat('session_message', 'COUNT')} AS projection_count, "
                f"{row_stat('session_message', 'MAX')} AS projection_rowid "
                "FROM session s ORDER BY effective_updated DESC, s.id LIMIT ?",
                (MAX_SESSION_FILES,),
            ).fetchall()
        finally:
            connection.close()
        sessions = []
        for row in rows:
            sessions.append(
                {
                    "id": str(row["id"]),
                    "parent_id": str(row["parent_id"] or ""),
                    "title": str(row["title"] or ""),
                    "directory": str(row["directory"] or ""),
                    "model": self._opencode_model(row["model"]),
                    "time_created": max(0, int(row["time_created"] or 0)),
                    "time_updated": max(0, int(row["time_updated"] or 0)),
                    "effective_updated": max(
                        0,
                        int(row["effective_updated"] or row["time_updated"] or 0),
                    ),
                    "revision": ":".join(
                        str(int(row[name] or 0))
                        for name in (
                            "effective_updated",
                            "message_count",
                            "message_rowid",
                            "part_count",
                            "part_rowid",
                            "projection_count",
                            "projection_rowid",
                        )
                    ),
                }
            )
        return sessions, total

    @staticmethod
    def _opencode_text_blocks(raw: Any) -> tuple[list[str], list[str]]:
        texts: list[str] = []
        tools: list[str] = []
        if isinstance(raw, str):
            return ([raw] if raw.strip() else []), tools
        if not isinstance(raw, list):
            return texts, tools
        for block in raw:
            if isinstance(block, str):
                if block.strip():
                    texts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind in {"text", "input_text", "output_text"}:
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text)
            elif kind in {"tool", "tool_use", "tool-call"}:
                name = block.get("tool") or block.get("name")
                if isinstance(name, str) and name:
                    tools.append(name[:200])
        return texts, tools

    def _opencode_legacy_message(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        data: dict[str, Any],
        part_rows: list[sqlite3.Row],
        parts_total: int,
    ) -> tuple[dict[str, Any] | None, int]:
        role = data.get("role")
        skipped_parts = max(0, parts_total - len(part_rows))
        if role not in {"user", "assistant"}:
            return None, skipped_parts
        texts: list[str] = []
        tools: list[str] = []
        for part in part_rows:
            part_bytes = int(part["bytes"] or 0)
            if part_bytes > MAX_JSONL_LINE_BYTES:
                skipped_parts += 1
                continue
            raw = connection.execute(
                "SELECT substr(CAST(data AS BLOB), 1, ?) FROM part WHERE id = ?",
                (MAX_JSONL_LINE_BYTES, part["id"]),
            ).fetchone()
            if raw is None:
                skipped_parts += 1
                continue
            try:
                payload = json.loads(raw[0])
            except (RecursionError, TypeError, ValueError):
                skipped_parts += 1
                continue
            if not isinstance(payload, dict):
                skipped_parts += 1
                continue
            kind = payload.get("type")
            if kind == "text":
                text = payload.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text)
            elif kind == "tool":
                name = payload.get("tool")
                if isinstance(name, str) and name:
                    tools.append(name[:200])
        content = "\n".join(texts)
        message_kind = "chat"
        if not content.strip() and tools:
            content = "Tool call: " + ", ".join(tools[:10])
            message_kind = "tool"
        if not content.strip():
            return None, skipped_parts
        metadata: dict[str, Any] = {}
        if tools:
            metadata["tools"] = tools[:10]
        if skipped_parts:
            metadata["skipped_parts"] = skipped_parts
        raw_ts = data.get("time", {}).get("created") if isinstance(data.get("time"), dict) else None
        return (
            {
                "key": f"legacy:{row['id']}",
                "role": str(role),
                "kind": message_kind,
                "content": content,
                "ts": _timestamp_ms(raw_ts, int(row["time_created"] or 0)),
                "metadata": metadata,
            },
            skipped_parts,
        )

    def _opencode_projection_message(self, row: sqlite3.Row, data: dict[str, Any]) -> dict[str, Any] | None:
        kind = row["type"]
        if kind == "user":
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                return None
            role = "user"
            content = text
            message_kind = "chat"
            metadata: dict[str, Any] = {}
        elif kind == "assistant":
            texts, tools = self._opencode_text_blocks(data.get("content"))
            content = "\n".join(texts)
            message_kind = "chat"
            if not content.strip() and tools:
                content = "Tool call: " + ", ".join(tools[:10])
                message_kind = "tool"
            if not content.strip():
                return None
            role = "assistant"
            metadata = {}
            if tools:
                metadata["tools"] = tools[:10]
            model = data.get("model")
            if isinstance(model, dict) and isinstance(model.get("id"), str):
                metadata["model"] = model["id"][:200]
        else:
            return None
        raw_ts = data.get("time", {}).get("created") if isinstance(data.get("time"), dict) else None
        return {
            "key": f"sm:{row['id']}",
            "role": role,
            "kind": message_kind,
            "content": content,
            "ts": _timestamp_ms(raw_ts, int(row["time_created"] or 0)),
            "metadata": metadata,
        }

    def _opencode_message_batch(
        self,
        path: Path,
        session_id: str,
        offset: int,
        max_bytes: int,
        max_messages: int,
    ) -> dict[str, Any]:
        """Read one bounded OpenCode message batch from the local database."""
        connection = self._open_session_db(path)
        try:
            connection.execute("BEGIN")
            tables = self._opencode_validate_schema(connection)
            legacy_total = (
                int(
                    connection.execute(
                        "SELECT count(*) FROM message WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()[0]
                )
                if "message" in tables
                else 0
            )
            projection_total = (
                int(
                    connection.execute(
                        "SELECT count(*) FROM session_message WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()[0]
                )
                if "session_message" in tables
                else 0
            )
            source = "mixed" if legacy_total and projection_total else ("legacy" if legacy_total else "session_message")
            if source == "mixed":
                total = legacy_total + projection_total
                rows = connection.execute(
                    "SELECT source, id, type, time_created, bytes FROM ("
                    "SELECT 0 AS source_order, 'legacy' AS source, id AS id, NULL AS type, "
                    "time_created AS time_created, octet_length(data) AS bytes FROM message WHERE session_id = ? "
                    "UNION ALL "
                    "SELECT 1 AS source_order, 'session_message' AS source, id AS id, "
                    "type AS type, time_created AS time_created, octet_length(data) AS bytes "
                    "FROM session_message WHERE session_id = ?"
                    ") ORDER BY source_order, time_created, id LIMIT ? OFFSET ?",
                    (session_id, session_id, max(0, max_messages), max(0, offset)),
                ).fetchall()
            elif source == "legacy":
                total = legacy_total
                rows = connection.execute(
                    "SELECT 'legacy' AS source, id, NULL AS type, time_created, "
                    "octet_length(data) AS bytes FROM message "
                    "WHERE session_id = ? ORDER BY time_created, id LIMIT ? OFFSET ?",
                    (session_id, max(0, max_messages), max(0, offset)),
                ).fetchall()
            elif "session_message" in tables:
                total = projection_total
                rows = connection.execute(
                    "SELECT 'session_message' AS source, id, type, time_created, octet_length(data) AS bytes "
                    "FROM session_message WHERE session_id = ? "
                    "ORDER BY seq, id LIMIT ? OFFSET ?",
                    (session_id, max(0, max_messages), max(0, offset)),
                ).fetchall()
            else:
                total = 0
                rows = []
            messages: list[dict[str, Any]] = []
            skipped = 0
            skipped_offsets: list[int] = []
            part_skipped_counts: dict[int, int] = {}
            bytes_read = 0
            consumed_any = False
            index = max(0, offset)
            budget_stopped = False
            if max_messages <= 0 or max_bytes <= 0:
                return {
                    "messages": [],
                    "next_offset": index,
                    "total": total,
                    "skipped": 0,
                    "skipped_offsets": [],
                    "part_skipped_counts": {},
                    "bytes": 0,
                    "complete": index >= total,
                    "budget_stopped": index < total,
                    "source": source,
                }
            for row in rows:
                row_source = str(row["source"])
                row_bytes = int(row["bytes"] or 0)
                row_charge = min(row_bytes, MAX_JSONL_LINE_BYTES + 1)
                part_rows: list[sqlite3.Row] = []
                parts_total = 0
                parts_charge = 0
                if row_source == "legacy" and "part" in tables:
                    parts_total = int(
                        connection.execute(
                            "SELECT count(*) FROM part WHERE message_id = ?",
                            (row["id"],),
                        ).fetchone()[0]
                    )
                    part_rows = []
                    parts_charge = 0
                    cursor = connection.execute(
                        "SELECT id, time_created, octet_length(data) AS bytes FROM part "
                        "WHERE message_id = ? ORDER BY time_created, id",
                        (row["id"],),
                    )
                    part_budget_reached = False
                    while len(part_rows) < MAX_OPENCODE_PART_ROWS and not part_budget_reached:
                        batch = cursor.fetchmany(min(256, MAX_OPENCODE_PART_ROWS - len(part_rows)))
                        if not batch:
                            break
                        for part in batch:
                            charge = min(int(part["bytes"] or 0), MAX_JSONL_LINE_BYTES + 1)
                            if part_rows and parts_charge + charge > MAX_JSONL_LINE_BYTES:
                                part_budget_reached = True
                                break
                            part_rows.append(part)
                            parts_charge += charge
                if consumed_any and bytes_read + row_charge + parts_charge > max_bytes:
                    budget_stopped = True
                    break
                consumed_any = True
                index += 1
                bytes_read += row_charge + parts_charge
                if row_bytes > MAX_JSONL_LINE_BYTES:
                    skipped += 1
                    skipped_offsets.append(index)
                    continue
                if row_source == "legacy":
                    raw = connection.execute(
                        "SELECT substr(CAST(data AS BLOB), 1, ?) FROM message WHERE id = ?",
                        (MAX_JSONL_LINE_BYTES, row["id"]),
                    ).fetchone()
                else:
                    raw = connection.execute(
                        "SELECT substr(CAST(data AS BLOB), 1, ?) FROM session_message WHERE id = ?",
                        (MAX_JSONL_LINE_BYTES, row["id"]),
                    ).fetchone()
                if raw is None:
                    skipped += 1
                    skipped_offsets.append(index)
                    continue
                try:
                    data = json.loads(raw[0])
                except (RecursionError, TypeError, ValueError):
                    skipped += 1
                    skipped_offsets.append(index)
                    continue
                if not isinstance(data, dict):
                    skipped += 1
                    skipped_offsets.append(index)
                    continue
                if row_source == "legacy":
                    message, part_skipped = self._opencode_legacy_message(connection, row, data, part_rows, parts_total)
                    if part_skipped:
                        skipped += part_skipped
                        part_skipped_counts[index] = part_skipped
                else:
                    message = self._opencode_projection_message(row, data)
                if message is not None:
                    message["row_offset"] = index
                    message["source"] = row_source
                    messages.append(message)
            return {
                "messages": messages,
                "next_offset": index,
                "total": total,
                "skipped": skipped,
                "skipped_offsets": skipped_offsets,
                "part_skipped_counts": part_skipped_counts,
                "bytes": bytes_read,
                "complete": index >= total,
                "budget_stopped": budget_stopped,
                "source": source,
            }
        finally:
            connection.close()

    def _opencode_skipped_under_cap(
        self,
        path: Path,
        session_id: str,
        cap: int = 0,
        *,
        start_offset: int = 0,
        source_mode: str = "",
        migration: bool = False,
        migration_fingerprints: Counter | None = None,
        migration_suppressed: dict[str, dict[str, Any]] | None = None,
        imported_fingerprints: Counter | None = None,
    ) -> dict[str, Any]:
        offset = max(0, start_offset)
        total = 0
        importable = 0
        malformed = 0
        counts = migration_fingerprints if migration_fingerprints is not None else Counter()
        suppressed = migration_suppressed if migration_suppressed is not None else {}
        imported_counts = imported_fingerprints if imported_fingerprints is not None else Counter()
        while True:
            batch = self._opencode_message_batch(
                path,
                session_id,
                offset,
                8 * 1024 * 1024,
                1000,
            )
            total = int(batch["total"])
            for message in batch["messages"]:
                raw_source_id = str(message["key"])
                suppression_key = self._suppression_key(raw_source_id)
                redacted_text = _clean_json(self.redactor.text(message["content"]))
                if not _chunk_text(redacted_text):
                    continue
                full_digest = _sha256(redacted_text.encode("utf-8"))
                fingerprint = self._migration_fingerprint_key(
                    str(message["role"]),
                    str(message["kind"]),
                    full_digest,
                )
                entry = suppressed.get(suppression_key)
                if entry is not None:
                    stored_fingerprint = entry.get("fingerprint", "")
                    if not stored_fingerprint or stored_fingerprint == fingerprint:
                        if migration and not entry.get("counted"):
                            if counts.get(fingerprint, 0) > 0:
                                counts[fingerprint] -= 1
                            entry["counted"] = True
                        continue
                    suppressed.pop(suppression_key, None)
                if batch["source"] == "mixed" and message.get("source") == "legacy":
                    counts[fingerprint] = counts.get(fingerprint, 0) + 1
                    importable += 1
                    continue
                if batch["source"] == "mixed" and counts.get(fingerprint, 0) > 0:
                    counts[fingerprint] -= 1
                    if imported_counts.get(fingerprint, 0) > 0:
                        imported_counts[fingerprint] -= 1
                        suppressed[suppression_key] = {
                            "fingerprint": fingerprint,
                            "mode": source_mode,
                            "counted": True,
                        }
                    continue
                if batch["source"] == "mixed":
                    importable += 1
                    continue
                importable += 1
                if migration and counts.get(fingerprint, 0) > 0:
                    counts[fingerprint] -= 1
                    suppressed[suppression_key] = {
                        "fingerprint": fingerprint,
                        "mode": source_mode,
                        "counted": True,
                    }
            malformed += int(batch["skipped"])
            self._run_read_bytes += int(batch["bytes"])
            next_offset = int(batch["next_offset"])
            if next_offset <= offset and not batch["complete"]:
                raise sqlite3.DatabaseError("OpenCode skipped-count scan made no progress")
            offset = next_offset
            complete = bool(batch["complete"] or offset >= total)
            if complete:
                return {
                    "importable": importable,
                    "malformed": malformed,
                    "total": total,
                    "offset": offset,
                    "complete": True,
                    "source": batch["source"],
                }
            if self.run_budget_bytes is not None and self._run_read_bytes >= self.run_budget_bytes:
                return {
                    "importable": importable,
                    "malformed": malformed,
                    "total": total,
                    "offset": offset,
                    "complete": False,
                    "source": batch["source"],
                }

    @staticmethod
    def _complete_source_ids(messages: list[dict[str, Any]]) -> set[str]:
        parts_by_id: dict[str, set[int]] = {}
        expected: dict[str, int] = {}
        for message in messages:
            metadata_value = message.get("metadata")
            metadata: dict[str, Any] = metadata_value if isinstance(metadata_value, dict) else {}
            imported_value = metadata.get("import")
            imported: dict[str, Any] = imported_value if isinstance(imported_value, dict) else {}
            source_id = imported.get("source_message_id")
            if not isinstance(source_id, str):
                continue
            part = imported.get("part")
            parts = imported.get("parts")
            if isinstance(part, int) and isinstance(parts, int) and parts > 0:
                parts_by_id.setdefault(source_id, set()).add(part)
                expected[source_id] = max(expected.get(source_id, 0), parts)
            else:
                parts_by_id.setdefault(source_id, set()).add(1)
                expected[source_id] = 1
        return {source_id for source_id, parts in parts_by_id.items() if len(parts) >= expected.get(source_id, 1)}

    def _thread_source_ids(self, thread_id: str | None, source_mode: str | None = None) -> set[str]:
        if not thread_id:
            return set()
        messages = self.thread_store.messages.get(thread_id, [])
        if source_mode is not None:
            filtered = []
            for message in messages:
                metadata_value = message.get("metadata")
                metadata = metadata_value if isinstance(metadata_value, dict) else {}
                imported = metadata.get("import")
                if not isinstance(imported, dict):
                    continue
                stored_mode = imported.get("source_mode")
                if source_mode == "legacy":
                    if stored_mode not in (None, "", "legacy"):
                        continue
                elif stored_mode != source_mode:
                    continue
                filtered.append(message)
            messages = filtered
        return self._complete_source_ids(messages)

    def _file_counts(
        self,
        thread_id: str | None,
        path: Path,
        source_file: str | None = None,
    ) -> tuple[int, int, set[str]]:
        if not thread_id:
            return 0, 0, set()
        redacted_path = str(self.redactor.text(str(path)))
        messages = []
        for message in self.thread_store.messages.get(thread_id, []):
            if not isinstance(message.get("metadata"), dict):
                continue
            imported = message["metadata"].get("import")
            if not isinstance(imported, dict):
                continue
            if source_file is not None and imported.get("source_file") == source_file:
                messages.append(message)
                continue
            if imported.get("source_path") in (str(path), redacted_path):
                messages.append(message)
        if not messages:
            messages = list(self.thread_store.messages.get(thread_id, []))
        source_ids = self._complete_source_ids(messages)
        return len(source_ids), len(messages), source_ids

    async def _import_file(self, spec: HarnessSpec, path: Path, state: dict[str, Any]) -> bool:
        """Import one file. Returns True when more work remains in this file."""
        key = self._file_key(spec, path)
        record = self.state["files"].get(key, {})
        stat = await asyncio.to_thread(path.stat)
        previous_offset = int(record.get("offset", 0))
        previous_size = int(record.get("size", 0))
        same_size_rewrite = stat.st_size == previous_size and (
            int(record.get("mtime_ns", -1)) != max(0, int(stat.st_mtime_ns))
            or int(record.get("ctime_ns", -1)) != max(0, int(stat.st_ctime_ns))
        )
        retry_rewrite = bool(record.get("error")) or int(record.get("retry_after_ms") or 0) > 0
        stored_cap = record.get("message_cap", _UNSET)
        cap_changed = stored_cap is not _UNSET and stored_cap != self.max_session_messages
        offset = (
            0 if cap_changed or stat.st_size < previous_size or same_size_rewrite or retry_rewrite else previous_offset
        )
        if offset == previous_offset and previous_offset > 0:
            stored_fingerprint = record.get("offset_sha256")
            if isinstance(stored_fingerprint, str):
                current_fingerprint, fingerprint_bytes = await asyncio.to_thread(
                    self._offset_fingerprint, path, previous_offset
                )
                self._run_read_bytes += fingerprint_bytes
                if current_fingerprint != stored_fingerprint:
                    offset = 0
        alias = self._alias_probe(spec, path)
        if alias == ALIAS_PENDING:
            self._has_more = True
            return False
        alias_record = alias if isinstance(alias, dict) else None
        alias_match = alias == ALIAS_MATCH
        canonical_session_id = None
        metadata_bytes = 0
        if offset == 0:
            if spec.id == "codex":
                metadata, metadata_bytes = self._codex_metadata(path)
                canonical_session_id = metadata.get("canonical_session_id")
            elif spec.id == "antigravity":
                metadata, metadata_bytes = self._antigravity_metadata(path)
            elif spec.id == "cursor":
                self._cursor_meta_index()
                if not self._metadata_scan_state("cursor").get("warmed"):
                    self._has_more = True
                    return True
                metadata, metadata_bytes = self._cursor_metadata(path)
            else:
                metadata, metadata_bytes = self._claude_metadata(path)
        else:
            stored_source_ts = record.get("source_ts")
            metadata = {
                "session_id": self._stable_id(record.get("session_id") or path.stem),
                "group_id": self._stable_id(record.get("group_id") or record.get("session_id") or path.stem),
                "cwd": record.get("project", ""),
                "branch": record.get("branch", ""),
                "model": record.get("model", ""),
                "title": record.get("title", ""),
                "timestamp": (
                    int(stored_source_ts)
                    if isinstance(stored_source_ts, int) and not isinstance(stored_source_ts, bool)
                    else max(0, int(stat.st_mtime * 1000))
                ),
            }
            if spec.id == "codex" and record:
                own_metadata, own_bytes = self._codex_metadata(path)
                metadata_bytes += own_bytes
                canonical_session_id = own_metadata.get("canonical_session_id")
                existing_session = str(record.get("session_id") or "")
                if alias_record is not None:
                    effective_session = existing_session or str(alias_record["session_id"])
                elif alias_match:
                    effective_session = existing_session or str(canonical_session_id or own_metadata.get("session_id"))
                else:
                    effective_session = own_metadata.get("session_id")
                if effective_session != record.get("session_id"):
                    offset = 0
                    metadata = own_metadata
                    record = {}
            elif spec.id == "antigravity" and record:
                own_metadata, own_bytes = self._antigravity_metadata(path)
                metadata_bytes += own_bytes
                for field in ("cwd", "branch", "model", "title"):
                    value = own_metadata.get(field)
                    if isinstance(value, str) and value:
                        metadata[field] = value
        self._charge_metadata(metadata_bytes)
        if self._metadata_deferred:
            self._metadata_deferred = False
            self._has_more = True
            return True
        existing_session = str(record.get("session_id") or "")
        if alias_record is not None:
            metadata["session_id"] = existing_session or str(alias_record["session_id"])
            metadata["group_id"] = str(record.get("group_id") or alias_record.get("group_id") or metadata["group_id"])
        elif alias_match:
            metadata["session_id"] = existing_session or str(canonical_session_id or metadata["session_id"])
        else:
            self._break_alias_record(spec, path, metadata)
        source_file = self._stable_id(_bounded_id(str(record.get("source_file") or str(path))))
        metadata["source_file"] = source_file
        batch_bytes = max(1024 * 1024, min(self.run_budget_bytes or DEFAULT_RUN_BYTES, 8 * 1024 * 1024))
        if self.run_budget_bytes is not None:
            remaining = max(0, self.run_budget_bytes - self._run_read_bytes)
            batch_bytes = max(1, min(batch_bytes, remaining))
        skip_line = bool(record.get("skip_line", False)) and offset > 0
        (
            records,
            next_offset,
            _oversized,
            _malformed,
            incomplete,
            bytes_read,
            skipped_offsets,
            skip_line_out,
        ) = await asyncio.to_thread(self._read_jsonl_batch, path, offset, batch_bytes, 5000, skip_line)
        self._run_read_bytes += bytes_read
        if (
            self.run_budget_bytes is not None
            and self._run_read_bytes >= self.run_budget_bytes
            and next_offset < stat.st_size
        ):
            self._has_more = True
        skipped_base = 0 if offset == 0 else int(record.get("skipped", 0))
        extra_skipped = 0

        def skipped_through(end_offset: int) -> int:
            return skipped_base + extra_skipped + sum(1 for item in skipped_offsets if item <= end_offset)

        resumed_growth = stat.st_size > int(record.get("size", 0))
        abandoned = bool(record.get("abandoned", False)) and not resumed_growth
        incomplete_since = record.get("incomplete_since_ms")
        grace_expired = False
        tail_abandoned = False
        if incomplete:
            if incomplete_since is None:
                incomplete_since = now_ms()
            if self.incomplete_grace_ms is not None and now_ms() - int(incomplete_since) >= self.incomplete_grace_ms:
                incomplete = False
                tail_abandoned = True
                skip_line_out = False
                grace_expired = True
        else:
            incomplete_since = None
        if grace_expired and not records:
            self._save_file_state(
                key,
                spec,
                path,
                metadata,
                record.get("thread_id"),
                stat.st_size,
                stat,
                int(record.get("messages", 0)),
                int(record.get("parts", 0)),
                skipped_through(stat.st_size) + 1,
                str(record.get("title") or f"{spec.name} session"),
                complete=True,
                truncated=bool(record.get("truncated", False)),
                incomplete_since_ms=None,
                abandoned=True,
                skip_line=False,
            )
            return False
        if not records and next_offset == offset:
            if incomplete:
                self._save_file_state(
                    key,
                    spec,
                    path,
                    metadata,
                    record.get("thread_id"),
                    offset,
                    stat,
                    int(record.get("messages", 0)),
                    int(record.get("parts", 0)),
                    skipped_through(offset),
                    str(record.get("title") or f"{spec.name} session"),
                    complete=False,
                    truncated=bool(record.get("truncated", False)),
                    incomplete_since_ms=incomplete_since,
                    abandoned=abandoned,
                    skip_line=skip_line_out,
                )
                return True
            if record and stat.st_size < int(record.get("size", 0)):
                self._save_file_state(
                    key,
                    spec,
                    path,
                    metadata,
                    record.get("thread_id"),
                    next_offset,
                    stat,
                    int(record.get("messages", 0)),
                    int(record.get("parts", 0)),
                    int(record.get("skipped", 0)),
                    str(record.get("title") or f"{spec.name} session"),
                    complete=True,
                    truncated=True,
                    incomplete_since_ms=None,
                    abandoned=False,
                    skip_line=False,
                )
            return False
        skip_dispatch_state: bool | None = None
        if spec.id == "codex":
            parsed = self._codex_messages(records, metadata["timestamp"])
        elif spec.id == "antigravity":
            if record.get("skip_dispatch"):
                parsed = []
                skip_dispatch_state = True
            else:
                parsed, skip_dispatch_state = self._antigravity_messages(records, metadata["timestamp"])
        elif spec.id == "cursor":
            parsed = self._cursor_messages(records, metadata["timestamp"])
        else:
            parsed = self._claude_messages(records, metadata["timestamp"])
        title = metadata.get("title") or ""
        if not title:
            first_user = next((item["content"] for item in parsed if item["role"] == "user"), "")
            title = " ".join(first_user.split())[:80]
        if not title:
            title = f"{spec.name} session"
        title = _clean_json(str(self.redactor.text(title))[:200])
        thread_id = record.get("thread_id")
        if thread_id and record.get("session_id") and metadata["session_id"] != record.get("session_id"):
            thread_id = None
        if thread_id and metadata.get("title"):
            existing_thread = self.thread_store.threads.get(thread_id)
            if isinstance(existing_thread, dict):
                refresh: dict[str, Any] = {}
                stored_title = str(record.get("title") or "")
                if (
                    title
                    and title != stored_title
                    and (not stored_title or existing_thread.get("title") == stored_title)
                ):
                    refresh["title"] = title
                project = str(metadata.get("cwd") or "")[:1024]
                stored_project = str(record.get("project") or "")
                if (
                    project
                    and project != stored_project
                    and (not stored_project or existing_thread.get("project") == stored_project)
                ):
                    refresh["project"] = project
                model_id = str(metadata.get("model") or "")[:200]
                stored_model = str(record.get("model") or "")
                if (
                    model_id
                    and model_id != stored_model
                    and (not stored_model or existing_thread.get("model_id") == stored_model)
                ):
                    refresh["model_id"] = model_id
                if refresh:
                    await self.thread_store.update(thread_id, refresh)
        if self.max_session_messages == 0:
            cap_offset = stat.st_size if tail_abandoned else next_offset
            cap_complete = tail_abandoned or (not incomplete and next_offset >= stat.st_size)
            self._save_file_state(
                key,
                spec,
                path,
                metadata,
                thread_id,
                cap_offset,
                stat,
                int(record.get("messages", 0)),
                int(record.get("parts", 0)),
                skipped_through(cap_offset) + len(parsed) + (1 if tail_abandoned else 0),
                title,
                complete=cap_complete,
                truncated=True,
                incomplete_since_ms=None if tail_abandoned else incomplete_since,
                abandoned=abandoned or tail_abandoned,
                skip_line=skip_line_out,
                skip_dispatch=skip_dispatch_state,
            )
            return not cap_complete
        if not thread_id and parsed:
            thread_payload = {
                "source": spec.id,
                "session_id": metadata["session_id"],
                "group_id": metadata.get("group_id") or metadata["session_id"],
                "title": title,
                "project": metadata.get("cwd", ""),
                "branch": metadata.get("branch", ""),
                "model_id": metadata.get("model", ""),
                "source_path": _clean_json(str(path)),
                "source_ts": metadata.get("timestamp"),
            }
            candidate = self.thread_store.build_imported_thread(thread_payload)
            redacted_candidate = self.redactor.value({"thread": candidate})
            estimated = len(canonical(redacted_candidate).encode("utf-8")) + 512
            if not self._journal_allows(estimated, include_run_budget=False):
                self._save_file_state(
                    key,
                    spec,
                    path,
                    metadata,
                    None,
                    offset,
                    stat,
                    0,
                    0,
                    skipped_through(offset),
                    title,
                    truncated=bool(record.get("truncated", False)),
                    incomplete_since_ms=incomplete_since,
                    abandoned=False,
                    skip_line=False,
                    skip_dispatch=skip_dispatch_state,
                )
                return True
            thread, _ = await self.thread_store.import_thread(thread_payload)
            thread_id = thread["thread_id"]
        messages, parts_count, counted_ids = self._file_counts(thread_id, path, source_file)
        thread_source_ids = self._thread_source_ids(thread_id)
        existing_messages: dict[str, dict[int, dict[str, Any]]] = {}
        for existing in self.thread_store.messages.get(thread_id, []):
            metadata_existing_value = existing.get("metadata")
            metadata_existing: dict[str, Any] = (
                metadata_existing_value if isinstance(metadata_existing_value, dict) else {}
            )
            imported_existing_value = metadata_existing.get("import")
            imported_existing: dict[str, Any] = (
                imported_existing_value if isinstance(imported_existing_value, dict) else {}
            )
            existing_id = imported_existing.get("source_message_id")
            part = imported_existing.get("part", 1)
            if isinstance(existing_id, str) and isinstance(part, int) and part > 0:
                existing_messages.setdefault(existing_id, {})[part] = existing

        def message_view(source_id: str) -> dict[str, Any] | None:
            parts = existing_messages.get(source_id)
            if not parts:
                return None
            ordered = [parts[index] for index in sorted(parts)]
            contents = [str(item.get("content") or "") for item in ordered]
            imports = []
            for item in ordered:
                metadata_item_value = item.get("metadata")
                metadata_item: dict[str, Any] = metadata_item_value if isinstance(metadata_item_value, dict) else {}
                imported_item_value = metadata_item.get("import")
                imported_item: dict[str, Any] = imported_item_value if isinstance(imported_item_value, dict) else {}
                imports.append(imported_item)
            expected = max(
                [int(item.get("parts", len(parts))) for item in imports if isinstance(item.get("parts"), int)]
                or [len(parts)]
            )
            digests = {item.get("content_sha256") for item in imports if isinstance(item.get("content_sha256"), str)}
            digest = next(iter(digests)) if len(digests) == 1 else None
            complete = set(parts) == set(range(1, expected + 1))
            return {
                "contents": contents,
                "expected": expected,
                "digest": digest,
                "complete": complete,
            }

        truncated = False if offset == 0 else bool(record.get("truncated", False))
        cap_skipped = 0
        source_importable = int(record.get("import_importable", 0) or 0) if offset > 0 else 0
        last_offset = offset
        conflict_occurrences: dict[tuple[str, str], int] = {}
        for message in parsed:
            raw_source_id = str(message["key"])
            source_message_id = self._stable_id(raw_source_id)
            legacy_source_id = str(self.redactor.text(raw_source_id))
            redacted_text = _clean_json(self.redactor.text(message["content"]))
            chunks = _chunk_text(redacted_text)
            if not chunks:
                continue
            full_digest = _sha256(redacted_text.encode("utf-8"))
            source_importable += 1
            if self.max_session_messages is not None and source_importable > self.max_session_messages:
                cap_skipped += 1
                truncated = True
                last_offset = int(message.get("offset", last_offset))
                continue
            identity_changed = False
            existing = message_view(source_message_id)
            if existing is not None:
                unchanged = existing["contents"] == chunks
                if existing["digest"] is not None:
                    if existing["digest"] == full_digest:
                        if existing["complete"]:
                            last_offset = int(message.get("offset", last_offset))
                            continue
                    else:
                        identity_changed = True
                elif unchanged:
                    last_offset = int(message.get("offset", last_offset))
                    continue
                elif not (
                    not existing["complete"]
                    and existing["expected"] == len(chunks)
                    and existing["contents"] == chunks[: len(existing["contents"])]
                ):
                    identity_changed = True
                if identity_changed:
                    occurrence_key = (raw_source_id, full_digest)
                    occurrence = conflict_occurrences.get(occurrence_key, 0)
                    conflict_occurrences[occurrence_key] = occurrence + 1
                    conflict_base = f"{raw_source_id}:conflict-{occurrence}:{full_digest}"
                    source_message_id = self._stable_id(_bounded_id(conflict_base))
                    identity_changed = True
                    existing = message_view(source_message_id)
                    conflict_index = 1
                    while existing is not None and existing["contents"] != chunks and existing["digest"] != full_digest:
                        source_message_id = self._stable_id(_bounded_id(f"{conflict_base}:{conflict_index}"))
                        conflict_index += 1
                        existing = message_view(source_message_id)
                    if existing is not None and (
                        existing["contents"] == chunks or (existing["digest"] == full_digest and existing["complete"])
                    ):
                        last_offset = int(message.get("offset", last_offset))
                        continue
            if source_message_id in counted_ids or (not identity_changed and legacy_source_id in counted_ids):
                last_offset = int(message.get("offset", last_offset))
                continue
            part_keys = []
            message_cost = 0
            for index, content in enumerate(chunks):
                part = index + 1
                import_key = f"{spec.id}:{metadata['session_id']}:{source_message_id}:{part}"
                part_keys.append(import_key)
                metadata_payload = _clean_json(
                    {
                        "import": {
                            "source": spec.id,
                            "session_id": metadata["session_id"],
                            "source_message_id": source_message_id,
                            "key": import_key,
                            "part": part,
                            "parts": len(chunks),
                            "content_sha256": full_digest,
                            "source_file": source_file,
                            "source_path": str(path),
                        },
                        **message["metadata"],
                    }
                )
                candidate = {
                    "message_id": self.thread_store.imported_message_id(thread_id, import_key),
                    "thread_id": thread_id,
                    "role": str(message["role"]),
                    "kind": str(message["kind"]),
                    "content": content,
                    "metadata": metadata_payload,
                    "ts": message["ts"] + index,
                }
                redacted_candidate = self.redactor.value({"thread_id": thread_id, "message": candidate})
                estimated = len(canonical(redacted_candidate).encode("utf-8")) + 512
                message_cost += estimated
                if not self._journal_allows(estimated):
                    source_importable = max(0, source_importable - 1)
                    self._save_file_state(
                        key,
                        spec,
                        path,
                        metadata,
                        thread_id,
                        last_offset,
                        stat,
                        messages,
                        parts_count,
                        skipped_through(last_offset),
                        title,
                        truncated=truncated,
                        incomplete_since_ms=incomplete_since,
                        abandoned=False,
                        skip_line=False,
                        scan_importable=source_importable,
                        import_importable=source_importable,
                        skip_dispatch=skip_dispatch_state,
                    )
                    return True
                stored = await self.thread_store.import_message(
                    thread_id,
                    {
                        "role": message["role"],
                        "kind": message["kind"],
                        "content": content,
                        "metadata": metadata_payload,
                        "ts": message["ts"] + index,
                    },
                )
                if stored is not None:
                    parts_count += 1
                    self._run_new_parts += 1
                    existing_messages.setdefault(source_message_id, {})[part] = stored
            if (
                all(part_key in self.thread_store.import_keys for part_key in part_keys)
                and source_message_id not in counted_ids
            ):
                counted_ids.add(source_message_id)
                thread_source_ids.add(source_message_id)
                messages = len(counted_ids)
                self._run_messages += 1
                self._run_new_messages += 1
                self._run_bytes += message_cost
            last_offset = int(message.get("offset", last_offset))
        if tail_abandoned:
            save_offset = stat.st_size
            complete = True
            extra_skipped = 1
            incomplete_since = None
        else:
            save_offset = next_offset
            complete = not incomplete and next_offset >= stat.st_size
        self._save_file_state(
            key,
            spec,
            path,
            metadata,
            thread_id,
            save_offset,
            stat,
            messages,
            parts_count,
            skipped_through(save_offset) + cap_skipped,
            title,
            complete=complete,
            truncated=truncated,
            incomplete_since_ms=incomplete_since,
            abandoned=abandoned or tail_abandoned,
            skip_line=skip_line_out,
            scan_importable=source_importable,
            import_importable=source_importable,
            skip_dispatch=skip_dispatch_state,
        )
        return not complete or (not tail_abandoned and bool(records and next_offset < stat.st_size))

    def _save_offset_fingerprint(self, path: Path, offset: int) -> str | None:
        fingerprint, bytes_read = self._offset_fingerprint(path, offset)
        self._run_read_bytes += bytes_read
        return fingerprint

    def _save_file_state(
        self,
        key: str,
        spec: HarnessSpec,
        path: Path,
        metadata: dict[str, Any],
        thread_id: str | None,
        offset: int,
        stat,
        messages: int,
        parts: int,
        skipped: int,
        title: str,
        complete: bool = False,
        truncated: bool = False,
        incomplete_since_ms: int | None = None,
        abandoned: bool = False,
        skip_line: bool = False,
        fingerprint: bool = True,
        scan_importable: int | None = None,
        import_importable: int | None = None,
        skip_dispatch: bool | None = None,
    ) -> None:
        previous = self.state["files"].get(key, {})
        effective_skip_dispatch = (
            bool(previous.get("skip_dispatch", False)) if skip_dispatch is None else bool(skip_dispatch)
        )
        changed = (
            messages != int(previous.get("messages", 0))
            or parts != int(previous.get("parts", 0))
            or thread_id != previous.get("thread_id")
            or bool(complete) != bool(previous.get("complete"))
            or bool(truncated) != bool(previous.get("truncated"))
            or bool(skip_line) != bool(previous.get("skip_line"))
            or effective_skip_dispatch != bool(previous.get("skip_dispatch", False))
        )
        updated_at = now_ms() if changed or not previous.get("updated_at_ms") else int(previous["updated_at_ms"])
        self.state["files"][key] = {
            "source": spec.id,
            "session_id": metadata.get("session_id"),
            "group_id": metadata.get("group_id") or metadata.get("session_id"),
            "source_file": metadata.get("source_file"),
            "thread_id": thread_id,
            "path": _clean_json(str(self.redactor.text(str(path)))[:1000]),
            "project": _clean_json(str(self.redactor.text(str(metadata.get("cwd", ""))))[:1000]),
            "branch": _clean_json(str(self.redactor.text(str(metadata.get("branch", ""))))[:200]),
            "model": _clean_json(str(self.redactor.text(str(metadata.get("model", ""))))[:200]),
            "title": _clean_json(str(title)[:200]),
            "source_ts": max(0, int(metadata.get("timestamp") or 0)),
            "offset": int(offset),
            "size": int(stat.st_size),
            "mtime_ms": max(0, int(stat.st_mtime * 1000)),
            "mtime_ns": max(0, int(stat.st_mtime_ns)),
            "ctime_ns": max(0, int(stat.st_ctime_ns)),
            "offset_sha256": (self._save_offset_fingerprint(path, int(offset)) if fingerprint else None),
            "messages": messages,
            "parts": parts,
            "skipped": skipped,
            "complete": bool(complete),
            "truncated": bool(truncated),
            "incomplete_since_ms": incomplete_since_ms,
            "abandoned": bool(abandoned),
            "skip_line": bool(skip_line),
            "skip_dispatch": effective_skip_dispatch,
            "scan_excluded": False,
            "source_mode": previous.get("source_mode"),
            "scan_offset": int(previous.get("scan_offset", 0) or 0),
            "migration_from": str(previous.get("migration_from") or ""),
            "migration_fingerprints": dict(previous.get("migration_fingerprints") or {}),
            "migration_suppressed": self._normalize_suppressed_keys(previous.get("migration_suppressed")),
            "message_cap": self.max_session_messages,
            "scan_importable": int(previous.get("scan_importable", 0) or 0),
            "scan_malformed": int(previous.get("scan_malformed", 0) or 0),
            "scan_error_skips": int(previous.get("scan_error_skips", 0) or 0),
            "import_importable": int(previous.get("import_importable", 0) or 0),
            "source_revision": previous.get("source_revision") or "",
            "updated_at_ms": updated_at,
            "retry_after_ms": None,
            "retry_count": 0,
            "first_error_ms": None,
        }
        if scan_importable is not None:
            self.state["files"][key]["scan_importable"] = max(0, int(scan_importable))
        if import_importable is not None:
            self.state["files"][key]["import_importable"] = max(0, int(import_importable))

    def _set_scan_exclusions(
        self,
        spec: HarnessSpec,
        active_keys: set[str],
        *,
        complete: bool,
        truncated: bool,
        authoritative: bool = True,
    ) -> bool:
        """Align status with the records in the latest bounded session scan."""
        changed = False
        for key, value in self.state["files"].items():
            if value.get("source") != spec.id:
                continue
            if key in active_keys:
                excluded = False
            elif not authoritative or (complete and truncated):
                excluded = True
            elif complete:
                excluded = False
            else:
                continue
            if bool(value.get("scan_excluded", False)) == excluded:
                continue
            value["scan_excluded"] = excluded
            changed = True
        return changed

    def _reconcile_session_records(self, spec: HarnessSpec, paths: list[Path], complete: bool) -> bool:
        if (
            not complete
            or self._last_session_scan_truncated.get(spec.id, False)
            or self._last_session_scan_security_excluded.get(spec.id, False)
        ):
            return False
        current = {self._file_key(spec, path) for path in paths}
        changed = False
        timestamp = now_ms()
        for key, value in self.state["files"].items():
            if value.get("source") != spec.id or key in current or value.get("abandoned"):
                continue
            if value.get("complete") and not value.get("error") and not value.get("retry_after_ms"):
                continue
            value["abandoned"] = True
            value["complete"] = False
            value["scan_excluded"] = False
            value["error"] = "source file is no longer available"
            value["retry_after_ms"] = 0
            value["updated_at_ms"] = timestamp
            changed = True
        return changed

    def _db_session_key(self, spec: HarnessSpec, session_id: str) -> str:
        return f"{spec.id}:db:{self._stable_id(_bounded_id(session_id))}"

    def _database_sentinel_key(self, spec: HarnessSpec) -> str:
        return f"{spec.id}:db-meta:__database__"

    def _database_state(self, spec: HarnessSpec) -> tuple[str, dict[str, Any]]:
        key = self._database_sentinel_key(spec)
        record = self.state["files"].get(key)
        if record is not None:
            return key, record
        legacy_key = f"{spec.id}:db:{self._stable_id(_bounded_id('__database__'))}"
        legacy = self.state["files"].get(legacy_key)
        if (
            legacy
            and legacy.get("title") == "OpenCode database"
            and legacy.get("thread_id") is None
            and int(legacy.get("messages", 0)) == 0
            and int(legacy.get("parts", 0)) == 0
            and not legacy.get("project")
            and not legacy.get("model")
            and not legacy.get("source_revision")
            and not legacy.get("source_mode")
        ):
            self.state["files"][key] = legacy
            self.state["files"].pop(legacy_key, None)
            return key, legacy
        return key, {}

    def _save_db_state(
        self,
        *,
        key: str,
        spec: HarnessSpec,
        db_path: Path,
        session: dict[str, Any],
        thread_id: str | None,
        offset: int,
        total: int,
        messages: int,
        parts: int,
        skipped: int,
        title: str,
        complete: bool,
        truncated: bool,
        stat,
        error: str | None = None,
        retry_after_ms: int = 0,
        retry_count: int = 0,
        first_error_ms: int | None = None,
        scan_offset: int | None = None,
        source_mode: str | None = None,
        migration_from: str | None = None,
        migration_fingerprints: dict[str, int] | None = None,
        migration_suppressed: dict[str, dict[str, Any]] | None = None,
        message_cap: object = _UNSET,
        scan_importable: int | None = None,
        scan_malformed: int | None = None,
        scan_error_skips: int | None = None,
        import_importable: int | None = None,
        source_ts: int | None = None,
        source_revision: str | None = None,
    ) -> None:
        session_id = str(session["id"])
        metadata = {
            "session_id": self._stable_id(_bounded_id(session_id)),
            "group_id": self._stable_id(_bounded_id(str(session.get("parent_id") or session_id))),
            "source_file": self._stable_id(_bounded_id(f"{db_path}#{session_id}")),
            "cwd": str(session.get("directory") or ""),
            "model": str(session.get("model") or ""),
            "timestamp": max(
                0,
                int(session.get("effective_updated") or session.get("time_updated") or 0),
            ),
        }
        self._save_file_state(
            key,
            spec,
            db_path,
            metadata,
            thread_id,
            offset,
            stat,
            messages,
            parts,
            skipped,
            title,
            complete=complete,
            truncated=truncated,
            incomplete_since_ms=None,
            abandoned=False,
            skip_line=False,
            fingerprint=False,
        )
        record = self.state["files"][key]
        record["offset"] = int(offset)
        record["size"] = int(total)
        record["source_ts"] = max(
            0,
            int(
                session.get("effective_updated") or session.get("time_updated") or 0 if source_ts is None else source_ts
            ),
        )
        record["source_revision"] = str(session.get("revision") or "" if source_revision is None else source_revision)
        record["error"] = _clean_json(error) if error else None
        record["retry_after_ms"] = int(retry_after_ms) if retry_after_ms else None
        record["retry_count"] = int(retry_count)
        record["first_error_ms"] = first_error_ms
        if scan_offset is not None:
            record["scan_offset"] = max(0, int(scan_offset))
        if source_mode is not None:
            record["source_mode"] = source_mode
        if migration_from is not None:
            record["migration_from"] = migration_from
        if migration_fingerprints is not None:
            record["migration_fingerprints"] = {
                str(key): int(count) for key, count in migration_fingerprints.items() if int(count) > 0
            }
        if migration_suppressed is not None:
            record["migration_suppressed"] = _normalize_migration_suppressed(migration_suppressed)
        if message_cap is not _UNSET:
            record["message_cap"] = message_cap
        if scan_importable is not None:
            record["scan_importable"] = max(0, int(scan_importable))
        if scan_malformed is not None:
            record["scan_malformed"] = max(0, int(scan_malformed))
        if scan_error_skips is not None:
            record["scan_error_skips"] = max(0, int(scan_error_skips))
        if import_importable is not None:
            record["import_importable"] = max(0, int(import_importable))

    @staticmethod
    def _migration_fingerprint_key(role: str, kind: str, digest: str) -> str:
        return canonical([role, kind, digest])

    def _migration_counts_from_thread(self, thread_id: str, from_mode: str) -> Counter:
        grouped: dict[str, dict[str, Any]] = {}
        for stored in self.thread_store.messages.get(thread_id, []):
            metadata_value = stored.get("metadata")
            metadata = metadata_value if isinstance(metadata_value, dict) else {}
            imported = metadata.get("import")
            if not isinstance(imported, dict):
                continue
            stored_mode = imported.get("source_mode")
            if from_mode == "legacy":
                if stored_mode not in (None, "", "legacy"):
                    continue
            elif stored_mode != from_mode:
                continue
            source_message = imported.get("source_message_id")
            content_digest = imported.get("content_sha256")
            if not isinstance(source_message, str) or not isinstance(content_digest, str):
                continue
            part = int(imported.get("part", 1) or 1)
            parts = int(imported.get("parts", 1) or 1)
            group = grouped.setdefault(source_message, {"parts": parts, "seen": set(), "first": None})
            group["seen"].add(part)
            if part == 1:
                group["first"] = (
                    str(stored.get("role") or ""),
                    str(stored.get("kind") or ""),
                    content_digest,
                )
        counts: Counter = Counter()
        for group in grouped.values():
            if group["first"] is not None and group["parts"] > 0 and len(group["seen"]) >= group["parts"]:
                counts[self._migration_fingerprint_key(*group["first"])] += 1
        return counts

    def _suppression_key(self, raw_source_id: str) -> str:
        return self._stable_id(_bounded_id(raw_source_id))

    def _normalize_suppressed_keys(self, value: Any) -> dict[str, dict[str, Any]]:
        normalized = _normalize_migration_suppressed(value)
        return {
            self._suppression_key(key) if key.startswith(("sm:", "legacy:")) else key: entry
            for key, entry in normalized.items()
        }

    def _migration_setup(
        self,
        record: dict[str, Any],
        thread_id: str | None,
        source_mode: str,
    ) -> tuple[bool, str, Counter, dict[str, dict[str, Any]]]:
        prior_mode = "legacy" if record.get("source_mode") == "mixed" else record.get("source_mode")
        if prior_mode not in {"legacy", "session_message"} and thread_id:
            inferred_mode = None
            for message in self.thread_store.messages.get(thread_id, []):
                metadata_value = message.get("metadata")
                metadata = metadata_value if isinstance(metadata_value, dict) else {}
                imported = metadata.get("import")
                if not isinstance(imported, dict):
                    continue
                candidate = imported.get("source_mode")
                if candidate in {"legacy", "session_message"}:
                    inferred_mode = candidate
            if inferred_mode is not None:
                prior_mode = inferred_mode
        migration_from = str(record.get("migration_from") or "")
        suppressed = self._normalize_suppressed_keys(record.get("migration_suppressed"))
        if record.get("source_mode") == "mixed" and source_mode != "mixed":
            counts = self._migration_counts_from_thread(thread_id, "legacy") if thread_id else Counter()
            for entry in suppressed.values():
                entry["counted"] = False
            return True, "legacy", counts, suppressed
        active = migration_from in {"legacy", "session_message"}
        if active and migration_from == source_mode:
            active = False
            migration_from = ""
        if not active and prior_mode in {"legacy", "session_message"} and prior_mode != source_mode:
            active = True
            migration_from = str(prior_mode)
            counts = self._migration_counts_from_thread(thread_id, migration_from) if thread_id else Counter()
            for entry in suppressed.values():
                entry["counted"] = False
            return True, migration_from, counts, suppressed
        if active:
            counts = Counter(
                {
                    str(key): int(value)
                    for key, value in (record.get("migration_fingerprints") or {}).items()
                    if int(value) > 0
                }
            )
            return True, migration_from, counts, suppressed
        return False, "", Counter(), suppressed

    def _sqlite_pending(self, spec: HarnessSpec) -> bool:
        path = self._session_db_file(spec)
        if path is None:
            return False
        _, database_record = self._database_state(spec)
        if database_record and database_record.get("abandoned"):
            return False
        try:
            sessions, _ = self._opencode_sessions(path)
        except (OSError, sqlite3.Error, RecursionError, TypeError, ValueError):
            return False
        current = now_ms()
        for session in sessions:
            record = self.state["files"].get(self._db_session_key(spec, session["id"]))
            if record is None:
                return True
            if record.get("abandoned"):
                continue
            if int(record.get("source_ts", 0)) < int(session.get("effective_updated") or session["time_updated"]):
                return True
            if str(record.get("source_revision") or "") != str(session.get("revision") or ""):
                return True
            size = int(record.get("size", 0))
            scan_offset = int(record.get("scan_offset", 0) or 0)
            if (
                not record.get("complete")
                or (int(record.get("offset", 0)) < size and scan_offset < size)
                or bool(record.get("error"))
                or int(record.get("retry_after_ms") or 0) > current
            ):
                return True
        return False

    async def _import_opencode_sessions(
        self,
        spec: HarnessSpec,
        summary: dict[str, Any],
        pending_harnesses: set[str],
    ) -> None:
        path = self._session_db_file(spec)
        if path is None:
            return
        database_key, database_record = self._database_state(spec)
        if database_record.get("abandoned"):
            if self._set_scan_exclusions(
                spec,
                {database_key},
                complete=True,
                truncated=True,
            ):
                self._checkpoint(force=True)
            return
        database_retry = int(database_record.get("retry_after_ms") or 0)
        if database_retry > now_ms():
            summary["has_more"] = True
            pending_harnesses.add(spec.id)
            current_retry = summary.get("next_retry_at_ms")
            summary["next_retry_at_ms"] = (
                database_retry if current_retry is None else min(current_retry, database_retry)
            )
            return
        stat = None
        try:
            stat = await asyncio.to_thread(path.stat)
            sessions, total_sessions = await asyncio.to_thread(self._opencode_sessions, path)
        except (OSError, sqlite3.Error, RecursionError, TypeError, ValueError) as error:
            self.last_error = _clean_json(str(self.redactor.text(str(error))))[:500]
            retry_count = int(database_record.get("retry_count", 0)) + 1
            first_error = int(database_record.get("first_error_ms") or now_ms())
            abandoned = retry_count >= MAX_IMPORT_FILE_RETRIES
            retry_at = (
                0
                if abandoned
                else now_ms()
                + min(
                    MAX_IMPORT_RETRY_BACKOFF_MS,
                    60_000 * (2 ** max(0, retry_count - 1)),
                )
            )
            if stat is None:
                stat = SimpleNamespace(st_size=0, st_mtime=0, st_mtime_ns=0, st_ctime_ns=0)
            placeholder = {
                "id": "__database__",
                "parent_id": "",
                "title": "OpenCode database",
                "directory": "",
                "model": "",
                "time_updated": 0,
                "effective_updated": 0,
            }
            self._save_db_state(
                key=database_key,
                spec=spec,
                db_path=path,
                session=placeholder,
                thread_id=None,
                offset=0,
                total=0,
                messages=0,
                parts=0,
                skipped=int(database_record.get("skipped", 0)) + 1,
                title="OpenCode database",
                complete=False,
                truncated=False,
                stat=stat,
                error=self.last_error,
                retry_after_ms=retry_at,
                retry_count=retry_count,
                first_error_ms=first_error,
            )
            self.state["files"][database_key]["abandoned"] = abandoned
            if abandoned:
                self._set_scan_exclusions(
                    spec,
                    {database_key},
                    complete=True,
                    truncated=True,
                )
            summary["skipped"] += 1
            if abandoned:
                summary["abandoned_files"] += 1
            else:
                summary["has_more"] = True
                pending_harnesses.add(spec.id)
                current_retry = summary.get("next_retry_at_ms")
                summary["next_retry_at_ms"] = retry_at if current_retry is None else min(current_retry, retry_at)
            self._checkpoint(force=True)
            return
        if database_key in self.state["files"]:
            self.state["files"].pop(database_key, None)
            self._checkpoint(force=True)
        current_ids = {str(item["id"]) for item in sessions}
        current_keys = {self._db_session_key(spec, session_id) for session_id in current_ids}
        if self._set_scan_exclusions(
            spec,
            current_keys,
            complete=True,
            truncated=total_sessions > MAX_SESSION_FILES,
        ):
            self._checkpoint(force=True)
        if total_sessions > MAX_SESSION_FILES:
            summary["session_files_truncated"] = True
        for session in sessions:
            if self.run_budget_bytes is not None and self._run_read_bytes >= self.run_budget_bytes:
                summary["has_more"] = True
                pending_harnesses.add(spec.id)
                break
            if self._budget_blocked:
                summary["has_more"] = True
                pending_harnesses.add(spec.id)
                break
            session_id = str(session["id"])
            stable_session_id = self._stable_id(_bounded_id(session_id))
            stable_group_id = self._stable_id(_bounded_id(str(session.get("parent_id") or session_id)))
            key = self._db_session_key(spec, session_id)
            record = self.state["files"].get(key, {})
            if record.get("abandoned") and not record.get("complete"):
                continue
            source_ts = int(session.get("effective_updated") or session.get("time_updated") or 0)
            stored_cap = record.get("message_cap", _UNSET)
            cap_changed = stored_cap is not _UNSET and stored_cap != self.max_session_messages
            cap_decreased = (
                cap_changed
                and stored_cap is not _UNSET
                and stored_cap is not None
                and self.max_session_messages is not None
                and self.max_session_messages < stored_cap
            )
            reset_source = cap_changed and not cap_decreased
            unchanged = int(record.get("source_ts", -1)) == source_ts and str(
                record.get("source_revision") or ""
            ) == str(session.get("revision") or "")
            if record.get("complete") and unchanged and not record.get("error") and not cap_changed:
                continue
            retry_after = int(record.get("retry_after_ms") or 0)
            if retry_after > now_ms():
                summary["has_more"] = True
                pending_harnesses.add(spec.id)
                current_retry = summary.get("next_retry_at_ms")
                summary["next_retry_at_ms"] = retry_after if current_retry is None else min(current_retry, retry_after)
                continue
            offset = 0 if reset_source else (int(record.get("offset", 0)) if unchanged else 0)
            existing_parts = (
                len(self.thread_store.messages.get(str(record.get("thread_id")), []))
                if record.get("thread_id")
                else int(record.get("parts", 0))
            )
            existing_skipped = 0 if reset_source else (int(record.get("skipped", 0)) if unchanged else 0)
            existing_messages = int(record.get("messages", 0))
            source_importable = int(record.get("import_importable", 0) or 0) if unchanged and not reset_source else 0
            source_malformed = int(record.get("scan_malformed", 0) or 0) if unchanged and not reset_source else 0
            truncated_initial = False if reset_source or not unchanged else bool(record.get("truncated", False))
            cap_remaining = (
                None if self.max_session_messages is None else max(0, self.max_session_messages - source_importable)
            )
            title = str(session.get("title") or "")
            if cap_remaining == 0:
                if not title:
                    title = "OpenCode session"
                title = _clean_json(str(self.redactor.text(title))[:200])
                scan_start = 0 if reset_source else (int(record.get("scan_offset", 0) or 0) if unchanged else 0)
                base_importable = int(record.get("scan_importable", 0) or 0) if scan_start else 0
                base_malformed = int(record.get("scan_malformed", 0) or 0) if scan_start else 0
                try:
                    source_mode = str(record.get("source_mode") or "")
                    had_source_mode = bool(source_mode)
                    migration_active, migration_from, migration_fingerprints, migration_suppressed = (
                        self._migration_setup(record, record.get("thread_id"), source_mode)
                    )
                    imported_fingerprints = (
                        self._migration_counts_from_thread(record.get("thread_id"), "legacy")
                        if record.get("thread_id")
                        else Counter()
                    )
                    scan = await asyncio.to_thread(
                        self._opencode_skipped_under_cap,
                        path,
                        session_id,
                        start_offset=scan_start,
                        source_mode=source_mode,
                        migration=migration_active,
                        migration_fingerprints=migration_fingerprints,
                        migration_suppressed=migration_suppressed,
                        imported_fingerprints=imported_fingerprints,
                    )
                    scanned_mode = str(scan.get("source") or "")
                    if scanned_mode and scanned_mode != source_mode:
                        source_mode = scanned_mode
                        migration_active, migration_from, migration_fingerprints, migration_suppressed = (
                            self._migration_setup(record, record.get("thread_id"), source_mode)
                        )
                        if had_source_mode:
                            scan_start = 0
                            base_importable = 0
                            base_malformed = 0
                            scan = await asyncio.to_thread(
                                self._opencode_skipped_under_cap,
                                path,
                                session_id,
                                start_offset=0,
                                source_mode=source_mode,
                                migration=migration_active,
                                migration_fingerprints=migration_fingerprints,
                                migration_suppressed=migration_suppressed,
                                imported_fingerprints=imported_fingerprints,
                            )
                except (OSError, sqlite3.Error, RecursionError, TypeError, ValueError) as error:
                    current = now_ms()
                    retry_count = int(record.get("retry_count", 0)) + 1
                    first_error = int(record.get("first_error_ms") or current)
                    abandoned = retry_count >= MAX_IMPORT_FILE_RETRIES
                    retry_at = (
                        0
                        if abandoned
                        else current
                        + min(
                            MAX_IMPORT_RETRY_BACKOFF_MS,
                            60_000 * (2 ** max(0, retry_count - 1)),
                        )
                    )
                    self._save_db_state(
                        key=key,
                        spec=spec,
                        db_path=path,
                        session=session,
                        thread_id=record.get("thread_id"),
                        offset=int(record.get("offset", 0)),
                        total=int(record.get("size", 0)),
                        messages=existing_messages,
                        parts=existing_parts,
                        skipped=int(record.get("skipped", 0)) + 1,
                        title=title,
                        complete=False,
                        truncated=truncated_initial,
                        stat=stat,
                        error=_clean_json(str(self.redactor.text(str(error))))[:500],
                        retry_after_ms=retry_at,
                        retry_count=retry_count,
                        first_error_ms=first_error,
                        scan_offset=scan_start,
                        scan_importable=base_importable,
                        scan_malformed=base_malformed,
                        scan_error_skips=int(record.get("scan_error_skips", 0) or 0) + 1,
                        message_cap=record.get("message_cap"),
                        source_ts=int(record.get("source_ts", 0) or 0),
                        source_revision=str(record.get("source_revision") or ""),
                    )
                    self.state["files"][key]["abandoned"] = abandoned
                    summary["skipped"] += 1
                    if abandoned:
                        summary["abandoned_files"] += 1
                    else:
                        summary["has_more"] = True
                        pending_harnesses.add(spec.id)
                        current_retry = summary.get("next_retry_at_ms")
                        summary["next_retry_at_ms"] = (
                            retry_at if current_retry is None else min(current_retry, retry_at)
                        )
                    self._checkpoint(force=True)
                    continue
                scan_importable = base_importable + int(scan["importable"])
                scan_malformed = base_malformed + int(scan["malformed"])
                scan_complete = bool(scan["complete"])
                total_rows = int(scan["total"])
                cap = int(self.max_session_messages or 0)
                error_skips = int(record.get("scan_error_skips", 0) or 0)
                skipped = error_skips + scan_malformed + max(0, scan_importable - cap)
                truncated = scan_importable > cap
                scan_offset = total_rows if scan_complete else int(scan["offset"])
                source_mode = str(scan.get("source") or source_mode)
                self._save_db_state(
                    key=key,
                    spec=spec,
                    db_path=path,
                    session=session,
                    thread_id=record.get("thread_id"),
                    offset=offset,
                    total=total_rows,
                    messages=existing_messages,
                    parts=existing_parts,
                    skipped=skipped,
                    title=title,
                    complete=scan_complete,
                    truncated=truncated,
                    stat=stat,
                    scan_offset=scan_offset,
                    scan_importable=scan_importable,
                    scan_malformed=scan_malformed,
                    scan_error_skips=int(record.get("scan_error_skips", 0) or 0),
                    source_mode=source_mode or None,
                    migration_from=migration_from if migration_active else "",
                    migration_fingerprints=migration_fingerprints if migration_active else {},
                    migration_suppressed=migration_suppressed,
                    message_cap=self.max_session_messages,
                    import_importable=source_importable,
                )
                summary["skipped"] += max(0, skipped - int(record.get("skipped", 0)))
                if not scan_complete:
                    summary["has_more"] = True
                    pending_harnesses.add(spec.id)
                    break
                continue
            if self.run_budget_bytes is not None:
                remaining_bytes = max(0, self.run_budget_bytes - self._run_read_bytes)
            else:
                remaining_bytes = DEFAULT_RUN_BYTES
            max_messages = MAX_SESSION_MESSAGES
            try:
                batch = await asyncio.to_thread(
                    self._opencode_message_batch,
                    path,
                    session_id,
                    offset,
                    max(1, remaining_bytes),
                    max_messages,
                )
            except (OSError, sqlite3.Error, RecursionError, TypeError, ValueError) as error:
                current = now_ms()
                retry_count = int(record.get("retry_count", 0)) + 1
                first_error = int(record.get("first_error_ms") or current)
                abandoned = retry_count >= MAX_IMPORT_FILE_RETRIES
                retry_at = (
                    0
                    if abandoned
                    else current
                    + min(
                        MAX_IMPORT_RETRY_BACKOFF_MS,
                        60_000 * (2 ** max(0, retry_count - 1)),
                    )
                )
                if not title:
                    title = "OpenCode session"
                title = _clean_json(str(self.redactor.text(title))[:200])
                self._save_db_state(
                    key=key,
                    spec=spec,
                    db_path=path,
                    session=session,
                    thread_id=record.get("thread_id"),
                    offset=int(record.get("offset", 0)),
                    total=int(record.get("size", 0)),
                    messages=existing_messages,
                    parts=existing_parts,
                    skipped=existing_skipped + 1,
                    title=title,
                    complete=False,
                    truncated=bool(record.get("truncated", False)),
                    stat=stat,
                    error=_clean_json(str(self.redactor.text(str(error))))[:500],
                    retry_after_ms=retry_at,
                    retry_count=retry_count,
                    first_error_ms=first_error,
                    message_cap=record.get("message_cap"),
                    source_ts=int(record.get("source_ts", 0) or 0),
                    source_revision=str(record.get("source_revision") or ""),
                )
                self.state["files"][key]["abandoned"] = abandoned
                summary["skipped"] += 1
                if abandoned:
                    summary["abandoned_files"] += 1
                else:
                    summary["has_more"] = True
                    pending_harnesses.add(spec.id)
                    current_retry = summary.get("next_retry_at_ms")
                    summary["next_retry_at_ms"] = retry_at if current_retry is None else min(current_retry, retry_at)
                self._checkpoint(force=True)
                continue
            self._run_read_bytes += int(batch["bytes"])
            source_mode = str(batch.get("source") or "")
            if not title or title.startswith("New session"):
                first_user = next(
                    (item["content"] for item in batch["messages"] if item["role"] == "user"),
                    "",
                )
                if first_user:
                    title = " ".join(first_user.split())[:80]
            if not title:
                title = "OpenCode session"
            title = _clean_json(str(self.redactor.text(title))[:200])
            thread_id = record.get("thread_id")
            if not thread_id and batch["messages"]:
                thread_payload = {
                    "source": spec.id,
                    "session_id": stable_session_id,
                    "group_id": stable_group_id,
                    "title": title,
                    "project": str(session.get("directory") or ""),
                    "branch": "",
                    "model_id": str(session.get("model") or ""),
                    "source_path": str(path),
                    "source_ts": max(0, int(session.get("time_created") or source_ts)),
                }
                candidate = self.thread_store.build_imported_thread(thread_payload)
                redacted_candidate = self.redactor.value({"thread": candidate})
                estimated = len(canonical(redacted_candidate).encode("utf-8")) + 512
                if not self._journal_allows(estimated, include_run_budget=False):
                    self._save_db_state(
                        key=key,
                        spec=spec,
                        db_path=path,
                        session=session,
                        thread_id=None,
                        offset=offset,
                        total=int(batch["total"]),
                        messages=existing_messages,
                        parts=existing_parts,
                        skipped=existing_skipped
                        + sum(1 for item in batch["skipped_offsets"] if item <= offset)
                        + sum(count for item, count in batch["part_skipped_counts"].items() if item <= offset),
                        title=title,
                        complete=False,
                        truncated=truncated_initial,
                        stat=stat,
                        message_cap=record.get("message_cap"),
                        source_ts=int(record.get("source_ts", 0) or 0),
                        source_revision=str(record.get("source_revision") or ""),
                    )
                    summary["has_more"] = True
                    pending_harnesses.add(spec.id)
                    break
                thread, _ = await self.thread_store.import_thread(thread_payload)
                thread_id = thread["thread_id"]
            migration, migration_from, migration_fingerprints, migration_suppressed = self._migration_setup(
                record, thread_id, source_mode
            )
            imported_fingerprints: Counter = Counter()
            if source_mode == "mixed":
                migration = True
                migration_from = "legacy"
                if record.get("source_mode") != "mixed" or offset == 0:
                    migration_fingerprints = (
                        self._migration_counts_from_thread(thread_id, "legacy") if thread_id else Counter()
                    )
                    migration_suppressed = self._normalize_suppressed_keys(record.get("migration_suppressed"))
                imported_fingerprints = (
                    self._migration_counts_from_thread(thread_id, "legacy") if thread_id else Counter()
                )
            if thread_id and batch["messages"]:
                needs_checkpoint = (
                    record.get("source_mode") != (source_mode or None)
                    or record.get("thread_id") != thread_id
                    or (migration and not record.get("migration_from"))
                )
                reset_scan = cap_changed or not unchanged
                self._save_db_state(
                    key=key,
                    spec=spec,
                    db_path=path,
                    session=session,
                    thread_id=thread_id,
                    offset=offset,
                    total=int(batch["total"]),
                    messages=existing_messages,
                    parts=existing_parts,
                    skipped=existing_skipped
                    + sum(1 for item in batch["skipped_offsets"] if item <= offset)
                    + sum(count for item, count in batch["part_skipped_counts"].items() if item <= offset),
                    title=title,
                    complete=False,
                    truncated=truncated_initial,
                    stat=stat,
                    source_mode=source_mode or None,
                    migration_from=migration_from if migration else "",
                    migration_fingerprints=migration_fingerprints if migration else {},
                    migration_suppressed=migration_suppressed,
                    import_importable=source_importable,
                    message_cap=self.max_session_messages,
                    scan_offset=0 if reset_scan else None,
                    scan_importable=0 if reset_scan else None,
                    scan_malformed=0 if reset_scan else None,
                )
                if needs_checkpoint:
                    self._checkpoint(force=True)
            counted_ids = self._thread_source_ids(thread_id) if thread_id else set()
            messages_count = max(existing_messages, len(counted_ids))
            parts_count = existing_parts
            truncated = truncated_initial
            cap_skipped = 0
            stop = False
            last_offset = offset
            source_file = self._stable_id(_bounded_id(f"{path}#{session_id}"))
            for _index, message in enumerate(batch["messages"]):
                raw_source_id = str(message["key"])
                suppression_key = self._suppression_key(raw_source_id)
                redacted_text = _clean_json(self.redactor.text(message["content"]))
                chunks = _chunk_text(redacted_text)
                if not chunks:
                    last_offset = int(message.get("row_offset", last_offset))
                    continue
                full_digest = _sha256(redacted_text.encode("utf-8"))
                fingerprint = self._migration_fingerprint_key(
                    str(message["role"]),
                    str(message["kind"]),
                    full_digest,
                )
                source_message_id = self._stable_id(_bounded_id(f"{raw_source_id}:{full_digest}"))
                if source_mode == "mixed":
                    suppressed_entry = migration_suppressed.get(suppression_key)
                    if suppressed_entry is not None:
                        stored_fingerprint = suppressed_entry.get("fingerprint", "")
                        if not stored_fingerprint or stored_fingerprint == fingerprint:
                            if migration and not suppressed_entry.get("counted"):
                                if migration_fingerprints.get(fingerprint, 0) > 0:
                                    migration_fingerprints[fingerprint] -= 1
                                suppressed_entry["counted"] = True
                            last_offset = int(message.get("row_offset", last_offset))
                            continue
                        migration_suppressed.pop(suppression_key, None)
                    if message.get("source") == "legacy":
                        source_importable += 1
                        migration_fingerprints[fingerprint] = migration_fingerprints.get(fingerprint, 0) + 1
                        if self.max_session_messages is not None and source_importable > self.max_session_messages:
                            cap_skipped += 1
                            truncated = True
                            last_offset = int(message.get("row_offset", last_offset))
                            continue
                        if source_message_id not in counted_ids:
                            imported_fingerprints[fingerprint] += 1
                    elif migration_fingerprints.get(fingerprint, 0) > 0:
                        migration_fingerprints[fingerprint] -= 1
                        if imported_fingerprints.get(fingerprint, 0) > 0:
                            imported_fingerprints[fingerprint] -= 1
                            migration_suppressed[suppression_key] = {
                                "fingerprint": fingerprint,
                                "mode": source_mode,
                                "counted": True,
                            }
                        last_offset = int(message.get("row_offset", last_offset))
                        continue
                    else:
                        source_importable += 1
                        if self.max_session_messages is not None and source_importable > self.max_session_messages:
                            cap_skipped += 1
                            truncated = True
                            last_offset = int(message.get("row_offset", last_offset))
                            continue
                else:
                    source_importable += 1
                    if self.max_session_messages is not None and source_importable > self.max_session_messages:
                        cap_skipped += 1
                        truncated = True
                        last_offset = int(message.get("row_offset", last_offset))
                        continue
                    suppressed_entry = migration_suppressed.get(suppression_key)
                    if suppressed_entry is not None:
                        stored_fingerprint = suppressed_entry.get("fingerprint", "")
                        if not stored_fingerprint or stored_fingerprint == fingerprint:
                            if migration and not suppressed_entry.get("counted"):
                                if migration_fingerprints.get(fingerprint, 0) > 0:
                                    migration_fingerprints[fingerprint] -= 1
                                suppressed_entry["counted"] = True
                            last_offset = int(message.get("row_offset", last_offset))
                            continue
                        migration_suppressed.pop(suppression_key, None)
                    if migration and migration_fingerprints.get(fingerprint, 0) > 0:
                        migration_fingerprints[fingerprint] -= 1
                        migration_suppressed[suppression_key] = {
                            "fingerprint": fingerprint,
                            "mode": source_mode,
                            "counted": True,
                        }
                        last_offset = int(message.get("row_offset", last_offset))
                        continue
                if source_message_id in counted_ids:
                    last_offset = int(message.get("row_offset", last_offset))
                    continue
                part_keys: list[str] = []
                message_cost = 0
                for part_index, content in enumerate(chunks):
                    part = part_index + 1
                    import_key = f"{spec.id}:{stable_session_id}:{source_message_id}:{part}"
                    part_keys.append(import_key)
                    metadata_payload = _clean_json(
                        {
                            "import": {
                                "source": spec.id,
                                "session_id": stable_session_id,
                                "source_message_id": source_message_id,
                                "key": import_key,
                                "part": part,
                                "parts": len(chunks),
                                "content_sha256": full_digest,
                                "source_file": source_file,
                                "source_path": str(path),
                                "source_mode": (
                                    str(message.get("source") or source_mode) if source_mode == "mixed" else source_mode
                                ),
                            },
                            **message["metadata"],
                        }
                    )
                    candidate = {
                        "message_id": self.thread_store.imported_message_id(thread_id, import_key),
                        "thread_id": thread_id,
                        "role": str(message["role"]),
                        "kind": str(message["kind"]),
                        "content": content,
                        "metadata": metadata_payload,
                        "ts": message["ts"] + part_index,
                    }
                    redacted_candidate = self.redactor.value({"thread_id": thread_id, "message": candidate})
                    estimated = len(canonical(redacted_candidate).encode("utf-8")) + 512
                    message_cost += estimated
                    if not self._journal_allows(estimated):
                        source_importable = max(0, source_importable - 1)
                        stop = True
                        break
                    stored = await self.thread_store.import_message(
                        thread_id,
                        {
                            "role": message["role"],
                            "kind": message["kind"],
                            "content": content,
                            "metadata": metadata_payload,
                            "ts": message["ts"] + part_index,
                        },
                    )
                    if stored is not None:
                        parts_count += 1
                        self._run_new_parts += 1
                if stop:
                    break
                if (
                    all(part_key in self.thread_store.import_keys for part_key in part_keys)
                    and source_message_id not in counted_ids
                ):
                    counted_ids.add(source_message_id)
                    messages_count += 1
                    self._run_messages += 1
                    self._run_new_messages += 1
                    self._run_bytes += message_cost
                last_offset = int(message.get("row_offset", last_offset))
            cap_hit = bool(
                self.max_session_messages is not None
                and source_importable >= self.max_session_messages
                and batch["next_offset"] < batch["total"]
            )
            scan_skipped: int | None = None
            scan_importable_out: int | None = None
            scan_malformed_out: int | None = None
            cap_scan_offset = 0
            if cap_hit:
                cap_scan_start = 0
                base_importable = 0
                base_malformed = 0
                try:
                    scan = await asyncio.to_thread(
                        self._opencode_skipped_under_cap,
                        path,
                        session_id,
                        start_offset=cap_scan_start,
                        source_mode=source_mode,
                        migration=migration,
                        migration_fingerprints=migration_fingerprints,
                        migration_suppressed=migration_suppressed,
                        imported_fingerprints=imported_fingerprints,
                    )
                except (OSError, sqlite3.Error, RecursionError, TypeError, ValueError) as error:
                    current = now_ms()
                    retry_count = int(record.get("retry_count", 0)) + 1
                    first_error = int(record.get("first_error_ms") or current)
                    abandoned = retry_count >= MAX_IMPORT_FILE_RETRIES
                    retry_at = (
                        0
                        if abandoned
                        else current
                        + min(
                            MAX_IMPORT_RETRY_BACKOFF_MS,
                            60_000 * (2 ** max(0, retry_count - 1)),
                        )
                    )
                    self._save_db_state(
                        key=key,
                        spec=spec,
                        db_path=path,
                        session=session,
                        thread_id=thread_id,
                        offset=0,
                        total=int(batch["total"]),
                        messages=messages_count,
                        parts=parts_count,
                        skipped=existing_skipped
                        + sum(1 for item in batch["skipped_offsets"] if item <= last_offset)
                        + sum(count for item, count in batch["part_skipped_counts"].items() if item <= last_offset)
                        + 1,
                        title=title,
                        complete=False,
                        truncated=True,
                        stat=stat,
                        error=_clean_json(str(self.redactor.text(str(error))))[:500],
                        retry_after_ms=retry_at,
                        retry_count=retry_count,
                        first_error_ms=first_error,
                        scan_offset=0,
                        scan_importable=0,
                        scan_malformed=0,
                        scan_error_skips=int(record.get("scan_error_skips", 0) or 0) + 1,
                        import_importable=0,
                        source_mode=source_mode or None,
                        migration_from=migration_from if migration else "",
                        migration_fingerprints=migration_fingerprints if migration else {},
                        migration_suppressed=migration_suppressed,
                        message_cap=record.get("message_cap"),
                        source_ts=int(record.get("source_ts", 0) or 0),
                        source_revision=str(record.get("source_revision") or ""),
                    )
                    self.state["files"][key]["abandoned"] = abandoned
                    summary["skipped"] += 1
                    if abandoned:
                        summary["abandoned_files"] += 1
                    else:
                        summary["has_more"] = True
                        pending_harnesses.add(spec.id)
                        current_retry = summary.get("next_retry_at_ms")
                        summary["next_retry_at_ms"] = (
                            retry_at if current_retry is None else min(current_retry, retry_at)
                        )
                    self._checkpoint(force=True)
                    continue
                scan_importable_out = base_importable + int(scan["importable"])
                scan_malformed_out = base_malformed + int(scan["malformed"])
                cap = int(self.max_session_messages or 0)
                error_skips = int(record.get("scan_error_skips", 0) or 0)
                scan_skipped = error_skips + scan_malformed_out + max(0, scan_importable_out - cap)
                truncated = scan_importable_out > cap
                complete = bool(scan["complete"])
                cap_scan_offset = int(scan["offset"])
                final_offset = int(batch["total"]) if complete else int(last_offset)
                if not complete:
                    stop = True
            else:
                complete = bool(batch["complete"] and not stop and not self._has_more and not self._budget_blocked)
                final_offset = int(batch["next_offset"]) if not stop else int(last_offset)
            self._save_db_state(
                key=key,
                spec=spec,
                db_path=path,
                session=session,
                thread_id=thread_id,
                offset=final_offset,
                total=int(batch["total"]),
                messages=messages_count,
                parts=parts_count,
                skipped=(
                    scan_skipped
                    if scan_skipped is not None
                    else int(record.get("scan_error_skips", 0) or 0)
                    + source_malformed
                    + sum(1 for item in batch["skipped_offsets"] if item <= final_offset)
                    + sum(count for item, count in batch["part_skipped_counts"].items() if item <= final_offset)
                    + cap_skipped
                ),
                title=title,
                complete=complete,
                truncated=truncated,
                stat=stat,
                scan_offset=cap_scan_offset if cap_hit else 0,
                scan_importable=(scan_importable_out if scan_importable_out is not None else source_importable),
                scan_malformed=(
                    scan_malformed_out
                    if scan_malformed_out is not None
                    else source_malformed
                    + sum(1 for item in batch["skipped_offsets"] if item <= final_offset)
                    + sum(count for item, count in batch["part_skipped_counts"].items() if item <= final_offset)
                ),
                scan_error_skips=int(record.get("scan_error_skips", 0) or 0),
                import_importable=source_importable,
                source_mode=source_mode or None,
                migration_from=(
                    "" if migration and complete and not cap_hit else (migration_from if migration else "")
                ),
                migration_fingerprints=(
                    {} if migration and complete and not cap_hit else (migration_fingerprints if migration else {})
                ),
                migration_suppressed=migration_suppressed,
                message_cap=self.max_session_messages,
            )
            final_skipped = (
                scan_skipped
                if scan_skipped is not None
                else int(record.get("scan_error_skips", 0) or 0)
                + source_malformed
                + sum(1 for item in batch["skipped_offsets"] if item <= final_offset)
                + sum(count for item, count in batch["part_skipped_counts"].items() if item <= final_offset)
                + cap_skipped
            )
            summary["skipped"] += max(0, final_skipped - int(record.get("skipped", 0)))
            if not complete:
                summary["has_more"] = True
                pending_harnesses.add(spec.id)
            read_budget_reached = bool(
                self.run_budget_bytes is not None and self._run_read_bytes >= self.run_budget_bytes
            )
            if self._budget_blocked or self._has_more or (read_budget_reached and not complete):
                summary["has_more"] = True
                pending_harnesses.add(spec.id)
                break
        if total_sessions <= MAX_SESSION_FILES:
            current_keys = {self._db_session_key(spec, session_id) for session_id in current_ids}
            timestamp = now_ms()
            for key, value in self.state["files"].items():
                if (
                    value.get("source") != spec.id
                    or not key.startswith(f"{spec.id}:db:")
                    or key in current_keys
                    or value.get("abandoned")
                ):
                    continue
                if value.get("complete") and not value.get("error") and not value.get("retry_after_ms"):
                    continue
                value["abandoned"] = True
                value["complete"] = False
                value["scan_excluded"] = False
                value["error"] = "source session is no longer available"
                value["retry_after_ms"] = 0
                value["updated_at_ms"] = timestamp

    def _pending_session_harnesses(self, scan_harnesses: set[str] | None = None) -> set[str]:
        requested = set(scan_harnesses or set())
        specs = {
            spec.id: spec
            for spec in self.specs()
            if spec.sessions_supported
            and self._installed(spec)
            and self.state["harnesses"].get(spec.id, True)
            and not self.state["suppressed"].get(spec.id)
        }
        abandoned_sources = set()
        for source, spec in specs.items():
            if not spec.session_db:
                continue
            _, database_record = self._database_state(spec)
            if (
                database_record
                and database_record.get("abandoned")
                and str(database_record.get("session_id") or "") == "__database__"
            ):
                abandoned_sources.add(source)
        for source in abandoned_sources:
            specs.pop(source, None)
        pending: set[str] = set()
        scan_paths: dict[str, list[Path]] = {}
        scan_keys: dict[str, set[str]] = {}
        db_scanned: set[str] = set()
        for source, spec in specs.items():
            if spec.session_db:
                db_scanned.add(source)
                _, database_record = self._database_state(spec)
                if (
                    database_record
                    and not database_record.get("abandoned")
                    and (database_record.get("error") or int(database_record.get("retry_after_ms") or 0) > now_ms())
                ):
                    pending.add(source)
                if self._sqlite_pending(spec):
                    pending.add(source)
                continue
            paths = self._session_files(spec)
            scan_paths[source] = paths
            scan_keys[source] = {self._file_key(spec, path) for path in paths}
            if source in requested:
                if not self._last_session_scan_complete.get(spec.id, True) and not self._last_session_scan_limited.get(
                    spec.id, False
                ):
                    pending.add(source)
                self._reconcile_session_records(
                    spec,
                    paths,
                    self._last_session_scan_complete.get(spec.id, False),
                )
        for key, value in self.state["files"].items():
            source = str(value.get("source") or "")
            if source not in specs or value.get("abandoned"):
                continue
            if source in db_scanned:
                continue
            if source in scan_keys and key not in scan_keys[source]:
                continue
            if (
                not value.get("complete")
                or int(value.get("offset", 0)) < int(value.get("size", 0))
                or bool(value.get("error"))
                or int(value.get("retry_after_ms") or 0) > now_ms()
            ):
                pending.add(source)
        for source, paths in scan_paths.items():
            if source not in requested or source in pending or source not in specs:
                continue
            spec = specs[source]
            for path in paths:
                record = self.state["files"].get(self._file_key(spec, path))
                if record is None:
                    pending.add(source)
                    break
                if record.get("abandoned"):
                    continue
                if (
                    not record.get("complete")
                    or int(record.get("offset", 0)) < int(record.get("size", 0))
                    or bool(record.get("error"))
                    or int(record.get("retry_after_ms") or 0) > now_ms()
                ):
                    pending.add(source)
                    break
        return pending

    def _merge_pending_summary(
        self,
        summary: dict[str, Any],
        selected: set[str],
        sessions: bool,
    ) -> dict[str, Any]:
        active_sessions = {
            spec.id
            for spec in self.specs()
            if spec.sessions_supported
            and self._installed(spec)
            and self.state["harnesses"].get(spec.id, True)
            and not self.state["suppressed"].get(spec.id)
        }
        if sessions:
            unselected = active_sessions - selected
            preserved = self._pending_session_harnesses(unselected)
        else:
            preserved = self._pending_session_harnesses(active_sessions)
        merged = set(summary.get("pending_harnesses") or []) | preserved
        summary["pending_harnesses"] = sorted(merged)
        if merged:
            summary["has_more"] = True
        retry_times = [
            int(value["retry_after_ms"])
            for value in self.state["files"].values()
            if value.get("source") in preserved
            and not value.get("scan_excluded")
            and int(value.get("retry_after_ms") or 0) > now_ms()
        ]
        current_retry = summary.get("next_retry_at_ms")
        if current_retry is not None:
            retry_times.append(int(current_retry))
        if retry_times:
            summary["next_retry_at_ms"] = min(retry_times)
        return summary

    async def _import_sessions(self, harness_ids: set[str] | None) -> dict[str, Any]:
        initial_threads = set(self.thread_store.threads)
        self._run_new_messages = 0
        self._run_new_parts = 0
        summary = {
            "sessions": 0,
            "messages": 0,
            "parts": 0,
            "skipped": 0,
            "has_more": False,
            "next_retry_at_ms": None,
            "pending_harnesses": [],
            "session_files_truncated": False,
            "session_scan_truncated": False,
            "abandoned_files": 0,
        }
        pending_harnesses: set[str] = set()
        for spec in self.specs():
            if not spec.sessions_supported or not self._installed(spec):
                continue
            if harness_ids is not None and spec.id not in harness_ids:
                continue
            if not self.state["harnesses"].get(spec.id, True):
                continue
            if self.state["suppressed"].get(spec.id):
                continue
            if spec.session_db:
                await self._import_opencode_sessions(spec, summary, pending_harnesses)
                if self._has_more or self._budget_blocked:
                    break
                continue
            paths = self._session_files(spec)
            active_keys = {self._file_key(spec, path) for path in paths}
            if self._set_scan_exclusions(
                spec,
                active_keys,
                complete=self._last_session_scan_complete.get(spec.id, False),
                truncated=self._last_session_scan_truncated.get(spec.id, False),
                authoritative=not self._last_session_scan_security_excluded.get(spec.id, False),
            ):
                self._checkpoint(force=True)
            if self._last_session_scan_limited.get(spec.id, False):
                summary["session_scan_truncated"] = True
            elif not self._last_session_scan_complete.get(spec.id, True):
                summary["has_more"] = True
                pending_harnesses.add(spec.id)
            if self._last_session_scan_truncated.get(spec.id, False):
                summary["session_files_truncated"] = True
            if self._reconcile_session_records(spec, paths, self._last_session_scan_complete.get(spec.id, False)):
                self._checkpoint(force=True)
            for path_index, path in enumerate(paths):
                if self._budget_blocked:
                    summary["has_more"] = True
                    break
                key = self._file_key(spec, path)
                before = self.state["files"].get(key, {})
                if before.get("abandoned") and not before.get("complete"):
                    continue
                try:
                    current_stat = await asyncio.to_thread(path.stat)
                except OSError:
                    current_stat = None
                unchanged = (
                    current_stat is not None
                    and before.get("complete")
                    and not before.get("skip_line")
                    and not before.get("error")
                    and int(before.get("offset", -1)) == current_stat.st_size
                    and int(before.get("size", -1)) == current_stat.st_size
                    and int(before.get("mtime_ns", -1)) == max(0, int(current_stat.st_mtime_ns))
                    and int(before.get("ctime_ns", -1)) == max(0, int(current_stat.st_ctime_ns))
                    and before.get("message_cap") == self.max_session_messages
                )
                if unchanged and os.name == "nt":
                    stored_fingerprint = before.get("offset_sha256")
                    if isinstance(stored_fingerprint, str):
                        current_fingerprint, fingerprint_bytes = await asyncio.to_thread(
                            self._offset_fingerprint, path, int(before.get("offset", 0))
                        )
                        self._run_read_bytes += fingerprint_bytes
                        unchanged = current_fingerprint == stored_fingerprint
                if unchanged:
                    continue
                retry_after = int(before.get("retry_after_ms") or 0)
                if retry_after > now_ms():
                    summary["has_more"] = True
                    pending_harnesses.add(spec.id)
                    current_retry = summary.get("next_retry_at_ms")
                    summary["next_retry_at_ms"] = (
                        retry_after if current_retry is None else min(current_retry, retry_after)
                    )
                    continue
                try:
                    more = await self._import_file(spec, path, self.state)
                except (OSError, UnicodeError) as error:
                    current = now_ms()
                    retry_count = int(before.get("retry_count", 0)) + 1
                    first_error = int(before.get("first_error_ms") or current)
                    abandoned = retry_count >= MAX_IMPORT_FILE_RETRIES
                    retry_after = (
                        0
                        if abandoned
                        else current
                        + min(
                            MAX_IMPORT_RETRY_BACKOFF_MS,
                            60_000 * (2 ** max(0, retry_count - 1)),
                        )
                    )
                    metadata = {
                        "session_id": before.get("session_id") or self._stable_id(path.stem),
                        "group_id": before.get("group_id") or before.get("session_id") or self._stable_id(path.stem),
                        "source_file": before.get("source_file") or self._stable_id(_bounded_id(str(path))),
                        "cwd": before.get("project", ""),
                        "branch": before.get("branch", ""),
                        "model": before.get("model", ""),
                        "title": before.get("title", ""),
                        "timestamp": int(before.get("source_ts") or 0),
                    }
                    try:
                        error_stat = path.stat()
                    except OSError:
                        error_stat = SimpleNamespace(st_size=0, st_mtime=0, st_mtime_ns=0, st_ctime_ns=0)
                    title = str(before.get("title") or f"{spec.name} session")
                    self._save_file_state(
                        key,
                        spec,
                        path,
                        metadata,
                        before.get("thread_id"),
                        int(before.get("offset", 0)),
                        error_stat,
                        int(before.get("messages", 0)),
                        int(before.get("parts", 0)),
                        int(before.get("skipped", 0)) + 1,
                        title,
                        complete=False,
                        truncated=bool(before.get("truncated", False)),
                        incomplete_since_ms=before.get("incomplete_since_ms"),
                        abandoned=abandoned,
                    )
                    self.state["files"][key].update(
                        {
                            "error": _clean_json(str(self.redactor.text(str(error))))[:500],
                            "retry_after_ms": retry_after,
                            "retry_count": retry_count,
                            "first_error_ms": first_error,
                            "abandoned": abandoned,
                            "complete": False,
                            "updated_at_ms": current,
                        }
                    )
                    summary["skipped"] += 1
                    if abandoned:
                        summary["abandoned_files"] += 1
                        self._checkpoint(force=True)
                        continue
                    summary["has_more"] = True
                    pending_harnesses.add(spec.id)
                    current_retry = summary.get("next_retry_at_ms")
                    summary["next_retry_at_ms"] = (
                        retry_after if current_retry is None else min(current_retry, retry_after)
                    )
                    self._checkpoint(force=True)
                    continue
                after = self.state["files"].get(key, {})
                summary["skipped"] += max(0, int(after.get("skipped", 0)) - int(before.get("skipped", 0)))
                force_checkpoint = bool(after.get("error")) or (
                    after.get("incomplete_since_ms") is not None and before.get("incomplete_since_ms") is None
                )
                self._checkpoint(force=force_checkpoint)
                read_budget_reached = bool(
                    self.run_budget_bytes is not None and self._run_read_bytes >= self.run_budget_bytes
                )
                if read_budget_reached and (path_index < len(paths) - 1 or more):
                    self._has_more = True
                    pending_harnesses.add(spec.id)
                if more or self._has_more or self._budget_blocked:
                    summary["has_more"] = True
                    pending_harnesses.add(spec.id)
                    if self._has_more or self._budget_blocked:
                        break
            if self._has_more or self._budget_blocked:
                break
        summary["sessions"] = len(set(self.thread_store.threads) - initial_threads)
        summary["messages"] = self._run_new_messages
        summary["parts"] = self._run_new_parts
        summary["pending_harnesses"] = sorted(pending_harnesses)
        self._has_more = self._has_more or summary["has_more"]
        return summary

    async def run(
        self,
        *,
        harness_ids: list[str] | None = None,
        sessions: bool = True,
        configs: bool = True,
        trigger: str = "manual",
        reimport: bool = False,
    ) -> dict[str, Any]:
        self._ensure_state_writable()
        if self.running:
            return {"status": "already_running", **self.status()}
        async with self._lock:
            if self.running:
                return {"status": "already_running", **self.status()}
            self.running = True
            self.last_error = None
            self._has_more = False
            self._budget_blocked = False
            self._run_messages = 0
            self._run_bytes = 0
            self._run_read_bytes = 0
            self._run_metadata_bytes = 0
            self._metadata_deferred = False
            self._antigravity_meta_cache.clear()
            self._cursor_meta_cache = None
            self._run_started_bytes = int(getattr(self.events, "byte_size", 0))
            started = now_ms()
            prior_sessions = {}
            prior_run = self.state.get("last_run")
            if isinstance(prior_run, dict) and isinstance(prior_run.get("sessions"), dict):
                prior_sessions = prior_run["sessions"]
            prior_truncated = bool(prior_sessions.get("session_files_truncated", False))
            prior_scan_truncated = bool(prior_sessions.get("session_scan_truncated", False))
            selected = set(harness_ids) if harness_ids is not None else None
            if selected is not None:
                unknown = selected - {spec.id for spec in self.specs()}
                if unknown:
                    self.running = False
                    raise ValueError(f"unknown harness: {sorted(unknown)[0]}")
            if self.state.get("active_run") is not None:
                self.state["active_run"] = None
                try:
                    self._save_state()
                except Exception:
                    self.running = False
                    raise
            if reimport:
                snapshot = copy.deepcopy(self.state)
                try:
                    targets = selected if selected is not None else {spec.id for spec in self.specs()}
                    if set(self.state["pending_tombstones"]) & targets:
                        try:
                            await self._reconcile_suppressed_unlocked()
                        except Exception:
                            self.running = False
                            raise
                        if set(self.state["pending_tombstones"]) & targets:
                            self.running = False
                            raise RuntimeError("pending tombstones must be durable before reimport")
                    for source in targets:
                        self.state["suppressed"].pop(source, None)
                    self.state["pending_tombstones"] = [
                        source for source in self.state["pending_tombstones"] if source not in targets
                    ]
                    for value in self.state["files"].values():
                        if value.get("source") in targets:
                            value["abandoned"] = False
                            value["retry_after_ms"] = 0
                            value["retry_count"] = 0
                            value["first_error_ms"] = None
                            if value.get("truncated"):
                                value["complete"] = False
                                value["truncated"] = False
                                value["offset"] = 0
                                value["size"] = 0
                                value["skip_line"] = False
                                value["source_revision"] = ""
                                value["scan_offset"] = 0
                    try:
                        self._save_state()
                        self._save_suppression()
                    except Exception:
                        self.running = False
                        raise
                except Exception:
                    self.state.clear()
                    self.state.update(snapshot)
                    self.running = False
                    raise
            selected_sessions = (
                selected if selected is not None else {spec.id for spec in self.specs() if spec.sessions_supported}
            )
            if self.run_budget_bytes == 0 or self.run_budget_messages == 0:
                self._has_more = True
                finished = now_ms()
                summary = {
                    "status": "checkpointed",
                    "trigger": trigger,
                    "started_at_ms": started,
                    "finished_at_ms": finished,
                    "duration_ms": finished - started,
                    "configs": {"harnesses": 0, "mcp_servers": 0, "skills": 0},
                    "sessions": {
                        "sessions": 0,
                        "messages": 0,
                        "parts": 0,
                        "skipped": 0,
                        "has_more": True,
                        "next_retry_at_ms": None,
                        "pending_harnesses": [],
                        "session_files_truncated": prior_truncated,
                        "session_scan_truncated": prior_scan_truncated,
                        "abandoned_files": 0,
                    },
                    "pending_harnesses": [],
                    "next_retry_at_ms": None,
                    "journal_bytes": int(getattr(self.events, "byte_size", 0)),
                    "journal_bytes_added": 0,
                    "auto_import": bool(self.state["auto_import"]),
                    "has_more": True,
                    "budget_blocked": False,
                }
                summary = self._merge_pending_summary(summary, selected_sessions, sessions)
                summary["sessions"]["has_more"] = summary["has_more"]
                summary["sessions"]["pending_harnesses"] = summary["pending_harnesses"]
                summary["sessions"]["next_retry_at_ms"] = summary["next_retry_at_ms"]
                self.state["last_run"] = summary
                try:
                    self._save_state()
                finally:
                    self.running = False
                return summary
            preflight = self._journal_allows(8192, include_run_budget=False)
            if not preflight:
                finished = now_ms()
                summary = {
                    "status": "paused_budget",
                    "trigger": trigger,
                    "started_at_ms": started,
                    "finished_at_ms": finished,
                    "duration_ms": finished - started,
                    "configs": {"harnesses": 0, "mcp_servers": 0, "skills": 0},
                    "sessions": {
                        "sessions": 0,
                        "messages": 0,
                        "parts": 0,
                        "skipped": 0,
                        "has_more": False,
                        "next_retry_at_ms": None,
                        "pending_harnesses": [],
                        "session_files_truncated": prior_truncated,
                        "session_scan_truncated": prior_scan_truncated,
                        "abandoned_files": 0,
                    },
                    "pending_harnesses": [],
                    "next_retry_at_ms": None,
                    "journal_bytes": int(getattr(self.events, "byte_size", 0)),
                    "journal_bytes_added": 0,
                    "auto_import": bool(self.state["auto_import"]),
                    "has_more": False,
                    "budget_blocked": True,
                }
                summary = self._merge_pending_summary(summary, selected_sessions, sessions)
                summary["sessions"]["has_more"] = summary["has_more"]
                summary["sessions"]["pending_harnesses"] = summary["pending_harnesses"]
                summary["sessions"]["next_retry_at_ms"] = summary["next_retry_at_ms"]
                self.state["last_run"] = summary
                try:
                    self._save_state()
                finally:
                    self.running = False
                return summary
            try:
                self.state["active_run"] = {"started_at_ms": started, "trigger": trigger}
                self._save_state()
                await self.emit(
                    "imports.run.started",
                    {"trigger": trigger, "harnesses": sorted(selected) if selected else "all"},
                )
                config_summary: dict[str, Any] = {
                    "harnesses": 0,
                    "mcp_servers": 0,
                    "skills": 0,
                }
                if configs:
                    inventory = await asyncio.to_thread(self.discover, selected, True, not reimport)
                    await asyncio.to_thread(self._write_inventory, inventory)
                    config_summary = {
                        "harnesses": len(inventory["harnesses"]),
                        "mcp_servers": sum(len(item["mcp_servers"]) for item in inventory["harnesses"]),
                        "skills": sum(len(item["skills"]) for item in inventory["harnesses"]),
                    }
                session_summary = (
                    await self._import_sessions(selected)
                    if sessions
                    else {
                        "sessions": 0,
                        "messages": 0,
                        "parts": 0,
                        "skipped": 0,
                        "has_more": False,
                        "next_retry_at_ms": None,
                        "pending_harnesses": [],
                        "session_files_truncated": prior_truncated,
                        "session_scan_truncated": prior_scan_truncated,
                        "abandoned_files": 0,
                    }
                )
                session_summary = self._merge_pending_summary(session_summary, selected_sessions, sessions)
                session_summary["pending_harnesses"] = session_summary.get("pending_harnesses", [])
                session_summary["next_retry_at_ms"] = session_summary.get("next_retry_at_ms")
                session_sources = {
                    spec.id for spec in self.specs() if spec.sessions_supported and self._installed(spec)
                }
                scanned_all_sessions = selected is None or session_sources <= selected
                if sessions and not scanned_all_sessions:
                    session_summary["session_files_truncated"] = (
                        bool(session_summary.get("session_files_truncated")) or prior_truncated
                    )
                    session_summary["session_scan_truncated"] = (
                        bool(session_summary.get("session_scan_truncated")) or prior_scan_truncated
                    )
                self._has_more = bool(self._has_more or session_summary.get("has_more"))
                run_status = (
                    "paused_budget" if self._budget_blocked else "checkpointed" if self._has_more else "completed"
                )
                summary = {
                    "status": run_status,
                    "trigger": trigger,
                    "started_at_ms": started,
                    "finished_at_ms": now_ms(),
                    "duration_ms": now_ms() - started,
                    "configs": config_summary,
                    "sessions": session_summary,
                    "pending_harnesses": session_summary.get("pending_harnesses", []),
                    "journal_bytes": int(getattr(self.events, "byte_size", 0)),
                    "journal_bytes_added": int(getattr(self.events, "byte_size", 0)) - self._run_started_bytes,
                    "auto_import": bool(self.state["auto_import"]),
                    "has_more": self._has_more,
                    "budget_blocked": self._budget_blocked,
                    "next_retry_at_ms": session_summary.get("next_retry_at_ms"),
                }
                completion_payload = {
                    "trigger": trigger,
                    "sessions": session_summary["sessions"],
                    "messages": session_summary["messages"],
                    "has_more": self._has_more,
                    "budget_blocked": self._budget_blocked,
                }
                completion_estimate = (
                    len(canonical({"event": "imports.run.completed", "payload": completion_payload}).encode("utf-8"))
                    + 512
                )
                if self._journal_allows(
                    completion_estimate,
                    include_run_budget=False,
                    reserve_lifecycle=False,
                ):
                    try:
                        await self.emit("imports.run.completed", completion_payload)
                    except Exception as error:
                        summary["audit_error"] = _clean_json(str(self.redactor.text(str(error))))[:500]
                else:
                    summary["audit_error"] = "completion event exceeds the import journal budget"
                summary["status"] = (
                    "paused_budget" if self._budget_blocked else "checkpointed" if self._has_more else "completed"
                )
                summary["budget_blocked"] = self._budget_blocked
                summary["journal_bytes"] = int(getattr(self.events, "byte_size", 0))
                summary["journal_bytes_added"] = int(getattr(self.events, "byte_size", 0)) - self._run_started_bytes
                self.state["last_run"] = summary
                self.state["active_run"] = None
                self._save_state()
                return summary
            except Exception as error:
                self.last_error = _clean_json(str(self.redactor.text(str(error))))[:500]
                self.state["last_run"] = {
                    "status": "failed",
                    "trigger": trigger,
                    "started_at_ms": started,
                    "finished_at_ms": now_ms(),
                    "error": self.last_error,
                }
                self.state["active_run"] = None
                self._save_state()
                with contextlib.suppress(Exception):
                    await self.emit("imports.run.failed", {"trigger": trigger, "error": self.last_error})
                raise
            finally:
                self.running = False

    def _write_inventory(self, inventory: dict[str, Any]) -> None:
        write_versioned(self.inventory_path, inventory)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._auto_loop())

    async def _auto_loop(self) -> None:
        with contextlib.suppress(Exception):
            await self._reconcile_suppressed()
        await asyncio.sleep(2)
        while not self._stop.is_set():
            delay = AUTO_IMPORT_INTERVAL_SECONDS
            if self.state.get("auto_import"):
                if self.auto_import_ready is not None and not self.auto_import_ready():
                    delay = 5
                else:
                    try:
                        result = await self.run(trigger="auto")
                        if result.get("has_more") and not result.get("budget_blocked"):
                            next_retry = result.get("next_retry_at_ms")
                            if isinstance(next_retry, int) and next_retry > 0:
                                delay = max(
                                    5,
                                    min(
                                        AUTO_IMPORT_INTERVAL_SECONDS,
                                        (next_retry - now_ms()) / 1000,
                                    ),
                                )
                            else:
                                delay = AUTO_IMPORT_CONTINUE_SECONDS
                    except Exception:
                        delay = AUTO_IMPORT_INTERVAL_SECONDS
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
            except TimeoutError:
                continue

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
