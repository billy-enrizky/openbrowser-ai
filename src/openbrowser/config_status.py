"""Stdlib-only configuration status snapshots for the CLI prelude."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import sys

from openbrowser.config_lifecycle import ConfigFilePhase, ConfigFileSnapshot

TYPE_CHECKING = False
if TYPE_CHECKING:
    from pathlib import Path


class ConfigStatusNeedsFallback(Exception):
    """Signal that the full configuration loader must resolve this case."""


class ConfigStatusResult:
    """Minimal result shape shared with `openbrowser.config.Config.load_result`."""

    __slots__ = ("snapshot",)

    def __init__(self, snapshot: ConfigFileSnapshot) -> None:
        self.snapshot = snapshot


_BOOL_ENV_TRUE = frozenset({"1", "on", "t", "true", "y", "yes"})
_BOOL_ENV_FALSE = frozenset({"0", "off", "f", "false", "n", "no"})
_BOOL_ENV_KEYS = (
    "ANONYMIZED_TELEMETRY",
    "MCP_TELEMETRY",
    "SKIP_LLM_API_KEY_VERIFICATION",
    "IN_DOCKER",
    "OPENBROWSER_ALLOW_NO_SANDBOX",
    "IS_IN_EVALS",
    "OPENBROWSER_HEADLESS",
)
_KNOWN_KEYS = ("browser_profile", "llm", "agent")

# `openbrowser.config._legacy_browser_profile` identifies the old flat format by
# `BrowserProfile.model_fields`. Keep this sorted set identical to that model;
# `tests/test_config_status_no_pydantic.py` fails when the model drifts.
_LEGACY_BROWSER_PROFILE_FIELDS = frozenset(
    {
        "accept_downloads",
        "allowed_domains",
        "args",
        "auto_download_pdfs",
        "auto_split_screen",
        "block_css",
        "block_fonts",
        "block_images",
        "block_ip_addresses",
        "block_media",
        "block_private_network_requests",
        "block_private_networks",
        "block_scripts",
        "cdp_url",
        "channel",
        "chromium_sandbox",
        "cookie_whitelist_domains",
        "cross_origin_iframes",
        "deterministic_rendering",
        "device_scale_factor",
        "devtools",
        "disable_security",
        "dom_highlight_elements",
        "downloads_path",
        "enable_default_extensions",
        "env",
        "executable_path",
        "filter_highlight_ids",
        "headers",
        "headless",
        "highlight_elements",
        "ignore_default_args",
        "interaction_highlight_color",
        "interaction_highlight_duration",
        "is_local",
        "keep_alive",
        "lightweight",
        "locale",
        "low_memory",
        "max_iframe_depth",
        "max_iframes",
        "minimum_wait_page_load_time",
        "no_viewport",
        "paint_order_filtering",
        "permissions",
        "profile_directory",
        "prohibited_domains",
        "proxy",
        "record_har_content",
        "record_har_mode",
        "record_har_path",
        "record_video_dir",
        "record_video_framerate",
        "record_video_size",
        "render_mode",
        "screen",
        "stealth_mode",
        "storage_state",
        "text_only",
        "timezone_id",
        "traces_dir",
        "use_headless_shell",
        "user_agent",
        "user_data_dir",
        "viewport",
        "wait_between_actions",
        "wait_for_network_idle_page_load_time",
        "window_height",
        "window_position",
        "window_size",
        "window_width",
    }
)


def _dotenv_disabled() -> bool:
    value = os.environ.get("PYTHON_DOTENV_DISABLED")
    return value is not None and value.casefold() in {"1", "true", "t", "yes", "y"}


def _is_file_or_fifo(path: str) -> bool:
    if os.path.isfile(path):
        return True
    try:
        return stat.S_ISFIFO(os.stat(path).st_mode)
    except OSError:
        return False


def _dotenv_start_dir() -> str:
    try:
        main_module = sys.modules.get("__main__")
        interactive = (
            hasattr(sys, "ps1") or hasattr(sys, "ps2") or main_module is None or not hasattr(main_module, "__file__")
        )
    except Exception:
        interactive = False
    if interactive or sys.gettrace() is not None or getattr(sys, "frozen", False):
        return os.getcwd()
    return os.path.dirname(os.path.abspath(__file__))


def _find_dotenv_from(start_dir: str) -> str | None:
    if not os.path.exists(start_dir):
        raise ConfigStatusNeedsFallback
    directory = os.path.abspath(start_dir)
    while True:
        candidate = os.path.join(directory, ".env")
        if _is_file_or_fifo(candidate):
            return candidate
        parent = os.path.dirname(directory)
        if parent == directory:
            return None
        directory = parent


def _valid_bool_env(value: str) -> bool:
    folded = value.casefold()
    return folded in _BOOL_ENV_TRUE or folded in _BOOL_ENV_FALSE


def load_status_environment() -> bool:
    """Load dotenv files for status and return whether cwd has a `.env` file.

    Mirrors the full loader: dotenv discovers from the package prelude file
    upward (or cwd in REPL/debugger/`python -c`), then `Config._get_config_path`
    reads a cwd `.env` through pydantic settings. The common no-env path
    imports nothing; the cwd-env path is accepted only when every boolean
    setting has a valid pydantic value, otherwise the caller falls back.
    """
    package_env = _find_dotenv_from(_dotenv_start_dir())
    cwd_env_exists = os.path.isfile(".env")
    if package_env is None and not cwd_env_exists:
        return False
    if _dotenv_disabled():
        if cwd_env_exists:
            raise ConfigStatusNeedsFallback
        return False
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ConfigStatusNeedsFallback from exc
    try:
        if package_env is not None:
            load_dotenv(dotenv_path=package_env, override=False)
        if cwd_env_exists:
            cwd_env = os.path.abspath(".env")
            if package_env is None or os.path.realpath(cwd_env) != os.path.realpath(package_env):
                load_dotenv(dotenv_path=cwd_env, override=False)
    except Exception as exc:
        raise ConfigStatusNeedsFallback from exc
    if cwd_env_exists:
        for name in _BOOL_ENV_KEYS:
            if name in os.environ and not _valid_bool_env(os.environ[name]):
                raise ConfigStatusNeedsFallback
    return cwd_env_exists


def _expand_user(text: str) -> str:
    """Expand `~` like `Path.expanduser`, including its undeterminable-home error."""
    if not text.startswith("~"):
        return text
    expanded = os.path.expanduser(text)
    if expanded.startswith("~"):
        raise RuntimeError("Could not determine home directory.")
    return expanded


def _canonical_path(text: str) -> str:
    """Collapse duplicate separators and `.` segments like `Path(text)`.

    `Path` keeps `..` segments and a leading `//`, and returns `.` for an empty
    path; this matches `str(PurePosixPath(text))` for every POSIX shape. On
    Windows the pathlib parser normalizes drives and separators, so that case
    still defers to `Path`.
    """
    if os.name == "nt":
        from pathlib import Path

        return str(Path(text))
    lead = "//" if text.startswith("//") and not text.startswith("///") else ("/" if text.startswith("/") else "")
    parts = [part for part in text.split("/") if part and part != "."]
    if not parts:
        return lead or "."
    return lead + "/".join(parts)


def _status_path_join(base: str, *names: str) -> str:
    return _canonical_path(os.path.join(_expand_user(base), *names))


def resolve_status_config_path_str(cwd_env_exists: bool) -> str:
    """Resolve the config path as text using the `Config._get_config_path` precedence.

    The CLI fast path calls this without importing `pathlib`; the `Path`
    wrapper below keeps the shared helper and its tests unchanged.
    """
    raw_path = os.environ.get("OPENBROWSER_CONFIG_PATH")
    if raw_path:
        return _canonical_path(_expand_user(raw_path))
    raw_dir = os.environ.get("OPENBROWSER_CONFIG_DIR")
    if raw_dir:
        return _status_path_join(raw_dir, "config.json")
    if cwd_env_exists:
        xdg_config = os.environ.get("XDG_CONFIG_HOME", "~/.config")
    else:
        xdg_config = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return _status_path_join(xdg_config, "openbrowser", "config.json")


def resolve_status_config_path(cwd_env_exists: bool) -> Path:
    """Resolve the config path using the same precedence as `Config._get_config_path`."""
    from pathlib import Path

    return Path(resolve_status_config_path_str(cwd_env_exists))


def _content_version(raw: bytes | None) -> str | None:
    if raw is None:
        return None
    return hashlib.sha256(raw).hexdigest()[:16]


def _config_hint(path: str, phase: ConfigFilePhase) -> str | None:
    display_path = str(path)
    if phase is ConfigFilePhase.READ_FAILED:
        return (
            f"Fix the file permissions, or move {display_path} to a unique backup name and restart. "
            "Moving it aside creates a new default and does not migrate old settings."
        )
    if phase in (ConfigFilePhase.INVALID, ConfigFilePhase.LEGACY_FORMAT):
        return (
            f"Inspect {display_path}, or move it to a unique backup name and restart. "
            "Moving it aside creates a new default and does not migrate old settings."
        )
    if phase is ConfigFilePhase.WRITE_FAILED:
        return (
            f"Check the config directory permissions for {display_path}. "
            "The file may have been created; run `openbrowser-ai config status` before retrying."
        )
    return None


def _snapshot(
    path: str,
    resolved_path: str,
    phase: ConfigFilePhase,
    *,
    file_version: str | None = None,
    error_code: str | None = None,
) -> ConfigFileSnapshot:
    return ConfigFileSnapshot(
        path=str(path),
        resolved_path=str(resolved_path),
        phase=phase,
        error_code=error_code,
        hint=_config_hint(path, phase),
        browser_start_allowed=phase in (ConfigFilePhase.READY, ConfigFilePhase.CREATED),
        file_version=file_version,
    )


def _blocked(path: str, resolved_path: str, phase: ConfigFilePhase, error_code: str) -> ConfigFileSnapshot:
    return _snapshot(path, resolved_path, phase, error_code=error_code)


def _file_identity(path: str) -> tuple[int, int, int, int, int]:
    stat_result = os.stat(path)
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    )


def _fsync_directory(path: str) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _default_config_payload() -> bytes:
    from datetime import UTC, datetime
    from uuid import uuid4

    profile_id = str(uuid4())
    llm_id = str(uuid4())
    agent_id = str(uuid4())
    data = {
        "browser_profile": {
            profile_id: {
                "id": profile_id,
                "default": True,
                "created_at": datetime.now(UTC).replace(tzinfo=None).isoformat(),
                "headless": True,
                "user_data_dir": None,
                "allowed_domains": None,
                "downloads_path": None,
            }
        },
        "llm": {
            llm_id: {
                "id": llm_id,
                "default": True,
                "created_at": datetime.now(UTC).replace(tzinfo=None).isoformat(),
                "api_key": "your-openai-api-key-here",
                "model": "gpt-4.1-mini",
                "temperature": None,
                "max_tokens": None,
            }
        },
        "agent": {
            agent_id: {
                "id": agent_id,
                "default": True,
                "created_at": datetime.now(UTC).replace(tzinfo=None).isoformat(),
                "max_steps": None,
                "use_vision": None,
                "system_prompt": None,
            }
        },
    }
    return json.dumps(data, indent=2).encode("utf-8")


def _remove_file(path: str) -> None:
    from contextlib import suppress

    with suppress(FileNotFoundError):
        os.unlink(path)


def _publish_default(path: str, resolved_path: str) -> ConfigFileSnapshot:
    import tempfile

    parent = os.path.dirname(resolved_path) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError:
        return _blocked(path, resolved_path, ConfigFilePhase.WRITE_FAILED, "config_write_failed")

    payload = _default_config_payload()
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{os.path.basename(resolved_path)}.",
            suffix=".tmp",
            dir=parent,
            delete=False,
        ) as handle:
            temp_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        if temp_name is not None:
            _remove_file(temp_name)
        return _blocked(path, resolved_path, ConfigFilePhase.WRITE_FAILED, "config_write_failed")

    assert temp_name is not None
    try:
        try:
            os.link(temp_name, resolved_path)
        except FileExistsError:
            return _load_existing(path, resolved_path)[0]
        except OSError:
            return _blocked(path, resolved_path, ConfigFilePhase.WRITE_FAILED, "config_write_failed")
        try:
            _fsync_directory(parent)
        except OSError:
            return _blocked(path, resolved_path, ConfigFilePhase.WRITE_FAILED, "config_write_failed")
        return _snapshot(
            path,
            resolved_path,
            ConfigFilePhase.CREATED,
            file_version=_content_version(payload),
        )
    finally:
        _remove_file(temp_name)


def _str_field(entry: dict, name: str) -> bool:
    return name not in entry or isinstance(entry[name], str)


def _optional_str_field(entry: dict, name: str) -> bool:
    if name not in entry:
        return True
    value = entry[name]
    return value is None or isinstance(value, str)


def _optional_str_list_field(entry: dict, name: str) -> bool:
    if name not in entry:
        return True
    value = entry[name]
    if value is None:
        return True
    if not isinstance(value, list):
        return False
    return all(isinstance(item, str) for item in value)


def _optional_bool_field(entry: dict, name: str) -> bool | None:
    if name not in entry:
        return True
    value = entry[name]
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, (int, float, str)):
        return None
    return False


def _required_bool_field(entry: dict, name: str) -> bool | None:
    if name not in entry:
        return True
    value = entry[name]
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float, str)):
        return None
    return False


def _optional_int_field(entry: dict, name: str) -> bool | None:
    if name not in entry:
        return True
    value = entry[name]
    if value is None or type(value) is int:
        return True
    if isinstance(value, (bool, float, str)):
        return None
    return False


def _optional_float_field(entry: dict, name: str) -> bool | None:
    if name not in entry:
        return True
    value = entry[name]
    if value is None or type(value) in (int, float):
        return True
    if isinstance(value, (bool, str)):
        return None
    return False


def _merge_state(current: str, check: bool | None) -> str:
    if check is False:
        return "invalid"
    if check is None and current == "valid":
        return "fallback"
    return current


def _entry_state(entry: dict, kind: str) -> str:
    if not isinstance(entry, dict):
        return "invalid"
    state = "valid"
    state = _merge_state(state, _str_field(entry, "id"))
    state = _merge_state(state, _required_bool_field(entry, "default"))
    state = _merge_state(state, _str_field(entry, "created_at"))
    if kind == "browser":
        state = _merge_state(state, _optional_bool_field(entry, "headless"))
        state = _merge_state(state, _optional_str_field(entry, "user_data_dir"))
        state = _merge_state(state, _optional_str_list_field(entry, "allowed_domains"))
        state = _merge_state(state, _optional_str_field(entry, "downloads_path"))
    elif kind == "llm":
        state = _merge_state(state, _optional_str_field(entry, "api_key"))
        state = _merge_state(state, _optional_str_field(entry, "model"))
        state = _merge_state(state, _optional_float_field(entry, "temperature"))
        state = _merge_state(state, _optional_int_field(entry, "max_tokens"))
    else:
        state = _merge_state(state, _optional_int_field(entry, "max_steps"))
        state = _merge_state(state, _optional_bool_field(entry, "use_vision"))
        state = _merge_state(state, _optional_str_field(entry, "system_prompt"))
    return state


def _db_config_state(data: dict) -> str:
    state = "valid"
    for section, kind in (("browser_profile", "browser"), ("llm", "llm"), ("agent", "agent")):
        for entry in data[section].values():
            entry_state = _entry_state(entry, kind)
            if entry_state == "invalid":
                return "invalid"
            if entry_state == "fallback":
                state = "fallback"
    return state


def _parse_existing(path: str, resolved_path: str, raw: bytes) -> ConfigFileSnapshot:
    file_version = _content_version(raw)
    try:
        decoded = raw.decode("utf-8")
        data = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _snapshot(
            path,
            resolved_path,
            ConfigFilePhase.INVALID,
            file_version=file_version,
            error_code="config_invalid_json",
        )
    if not isinstance(data, dict):
        return _snapshot(
            path,
            resolved_path,
            ConfigFilePhase.INVALID,
            file_version=file_version,
            error_code="config_invalid_schema",
        )
    if not all(key in data and isinstance(data[key], dict) for key in _KNOWN_KEYS):
        return _snapshot(
            path,
            resolved_path,
            ConfigFilePhase.INVALID,
            file_version=file_version,
            error_code="config_invalid_schema",
        )
    browser_profile = data["browser_profile"]
    if not browser_profile:
        return _snapshot(
            path,
            resolved_path,
            ConfigFilePhase.INVALID,
            file_version=file_version,
            error_code="config_invalid_schema",
        )
    values_are_dicts = [isinstance(value, dict) for value in browser_profile.values()]
    if not all(values_are_dicts):
        if any(values_are_dicts) or not any(key in _LEGACY_BROWSER_PROFILE_FIELDS for key in browser_profile):
            return _snapshot(
                path,
                resolved_path,
                ConfigFilePhase.INVALID,
                file_version=file_version,
                error_code="config_invalid_schema",
            )
        return _snapshot(
            path,
            resolved_path,
            ConfigFilePhase.LEGACY_FORMAT,
            file_version=file_version,
            error_code="config_legacy_format",
        )
    state = _db_config_state(data)
    if state == "fallback":
        raise ConfigStatusNeedsFallback
    if state == "invalid":
        return _snapshot(
            path,
            resolved_path,
            ConfigFilePhase.INVALID,
            file_version=file_version,
            error_code="config_invalid_schema",
        )
    return _snapshot(path, resolved_path, ConfigFilePhase.READY, file_version=file_version)


def _load_existing(path: str, resolved_path: str) -> tuple[ConfigFileSnapshot, tuple[int, int, int, int, int] | None]:
    if not os.path.isfile(resolved_path):
        return _blocked(path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed"), None
    for _ in range(2):
        try:
            before = _file_identity(resolved_path)
        except FileNotFoundError:
            return _publish_default(path, resolved_path), None
        except (OSError, RuntimeError):
            return _blocked(path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed"), None
        try:
            with open(resolved_path, "rb") as handle:
                raw = handle.read()
        except FileNotFoundError:
            continue
        except OSError:
            return _blocked(path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed"), None
        try:
            after = _file_identity(resolved_path)
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError):
            return _blocked(path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed"), None
        if before == after:
            return _parse_existing(path, resolved_path, raw), after
    return _blocked(path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed"), None


def load_status_snapshot(config_path: str | os.PathLike[str]) -> ConfigFileSnapshot:
    user_path = _canonical_path(_expand_user(os.fspath(config_path)))
    try:
        resolved_path = os.path.realpath(user_path, strict=False)
    except (OSError, RuntimeError):
        return _blocked(user_path, user_path, ConfigFilePhase.READ_FAILED, "config_read_failed")
    try:
        os.stat(resolved_path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return _blocked(user_path, user_path, ConfigFilePhase.READ_FAILED, "config_read_failed")
    for _ in range(2):
        try:
            _file_identity(resolved_path)
        except FileNotFoundError:
            return _publish_default(user_path, resolved_path)
        except (OSError, RuntimeError):
            return _blocked(user_path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed")
        result, read_identity = _load_existing(user_path, resolved_path)
        if read_identity is None:
            return result
        try:
            current_identity = _file_identity(resolved_path)
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError):
            return _blocked(user_path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed")
        if current_identity != read_identity:
            continue
        return result
    return _blocked(user_path, resolved_path, ConfigFilePhase.READ_FAILED, "config_read_failed")


def load_status_result(config_path: str | os.PathLike[str]) -> ConfigStatusResult:
    return ConfigStatusResult(load_status_snapshot(config_path))
