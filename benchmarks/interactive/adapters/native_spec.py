"""Emit the openbrowser-native-spec-v1 launch spec from the product's own profile resolution.

The spec is built inside the benchmark worker before the task timer starts, using the same config the Python daemon
reads. The measured `-c` invocation is unchanged; the adapter only receives OPENBROWSER_NATIVE_SPEC in its env.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "openbrowser-native-spec-v1"
SCHEMA_V2 = "openbrowser-native-spec-v2"
CHROME_VERSION_ENV = "OPENBROWSER_BENCH_CHROME_VERSION"
_DOTTED_VERSION = re.compile(r"\d+(?:\.\d+){1,3}")


_SERVER_VERSION_CACHE: dict[str, str] = {}


def _measured_server_version(binary: str | None) -> str:
    """Return the version of the binary actually being measured, never a stale harness env."""
    import subprocess

    candidate = binary or os.environ.get("OPENBROWSER_BIN")
    if candidate:
        cached = _SERVER_VERSION_CACHE.get(candidate)
        if cached:
            return cached
        try:
            completed = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=30)
            value = completed.stdout.strip().splitlines()[0].strip() if completed.stdout.strip() else ""
            if completed.returncode == 0 and value:
                _SERVER_VERSION_CACHE[candidate] = value
                return value
        except (OSError, subprocess.SubprocessError):
            pass
    return importlib_version("openbrowser-ai")


def importlib_version(name: str) -> str:
    """Return the installed distribution version without importing the package."""
    from importlib.metadata import version

    return version(name)


MARKER_PREFIX = "--openbrowser-instance-id="
PIN_ENV_NAMES = ("CHROME_BIN", "OPENBROWSER_BENCH_ENGINE_PIN")


class NativeSpecError(RuntimeError):
    """The product resolution cannot support a faithful native launch spec."""


def canonical_sha256(value: Any) -> str:
    """Python canonical JSON digest, matching benchmarks/interactive/native_provenance.py."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _storage_state_path(profile, ctx) -> str | None:
    """Return the storage-state file the launch must load, writing inline state to a run-owned file."""
    state = getattr(profile, "storage_state", None)
    if state is None:
        return None
    if isinstance(state, dict):
        path = Path(str(ctx.root)) / "native-storage-state.json"
        path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
        return str(path)
    path = Path(str(state))
    return str(path) if path.is_absolute() else None


def _resolve_profile(ctx, child_env: dict[str, str]):
    """Resolve the product profile and argv for one sample (shared by both spec surfaces)."""
    for name in (
        "OPENBROWSER_CONFIG_DIR",
        "OPENBROWSER_SOCKET",
        "OPENBROWSER_HEADLESS",
        "OPENBROWSER_LOGGING_LEVEL",
        "OPENBROWSER_SETUP_LOGGING",
    ):
        if name in child_env:
            os.environ[name] = child_env[name]
    os.environ["OPENBROWSER_CONFIG_DIR"] = str(ctx.config)
    import openbrowser.config as product_config

    product_config.CONFIG._env_config = None
    product_config.CONFIG._old_config = None
    from openbrowser.daemon.server import DaemonServer

    server = DaemonServer(defer_config_load=False)
    profile = server._build_browser_profile()
    return profile


def prime_chrome_version_env() -> str | None:
    """Resolve the pinned Chrome version once in the unsampled lane controller.

    On Linux ``chrome_version_from_executable`` runs ``chrome --version`` as a child process. Inside a
    sampled resource worker that transient browser-named child is recorded as a browser main and inflates
    the peak tree RSS of rows that never start a browser. Probing once in the lane controller and passing
    the exact value through ``OPENBROWSER_BENCH_CHROME_VERSION`` keeps the emitted spec identical while
    leaving no browser-named child in the sampled worker.
    """
    executable = os.environ.get("CHROME_BIN")
    if not executable:
        return None
    from openbrowser.browser.chrome_args import chrome_version_from_executable

    version = chrome_version_from_executable(executable)
    if version:
        os.environ[CHROME_VERSION_ENV] = version
    return version


def _pinned_chrome_version(child_env: dict[str, str]) -> str | None:
    """Return the controller-probed Chrome version when it is a plain dotted version."""
    value = str(child_env.get(CHROME_VERSION_ENV, "")).strip()
    return value if _DOTTED_VERSION.fullmatch(value) else None


def _stealth_settings(
    profile, argv: list[str], executable: str, child_env: dict[str, str], *, version: str | None = None
) -> dict[str, Any] | None:
    """Describe the CDP overrides a native service must apply before navigation."""
    if not profile.stealth_enabled():
        return None
    from openbrowser.browser.chrome_args import chrome_version_from_executable, stealth_user_agent
    from openbrowser.browser.session import BrowserSession
    from openbrowser.browser.stealth import stealth_window_geometry

    viewport = getattr(profile, "viewport", None)
    window_size = getattr(profile, "window_size", None)
    if viewport is not None:
        viewport_width, viewport_height = int(viewport.width), int(viewport.height)
    elif window_size:
        viewport_width, viewport_height = int(window_size["width"]), int(window_size["height"])
    else:
        viewport_width, viewport_height = 1920, 1080
    window_width, window_height, screen_width, screen_height = stealth_window_geometry(viewport_width, viewport_height)
    user_agent = next((argument.split("=", 1)[1] for argument in argv if argument.startswith("--user-agent=")), None)
    if not user_agent:
        user_agent = stealth_user_agent(executable, version=version)
    full_version = version or chrome_version_from_executable(executable)
    metadata = None
    if user_agent:
        metadata = BrowserSession._build_stealth_metadata(
            user_agent, {"uaFullVersion": full_version} if full_version else None
        )
    notification_override = str(child_env.get("OPENBROWSER_STEALTH_NOTIFICATIONS", "")).strip().lower()
    return {
        "viewport_width": viewport_width,
        "viewport_height": viewport_height,
        "window_width": window_width,
        "window_height": window_height,
        "screen_width": screen_width,
        "screen_height": screen_height,
        "device_scale_factor": float(getattr(profile, "device_scale_factor", None) or 1.0),
        "set_viewport": not bool(getattr(profile, "no_viewport", False)),
        "user_agent": user_agent,
        "user_agent_metadata": metadata,
        "normalize_notifications": bool(getattr(profile, "headless", False))
        and notification_override not in ("0", "false", "no", "off"),
    }


def _emulation_settings(profile) -> dict[str, Any] | None:
    """Describe locale and timezone CDP overrides that apply independently of stealth."""
    locale = getattr(profile, "locale", None)
    timezone_id = getattr(profile, "timezone_id", None)
    if not locale and not timezone_id:
        return None
    settings: dict[str, Any] = {}
    if locale:
        settings["locale"] = str(locale)
    if timezone_id:
        settings["timezone_id"] = str(timezone_id)
    return settings


def emit_mcp_spec(ctx, *, env: dict[str, str] | None = None, owner_id: str | None = None) -> dict[str, Any]:
    """Build and persist an M3 MCP launch spec (surface mcp) for one measured MCP context.

    The profile is the product's managed ``mcp-<owner>`` profile and the ownership marker carries the
    same owner id; the native MCP server validates that binding before it spawns anything.
    """
    from .openbrowser import _env

    child_env = dict(env) if env is not None else _env(ctx)
    profile = _resolve_profile(ctx, child_env)
    owner = owner_id or uuid.uuid4().hex
    profile_dir = Path(str(ctx.config)).resolve() / "profiles" / f"mcp-{owner}"
    profile_dir.mkdir(parents=True, exist_ok=True)
    profile.user_data_dir = str(profile_dir)
    argv = list(profile.get_args())
    executable = str(profile.executable_path or "")
    if not executable:
        raise NativeSpecError("profile resolution produced no executable_path for the MCP spec")
    pinned_version = _pinned_chrome_version(child_env)
    if profile.stealth_enabled():
        from openbrowser.browser.chrome_args import with_stealth_user_agent

        argv = with_stealth_user_agent(argv, executable, version=pinned_version)
    stealth = _stealth_settings(profile, argv, executable, child_env, version=pinned_version)
    emulation = _emulation_settings(profile)
    engine_pin = {name: child_env[name] for name in PIN_ENV_NAMES if name in child_env}
    if "CHROME_BIN" not in engine_pin:
        raise NativeSpecError("CHROME_BIN is required for a native measurement")
    if Path(engine_pin["CHROME_BIN"]).resolve() != Path(executable).resolve():
        raise NativeSpecError("resolved executable does not match the CHROME_BIN engine pin")
    engine_pin["CHROME_BIN"] = str(Path(engine_pin["CHROME_BIN"]).resolve())
    if not any(argument == f"--user-data-dir={profile_dir}" for argument in argv):
        raise NativeSpecError("resolved MCP argv does not carry the managed profile user-data-dir")
    if not any(argument == "--use-mock-keychain" for argument in argv):
        raise NativeSpecError("resolved MCP argv lacks --use-mock-keychain")
    server_version = _measured_server_version(child_env.get("OPENBROWSER_BIN"))
    spec: dict[str, Any] = {
        "schema": SCHEMA_V2,
        "surface": "mcp",
        "owner_id": owner,
        "server_version": server_version,
        "chrome_executable": str(Path(executable).resolve()),
        "argv": argv,
        "profile_dir": str(profile_dir.resolve()),
        "downloads_dir": str(Path(str(ctx.downloads)).resolve()),
        "config_dir": str(Path(str(ctx.config)).resolve()),
        "cwd": os.getcwd(),
        "engine_pin": engine_pin,
        "ownership_marker": MARKER_PREFIX + owner,
        "blank_page_policy": "pristine",
    }
    if stealth is not None:
        spec["stealth"] = stealth
    if emulation is not None:
        spec["emulation"] = emulation
    storage_state = _storage_state_path(profile, ctx)
    if storage_state is not None:
        spec["storage_state"] = storage_state
    spec["spec_sha256"] = spec_sha256(spec)
    path = ctx.root / "native-spec.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    return {"spec": spec, "path": path, "sha256": spec["spec_sha256"]}


def spec_sha256(spec: dict[str, Any]) -> str:
    """Digest the spec with its own spec_sha256 field removed."""
    return canonical_sha256({key: value for key, value in spec.items() if key != "spec_sha256"})


def emit_native_spec(ctx, *, env: dict[str, str] | None = None, blank_page_policy: str | None = None) -> dict[str, Any]:
    """Build and persist the native launch spec for one sample context.

    Imports product modules lazily so the worker's own startup is not polluted, and requires an explicit executable
    and engine pin: a native row without a resolved, pinned engine must fail before any browser work.
    """
    from .openbrowser import _env

    child_env = dict(env) if env is not None else _env(ctx)
    profile = _resolve_profile(ctx, child_env)
    argv = list(profile.get_args())
    executable = str(profile.executable_path or "")
    if not executable:
        from openbrowser.config import CONFIG

        config_path = CONFIG._get_config_path()
        detail = f"config_path={config_path} exists={config_path.is_file()}"
        if config_path.is_file():
            import json as _json

            try:
                payload = _json.loads(config_path.read_text())
                bench = (payload.get("browser_profile") or {}).get("bench") or {}
                detail += f" executable_path={bench.get('executable_path')!r} channel={bench.get('channel')!r}"
            except ValueError:
                detail += " config_json=invalid"
        raise NativeSpecError(f"profile resolution produced no executable_path ({detail})")
    pinned_version = _pinned_chrome_version(child_env)
    if profile.stealth_enabled():
        from openbrowser.browser.chrome_args import with_stealth_user_agent

        argv = with_stealth_user_agent(argv, executable, version=pinned_version)
    stealth = _stealth_settings(profile, argv, executable, child_env, version=pinned_version)
    emulation = _emulation_settings(profile)
    profile_dir = Path(str(profile.user_data_dir))
    if not profile_dir.is_absolute():
        raise NativeSpecError("resolved profile_dir is not absolute")
    downloads = profile.downloads_path or ctx.downloads
    engine_pin = {name: child_env[name] for name in PIN_ENV_NAMES if name in child_env}
    if "CHROME_BIN" not in engine_pin:
        raise NativeSpecError("CHROME_BIN is required for a native measurement")
    if Path(engine_pin["CHROME_BIN"]).resolve() != Path(executable).resolve():
        raise NativeSpecError("resolved executable does not match the CHROME_BIN engine pin")
    engine_pin["CHROME_BIN"] = str(Path(engine_pin["CHROME_BIN"]).resolve())
    if not any(argument == f"--user-data-dir={profile_dir}" for argument in argv):
        raise NativeSpecError("resolved argv does not carry the profile user-data-dir")
    if not any(argument == "--use-mock-keychain" for argument in argv):
        raise NativeSpecError("resolved argv lacks --use-mock-keychain")
    blank_page = not profile_dir.exists() or not any(profile_dir.iterdir())
    spec: dict[str, Any] = {
        "schema": SCHEMA,
        "chrome_executable": str(Path(executable).resolve()),
        "argv": argv,
        "profile_dir": str(profile_dir.resolve()),
        "downloads_dir": str(Path(str(downloads)).resolve()),
        "config_dir": str(ctx.config.resolve()),
        "cwd": os.getcwd(),
        "engine_pin": engine_pin,
        "ownership_marker": MARKER_PREFIX + uuid.uuid4().hex,
    }
    if stealth is not None:
        spec["stealth"] = stealth
    if emulation is not None:
        spec["emulation"] = emulation
    storage_state = _storage_state_path(profile, ctx)
    if storage_state is not None:
        spec["storage_state"] = storage_state
    if getattr(profile, "block_private_networks", False):
        spec["block_private_networks"] = True
    if blank_page_policy is None:
        spec["blank_page"] = blank_page
    else:
        if blank_page_policy not in ("pristine", "always", "never"):
            raise NativeSpecError(f"unknown blank page policy: {blank_page_policy!r}")
        spec["blank_page_policy"] = blank_page_policy
    spec["spec_sha256"] = spec_sha256(spec)
    path = ctx.root / "native-spec.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    return {"spec": spec, "path": path, "sha256": spec["spec_sha256"]}


def verify_spec_file(path: Path) -> dict[str, Any]:
    """Recompute the declared and canonical digest of an emitted spec file."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise NativeSpecError("spec file is not an object")
    declared = data.get("spec_sha256")
    computed = spec_sha256(data)
    return {"file": path.name, "sha256": computed, "declared_sha256": declared, "verified": declared == computed}
