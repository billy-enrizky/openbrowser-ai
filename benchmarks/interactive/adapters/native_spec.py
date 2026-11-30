"""Emit the openbrowser-native-spec-v1 launch spec from the product's own profile resolution.

The spec is built inside the benchmark worker before the task timer starts, using the same config the Python daemon
reads. The measured `-c` invocation is unchanged; the adapter only receives OPENBROWSER_NATIVE_SPEC in its env.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "openbrowser-native-spec-v1"
MARKER_PREFIX = "--openbrowser-instance-id="
PIN_ENV_NAMES = ("CHROME_BIN", "OPENBROWSER_BENCH_ENGINE_PIN")


class NativeSpecError(RuntimeError):
    """The product resolution cannot support a faithful native launch spec."""


def canonical_sha256(value: Any) -> str:
    """Python canonical JSON digest, matching benchmarks/interactive/native_provenance.py."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def spec_sha256(spec: dict[str, Any]) -> str:
    """Digest the spec with its own spec_sha256 field removed."""
    return canonical_sha256({key: value for key, value in spec.items() if key != "spec_sha256"})


def emit_native_spec(
    ctx, *, env: dict[str, str] | None = None, blank_page_policy: str | None = None
) -> dict[str, Any]:
    """Build and persist the native launch spec for one sample context.

    Imports product modules lazily so the worker's own startup is not polluted, and requires an explicit executable
    and engine pin: a native row without a resolved, pinned engine must fail before any browser work.
    """
    from .openbrowser import _env

    child_env = dict(env) if env is not None else _env(ctx)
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

    # The harness process is reused across samples; the product's cached env-config and legacy config
    # objects must be rebuilt so the current sample's config dir is the one that resolves.
    product_config.CONFIG._env_config = None
    product_config.CONFIG._old_config = None
    from openbrowser.daemon.server import DaemonServer

    server = DaemonServer(defer_config_load=False)
    profile = server._build_browser_profile()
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
    profile_dir = Path(str(profile.user_data_dir))
    if not profile_dir.is_absolute():
        raise NativeSpecError("resolved profile_dir is not absolute")
    downloads = profile.downloads_path or ctx.downloads
    engine_pin = {name: child_env[name] for name in PIN_ENV_NAMES if name in child_env}
    if "CHROME_BIN" not in engine_pin:
        raise NativeSpecError("CHROME_BIN is required for a native measurement")
    if Path(engine_pin["CHROME_BIN"]).resolve() != Path(executable).resolve():
        raise NativeSpecError("resolved executable does not match the CHROME_BIN engine pin")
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
