"""Tests for the stdlib config status loader used by the CLI prelude."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from openbrowser.config import DBStyleConfigJSON, load_and_migrate_config_result
from openbrowser.config_lifecycle import ConfigFilePhase
from openbrowser.config_status import (
    _LEGACY_BROWSER_PROFILE_FIELDS,
    ConfigStatusNeedsFallback,
    _db_config_state,
    _parse_existing,
    load_status_snapshot,
    resolve_status_config_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALID_CONFIG = {
    "browser_profile": {
        "p": {
            "id": "p",
            "default": True,
            "created_at": "2026-01-01T00:00:00",
            "headless": True,
            "user_data_dir": None,
            "allowed_domains": None,
            "downloads_path": None,
        }
    },
    "llm": {
        "l": {
            "id": "l",
            "default": True,
            "created_at": "2026-01-01T00:00:00",
            "api_key": "k",
            "model": "m",
            "temperature": None,
            "max_tokens": None,
        }
    },
    "agent": {
        "a": {
            "id": "a",
            "default": True,
            "created_at": "2026-01-01T00:00:00",
            "max_steps": None,
            "use_vision": None,
            "system_prompt": None,
        }
    },
}


def _json_bytes(data: object) -> bytes:
    return json.dumps(data).encode("utf-8")


def _browser_entry(**overrides: object) -> dict[str, object]:
    entry = dict(VALID_CONFIG["browser_profile"]["p"])
    entry.update(overrides)
    return {"browser_profile": {"p": entry}, "llm": {}, "agent": {}}


def _llm_entry(**overrides: object) -> dict[str, object]:
    entry = dict(VALID_CONFIG["llm"]["l"])
    entry.update(overrides)
    return {"browser_profile": VALID_CONFIG["browser_profile"], "llm": {"l": entry}, "agent": {}}


def _agent_entry(**overrides: object) -> dict[str, object]:
    entry = dict(VALID_CONFIG["agent"]["a"])
    entry.update(overrides)
    return {"browser_profile": VALID_CONFIG["browser_profile"], "llm": {}, "agent": {"a": entry}}


MATRIX_CASES: list[tuple[str, bytes, bool]] = [
    ("invalid-json", b"NOT JSON {{{", False),
    ("valid", _json_bytes(VALID_CONFIG), False),
    ("empty-profile", _json_bytes({"browser_profile": {}, "llm": {}, "agent": {}}), False),
    ("partial-config", _json_bytes({"browser_profile": VALID_CONFIG["browser_profile"]}), False),
    (
        "mixed-profile",
        _json_bytes(
            {"browser_profile": {"x": VALID_CONFIG["browser_profile"]["p"], "headless": True}, "llm": {}, "agent": {}}
        ),
        False,
    ),
    ("legacy", _json_bytes({"browser_profile": {"headless": True}, "llm": {}, "agent": {}}), False),
    ("scalar-unknown", _json_bytes({"browser_profile": {"nope": 1}, "llm": {}, "agent": {}}), False),
    ("top-list", _json_bytes([1, 2]), False),
    ("empty-file", b"", False),
    ("null-file", b"null", False),
    ("non-utf8", b"\xff\xfe{}", False),
    (
        "llm-nondict",
        _json_bytes({"browser_profile": VALID_CONFIG["browser_profile"], "llm": {"x": "str"}, "agent": {}}),
        False,
    ),
    ("id-int", _json_bytes(_browser_entry(id=3)), False),
    ("default-yes", _json_bytes(_browser_entry(default="yes")), True),
    ("default-maybe", _json_bytes(_browser_entry(default="maybe")), True),
    ("headless-1", _json_bytes(_browser_entry(headless=1)), True),
    ("headless-2", _json_bytes(_browser_entry(headless=2)), True),
    ("temperature-int", _json_bytes(_llm_entry(temperature=1)), False),
    ("temperature-str", _json_bytes(_llm_entry(temperature="0.5")), True),
    ("maxtokens-float-int", _json_bytes(_llm_entry(max_tokens=5.0)), True),
    ("maxtokens-float-frac", _json_bytes(_llm_entry(max_tokens=5.5)), True),
    ("maxtokens-str", _json_bytes(_llm_entry(max_tokens="7")), True),
    ("maxtokens-bool", _json_bytes(_llm_entry(max_tokens=True)), True),
    ("domains-ints", _json_bytes(_browser_entry(allowed_domains=["a", 1])), False),
    ("domains-null-item", _json_bytes(_browser_entry(allowed_domains=["a", None])), False),
    ("domains-str", _json_bytes(_browser_entry(allowed_domains="a")), False),
    ("unknown-extra-entry", _json_bytes(_browser_entry(weird=[1, {"x": None}])), False),
    ("missing-id", _json_bytes({"browser_profile": {"p": {"default": True}}, "llm": {}, "agent": {}}), False),
    (
        "agent-nondict",
        _json_bytes({"browser_profile": VALID_CONFIG["browser_profile"], "llm": {}, "agent": {"a": 5}}),
        False,
    ),
    ("empty-sections", _json_bytes({"browser_profile": {"p": {}}, "llm": {}, "agent": {}}), False),
    ("top-extra-keys", _json_bytes({**VALID_CONFIG, "extra": 1}), False),
    (
        "llm-extra-key",
        _json_bytes({**VALID_CONFIG, "llm": {"l": {**VALID_CONFIG["llm"]["l"], "bogus": [1, "x"]}}}),
        False,
    ),
    ("agent-max-steps-str", _json_bytes(_agent_entry(max_steps="3")), True),
    ("agent-use-vision-str", _json_bytes(_agent_entry(use_vision="true")), True),
    ("agent-system-prompt-int", _json_bytes(_agent_entry(system_prompt=5)), False),
]


@pytest.mark.parametrize(("name", "raw", "expect_fallback"), MATRIX_CASES, ids=[case[0] for case in MATRIX_CASES])
def test_fast_snapshot_matches_full_loader(tmp_path, name, raw, expect_fallback):
    path = tmp_path / f"{name}.json"
    path.write_bytes(raw)
    resolved = path.resolve(strict=False)
    try:
        fast = _parse_existing(path, resolved, raw)
        fell_back = False
    except ConfigStatusNeedsFallback:
        fast = load_and_migrate_config_result(path).snapshot
        fell_back = True
    assert fell_back is expect_fallback
    assert fast == load_and_migrate_config_result(path).snapshot


def test_legacy_field_set_matches_browser_profile_model():
    from openbrowser.browser.profile import BrowserProfile

    assert frozenset(BrowserProfile.model_fields) == _LEGACY_BROWSER_PROFILE_FIELDS


@pytest.mark.parametrize("field", sorted(_LEGACY_BROWSER_PROFILE_FIELDS))
def test_every_browser_profile_field_classifies_as_legacy(tmp_path, field):
    raw = _json_bytes({"browser_profile": {field: True}, "llm": {}, "agent": {}})
    path = tmp_path / "config.json"
    path.write_bytes(raw)
    fast = _parse_existing(path, path.resolve(strict=False), raw)
    assert fast.phase is ConfigFilePhase.LEGACY_FORMAT
    assert fast.error_code == "config_legacy_format"
    assert fast == load_and_migrate_config_result(path).snapshot


def test_hand_rolled_validator_matches_pydantic_field_grid():
    values = [None, True, False, 0, 1, 2, 1.0, 0.0, 1.5, "", "true", "false", "yes", "no", "1", "0", "abc"]
    values += [[], ["a"], ["a", 1], ["a", None], {}, {"a": 1}]
    fields = {
        "browser": ["id", "default", "created_at", "headless", "user_data_dir", "allowed_domains", "downloads_path"],
        "llm": ["id", "default", "created_at", "api_key", "model", "temperature", "max_tokens"],
        "agent": ["id", "default", "created_at", "max_steps", "use_vision", "system_prompt"],
    }
    section = {"browser": "browser_profile", "llm": "llm", "agent": "agent"}
    base_entry = {
        "browser": dict(VALID_CONFIG["browser_profile"]["p"]),
        "llm": dict(VALID_CONFIG["llm"]["l"]),
        "agent": dict(VALID_CONFIG["agent"]["a"]),
    }

    def base_accepts(kind: str, entry: object) -> bool:
        data: dict[str, object] = {"browser_profile": {}, "llm": {}, "agent": {}}
        data[section[kind]] = {"k": entry}
        try:
            DBStyleConfigJSON.model_validate(data)
        except ValueError:
            return False
        return True

    for kind, names in fields.items():
        for field in names:
            for value in values:
                entry = dict(base_entry[kind])
                entry[field] = value
                data = {"browser_profile": {}, "llm": {}, "agent": {}, section[kind]: {"k": entry}}
                state = _db_config_state(data)
                if state == "fallback":
                    continue
                assert (state == "valid") is base_accepts(kind, entry), (kind, field, value, state)
        for value in values:
            state = _db_config_state({**{"browser_profile": {}, "llm": {}, "agent": {}}, section[kind]: {"k": value}})
            if state == "fallback":
                continue
            assert (state == "valid") is base_accepts(kind, value), (kind, value, state)


@pytest.mark.parametrize(
    ("cwd_env_exists", "env"),
    [
        (False, {}),
        (True, {}),
        (False, {"OPENBROWSER_CONFIG_PATH": "~/custom/config.json"}),
        (True, {"OPENBROWSER_CONFIG_PATH": "~/custom/config.json"}),
        (False, {"OPENBROWSER_CONFIG_DIR": "~/configs"}),
        (True, {"OPENBROWSER_CONFIG_DIR": "~/configs"}),
        (False, {"XDG_CONFIG_HOME": "~/xdg"}),
        (True, {"XDG_CONFIG_HOME": "~/xdg"}),
        (True, {"XDG_CONFIG_HOME": ""}),
        (True, {"OPENBROWSER_CONFIG_DIR": "", "XDG_CONFIG_HOME": "~/xdg"}),
    ],
)
def test_resolve_status_config_path_matches_config(tmp_path, monkeypatch, cwd_env_exists, env):
    monkeypatch.chdir(tmp_path)
    if cwd_env_exists:
        (tmp_path / ".env").write_text("", encoding="utf-8")
    names = (
        "OPENBROWSER_CONFIG_PATH",
        "OPENBROWSER_CONFIG_DIR",
        "XDG_CONFIG_HOME",
        "ANONYMIZED_TELEMETRY",
        "MCP_TELEMETRY",
        "SKIP_LLM_API_KEY_VERIFICATION",
        "IN_DOCKER",
        "OPENBROWSER_ALLOW_NO_SANDBOX",
        "IS_IN_EVALS",
        "OPENBROWSER_HEADLESS",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    from openbrowser.config import Config

    assert resolve_status_config_path(cwd_env_exists) == Config()._get_config_path()


def test_publish_default_is_atomic_and_matches_default_shape(tmp_path):
    config_path = tmp_path / "nested" / "config.json"
    snapshot = load_status_snapshot(config_path)
    assert snapshot.phase is ConfigFilePhase.CREATED
    assert snapshot.browser_start_allowed is True
    assert snapshot.error_code is None
    assert snapshot.hint is None
    assert snapshot.path == str(config_path)
    assert snapshot.resolved_path == str(config_path.resolve(strict=False))
    raw = config_path.read_bytes()
    assert snapshot.file_version == hashlib.sha256(raw).hexdigest()[:16]
    assert not list(config_path.parent.glob("*.tmp"))
    data = json.loads(raw)
    assert list(data) == ["browser_profile", "llm", "agent"]
    for section in ("browser_profile", "llm", "agent"):
        assert len(data[section]) == 1
        key, value = next(iter(data[section].items()))
        assert value["id"] == key
        assert value["default"] is True
        assert isinstance(value["created_at"], str)
    assert data["browser_profile"][next(iter(data["browser_profile"]))]["headless"] is True
    assert data["llm"][next(iter(data["llm"]))]["model"] == "gpt-4.1-mini"

    again = load_status_snapshot(config_path)
    assert again.phase is ConfigFilePhase.READY
    assert again.file_version == snapshot.file_version
    assert config_path.read_bytes() == raw


def test_existing_invalid_file_is_never_rewritten(tmp_path):
    config_path = tmp_path / "config.json"
    secret = "SENTINEL-CONFIG-SECRET-2c1b"
    raw = _json_bytes(
        {"browser_profile": {"p": {"id": secret, "default": True, "headless": [secret]}}, "llm": {}, "agent": {}}
    )
    config_path.write_bytes(raw)
    snapshot = load_status_snapshot(config_path)
    assert snapshot.phase is ConfigFilePhase.INVALID
    assert snapshot.error_code == "config_invalid_schema"
    assert snapshot.browser_start_allowed is False
    assert snapshot == load_and_migrate_config_result(config_path).snapshot
    assert config_path.read_bytes() == raw
    assert secret not in json.dumps(snapshot.to_dict())


def test_directory_path_is_read_failed(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.mkdir()
    snapshot = load_status_snapshot(config_path)
    assert snapshot.phase is ConfigFilePhase.READ_FAILED
    assert snapshot.error_code == "config_read_failed"
    assert snapshot.browser_start_allowed is False
    assert snapshot == load_and_migrate_config_result(config_path).snapshot


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file mode bits")
def test_unreadable_file_is_read_failed(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(VALID_CONFIG), encoding="utf-8")
    config_path.chmod(0)
    try:
        snapshot = load_status_snapshot(config_path)
        assert snapshot.phase is ConfigFilePhase.READ_FAILED
        assert snapshot.error_code == "config_read_failed"
        assert snapshot.browser_start_allowed is False
        assert snapshot == load_and_migrate_config_result(config_path).snapshot
    finally:
        config_path.chmod(0o600)


def test_resolve_error_is_read_failed(tmp_path):
    link = tmp_path / "loop.json"
    link.symlink_to(link)
    try:
        snapshot = load_status_snapshot(link)
    except OSError:
        pytest.skip("filesystem refuses self-referential symlinks")
    assert snapshot.phase is ConfigFilePhase.READ_FAILED
    assert snapshot.error_code == "config_read_failed"


PROBE = """
import json, sys
args = json.loads(sys.argv[1])
sys.argv = ["openbrowser-ai", *args]
from openbrowser.cli_entry import cli
rc = 0
error = None
try:
    cli()
except SystemExit as exc:
    rc = exc.code if isinstance(exc.code, int) else 1
except BaseException as exc:
    rc = 1
    error = type(exc).__name__ + ": " + str(exc)
print("@@" + json.dumps({
    "rc": rc,
    "error": error,
    "config": "openbrowser.config" in sys.modules,
    "click": "click" in sys.modules,
    "dotenv": "dotenv" in sys.modules,
    "pydantic": "pydantic" in sys.modules,
}))
"""

MODULE_PROBE = """
import json, runpy, sys
args = json.loads(sys.argv[1])
sys.argv = ["openbrowser.cli", *args]
rc = 0
try:
    runpy.run_module("openbrowser.cli", run_name="__main__")
except SystemExit as exc:
    rc = exc.code if isinstance(exc.code, int) else 1
print("@@" + json.dumps({
    "rc": rc,
    "config": "openbrowser.config" in sys.modules,
    "click": "click" in sys.modules,
    "dotenv": "dotenv" in sys.modules,
    "pydantic": "pydantic" in sys.modules,
}))
"""


@pytest.fixture(scope="module")
def isolated_src(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("config-status-src")
    shutil.copytree(PROJECT_ROOT / "src" / "openbrowser", root / "src" / "openbrowser")
    return root


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        "TERM": "xterm-256color",
    }
    if extra:
        env.update(extra)
    return env


def _run_probe(
    src_root: Path,
    config_dir: Path,
    *,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
    drop_env: tuple[str, ...] = (),
    script: str = PROBE,
    args: list[str] | None = None,
) -> tuple[subprocess.CompletedProcess, dict, str]:
    env = _clean_env(
        {
            "PYTHONPATH": str(src_root / "src"),
            "HOME": str(config_dir.parent / "home"),
            "XDG_CACHE_HOME": str(config_dir.parent / "home" / ".cache"),
            "XDG_CONFIG_HOME": str(config_dir.parent / "home" / ".config"),
            "OPENBROWSER_CONFIG_DIR": str(config_dir),
            **(extra_env or {}),
        }
    )
    for name in drop_env:
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(args or ["config", "status"])],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-500:], result.stderr[-500:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    return result, payload, result.stdout[:marker]


def test_cli_status_without_env_file_skips_heavy_imports(isolated_src, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result, payload, stdout = _run_probe(isolated_src, config_dir, cwd=cwd)
    assert payload["rc"] == 0, result.stderr
    assert payload["error"] is None
    assert payload["config"] is False
    assert payload["click"] is False
    assert payload["dotenv"] is False
    assert payload["pydantic"] is False
    snapshot = json.loads(stdout)
    assert snapshot["phase"] == "invalid"
    assert snapshot["error_code"] == "config_invalid_json"
    assert snapshot["path"] == str(config_dir / "config.json")


def test_config_status_module_import_stays_stdlib_only(isolated_src, tmp_path):
    script = """
import json, sys
import openbrowser.config_status
print("@@" + json.dumps({
    "config": "openbrowser.config" in sys.modules,
    "dotenv": "dotenv" in sys.modules,
    "pydantic": "pydantic" in sys.modules,
    "pydantic_settings": "pydantic_settings" in sys.modules,
    "click": "click" in sys.modules,
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=_clean_env({"PYTHONPATH": str(isolated_src / "src")}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-500:], result.stderr[-500:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    assert payload == {"config": False, "dotenv": False, "pydantic": False, "pydantic_settings": False, "click": False}


def test_cli_status_cwd_env_with_valid_bools_stays_fast(isolated_src, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text(f"OPENBROWSER_CONFIG_DIR={config_dir}\nOPENBROWSER_HEADLESS=true\n", encoding="utf-8")
    result, payload, stdout = _run_probe(isolated_src, config_dir, cwd=cwd, drop_env=("OPENBROWSER_CONFIG_DIR",))
    assert payload["rc"] == 0, result.stderr
    assert payload["dotenv"] is True
    assert payload["config"] is False
    assert payload["pydantic"] is False
    assert payload["click"] is False
    assert json.loads(stdout)["phase"] == "invalid"
    assert json.loads(stdout)["path"] == str(config_dir / "config.json")


def test_cli_status_invalid_cwd_env_bool_matches_full_loader_failure(isolated_src, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text("OPENBROWSER_HEADLESS=maybe\n", encoding="utf-8")
    _result, payload, stdout = _run_probe(isolated_src, config_dir, cwd=cwd)
    assert payload["rc"] == 1
    assert stdout == ""
    assert payload["error"] is not None
    assert payload["error"].startswith("ValidationError:")
    assert "OPENBROWSER_HEADLESS" in payload["error"]
    assert payload["config"] is True
    assert payload["pydantic"] is True
    assert "Input should be a valid boolean" in payload["error"]


def test_cli_status_dotenv_disabled_with_cwd_env_falls_back(isolated_src, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text(f"OPENBROWSER_CONFIG_DIR={config_dir}\n", encoding="utf-8")
    result, payload, _ = _run_probe(
        isolated_src,
        config_dir,
        cwd=cwd,
        drop_env=("OPENBROWSER_CONFIG_DIR",),
        extra_env={"PYTHON_DOTENV_DISABLED": "1"},
    )
    assert payload["rc"] == 0, result.stderr
    assert payload["config"] is True
    assert payload["dotenv"] is True


def test_cli_status_disabled_dotenv_without_cwd_env_skips_dotenv_import(isolated_src, tmp_path):
    package_env = isolated_src / ".env"
    package_env.write_text("OPENBROWSER_HEADLESS=maybe\n", encoding="utf-8")
    try:
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "config.json").write_text("NOT JSON {{{", encoding="utf-8")
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        result, payload, stdout = _run_probe(
            isolated_src,
            config_dir,
            cwd=cwd,
            extra_env={"PYTHON_DOTENV_DISABLED": "1"},
        )
        assert payload["rc"] == 0, result.stderr
        assert payload["dotenv"] is False
        assert payload["config"] is False
        assert payload["pydantic"] is False
        assert json.loads(stdout)["phase"] == "invalid"
    finally:
        package_env.unlink(missing_ok=True)


def test_module_entry_uses_package_env_file(isolated_src, tmp_path):
    package_env = isolated_src / ".env"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{", encoding="utf-8")
    package_env.write_text(f"OPENBROWSER_CONFIG_DIR={config_dir}\n", encoding="utf-8")
    try:
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        env = _clean_env(
            {
                "PYTHONPATH": str(isolated_src / "src"),
                "HOME": str(tmp_path / "home"),
                "XDG_CACHE_HOME": str(tmp_path / "home" / ".cache"),
                "XDG_CONFIG_HOME": str(tmp_path / "home" / ".config"),
            }
        )
        result = subprocess.run(
            [sys.executable, "-m", "openbrowser.cli", "config", "status"],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        snapshot = json.loads(result.stdout)
        assert snapshot["phase"] == "invalid"
        assert snapshot["path"] == str(config_dir / "config.json")

        script = tmp_path / "module_probe.py"
        script.write_text(MODULE_PROBE, encoding="utf-8")
        probe = subprocess.run(
            [sys.executable, str(script), json.dumps(["config", "status"])],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        marker = probe.stdout.rfind("@@")
        assert marker >= 0, (probe.returncode, probe.stdout[-500:], probe.stderr[-500:])
        payload = json.loads(probe.stdout[marker + 2 :].strip())
        assert payload == {
            "rc": 0,
            "config": False,
            "click": False,
            "dotenv": True,
            "pydantic": False,
        }
    finally:
        package_env.unlink(missing_ok=True)


def test_cli_status_ambiguous_coercion_falls_back_with_exact_snapshot(isolated_src, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    data = _browser_entry(default="yes")
    (config_dir / "config.json").write_text(json.dumps(data), encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result, payload, stdout = _run_probe(isolated_src, config_dir, cwd=cwd)
    assert payload["rc"] == 0, result.stderr
    assert payload["config"] is True
    assert payload["pydantic"] is True
    assert json.loads(stdout) == load_and_migrate_config_result(config_dir / "config.json").snapshot.to_dict()


def test_cli_status_missing_file_creation_matches_full_loader_shape(isolated_src, tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    fast_dir = tmp_path / "fast"
    fast_dir.mkdir()
    result, payload, stdout = _run_probe(isolated_src, fast_dir, cwd=cwd)
    assert payload["rc"] == 0, result.stderr
    fast_snapshot = json.loads(stdout)
    assert fast_snapshot["phase"] == "created"
    assert fast_snapshot["browser_start_allowed"] is True
    assert (fast_dir / "config.json").is_file()

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    expected = load_and_migrate_config_result(base_dir / "config.json").snapshot.to_dict()
    assert fast_snapshot["path"] == str(fast_dir / "config.json")
    assert expected["phase"] == "created"
    ignored = {"path", "resolved_path", "file_version"}
    assert {key: value for key, value in fast_snapshot.items() if key not in ignored} == {
        key: value for key, value in expected.items() if key not in ignored
    }


def test_module_and_console_entry_parity_for_invalid_json(isolated_src, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    _, payload, stdout = _run_probe(isolated_src, config_dir, cwd=cwd)
    assert payload["rc"] == 0
    env = _clean_env(
        {
            "PYTHONPATH": str(isolated_src / "src"),
            "HOME": str(tmp_path / "home"),
            "XDG_CACHE_HOME": str(tmp_path / "home" / ".cache"),
            "XDG_CONFIG_HOME": str(tmp_path / "home" / ".config"),
            "OPENBROWSER_CONFIG_DIR": str(config_dir),
        }
    )
    module = subprocess.run(
        [sys.executable, "-m", "openbrowser.cli", "config", "status"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout
