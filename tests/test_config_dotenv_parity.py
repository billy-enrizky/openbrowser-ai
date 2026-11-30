"""Configuration must retain the established settings parsing and cache contracts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from openbrowser import config as config_module


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings_class = config_module._get_flat_env_config_cls()
    for name in settings_class.model_fields:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('OPENBROWSER_CONFIG_PATH="config.json" # inline comment\n', "config.json"),
        ('OPENBROWSER_CONFIG_PATH="${SYNTHETIC_ROOT}/config.json"\n', "expanded/config.json"),
        ('OPENBROWSER_CONFIG_PATH="a\\"b.json"\n', 'a"b.json'),
        ('OPENBROWSER_CONFIG_PATH="a\nb.json"\n', "a\nb.json"),
        ("export OPENBROWSER_CONFIG_PATH='a # b.json'\n", "a # b.json"),
    ],
)
def test_config_path_uses_full_dotenv_syntax(content, expected, monkeypatch):
    monkeypatch.setenv("SYNTHETIC_ROOT", "expanded")
    Path(".env").write_text(content)

    assert config_module.Config()._get_config_path() == Path(expected)


def test_dotenv_expansion_observes_environment_in_a_new_config(monkeypatch):
    Path(".env").write_text('OPENBROWSER_CONFIG_PATH="${SYNTHETIC_ROOT}/config.json"\n')
    monkeypatch.setenv("SYNTHETIC_ROOT", "first")
    first = config_module.Config()
    assert first._get_config_path() == Path("first/config.json")

    monkeypatch.setenv("SYNTHETIC_ROOT", "second")
    assert first._get_config_path() == Path("first/config.json")
    assert config_module.Config()._get_config_path() == Path("second/config.json")


def test_process_environment_takes_precedence_over_dotenv(monkeypatch):
    Path(".env").write_text('OPENBROWSER_CONFIG_PATH="from-file.json"\n')
    monkeypatch.setenv("OPENBROWSER_CONFIG_PATH", "from-environment.json")

    assert config_module.Config()._get_config_path() == Path("from-environment.json")


@pytest.mark.parametrize(
    "name",
    ["ANONYMIZED_TELEMETRY", "SKIP_LLM_API_KEY_VERIFICATION", "IN_DOCKER", "IS_IN_EVALS", "OPENBROWSER_HEADLESS"],
)
def test_invalid_dotenv_settings_fail_before_selecting_a_config_path(name):
    Path(".env").write_text(f"{name}=not-a-boolean\nOPENBROWSER_CONFIG_PATH=selected.json\n")

    with pytest.raises(ValidationError):
        config_module.Config()._get_config_path()


@pytest.mark.parametrize(
    "name",
    ["ANONYMIZED_TELEMETRY", "SKIP_LLM_API_KEY_VERIFICATION", "IN_DOCKER", "IS_IN_EVALS", "OPENBROWSER_HEADLESS"],
)
def test_invalid_process_settings_fail_before_applying_overrides(name, monkeypatch):
    monkeypatch.setenv(name, "not-a-boolean")

    with pytest.raises(ValidationError):
        config_module.Config()._apply_env_overrides({"browser_profile": {}, "llm": {}})


def test_existing_config_keeps_its_settings_snapshot(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_HEADLESS", "true")
    config = config_module.Config()
    assert config._apply_env_overrides({"browser_profile": {}, "llm": {}})["browser_profile"]["headless"] is True

    monkeypatch.setenv("OPENBROWSER_HEADLESS", "false")
    assert config._apply_env_overrides({"browser_profile": {}, "llm": {}})["browser_profile"]["headless"] is True
    assert (
        config_module.Config()._apply_env_overrides({"browser_profile": {}, "llm": {}})["browser_profile"]["headless"]
        is False
    )


def test_invalid_dotenv_utf8_is_not_replaced_silently():
    Path(".env").write_bytes(b"OPENBROWSER_CONFIG_PATH=bad-\xff.json\n")

    with pytest.raises(UnicodeDecodeError):
        config_module.Config()._get_config_path()


def test_path_lookup_without_dotenv_keeps_settings_import_lazy(tmp_path):
    source = Path(config_module.__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": str(source),
        "OPENBROWSER_SETUP_LOGGING": "false",
        "OPENBROWSER_CONFIG_PATH": "explicit.json",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from openbrowser.config import Config; import sys; "
            "assert str(Config()._get_config_path()) == 'explicit.json'; "
            "assert 'pydantic_settings' not in sys.modules",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0, result.stderr
