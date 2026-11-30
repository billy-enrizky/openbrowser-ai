"""Config's psutil dependency stays lazy and retains its public patch seam."""

from __future__ import annotations

import builtins
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import openbrowser.config as config


@pytest.fixture(autouse=True)
def clear_docker_cache():
    config.is_running_in_docker.cache_clear()
    yield
    config.is_running_in_docker.cache_clear()


def no_container_files():
    paths = Mock()
    paths.return_value.exists.return_value = False
    paths.return_value.read_text.return_value = "host"
    return patch.object(config, "Path", paths)


def test_fresh_config_import_does_not_import_psutil():
    code = """
import sys
assert 'psutil' not in sys.modules
import openbrowser.config as config
assert 'psutil' not in sys.modules
assert 'psutil' in vars(config)
assert vars(config.psutil)['_module'] is None
"""
    subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=True)


def test_first_attribute_resolves_module_once_and_caches_it(monkeypatch):
    fake = SimpleNamespace(pids=Mock(return_value=[1, 2, 3]), Process=Mock())
    original = builtins.__import__
    imports = []

    def tracked(name, *args, **kwargs):
        if name == "psutil":
            imports.append(name)
            return fake
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", tracked)
    proxy = config._LazyPsutilProxy()
    assert proxy._module is None
    assert imports == []
    assert proxy.pids() == [1, 2, 3]
    assert proxy.Process is fake.Process
    assert proxy.pids is fake.pids
    assert imports == ["psutil"]


def test_module_object_patch_controls_the_existing_heuristic():
    with patch("openbrowser.config.psutil") as mocked, no_container_files():
        mocked.Process.side_effect = RuntimeError("no process1")
        mocked.pids.return_value = [1, 2, 3]
        assert config.is_running_in_docker() is True
        mocked.Process.assert_called_once_with(1)
        mocked.pids.assert_called_once_with()


def test_pids_attribute_patch_remains_effective_and_is_removed(monkeypatch):
    fake = SimpleNamespace(Process=Mock(side_effect=RuntimeError("no init")), pids=Mock(return_value=list(range(30))))
    proxy = config._LazyPsutilProxy()
    proxy._module = fake
    monkeypatch.setattr(config, "psutil", proxy)
    with no_container_files(), patch("openbrowser.config.psutil.pids", return_value=[1, 2]) as pids:
        assert config.is_running_in_docker() is True
        pids.assert_called_once_with()
    assert proxy.pids is fake.pids
    config.is_running_in_docker.cache_clear()
    with no_container_files():
        assert config.is_running_in_docker() is False


def test_cached_heuristic_does_not_repeat_process_reads():
    with patch("openbrowser.config.psutil") as mocked, no_container_files():
        mocked.Process.return_value.cmdline.return_value = ["/sbin/init"]
        mocked.pids.return_value = list(range(30))
        assert config.is_running_in_docker() is False
        mocked.pids.return_value = [1, 2]
        assert config.is_running_in_docker() is False
        mocked.pids.assert_called_once_with()
        config.is_running_in_docker.cache_clear()
        assert config.is_running_in_docker() is True
        assert mocked.pids.call_count == 2


def test_dockerenv_short_circuit_never_resolves_psutil(monkeypatch):
    proxy = config._LazyPsutilProxy()
    monkeypatch.setattr(config, "psutil", proxy)
    with patch.object(config, "Path") as paths:
        paths.return_value.exists.return_value = True
        assert config.is_running_in_docker() is True
    assert proxy._module is None


@pytest.mark.parametrize("command", [["python", "server.py"], ["uv", "run"], ["/app/service"]])
def test_init_command_heuristic_still_short_circuits(command):
    with patch("openbrowser.config.psutil") as mocked, no_container_files():
        mocked.Process.return_value.cmdline.return_value = command
        assert config.is_running_in_docker() is True
        mocked.pids.assert_not_called()


def test_process_errors_preserve_false_fallback():
    with patch("openbrowser.config.psutil") as mocked, no_container_files():
        mocked.Process.side_effect = OSError("unavailable")
        mocked.pids.side_effect = OSError("unavailable")
        assert config.is_running_in_docker() is False
