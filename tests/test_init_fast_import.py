"""Package import must stay cheap for explicit CLI fast paths."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _run(source: str, *, argv: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    env.pop("OPENBROWSER_SETUP_LOGGING", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_fast_cli_argv_skips_logging_configuration():
    result = _run(
        "import sys\n"
        "sys.argv = ['openbrowser-ai', '-c', 'print(1)']\n"
        "import openbrowser\n"
        "print('config', 'openbrowser.config' in sys.modules)\n"
        "print('asyncio', 'asyncio' in sys.modules)\n"
        "print('logger', openbrowser.logger.name)\n",
        argv=[],
    )
    assert result.returncode == 0, result.stderr
    assert "config False" in result.stdout
    assert "asyncio False" in result.stdout
    assert "logger openbrowser" in result.stdout


def test_ordinary_script_argv_keeps_logging_configuration():
    result = _run(
        "import sys\n"
        "sys.argv = ['my-script.py', '-c', 'config.json']\n"
        "import openbrowser\n"
        "print('has_setup', hasattr(openbrowser.logger, 'handlers'))\n",
        argv=[],
    )
    assert result.returncode == 0, result.stderr
    assert "has_setup True" in result.stdout


def test_should_setup_logging_matrix():
    from openbrowser import _should_setup_logging

    assert _should_setup_logging(["openbrowser-ai"], {}) is False
    assert _should_setup_logging(["openbrowser-ai", "-c", "print(1)"], {}) is False
    assert _should_setup_logging(["openbrowser-ai", "--mcp"], {}) is False
    assert _should_setup_logging(["openbrowser-ai", "daemon", "status"], {}) is False
    assert _should_setup_logging(["openbrowser-ai", "-p", "-c"], {}) is True
    assert _should_setup_logging(["openbrowser-ai", "scrape", "https://example.com"], {}) is True
    assert _should_setup_logging(["my-script.py", "-c", "config.json"], {}) is True
    assert _should_setup_logging(["openbrowser-ai", "-c", "print(1)"], {"OPENBROWSER_SETUP_LOGGING": "false"}) is False


def test_python_module_argument_parses_interpreter_options():
    from openbrowser import _python_module_argument

    daemon = "openbrowser.daemon.server"
    assert _python_module_argument(["python", "-m", daemon]) == daemon
    assert _python_module_argument(["python", "-P", "-m", daemon]) == daemon
    assert _python_module_argument(["python", "-uPm", daemon]) == daemon
    assert _python_module_argument(["python", "-mopenbrowser.daemon.server"]) == daemon
    options = ["python", "-X", "dev", "-W", "default", "-Werror", "-Xdev"]
    assert _python_module_argument([*options, "-m", daemon]) == daemon
    assert _python_module_argument(["python", "--check-hash-based-pycs", "always", "-m", daemon]) == daemon
    assert _python_module_argument(["python", "--check-hash-based-pycs=always", "-m", daemon]) == daemon
    assert _python_module_argument(["python", "-c", "import openbrowser", "-m", daemon]) is None
    assert _python_module_argument(["python", "-cimport openbrowser", "-m", daemon]) is None
    assert _python_module_argument(["python", "--", "-m", daemon]) is None
    assert _python_module_argument(["python", "-"]) is None
    assert _python_module_argument(["python", "script.py", "-m", daemon]) is None
    assert _python_module_argument(["python", "-m"]) is None
    assert _python_module_argument([]) is None


def test_daemon_invocation_detection(monkeypatch, tmp_path):
    from openbrowser import _is_openbrowser_daemon

    monkeypatch.setattr(sys, "orig_argv", ["python", "-P", "-m", "openbrowser.daemon.server"])
    assert _is_openbrowser_daemon(["-m"]) is True
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "openbrowser.mcp"])
    assert _is_openbrowser_daemon(["-m"]) is False
    monkeypatch.setattr(sys, "orig_argv", ["python", "script.py", "-m", "openbrowser.daemon.server"])
    assert _is_openbrowser_daemon(["script.py", "-m", "openbrowser.daemon.server"]) is False

    server = Path(__file__).parents[1] / "src" / "openbrowser" / "daemon" / "server.py"
    monkeypatch.setattr(sys, "orig_argv", ["python", str(server)])
    assert _is_openbrowser_daemon([str(server)]) is True
    other = tmp_path / "server.py"
    other.write_text("", encoding="utf-8")
    assert _is_openbrowser_daemon([str(other)]) is False


def test_daemon_module_configures_logging_to_stderr():
    result = _run(
        "import sys\n"
        "sys.orig_argv = ['python', '-m', 'openbrowser.daemon.server']\n"
        "sys.argv = ['-m']\n"
        "import openbrowser\n"
        "import logging\n"
        "handlers = logging.getLogger('openbrowser').handlers\n"
        "print('stderr', any(getattr(h, 'stream', None) is sys.stderr for h in handlers),"
        " 'stdout', any(getattr(h, 'stream', None) is sys.stdout for h in handlers))\n",
        argv=[],
    )
    assert result.returncode == 0, result.stderr
    assert "stderr True stdout False" in result.stdout


def test_ordinary_script_logging_stays_on_stdout():
    result = _run(
        "import sys\n"
        "sys.orig_argv = ['python', 'my-script.py']\n"
        "sys.argv = ['my-script.py']\n"
        "import openbrowser\n"
        "import logging\n"
        "handlers = logging.getLogger('openbrowser').handlers\n"
        "print('stderr', any(getattr(h, 'stream', None) is sys.stderr for h in handlers),"
        " 'stdout', any(getattr(h, 'stream', None) is sys.stdout for h in handlers))\n",
        argv=[],
    )
    assert result.returncode == 0, result.stderr
    assert "stderr False stdout True" in result.stdout


def test_daemon_module_honors_suppressed_logging():
    result = _run(
        "import sys\n"
        "sys.orig_argv = ['python', '-m', 'openbrowser.daemon.server']\n"
        "sys.argv = ['-m']\n"
        "import openbrowser\n"
        "import logging\n"
        "print('handlers', bool(logging.getLogger('openbrowser').handlers))\n",
        argv=[],
        extra_env={"OPENBROWSER_SETUP_LOGGING": "false"},
    )
    assert result.returncode == 0, result.stderr
    assert "handlers False" in result.stdout


def test_package_version_attribute_matches_installed_metadata():
    import importlib.metadata

    import openbrowser

    installed = importlib.metadata.version("openbrowser-ai")
    assert installed != "unknown"
    assert openbrowser.__version__ == installed


def test_package_version_agrees_with_version_helper():
    import openbrowser
    from openbrowser.utils import get_openbrowser_version

    assert openbrowser.__version__ == get_openbrowser_version()


def test_package_version_is_cached(monkeypatch):
    import openbrowser

    calls = []

    def fake_version() -> str:
        calls.append(1)
        return "9.9.9-test"

    monkeypatch.setattr(openbrowser, "_package_version", fake_version)
    openbrowser._import_cache.pop("__version__", None)
    openbrowser.__dict__.pop("__version__", None)
    try:
        assert openbrowser.__version__ == "9.9.9-test"
        assert openbrowser.__version__ == "9.9.9-test"
        assert len(calls) == 1
    finally:
        openbrowser._import_cache.pop("__version__", None)
        openbrowser.__dict__.pop("__version__", None)


def test_package_version_falls_back_to_unknown(monkeypatch):
    import importlib.metadata

    import openbrowser

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr("openbrowser._dist_version._from_dist_info", lambda: None)
    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert openbrowser._package_version() == "unknown"


def test_package_version_reads_dist_info_before_importlib_metadata(monkeypatch):
    import openbrowser

    monkeypatch.setattr("openbrowser._dist_version._from_dist_info", lambda: "9.9.9-scan")
    assert openbrowser._package_version() == "9.9.9-scan"


def test_package_version_import_form():
    result = _run(
        "import importlib.metadata\n"
        "from openbrowser import __version__\n"
        "print(__version__ == importlib.metadata.version('openbrowser-ai'))\n",
        argv=[],
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"
