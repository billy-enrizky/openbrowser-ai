"""Comprehensive tests for openbrowser.logging_config module.

Covers: addLoggingLevel, OpenBrowserFormatter, setup_logging,
FIFOHandler, setup_log_pipes.
"""

import io
import logging
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openbrowser.logging_config import (
    FIFOHandler,
    OpenBrowserFormatter,
    _CDP_LOGGERS,
    _RESULT_LEVEL,
    _THIRD_PARTY_LOGGERS,
    _cdp_logging_module_available,
    addLoggingLevel,
    setup_log_pipes,
    setup_logging,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# addLoggingLevel
# ---------------------------------------------------------------------------


class TestAddLoggingLevel:
    def test_add_custom_level(self):
        # Use a unique name to avoid collision
        level_name = "TESTCUSTOM_" + str(id(self))[-6:]
        method_name = level_name.lower()

        # Clean up in case of prior run
        for attr in (level_name, method_name):
            if hasattr(logging, attr):
                delattr(logging, attr)
            if hasattr(logging.getLoggerClass(), attr):
                delattr(logging.getLoggerClass(), attr)

        addLoggingLevel(level_name, 25, method_name)
        assert hasattr(logging, level_name)
        assert getattr(logging, level_name) == 25
        assert hasattr(logging.getLoggerClass(), method_name)

        # Clean up
        delattr(logging, level_name)
        delattr(logging, method_name)
        delattr(logging.getLoggerClass(), method_name)

    def test_duplicate_level_name_raises(self):
        with pytest.raises(AttributeError, match="already defined"):
            addLoggingLevel("INFO", 99)

    def test_duplicate_method_name_raises(self):
        with pytest.raises(AttributeError, match="already defined"):
            addLoggingLevel("UNIQUE_LEVEL_XYZ_" + str(id(self))[-6:], 99, "info")

    def test_default_method_name(self):
        level_name = "AUTOMETHOD_" + str(id(self))[-6:]
        method_name = level_name.lower()

        for attr in (level_name, method_name):
            if hasattr(logging, attr):
                delattr(logging, attr)
            if hasattr(logging.getLoggerClass(), attr):
                delattr(logging.getLoggerClass(), attr)

        addLoggingLevel(level_name, 99)
        assert hasattr(logging, method_name)

        # Clean up
        delattr(logging, level_name)
        delattr(logging, method_name)
        delattr(logging.getLoggerClass(), method_name)


# ---------------------------------------------------------------------------
# OpenBrowserFormatter
# ---------------------------------------------------------------------------


class TestOpenBrowserFormatter:
    def test_debug_mode_keeps_full_name(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.DEBUG)
        record = logging.LogRecord(
            name="openbrowser.agent.service",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test message",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "openbrowser.agent.service" in result

    def test_info_mode_cleans_agent_name(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name="openbrowser.CodeAgent.service",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "Agent" in result

    def test_info_mode_cleans_browser_session_name(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name="openbrowser.browser.BrowserSession",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "BrowserSession" in result

    def test_info_mode_cleans_tools_name(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name="openbrowser.tools.service",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "tools" in result

    def test_info_mode_cleans_dom_name(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name="openbrowser.dom.service",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "dom" in result

    def test_info_mode_uses_last_part_for_other(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name="openbrowser.custom.module",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "module" in result

    def test_non_openbrowser_name_unchanged(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name="some.other.logger",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "some.other.logger" in result

    def test_non_string_name_unchanged(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name="simple",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        assert "simple" in result

    @pytest.mark.parametrize(
        ("logger_name", "display_name"),
        [
            ("openbrowser.CodeAgent.service", "Agent"),
            ("openbrowser.browser.BrowserSession", "BrowserSession"),
            ("openbrowser.tools.service", "tools"),
            ("openbrowser.dom.service", "dom"),
            ("openbrowser.custom.module", "module"),
            ("openbrowser.singlepart", "singlepart"),
        ],
    )
    def test_info_mode_format_keeps_record_name(self, logger_name, display_name):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO)
        record = logging.LogRecord(
            name=logger_name,
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        assert fmt.format(record) == f"{display_name} - test"
        assert record.name == logger_name

    def test_debug_mode_format_keeps_record_name(self):
        fmt = OpenBrowserFormatter("%(name)s - %(message)s", logging.DEBUG)
        record = logging.LogRecord(
            name="openbrowser.custom.module",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test",
            args=(),
            exc_info=None,
        )
        assert fmt.format(record) == "openbrowser.custom.module - test"
        assert record.name == "openbrowser.custom.module"

    def test_later_handler_sees_original_record_name(self):
        stream = io.StringIO()
        seen: list[str] = []

        class Capture(logging.Handler):
            def emit(self, record):
                seen.append(record.name)

        class FormattingHandler(logging.StreamHandler):
            def emit(self, record):
                self.stream.write(self.format(record) + "\n")

        logger = logging.getLogger("openbrowser.test_order_guard")
        saved_handlers = list(logger.handlers)
        saved_level = logger.level
        saved_propagate = logger.propagate
        formatting = FormattingHandler(stream)
        formatting.setFormatter(OpenBrowserFormatter("%(name)s - %(message)s", logging.INFO))
        capture = Capture()
        logger.handlers = [formatting, capture]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        previous_disable = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            logger.info("cleanup failed")
        finally:
            logging.disable(previous_disable)
            logger.handlers = saved_handlers
            logger.setLevel(saved_level)
            logger.propagate = saved_propagate

        assert stream.getvalue().strip() == "test_order_guard - cleanup failed"
        assert seen == ["openbrowser.test_order_guard"]


# ---------------------------------------------------------------------------
# setup_logging
# ---------------------------------------------------------------------------


class TestSetupLogging:
    def test_returns_logger(self):
        result = setup_logging(force_setup=True)
        assert isinstance(result, logging.Logger)
        assert result.name == "openbrowser"

    def test_force_setup_clears_handlers(self):
        setup_logging(force_setup=True)
        root = logging.getLogger()
        # Should have at least one handler after setup
        assert len(root.handlers) >= 1

    def test_custom_stream(self):
        stream = io.StringIO()
        result = setup_logging(stream=stream, force_setup=True)
        assert isinstance(result, logging.Logger)

    def test_debug_level(self):
        result = setup_logging(log_level="debug", force_setup=True)
        assert isinstance(result, logging.Logger)

    def test_result_level(self):
        result = setup_logging(log_level="result", force_setup=True)
        assert isinstance(result, logging.Logger)

    def test_info_level(self):
        result = setup_logging(log_level="info", force_setup=True)
        assert isinstance(result, logging.Logger)

    def test_debug_log_file(self, tmp_path):
        log_file = tmp_path / "debug.log"
        result = setup_logging(
            force_setup=True,
            debug_log_file=str(log_file),
        )
        assert isinstance(result, logging.Logger)
        # File handler should be created
        assert log_file.parent.exists()

    def test_info_log_file(self, tmp_path):
        log_file = tmp_path / "info.log"
        result = setup_logging(
            force_setup=True,
            info_log_file=str(log_file),
        )
        assert isinstance(result, logging.Logger)

    def test_skip_setup_if_handlers_exist(self):
        # First setup
        setup_logging(force_setup=True)
        # Second setup without force should skip
        result = setup_logging(force_setup=False)
        assert isinstance(result, logging.Logger)

    def test_third_party_loggers_silenced(self):
        setup_logging(force_setup=True)
        for name in _THIRD_PARTY_LOGGERS:
            lgr = logging.getLogger(name)
            assert lgr.level >= logging.ERROR or not lgr.propagate


# ---------------------------------------------------------------------------
# FIFOHandler
# ---------------------------------------------------------------------------


class TestFIFOHandler:
    def test_init_creates_fifo(self, tmp_path):
        fifo_path = str(tmp_path / "test.pipe")
        handler = FIFOHandler(fifo_path)
        assert os.path.exists(fifo_path)
        assert handler.fd is None
        handler.close()

    def test_emit_without_reader_skips(self, tmp_path):
        fifo_path = str(tmp_path / "test.pipe")
        handler = FIFOHandler(fifo_path)

        record = logging.LogRecord(
            name="test", level=logging.INFO,
            pathname="", lineno=0,
            msg="test message", args=(), exc_info=None,
        )
        # Should not crash even without a reader
        handler.emit(record)
        handler.close()

    def test_close_without_fd(self, tmp_path):
        fifo_path = str(tmp_path / "test.pipe")
        handler = FIFOHandler(fifo_path)
        handler.close()  # Should not crash

    def test_close_with_fd(self, tmp_path):
        fifo_path = str(tmp_path / "test.pipe")
        handler = FIFOHandler(fifo_path)
        handler.fd = None  # Simulate no connection
        handler.close()  # Should not crash


# ---------------------------------------------------------------------------
# setup_log_pipes
# ---------------------------------------------------------------------------


class TestSetupLogPipes:
    def test_creates_pipe_directory(self, tmp_path):
        setup_log_pipes("test-session-1234", base_dir=str(tmp_path))
        pipe_dir = tmp_path / "buagent.1234"
        # The FIFOHandler should have created the directory
        assert pipe_dir.exists()

    def test_creates_named_pipes(self, tmp_path):
        setup_log_pipes("session-abcd", base_dir=str(tmp_path))
        pipe_dir = tmp_path / "buagent.abcd"
        assert (pipe_dir / "agent.pipe").exists()
        assert (pipe_dir / "cdp.pipe").exists()
        assert (pipe_dir / "events.pipe").exists()


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


class TestModuleConstants:
    def test_result_level(self):
        assert _RESULT_LEVEL == 35

    def test_third_party_loggers_is_frozenset(self):
        assert isinstance(_THIRD_PARTY_LOGGERS, frozenset)
        assert "httpx" in _THIRD_PARTY_LOGGERS

    def test_cdp_loggers_is_tuple(self):
        assert isinstance(_CDP_LOGGERS, tuple)
        assert "cdp_use" in _CDP_LOGGERS


def test_setup_logging_reads_cdp_level_without_settings_model(monkeypatch):
    """CDP_LOGGING_LEVEL must resolve from the environment, not FlatEnvConfig."""
    monkeypatch.setenv("CDP_LOGGING_LEVEL", "debug")
    setup_logging(force_setup=True)
    assert logging.getLogger("cdp_use").level == logging.DEBUG


def test_daemon_module_import_does_not_load_pydantic_settings():
    """The daemon fast path must not pay the pydantic_settings import."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import openbrowser.daemon.server\n"
        "print('pydantic_settings' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", result.stdout + result.stderr


def test_base_import_does_not_load_config_or_settings():
    """The base package must not pay the config or pydantic_settings import."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import openbrowser\n"
        "print('openbrowser.config' in sys.modules)\n"
        "print('pydantic_settings' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["False", "False"], result.stdout + result.stderr


def test_setup_logging_resolves_level_from_environment():
    """The lazy config fallback keeps OPENBROWSER_LOGGING_LEVEL behavior."""
    import subprocess
    import sys

    code = (
        "import logging, os\n"
        "os.environ['OPENBROWSER_LOGGING_LEVEL'] = 'RESULT'\n"
        "from openbrowser.logging_config import _RESULT_LEVEL, setup_logging\n"
        "setup_logging(force_setup=True)\n"
        "print(logging.getLogger('openbrowser').level == _RESULT_LEVEL)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True", result.stdout + result.stderr


def test_base_import_with_empty_log_level_does_not_load_config():
    """An empty level defaults to info without importing config."""
    import subprocess
    import sys

    code = (
        "import os, sys\n"
        "os.environ['OPENBROWSER_LOGGING_LEVEL'] = ''\n"
        "import openbrowser\n"
        "print('openbrowser.config' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", result.stdout + result.stderr


def test_working_directory_dotenv_configures_log_level(tmp_path):
    """A cwd .env still supplies logging settings without importing config."""
    import subprocess
    import sys

    (tmp_path / ".env").write_text("OPENBROWSER_LOGGING_LEVEL=DEBUG\n", encoding="utf-8")
    root = Path(__file__).parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    for key in (
        "OPENBROWSER_SETUP_LOGGING",
        "OPENBROWSER_LOGGING_LEVEL",
        "OPENBROWSER_DEBUG_LOG_FILE",
        "OPENBROWSER_INFO_LOG_FILE",
    ):
        env.pop(key, None)
    code = "import logging; import openbrowser; print(logging.getLogger('openbrowser').level)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "10", result.stdout + result.stderr

def test_base_import_does_not_load_cdp_use_package():
    """Logging setup must not import cdp_use just to discover cdp_use.logging."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import openbrowser\n"
        "print('cdp_use' in sys.modules)\n"
        "print('websockets' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["False", "False"], result.stdout + result.stderr


def test_cdp_logging_module_available_probes_without_importing(tmp_path, monkeypatch):
    """A cdp_use package with logging.py is detected without executing __init__.py."""
    import sys

    package = tmp_path / "cdp_use"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('cdp_use must not be imported')\n", encoding="utf-8")
    (package / "logging.py").write_text("def setup_cdp_logging(**kwargs): pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "cdp_use", raising=False)
    monkeypatch.delitem(sys.modules, "cdp_use.logging", raising=False)
    assert _cdp_logging_module_available() is True
    assert "cdp_use" not in sys.modules


def test_cdp_logging_module_available_false_without_logging_module(tmp_path, monkeypatch):
    """A cdp_use package without logging.py resolves to the manual fallback."""
    import sys

    package = tmp_path / "cdp_use"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "cdp_use", raising=False)
    monkeypatch.delitem(sys.modules, "cdp_use.logging", raising=False)
    assert _cdp_logging_module_available() is False
    assert "cdp_use" not in sys.modules


def test_setup_logging_uses_cdp_setup_when_logging_module_present(monkeypatch):
    """When cdp_use.logging is installed, setup_logging still calls its setup function."""
    import sys
    import types

    calls = []

    def fake_setup(**kwargs):
        calls.append(kwargs)

    fake_logging = types.ModuleType("cdp_use.logging")
    fake_logging.setup_cdp_logging = fake_setup
    fake_package = types.ModuleType("cdp_use")
    monkeypatch.setitem(sys.modules, "cdp_use", fake_package)
    monkeypatch.setitem(sys.modules, "cdp_use.logging", fake_logging)
    setup_logging(force_setup=True, log_level="info")
    assert len(calls) == 1
    assert calls[0]["level"] == logging.WARNING
    assert calls[0]["format_string"] == "%(levelname)-8s [%(name)s] %(message)s"


def test_dotenv_file_reachable_walks_package_parents(tmp_path, monkeypatch):
    import sys

    import openbrowser.logging_config as lc

    package = tmp_path / "pkg"
    package.mkdir()
    (tmp_path / ".env").write_text("OPENBROWSER_LOGGING_LEVEL=DEBUG\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(lc, "__file__", str(package / "logging_config.py"))
    monkeypatch.setattr(sys, "argv", ["-"])
    monkeypatch.chdir(work)
    assert lc._dotenv_file_reachable() is True


def test_dotenv_file_reachable_checks_working_directory(tmp_path, monkeypatch):
    import sys

    import openbrowser.logging_config as lc

    package = tmp_path / "pkg"
    package.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env").write_text("OPENBROWSER_LOGGING_LEVEL=DEBUG\n", encoding="utf-8")
    monkeypatch.setattr(lc, "__file__", str(package / "logging_config.py"))
    monkeypatch.setattr(sys, "argv", ["-"])
    monkeypatch.chdir(work)
    assert lc._dotenv_file_reachable() is True


def test_dotenv_file_reachable_false_without_env_file(tmp_path, monkeypatch):
    import sys

    import openbrowser.logging_config as lc

    package = tmp_path / "pkg"
    package.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(lc, "__file__", str(package / "logging_config.py"))
    monkeypatch.setattr(sys, "argv", ["-"])
    monkeypatch.chdir(work)
    assert lc._dotenv_file_reachable() is False


def test_staged_import_without_env_skips_optional_imports(tmp_path):
    """No reachable .env keeps dotenv, pathlib, and cdp_use off the import path."""
    import shutil
    import subprocess
    import sys

    src = Path(__file__).parents[1] / "src/openbrowser"
    shutil.copytree(src, tmp_path / "proj/src/openbrowser", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    work = tmp_path / "work"
    work.mkdir()
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "proj/src"), "PYTHONNOUSERSITE": "1"}
    env.pop("OPENBROWSER_SETUP_LOGGING", None)
    code = (
        "import sys\n"
        "import openbrowser\n"
        "print('cdp_use' in sys.modules)\n"
        "print('dotenv' in sys.modules)\n"
        "print('pathlib' in sys.modules)\n"
        "import logging\n"
        "print(logging.getLogger('cdp_use').level)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    expected = ["False", "False", "False", str(logging.WARNING)]
    assert result.stdout.splitlines() == expected, result.stdout + result.stderr
