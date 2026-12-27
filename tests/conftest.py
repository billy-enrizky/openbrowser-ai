"""Pytest configuration and fixtures for openbrowser test suite.

This module provides shared configuration and fixtures used across the entire
test suite. It sets up the Python path to allow importing from openbrowser
and defines common fixtures for browser sessions, mock objects, and test data.

Configuration:
    - Adds src/ directory to Python path for test imports
    - Configures pytest-asyncio for async test support
    - Sets up logging for test visibility

Shared Stubs:
    DummyServer only replaces stream serving. DummyTypes aliases real protocol
    models so application tests cannot hide model or registration incompatibilities.
    Protocol tests use the actual SDK Server and real subprocess streams instead.

Path Setup:
    The src directory is added to sys.path to enable imports like:
    ``from openbrowser.browser.session import BrowserSession``
"""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from mcp import types as DummyTypes
from mcp.server import Server as SDKServer

# Add the src directory to the path so tests can import using openbrowser
# This allows consistent import paths across all test modules
src_path = (Path(__file__).parent.parent / "src").resolve()
_src_path_entry = str(src_path)
# Put the package root first so a stale installed distribution cannot shadow
# the worktree under test, even when PYTHONPATH already contains the same path.
sys.path[:] = [entry for entry in sys.path if entry != _src_path_entry]
sys.path.insert(0, _src_path_entry)

# Child processes spawned by tests inherit a shared virtualenv. Keep the
# checkout under test first on PYTHONPATH so its package cannot be shadowed by
# another checkout reached through an editable install.
_pythonpath_entries = [
    entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry and entry != _src_path_entry
]
os.environ["PYTHONPATH"] = os.pathsep.join([_src_path_entry, *_pythonpath_entries])

# Import the action service before any test patches openbrowser.browser.
# The service binds BrowserSession annotations at import time; a mock loaded
# first would poison the action registry for every later test in the worker.
import openbrowser.code_use.service as code_use_service  # noqa: E402,F401
from openbrowser.mcp import server as mcp_server_module  # noqa: E402

# ---------------------------------------------------------------------------
# Shared dummy MCP SDK stubs (single source of truth)
# ---------------------------------------------------------------------------


class DummyServer(SDKServer):
    """Register real SDK callbacks and models, but do not serve unit-test streams."""

    async def run(self, *args, **kwargs):
        return None


# ---------------------------------------------------------------------------
# Shared mock helpers
# ---------------------------------------------------------------------------


def make_mock_element(
    tag_name="a",
    text="Click here",
    attributes=None,
    node_id=1,
):
    """Create a mock EnhancedDOMTreeNode-like object."""
    elem = MagicMock()
    elem.tag_name = tag_name
    elem.node_name = tag_name
    elem.attributes = attributes or {}
    elem.get_all_children_text = MagicMock(return_value=text)
    elem.node_id = node_id
    return elem


def make_mock_browser_state(url="https://example.com", title="Example", tabs=None, selector_map=None):
    """Create a mock BrowserStateSummary-like object."""
    state = MagicMock()
    state.url = url
    state.title = title

    tab = MagicMock()
    tab.url = url
    tab.title = title
    state.tabs = tabs or [tab]

    dom_state = MagicMock()
    dom_state.selector_map = selector_map or {}
    state.dom_state = dom_state

    return state


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def isolated_config_path(tmp_path, monkeypatch):
    """Isolate the config file, Config caches, and supported env overrides."""
    from openbrowser.config import (
        CONFIG,
        OldConfig,
        _config_cache,
        _get_env_bool_cached,
        _get_env_cached,
        _get_path_cached,
    )

    config_path = tmp_path / "config.json"
    monkeypatch.setenv("OPENBROWSER_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("OPENBROWSER_CONFIG_DIR", raising=False)
    for name in (
        "OPENBROWSER_HEADLESS",
        "OPENBROWSER_ALLOWED_DOMAINS",
        "OPENBROWSER_USER_DATA_DIR",
        "OPENBROWSER_STORAGE_STATE",
        "OPENBROWSER_PROXY_URL",
        "OPENBROWSER_NO_PROXY",
        "OPENBROWSER_PROXY_USERNAME",
        "OPENBROWSER_PROXY_PASSWORD",
        "OPENBROWSER_LLM_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    def reset():
        _config_cache.clear()
        CONFIG._old_config = None
        CONFIG._env_config = None
        OldConfig._dirs_created = False
        _get_env_cached.cache_clear()
        _get_env_bool_cached.cache_clear()
        _get_path_cached.cache_clear()

    reset()
    yield config_path
    reset()


@pytest.fixture()
def mcp_server(monkeypatch, isolated_config_path):
    """Create an application owner without serving streams; use real SDK models."""
    monkeypatch.setattr(mcp_server_module, "MCP_AVAILABLE", True)
    monkeypatch.setattr(mcp_server_module, "Server", DummyServer)
    monkeypatch.setattr(mcp_server_module, "types", DummyTypes)
    return mcp_server_module.OpenBrowserServer()


@pytest.fixture(scope="module")
def monkeypatch_module():
    """Module-scoped monkeypatch (workaround for scope mismatch)."""
    from _pytest.monkeypatch import MonkeyPatch

    mp = MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="session", autouse=True)
def real_mcp_profile_guard():
    """Fail the session when a test creates MCP profiles in the real config dir.

    Tests must isolate configuration with isolated_config_path. Set
    OPENBROWSER_TEST_ALLOW_REAL_PROFILES=1 on a host that intentionally runs
    concurrent OpenBrowser MCP clients during the suite.
    """
    if os.environ.get("OPENBROWSER_TEST_ALLOW_REAL_PROFILES") == "1":
        yield
        return
    config_dir = Path(os.environ.get("OPENBROWSER_TEST_REAL_CONFIG_DIR") or Path.home() / ".config" / "openbrowser")
    profiles = config_dir / "profiles"

    def snapshot() -> set[str]:
        return {entry.name for entry in profiles.glob("mcp-*")} if profiles.is_dir() else set()

    before = snapshot()
    yield
    created = sorted(snapshot() - before)
    assert not created, (
        f"tests created real MCP profiles under {profiles}: {created}. "
        "Add isolated_config_path to the fixture that builds the server."
    )


@pytest.fixture(scope="session", autouse=True)
def force_headless_browser_in_tests():
    """Never open a visible browser from the suite, even when it reads the real config.

    The environment override feeds the config layer, so any MCP server or daemon
    built during a test starts headless. Tests that set their own headless value
    through an isolated config path can still override it.
    """
    previous = os.environ.get("OPENBROWSER_HEADLESS")
    os.environ["OPENBROWSER_HEADLESS"] = "true"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("OPENBROWSER_HEADLESS", None)
        else:
            os.environ["OPENBROWSER_HEADLESS"] = previous
