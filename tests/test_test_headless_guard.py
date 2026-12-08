"""The suite must never open a visible browser, even with a visible user config."""

import json
import os


def test_session_guard_sets_headless(monkeypatch):
    # The session fixture already set the value; prove the contract explicitly.
    assert os.environ["OPENBROWSER_HEADLESS"] == "true"


def test_mcp_profile_is_headless_even_when_the_config_says_visible(tmp_path, monkeypatch):
    from openbrowser.config import CONFIG, OldConfig, _config_cache

    config_dir = tmp_path / "openbrowser-config"
    config_dir.mkdir()
    config_path = config_dir / "config.json"
    config_path.write_text(
        json.dumps({"browser_profile": {"headless": False, "user_data_dir": str(tmp_path / "profile")}})
    )
    monkeypatch.setenv("OPENBROWSER_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("OPENBROWSER_CONFIG_PATH", str(config_path))
    _config_cache.clear()
    CONFIG._old_config = None
    CONFIG._env_config = None
    OldConfig._dirs_created = False

    from openbrowser.mcp.server import OpenBrowserServer

    server = OpenBrowserServer()
    profile = server._build_browser_profile()
    assert profile.headless is True


def test_isolation_can_still_choose_visible(tmp_path):
    # Documents the escape hatch: a test that explicitly builds a visible profile
    # is unaffected by the environment guard.
    from openbrowser.browser.profile import BrowserProfile

    assert BrowserProfile(headless=False).headless is False
