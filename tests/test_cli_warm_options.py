"""Warm command global-option handling."""

import os
from unittest.mock import patch

from click.testing import CliRunner

from openbrowser.cli import _unsupported_warm_options, _warm_env_overrides, main


def test_warm_env_overrides_maps_supported_options():
    params = {
        "proxy_url": "http://127.0.0.1:9",
        "no_proxy": "localhost,127.0.0.1",
        "proxy_username": "user",
        "proxy_password": "pass",
        "user_data_dir": "/tmp/profile",
        "headless": True,
    }

    assert _warm_env_overrides(params) == {
        "OPENBROWSER_PROXY_URL": "http://127.0.0.1:9",
        "OPENBROWSER_NO_PROXY": "localhost,127.0.0.1",
        "OPENBROWSER_PROXY_USERNAME": "user",
        "OPENBROWSER_PROXY_PASSWORD": "pass",
        "OPENBROWSER_USER_DATA_DIR": "/tmp/profile",
        "OPENBROWSER_HEADLESS": "true",
    }


def test_unsupported_warm_options_ignores_false_flags():
    params = {
        "mcp": False,
        "no_render": False,
        "text_only": False,
        "version": False,
        "profile_directory": "Default",
    }

    assert _unsupported_warm_options(params) == ["profile_directory"]


def test_click_warm_applies_proxy_and_headless(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_PROXY_URL", raising=False)
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    calls = []

    async def fake_warm(*, force_restart=False):
        calls.append(force_restart)

    with patch("openbrowser.cli._warm_daemon", fake_warm):
        result = CliRunner().invoke(
            main,
            ["--proxy-url", "http://127.0.0.1:9", "--headless", "warm"],
        )

    assert result.exit_code == 0, result.output
    assert calls == [True]
    assert os.environ["OPENBROWSER_PROXY_URL"] == "http://127.0.0.1:9"
    assert os.environ["OPENBROWSER_HEADLESS"] == "true"


def test_click_warm_help_does_not_call_warm():
    with patch("openbrowser.cli._warm_daemon") as warm:
        result = CliRunner().invoke(
            main,
            ["--proxy-url", "http://127.0.0.1:9", "warm", "--help"],
        )

    assert result.exit_code == 0
    assert "Start the daemon and browser" in result.output
    warm.assert_not_called()


def test_click_warm_rejects_unsupported_options():
    with patch("openbrowser.cli._warm_daemon") as warm:
        result = CliRunner().invoke(main, ["--profile-directory", "Default", "warm"])

    assert result.exit_code == 2
    assert "does not support" in result.output
    warm.assert_not_called()
