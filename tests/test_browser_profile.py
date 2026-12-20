"""Comprehensive tests for openbrowser.browser.profile module.

Covers: ViewportSize, get_window_adjustments, validate_url, validate_float_range,
validate_cli_arg, BrowserChannel, BrowserContextArgs, BrowserLaunchArgs,
BrowserConnectArgs, BrowserLaunchPersistentContextArgs, ProxySettings,
BrowserProfile and its validators.
"""

import logging
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import openbrowser.browser.profile as profile_module
from openbrowser.browser.profile import (
    CHROME_DEBUG_PORT,
    CHROME_DEFAULT_ARGS,
    CHROME_DISABLE_SECURITY_ARGS,
    CHROME_DOCKER_ARGS,
    CHROME_HEADLESS_ARGS,
    CHROME_HEADLESS_DISABLED_FEATURES,
    DOMAIN_OPTIMIZATION_THRESHOLD,
    BrowserChannel,
    BrowserConnectArgs,
    BrowserContextArgs,
    BrowserLaunchArgs,
    BrowserLaunchPersistentContextArgs,
    BrowserNewContextArgs,
    BrowserProfile,
    ProxySettings,
    RecordHarContent,
    RecordHarMode,
    ViewportSize,
    get_window_adjustments,
    headless_disabled_feature_args,
    validate_cli_arg,
    validate_float_range,
    validate_url,
)
from openbrowser.config import _get_env_bool_cached

logger = logging.getLogger(__name__)


def _merged_disable_features(args: list[str]) -> list[str]:
    values = [arg.split('=', 1)[1] for arg in args if arg.startswith('--disable-features=')]
    assert len(values) == 1
    return values[0].split(',')


# ---------------------------------------------------------------------------
# ViewportSize
# ---------------------------------------------------------------------------


class TestViewportSize:
    def test_creation(self):
        vs = ViewportSize(width=1920, height=1080)
        assert vs.width == 1920
        assert vs.height == 1080

    def test_getitem(self):
        vs = ViewportSize(width=1920, height=1080)
        assert vs["width"] == 1920
        assert vs["height"] == 1080

    def test_setitem(self):
        vs = ViewportSize(width=0, height=0)
        vs["width"] = 800
        vs["height"] = 600
        assert vs.width == 800
        assert vs.height == 600

    def test_negative_width_rejected(self):
        with pytest.raises(Exception):
            ViewportSize(width=-1, height=100)

    def test_zero_width_allowed(self):
        vs = ViewportSize(width=0, height=0)
        assert vs.width == 0


# ---------------------------------------------------------------------------
# get_window_adjustments
# ---------------------------------------------------------------------------


class TestGetWindowAdjustments:
    def test_returns_tuple(self):
        result = get_window_adjustments()
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_macos(self):
        with patch.object(sys, "platform", "darwin"):
            x, y = get_window_adjustments()
            assert x == -4
            assert y == 24

    def test_windows(self):
        with patch.object(sys, "platform", "win32"):
            x, y = get_window_adjustments()
            assert x == -8
            assert y == 0

    def test_linux(self):
        with patch.object(sys, "platform", "linux"):
            x, y = get_window_adjustments()
            assert x == 0
            assert y == 0


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


class TestValidateUrl:
    def test_valid_url(self):
        result = validate_url("https://example.com")
        assert result == "https://example.com"

    def test_invalid_url_no_netloc(self):
        with pytest.raises(ValueError, match="Invalid URL"):
            validate_url("not-a-url")

    def test_valid_url_with_scheme_check(self):
        result = validate_url("https://example.com", schemes=["https"])
        assert result == "https://example.com"

    def test_invalid_scheme(self):
        with pytest.raises(ValueError, match="invalid scheme"):
            validate_url("ftp://example.com", schemes=["http", "https"])

    def test_no_scheme_check(self):
        result = validate_url("http://example.com")
        assert result == "http://example.com"


class TestValidateFloatRange:
    def test_in_range(self):
        assert validate_float_range(5.0, 0.0, 10.0) == 5.0

    def test_at_min(self):
        assert validate_float_range(0.0, 0.0, 10.0) == 0.0

    def test_at_max(self):
        assert validate_float_range(10.0, 0.0, 10.0) == 10.0

    def test_below_min(self):
        with pytest.raises(ValueError, match="outside of range"):
            validate_float_range(-1.0, 0.0, 10.0)

    def test_above_max(self):
        with pytest.raises(ValueError, match="outside of range"):
            validate_float_range(11.0, 0.0, 10.0)


class TestValidateCliArg:
    def test_valid_arg(self):
        assert validate_cli_arg("--headless") == "--headless"

    def test_valid_arg_with_value(self):
        assert validate_cli_arg("--user-data-dir=/tmp/test") == "--user-data-dir=/tmp/test"

    def test_invalid_arg(self):
        with pytest.raises(ValueError, match="Invalid CLI argument"):
            validate_cli_arg("headless")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TestEnums:
    def test_record_har_content_values(self):
        assert RecordHarContent.OMIT == "omit"
        assert RecordHarContent.EMBED == "embed"
        assert RecordHarContent.ATTACH == "attach"

    def test_record_har_mode_values(self):
        assert RecordHarMode.FULL == "full"
        assert RecordHarMode.MINIMAL == "minimal"

    def test_browser_channel_values(self):
        assert BrowserChannel.CHROMIUM == "chromium"
        assert BrowserChannel.CHROME == "chrome"
        assert BrowserChannel.MSEDGE == "msedge"


# ---------------------------------------------------------------------------
# BrowserContextArgs
# ---------------------------------------------------------------------------


class TestBrowserContextArgs:
    def test_defaults(self):
        ctx = BrowserContextArgs()
        assert ctx.accept_downloads is True
        assert "clipboardReadWrite" in ctx.permissions
        assert ctx.viewport is None
        assert ctx.user_agent is None

    def test_custom_permissions(self):
        ctx = BrowserContextArgs(permissions=["camera"])
        assert ctx.permissions == ["camera"]


# ---------------------------------------------------------------------------
# BrowserConnectArgs
# ---------------------------------------------------------------------------


class TestBrowserConnectArgs:
    def test_defaults(self):
        args = BrowserConnectArgs()
        assert args.headers is None

    def test_custom_headers(self):
        args = BrowserConnectArgs(headers={"Authorization": "Bearer token"})
        assert args.headers["Authorization"] == "Bearer token"


# ---------------------------------------------------------------------------
# BrowserLaunchArgs
# ---------------------------------------------------------------------------


class TestBrowserLaunchArgs:
    def test_defaults(self):
        args = BrowserLaunchArgs()
        assert args.headless is True
        assert args.executable_path is None
        assert args.devtools is False

    def test_args_as_dict(self):
        result = BrowserLaunchArgs.args_as_dict(["--headless", "--user-data-dir=/tmp/test"])
        assert "headless" in result
        assert result["user-data-dir"] == "/tmp/test"

    def test_args_as_list(self):
        result = BrowserLaunchArgs.args_as_list({"headless": "", "user-data-dir": "/tmp"})
        assert "--headless" in result
        assert "--user-data-dir=/tmp" in result

    def test_args_as_dict_with_dashes(self):
        result = BrowserLaunchArgs.args_as_dict(["--some-key=value"])
        assert "some-key" in result
        assert result["some-key"] == "value"

    def test_headless_devtools_conflict(self):
        with pytest.raises(Exception):
            BrowserLaunchArgs(headless=True, devtools=True)

    def test_custom_args(self):
        args = BrowserLaunchArgs(args=["--custom-flag=value"])
        assert "--custom-flag=value" in args.args

    def test_downloads_path_auto_generated(self):
        args = BrowserLaunchArgs()
        assert args.downloads_path is not None


# ---------------------------------------------------------------------------
# BrowserLaunchPersistentContextArgs
# ---------------------------------------------------------------------------


class TestBrowserLaunchPersistentContextArgs:
    def test_user_data_dir_none_creates_temp(self):
        args = BrowserLaunchPersistentContextArgs(user_data_dir=None)
        assert args.user_data_dir is not None
        assert "openbrowser-user-data-dir" in str(args.user_data_dir)

    def test_user_data_dir_expanded(self, tmp_path):
        args = BrowserLaunchPersistentContextArgs(user_data_dir=str(tmp_path))
        assert Path(args.user_data_dir).is_absolute()


# ---------------------------------------------------------------------------
# ProxySettings
# ---------------------------------------------------------------------------


class TestProxySettings:
    def test_defaults(self):
        proxy = ProxySettings()
        assert proxy.server is None
        assert proxy.bypass is None
        assert proxy.username is None
        assert proxy.password is None

    def test_custom(self):
        proxy = ProxySettings(
            server="http://proxy:8080",
            bypass="localhost,127.0.0.1",
            username="user",
            password="pass",
        )
        assert proxy.server == "http://proxy:8080"

    def test_getitem(self):
        proxy = ProxySettings(server="http://proxy:8080")
        assert proxy["server"] == "http://proxy:8080"
        assert proxy["bypass"] is None


# ---------------------------------------------------------------------------
# BrowserProfile
# ---------------------------------------------------------------------------


class TestBrowserProfile:
    def test_default_creation(self):
        profile = BrowserProfile()
        assert profile.cdp_url is None
        assert profile.disable_security is False
        assert profile.deterministic_rendering is False
        assert profile.allowed_domains is None
        assert profile.prohibited_domains is None

    def test_default_profile_does_not_enable_extensions(self, tmp_path):
        with patch.object(BrowserProfile, "_ensure_default_extensions_downloaded") as download:
            profile = BrowserProfile(user_data_dir=str(tmp_path / "data"))
            args = profile.get_args()

        assert profile.enable_default_extensions is False
        download.assert_not_called()
        assert "--enable-extensions" not in args
        assert not any(arg.startswith("--load-extension=") for arg in args)

    def test_explicit_extensions_still_load_from_cache(self, tmp_path):
        with patch.object(
            BrowserProfile,
            "_ensure_default_extensions_downloaded",
            return_value=["/tmp/extensions/ublock"],
        ) as download:
            profile = BrowserProfile(
                enable_default_extensions=True,
                user_data_dir=str(tmp_path / "data"),
            )
            args = profile.get_args()

        download.assert_called_once_with()
        assert "--enable-extensions" in args
        assert "--load-extension=/tmp/extensions/ublock" in args

    def test_str(self):
        profile = BrowserProfile()
        assert str(profile) == "BrowserProfile"

    def test_repr(self, tmp_path):
        profile = BrowserProfile(user_data_dir=str(tmp_path / "data"))
        result = repr(profile)
        assert "BrowserProfile" in result


    def test_disable_security(self, tmp_path):
        profile = BrowserProfile(disable_security=True, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        args = profile.get_args()
        assert any("--disable-web-security" in arg for arg in args)
        assert "--disable-site-isolation-trials" in args

    def test_headless_mode(self, tmp_path):
        profile = BrowserProfile(headless=True, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        args = profile.get_args()
        assert any("--headless" in arg for arg in args)

    def test_headless_without_stealth_disables_gpu(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENBROWSER_HEADLESS_GPU", raising=False)
        profile = BrowserProfile(
            headless=True,
            stealth_mode=False,
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        assert "--disable-gpu" in profile.get_args()

    def test_headless_stealth_keeps_gpu_on_macos(self, tmp_path, monkeypatch):
        import sys

        monkeypatch.delenv("OPENBROWSER_HEADLESS_GPU", raising=False)
        monkeypatch.setattr(sys, "platform", "darwin")
        profile = BrowserProfile(
            headless=True,
            stealth_mode=True,
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        assert "--disable-gpu" not in profile.get_args()

    def test_headless_full_gpu_opt_in(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENBROWSER_HEADLESS_GPU", "1")
        profile = BrowserProfile(headless=True, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        assert "--disable-gpu" not in profile.get_args()

    def test_headed_full_keeps_gpu(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENBROWSER_HEADLESS_GPU", raising=False)
        profile = BrowserProfile(headless=False, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        assert "--disable-gpu" not in profile.get_args()

    def test_headless_uses_native_omnibox_popup(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENBROWSER_HEADLESS_WEBUI_OMNIBOX", raising=False)
        profile = BrowserProfile(headless=True, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        features = _merged_disable_features(profile.get_args())
        assert features.count("WebUIOmniboxPopup") == 1
        assert "Translate" in features
        assert "AutomationControlled" in features

    def test_headed_keeps_webui_omnibox_popup(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENBROWSER_HEADLESS_WEBUI_OMNIBOX", raising=False)
        profile = BrowserProfile(headless=False, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        assert "WebUIOmniboxPopup" not in _merged_disable_features(profile.get_args())

    def test_headless_webui_omnibox_opt_out(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENBROWSER_HEADLESS_WEBUI_OMNIBOX", "1")
        profile = BrowserProfile(headless=True, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        assert "WebUIOmniboxPopup" not in _merged_disable_features(profile.get_args())

    def test_macos_adds_mock_keychain(self, tmp_path, monkeypatch):
        monkeypatch.setattr("openbrowser.browser.profile.sys.platform", "darwin")
        profile = BrowserProfile(user_data_dir=str(tmp_path / "data"), enable_default_extensions=False)
        assert "--use-mock-keychain" in profile.get_args()

    def test_non_macos_omits_mock_keychain(self, tmp_path, monkeypatch):
        monkeypatch.setattr("openbrowser.browser.profile.sys.platform", "linux")
        profile = BrowserProfile(user_data_dir=str(tmp_path / "data"), enable_default_extensions=False)
        assert "--use-mock-keychain" not in profile.get_args()

    def test_custom_window_size(self, tmp_path):
        profile = BrowserProfile(window_size=ViewportSize(width=1920, height=1080), headless=False, enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        args = profile.get_args()
        assert any("--window-size=1920,1080" in arg for arg in args)

    def test_proxy_settings_in_args(self, tmp_path):
        profile = BrowserProfile(
            proxy=ProxySettings(server="http://proxy:8080", bypass="localhost"),
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        args = profile.get_args()
        assert any("--proxy-server" in arg for arg in args)
        assert any("--proxy-bypass-list" in arg for arg in args)

    def test_user_agent_in_args(self, tmp_path):
        profile = BrowserProfile(user_agent="Custom Agent/1.0", enable_default_extensions=False, user_data_dir=str(tmp_path / "data"))
        args = profile.get_args()
        assert any("--user-agent=Custom Agent/1.0" in arg for arg in args)


    def test_allowed_domains_list(self):
        profile = BrowserProfile(allowed_domains=["example.com", "*.google.com"])
        assert isinstance(profile.allowed_domains, list)
        assert len(profile.allowed_domains) == 2

    def test_large_domain_list_optimized_to_set(self):
        domains = [f"domain{i}.com" for i in range(150)]
        profile = BrowserProfile(allowed_domains=domains)
        assert isinstance(profile.allowed_domains, set)

    def test_prohibited_domains(self):
        profile = BrowserProfile(prohibited_domains=["evil.com"])
        assert profile.prohibited_domains == ["evil.com"]

    def test_block_ip_addresses(self):
        profile = BrowserProfile(block_ip_addresses=True)
        assert profile.block_ip_addresses is True

    def test_block_private_networks_default_and_env(self, monkeypatch):
        monkeypatch.delenv('OPENBROWSER_BLOCK_PRIVATE_NETWORKS', raising=False)
        assert BrowserProfile().block_private_networks is False
        monkeypatch.setenv('OPENBROWSER_BLOCK_PRIVATE_NETWORKS', 'true')
        assert BrowserProfile().block_private_networks is True

    def test_block_private_network_requests_requires_navigation_policy(self):
        with pytest.raises(ValueError, match='block_private_network_requests requires'):
            BrowserProfile(block_private_network_requests=True)
        profile = BrowserProfile(block_private_networks=True, block_private_network_requests=True)
        assert profile.block_private_network_requests is True

    def test_highlight_conflict_resolved(self):
        """When both highlight_elements and dom_highlight_elements are True,
        highlight_elements should be set to False."""
        profile = BrowserProfile(highlight_elements=True, dom_highlight_elements=True)
        assert profile.highlight_elements is False
        assert profile.dom_highlight_elements is True

    def test_deterministic_rendering_warning(self, tmp_path):
        """deterministic_rendering=True should not crash."""
        profile = BrowserProfile(deterministic_rendering=True, user_data_dir=str(tmp_path / "data"))
        assert profile.deterministic_rendering is True
        args = profile.get_args()
        assert any("--deterministic-mode" in arg for arg in args)

    def test_lightweight_is_off_by_default(self, tmp_path):
        profile = BrowserProfile(user_data_dir=str(tmp_path / "data"))
        assert profile.lightweight is False
        args = profile.get_args()
        assert not any("--blink-settings=imagesEnabled=false" in arg for arg in args)

    def test_lightweight_adds_render_reduction_args(self, tmp_path):
        profile = BrowserProfile(
            lightweight=True,
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        assert profile.lightweight is True
        args = profile.get_args()
        assert "--blink-settings=imagesEnabled=false" in args
        assert "--disable-remote-fonts" in args
        assert "--disable-gpu" in args


    def test_proxy_bypass_without_server_warning(self):
        """proxy.bypass without proxy.server should not crash."""
        profile = BrowserProfile(proxy=ProxySettings(bypass="localhost"))
        assert profile.proxy.bypass == "localhost"

    def test_window_position(self, tmp_path):
        profile = BrowserProfile(window_position=ViewportSize(width=100, height=200), headless=False, user_data_dir=str(tmp_path / "data"))
        args = profile.get_args()
        assert any("--window-position=100,200" in arg for arg in args)

    def test_cookie_whitelist_domains_default(self):
        profile = BrowserProfile()
        assert "nature.com" in profile.cookie_whitelist_domains


    def test_get_args_dedupes(self, tmp_path):
        """get_args should deduplicate args."""
        profile = BrowserProfile(args=["--custom-flag"], user_data_dir=str(tmp_path / "data"))
        args = profile.get_args()
        # No duplicate --custom-flag
        custom_count = sum(1 for a in args if "custom-flag" in a)
        assert custom_count == 1


    def test_ignore_default_args_list_is_deterministic_across_processes(self, tmp_path):
        """Two fresh processes must emit the same argv order.

        The filtered default list used to come from a set, so Python hash randomization reordered the
        switches in every process and no launch argv pin could ever match across runs.
        """
        import json
        import subprocess
        import textwrap

        home = tmp_path / "home"
        home.mkdir()
        script = textwrap.dedent(
            """
            import json
            import sys
            from openbrowser.browser.profile import CHROME_DEFAULT_ARGS, BrowserProfile
            profile = BrowserProfile(
                ignore_default_args=[CHROME_DEFAULT_ARGS[1], CHROME_DEFAULT_ARGS[3]],
                enable_default_extensions=False,
                user_data_dir="USER_DIR",
            )
            with open(sys.argv[1], "w", encoding="utf-8") as handle:
                json.dump(profile.get_args(), handle)
            """
        ).replace("USER_DIR", str(tmp_path / "data"))
        outputs = []
        for index, seed in enumerate(("1", "2")):
            output = tmp_path / f"args-{index}.json"
            subprocess.run(
                [sys.executable, "-c", script, str(output)],
                capture_output=True,
                text=True,
                check=True,
                env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin", "HOME": str(home)},
            )
            outputs.append(json.loads(output.read_text(encoding="utf-8")))
        assert outputs[0] == outputs[1]

    def test_ignore_default_args_true(self, tmp_path):
        """Setting ignore_default_args=True should exclude all defaults."""
        profile = BrowserProfile(ignore_default_args=True, user_data_dir=str(tmp_path / "data"))
        args = profile.get_args()
        # Should still include user_data_dir at minimum
        assert any("--user-data-dir" in a for a in args)


    def test_domain_list_none_stays_none(self):
        profile = BrowserProfile(allowed_domains=None)
        assert profile.allowed_domains is None

    def test_domain_set_stays_set(self):
        profile = BrowserProfile(allowed_domains={"example.com", "test.com"})
        assert isinstance(profile.allowed_domains, set)

    def test_cross_origin_iframes_default(self):
        profile = BrowserProfile()
        assert profile.cross_origin_iframes is True

    def test_max_iframes_default(self):
        profile = BrowserProfile()
        assert profile.max_iframes == 100

    def test_max_iframe_depth_default(self):
        profile = BrowserProfile()
        assert profile.max_iframe_depth == 5

    def test_auto_download_pdfs_default(self):
        profile = BrowserProfile()
        assert profile.auto_download_pdfs is True


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------


class TestModuleConstants:
    def test_chrome_debug_port(self):
        assert CHROME_DEBUG_PORT == 9242

    def test_domain_optimization_threshold(self):
        assert DOMAIN_OPTIMIZATION_THRESHOLD == 100

    def test_chrome_default_args_is_list(self):
        assert isinstance(CHROME_DEFAULT_ARGS, list)
        assert len(CHROME_DEFAULT_ARGS) > 0

    def test_chrome_headless_args(self):
        assert "--headless=new" in CHROME_HEADLESS_ARGS

    def test_chrome_headless_disabled_features(self):
        assert CHROME_HEADLESS_DISABLED_FEATURES == ["WebUIOmniboxPopup"]

    def test_headless_disabled_feature_args_default(self):
        assert headless_disabled_feature_args({}) == ["--disable-features=WebUIOmniboxPopup"]

    @pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", " Yes "])
    def test_headless_disabled_feature_args_opt_out(self, value):
        assert headless_disabled_feature_args({"OPENBROWSER_HEADLESS_WEBUI_OMNIBOX": value}) == []

    @pytest.mark.parametrize("value", ["0", "false", "no", "", "banana"])
    def test_headless_disabled_feature_args_non_opt_out(self, value):
        assert headless_disabled_feature_args({"OPENBROWSER_HEADLESS_WEBUI_OMNIBOX": value}) == [
            "--disable-features=WebUIOmniboxPopup"
        ]

    def test_chrome_docker_args(self):
        assert "--no-sandbox" in CHROME_DOCKER_ARGS

    def test_chrome_disable_security_args(self):
        assert "--disable-web-security" in CHROME_DISABLE_SECURITY_ARGS


# ---------------------------------------------------------------------------
# BrowserNewContextArgs
# ---------------------------------------------------------------------------


class TestBrowserNewContextArgs:
    def test_defaults(self):
        args = BrowserNewContextArgs()
        assert args.storage_state is None

    def test_storage_state_string(self):
        args = BrowserNewContextArgs(storage_state="/path/to/state.json")
        assert args.storage_state == "/path/to/state.json"

    def test_storage_state_dict(self):
        state = {"cookies": [], "origins": []}
        args = BrowserNewContextArgs(storage_state=state)
        assert args.storage_state == state


class TestContainerLaunchArgs:
    """Container detection and sandbox opt-in stay separate and deterministic."""

    @pytest.fixture(autouse=True)
    def clean_sandbox_env(self, monkeypatch):
        monkeypatch.delenv("IN_DOCKER", raising=False)
        monkeypatch.delenv("OPENBROWSER_ALLOW_NO_SANDBOX", raising=False)
        _get_env_bool_cached.cache_clear()
        yield
        _get_env_bool_cached.cache_clear()

    @pytest.fixture
    def container_detected(self, monkeypatch):
        monkeypatch.setattr(profile_module, "is_running_in_docker", lambda: True)

    @pytest.fixture
    def desktop_detected(self, monkeypatch):
        monkeypatch.setattr(profile_module, "is_running_in_docker", lambda: False)

    def test_container_without_no_sandbox_opt_in_fails(self, tmp_path, container_detected):
        profile = BrowserProfile(
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )

        with pytest.raises(RuntimeError, match="OPENBROWSER_ALLOW_NO_SANDBOX"):
            profile.get_args()

    def test_container_with_env_opt_in_keeps_site_isolation(self, tmp_path, container_detected, monkeypatch):
        monkeypatch.setenv("OPENBROWSER_ALLOW_NO_SANDBOX", "true")
        _get_env_bool_cached.cache_clear()
        profile = BrowserProfile(
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        args = profile.get_args()

        assert "--no-sandbox" in args
        assert "--disable-gpu-sandbox" in args
        assert "--disable-setuid-sandbox" in args
        assert "--disable-dev-shm-usage" in args
        assert "--no-xshm" in args
        assert "--no-zygote" in args
        assert "--disable-site-isolation-trials" not in args
        features = _merged_disable_features(args)
        assert "IsolateOrigins" not in features
        assert "site-per-process" not in features

    def test_in_docker_is_an_explicit_opt_in_alias(self, tmp_path, container_detected, monkeypatch):
        monkeypatch.setenv("IN_DOCKER", "true")
        _get_env_bool_cached.cache_clear()
        profile = BrowserProfile(
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        args = profile.get_args()

        assert "--no-sandbox" in args
        assert "--disable-site-isolation-trials" not in args

    def test_explicit_profile_sandbox_false_allows_container_launch(self, tmp_path, container_detected):
        profile = BrowserProfile(
            chromium_sandbox=False,
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        args = profile.get_args()

        assert "--no-sandbox" in args
        assert "--disable-site-isolation-trials" not in args

    def test_container_env_opt_in_conflicts_with_explicit_sandbox_true(
        self, tmp_path, container_detected, monkeypatch
    ):
        monkeypatch.setenv("OPENBROWSER_ALLOW_NO_SANDBOX", "true")
        _get_env_bool_cached.cache_clear()
        profile = BrowserProfile(
            chromium_sandbox=True,
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )

        with pytest.raises(RuntimeError, match="conflicts with OPENBROWSER_ALLOW_NO_SANDBOX"):
            profile.get_args()

    def test_desktop_default_keeps_sandbox_and_site_isolation(self, tmp_path, desktop_detected):
        profile = BrowserProfile(
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        args = profile.get_args()

        assert "--no-sandbox" not in args
        assert "--disable-gpu-sandbox" not in args
        assert "--disable-setuid-sandbox" not in args
        assert "--disable-site-isolation-trials" not in args

    def test_explicit_sandbox_true_keeps_sandbox_on_desktop(self, tmp_path, desktop_detected):
        profile = BrowserProfile(
            chromium_sandbox=True,
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        args = profile.get_args()

        assert "--no-sandbox" not in args
        assert "--disable-site-isolation-trials" not in args

    def test_explicit_site_isolation_override_is_preserved(self, tmp_path, desktop_detected):
        profile = BrowserProfile(
            args=["--disable-site-isolation-trials"],
            enable_default_extensions=False,
            user_data_dir=str(tmp_path / "data"),
        )
        assert "--disable-site-isolation-trials" in profile.get_args()


def test_default_downloads_path_uses_tempdir(monkeypatch, tmp_path):
    monkeypatch.setattr(profile_module.tempfile, "gettempdir", lambda: str(tmp_path))
    path = profile_module._default_downloads_path()
    assert path.parent == tmp_path
    assert path.exists()


def test_default_downloads_path_falls_back_to_cache(monkeypatch, tmp_path):
    denied = tmp_path / "denied"
    denied.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(profile_module.tempfile, "gettempdir", lambda: str(denied))
    monkeypatch.setattr(profile_module.Path, "home", classmethod(lambda cls: home))
    real_mkdir = profile_module.Path.mkdir

    def fake_mkdir(self, *args, **kwargs):
        if str(self).startswith(str(denied)):
            raise PermissionError(1, "Operation not permitted", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(profile_module.Path, "mkdir", fake_mkdir)
    path = profile_module._default_downloads_path()
    assert path.parent == home / ".cache" / "openbrowser" / "downloads"
    assert path.exists()


def test_default_downloads_path_never_raises_when_unwritable(monkeypatch, tmp_path):
    monkeypatch.setattr(profile_module.tempfile, "gettempdir", lambda: str(tmp_path / "denied"))
    monkeypatch.setattr(profile_module.Path, "home", classmethod(lambda cls: tmp_path / "home"))

    def denied_mkdir(self, *args, **kwargs):
        raise PermissionError(1, "Operation not permitted", str(self))

    monkeypatch.setattr(profile_module.Path, "mkdir", denied_mkdir)
    path = profile_module._default_downloads_path()
    assert isinstance(path, Path)


def test_browser_launch_args_downloads_path_uses_tempdir(monkeypatch, tmp_path):
    monkeypatch.setattr(profile_module.tempfile, "gettempdir", lambda: str(tmp_path))
    args = BrowserLaunchArgs()
    assert Path(args.downloads_path).parent == tmp_path


def test_default_args_keep_the_automationcontrolled_blink_feature():
    # A controlled SEEK bisect on 2026-12-20: system Chrome with this flag got
    # Cloudflare's hard "check your connection" block page, while the same launch
    # without it got the solvable checkbox. Keep the flag out of the defaults.
    assert "--disable-blink-features=AutomationControlled" not in CHROME_DEFAULT_ARGS
