"""Stealth normalization: UA, window and screen alignment, and enablement."""

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from openbrowser.browser.profile import BrowserProfile, ViewportSize
from openbrowser.browser.session import BrowserSession


def _session(**profile_kwargs) -> BrowserSession:
    return BrowserSession(browser_profile=BrowserProfile(**profile_kwargs))


def test_stealth_auto_enables_for_headless(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_STEALTH", raising=False)
    assert _session(headless=True)._stealth_enabled() is True
    assert _session(headless=False)._stealth_enabled() is False


def test_stealth_explicit_mode_and_env_override(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_STEALTH", raising=False)
    assert _session(headless=False, stealth_mode=True)._stealth_enabled() is True
    assert _session(headless=True, stealth_mode=False)._stealth_enabled() is False
    monkeypatch.setenv("OPENBROWSER_STEALTH", "off")
    assert _session(headless=True, stealth_mode=True)._stealth_enabled() is False
    monkeypatch.setenv("OPENBROWSER_STEALTH", "1")
    assert _session(headless=False, stealth_mode=False)._stealth_enabled() is True


def test_build_stealth_metadata_removes_headless_brand_and_matches_version():
    ua = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) HeadlessChrome/158.0.8127.108 Safari/537.36"
    )
    metadata = BrowserSession._build_stealth_metadata(ua.replace("HeadlessChrome/", "Chrome/"))
    assert metadata is not None
    assert metadata["fullVersion"] == "158.0.8127.108"
    assert {"brand": "Google Chrome", "version": "158"} in metadata["brands"]
    assert "HeadlessChrome" not in str(metadata)
    assert metadata["mobile"] is False
    assert metadata["bitness"] == "64"


def test_stealth_viewport_prefers_profile_values(monkeypatch):
    monkeypatch.setattr("openbrowser.browser.profile.get_display_size", lambda: None)
    session = _session(headless=True, viewport={"width": 1280, "height": 720})
    assert session._stealth_viewport() == (1280, 720)
    session = _session(headless=True, window_size={"width": 1440, "height": 900})
    assert session._stealth_viewport() == (1440, 900)
    session = _session(headless=True)
    assert session._stealth_viewport() == (1920, 1080)


def test_stealth_viewport_follows_the_host_screen(monkeypatch):
    monkeypatch.setattr(
        "openbrowser.browser.profile.get_display_size",
        lambda: ViewportSize(width=2560, height=1440),
    )
    session = _session(headless=True)
    assert session._stealth_viewport() == (2560, 1440)


@pytest.mark.parametrize(
    ("viewport", "expected"),
    [
        ((1920, 1080), (1920, 1140, 1920, 1200)),
        ((1280, 720), (1280, 780, 1920, 1200)),
        ((2560, 1440), (2560, 1500, 2560, 1600)),
    ],
)
def test_stealth_window_geometry_keeps_a_realistic_desktop_nesting(viewport, expected):
    geometry = BrowserSession._stealth_window_geometry(*viewport)

    assert geometry == expected
    window_width, window_height, screen_width, screen_height = geometry
    assert window_width >= viewport[0]
    assert window_height > viewport[1]
    assert screen_width >= window_width
    assert screen_height > window_height


def test_stealth_omits_automation_only_chrome_defaults(tmp_path, monkeypatch):
    from openbrowser.browser.chrome_args import (
        CHROME_STEALTH_UNSAFE_DEFAULT_ARGS,
        CHROME_STEALTH_UNSAFE_FEATURES,
    )

    monkeypatch.delenv("OPENBROWSER_STEALTH", raising=False)
    stealth_args = BrowserProfile(
        headless=True,
        user_data_dir=str(tmp_path / "stealth"),
    ).get_args()
    for unsafe_arg in CHROME_STEALTH_UNSAFE_DEFAULT_ARGS:
        assert unsafe_arg not in stealth_args
    stealth_disabled_features = {
        feature
        for argument in stealth_args
        if argument.startswith("--disable-features=")
        for feature in argument.split("=", 1)[1].split(",")
    }
    for unsafe_feature in CHROME_STEALTH_UNSAFE_FEATURES:
        assert unsafe_feature not in stealth_disabled_features

    explicit_non_stealth = BrowserProfile(
        headless=True,
        stealth_mode=False,
        user_data_dir=str(tmp_path / "non-stealth"),
    ).get_args()
    for unsafe_arg in CHROME_STEALTH_UNSAFE_DEFAULT_ARGS:
        assert unsafe_arg in explicit_non_stealth
    non_stealth_disabled_features = {
        feature
        for argument in explicit_non_stealth
        if argument.startswith("--disable-features=")
        for feature in argument.split("=", 1)[1].split(",")
    }
    for unsafe_feature in CHROME_STEALTH_UNSAFE_FEATURES:
        assert unsafe_feature in non_stealth_disabled_features

    explicit_user_arg = BrowserProfile(
        headless=True,
        args=[
            "--disable-popup-blocking",
            *[f"--disable-features={feature}" for feature in CHROME_STEALTH_UNSAFE_FEATURES],
        ],
        user_data_dir=str(tmp_path / "explicit"),
    ).get_args()
    assert "--disable-popup-blocking" in explicit_user_arg
    explicit_features = {
        feature
        for argument in explicit_user_arg
        if argument.startswith("--disable-features=")
        for feature in argument.split("=", 1)[1].split(",")
    }
    for unsafe_feature in CHROME_STEALTH_UNSAFE_FEATURES:
        assert unsafe_feature in explicit_features


@pytest.mark.asyncio
async def test_apply_stealth_sets_ua_metadata_window_and_screen(monkeypatch):
    monkeypatch.setattr("openbrowser.browser.profile.get_display_size", lambda: None)
    session = _session(headless=True)
    root = MagicMock()
    root.send.Runtime.evaluate = AsyncMock(
        return_value={"result": {"value": "Mozilla/5.0 HeadlessChrome/158.0.8127.108 Safari/537.36"}}
    )
    root.send.Browser.getWindowForTarget = AsyncMock(return_value={"windowId": 7})
    root.send.Browser.setWindowBounds = AsyncMock()
    root.send.Emulation.setUserAgentOverride = AsyncMock()
    root.send.Emulation.setDeviceMetricsOverride = AsyncMock()

    await session._apply_stealth(root, "session-id", "target-id")

    ua_params = root.send.Emulation.setUserAgentOverride.await_args.kwargs["params"]
    assert "HeadlessChrome" not in ua_params["userAgent"]
    assert ua_params["userAgentMetadata"]["fullVersion"] == "158.0.8127.108"
    metrics = root.send.Emulation.setDeviceMetricsOverride.await_args.kwargs["params"]
    assert (metrics["width"], metrics["height"]) == (1920, 1080)
    assert (metrics["screenWidth"], metrics["screenHeight"]) == (1920, 1200)
    window_bounds = root.send.Browser.setWindowBounds.await_args.kwargs["params"]["bounds"]
    assert (window_bounds["width"], window_bounds["height"]) == (1920, 1140)
    assert window_bounds["windowState"] == "normal"


@pytest.mark.asyncio
async def test_prepare_navigation_tab_applies_stealth_to_a_new_tab(monkeypatch):
    session = _session(headless=True)
    cdp_client = MagicMock()
    cdp_client.send.Emulation.setDeviceMetricsOverride = AsyncMock()
    cdp_session = MagicMock(session_id="new-session", target_id="new-target", cdp_client=cdp_client)
    session._cdp_client_root = cdp_session.cdp_client
    object.__setattr__(session, "_marked_navigation", MagicMock(return_value=object()))
    object.__setattr__(session, "_check_navigation_owner", MagicMock())
    object.__setattr__(session, "get_or_create_cdp_session", AsyncMock(return_value=cdp_session))
    object.__setattr__(session, "_apply_stealth", AsyncMock())
    session._tab_registry = MagicMock()

    event = MagicMock(target_id="new-target", url="about:blank")
    await session._prepare_navigation_tab(event)

    session._apply_stealth.assert_awaited_once_with(session._cdp_client_root, "new-session", "new-target")


def test_profile_stealth_enabled_matches_session_switch(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_STEALTH", raising=False)
    assert BrowserProfile(headless=True).stealth_enabled() is True
    assert BrowserProfile(headless=False).stealth_enabled() is False
    assert BrowserProfile(headless=False, stealth_mode=True).stealth_enabled() is True
    monkeypatch.setenv("OPENBROWSER_STEALTH", "off")
    assert BrowserProfile(headless=True, stealth_mode=True).stealth_enabled() is False


def test_launch_user_agent_covers_worker_scopes(monkeypatch):
    from openbrowser.browser import chrome_args

    monkeypatch.setattr(chrome_args, "chrome_version_from_executable", lambda path: "158.0.8127.108")
    args = chrome_args.with_stealth_user_agent(
        ["--headless=new"],
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
    assert len(args) == 2
    assert args[1].startswith("--user-agent=Mozilla/5.0 (")
    assert "Chrome/158.0.0.0" in args[1]
    assert "HeadlessChrome" not in args[1]


def test_launch_user_agent_uses_a_provided_version_without_probing(monkeypatch):
    from openbrowser.browser import chrome_args

    monkeypatch.setattr(
        chrome_args,
        "chrome_version_from_executable",
        lambda path: pytest.fail("version override must skip the browser probe"),
    )
    args = chrome_args.with_stealth_user_agent(
        ["--headless=new"],
        "/fake/chrome",
        version="158.0.8127.108",
    )
    assert args[1].startswith("--user-agent=Mozilla/5.0 (")
    assert "Chrome/158.0.0.0" in args[1]
    assert chrome_args.stealth_user_agent("/fake/chrome", version="158.0.8127.108") == args[1].split("=", 1)[1]


def test_launch_user_agent_respects_an_explicit_value(monkeypatch):
    from openbrowser.browser import chrome_args

    monkeypatch.setattr(chrome_args, "chrome_version_from_executable", lambda path: "158.0.8127.108")
    args = ["--headless=new", "--user-agent=Custom/1"]
    assert (
        chrome_args.with_stealth_user_agent(
            args,
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        )
        == args
    )


def test_headless_gpu_defaults_on_macos_stealth(monkeypatch):
    import sys

    from openbrowser.browser.chrome_args import headless_gpu_args

    monkeypatch.delenv("OPENBROWSER_HEADLESS_GPU", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert headless_gpu_args(stealth=True) == []
    assert headless_gpu_args(stealth=False) == ["--disable-gpu"]
    monkeypatch.setenv("OPENBROWSER_HEADLESS_GPU", "0")
    assert headless_gpu_args(stealth=True) == ["--disable-gpu"]


def test_linux_stealth_enables_software_webgl(monkeypatch):
    from openbrowser.browser.chrome_args import headless_gpu_args

    monkeypatch.delenv("OPENBROWSER_HEADLESS_GPU", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert headless_gpu_args(stealth=True) == ["--disable-gpu", "--enable-unsafe-swiftshader"]
    monkeypatch.setenv("OPENBROWSER_HEADLESS_GPU", "1")
    assert headless_gpu_args(stealth=True) == ["--enable-unsafe-swiftshader"]
    monkeypatch.setenv("OPENBROWSER_HEADLESS_GPU", "0")
    assert headless_gpu_args(stealth=True) == ["--disable-gpu", "--enable-unsafe-swiftshader"]
    assert headless_gpu_args(stealth=False) == ["--disable-gpu"]


def test_build_stealth_metadata_preserves_high_entropy_full_version():
    high = {
        "uaFullVersion": "158.0.8127.108",
        "fullVersionList": [
            {"brand": "Chromium", "version": "158.0.8127.108"},
            {"brand": "Not.A/Brand", "version": "24.0.0.0"},
            {"brand": "Google Chrome", "version": "158.0.8127.108"},
        ],
        "platformVersion": "26.6.0",
        "architecture": "arm",
        "bitness": "64",
    }
    metadata = BrowserSession._build_stealth_metadata(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36",
        high,
    )
    assert metadata is not None
    assert metadata["fullVersion"] == "158.0.8127.108"
    assert metadata["fullVersionList"][0]["version"] == "158.0.8127.108"
    assert metadata["platformVersion"] == "26.6.0"
    assert metadata["architecture"] == "arm"


@pytest.mark.asyncio
async def test_apply_stealth_preserves_high_entropy_full_version():
    session = _session(headless=True)
    root = MagicMock()
    root.send.Runtime.evaluate = AsyncMock(
        side_effect=[
            {"result": {"value": "Mozilla/5.0 HeadlessChrome/158.0.8127.108 Safari/537.36"}},
            {
                "result": {
                    "value": {
                        "uaFullVersion": "158.0.8127.108",
                        "fullVersionList": [
                            {"brand": "Chromium", "version": "158.0.8127.108"},
                            {"brand": "Not.A/Brand", "version": "24.0.0.0"},
                            {"brand": "Google Chrome", "version": "158.0.8127.108"},
                        ],
                        "platformVersion": "26.6.0",
                        "architecture": "arm",
                        "bitness": "64",
                    }
                }
            },
        ]
    )
    root.send.Browser.getVersion = AsyncMock(return_value={"product": "Chrome/158.0.8127.108"})
    root.send.Browser.getWindowForTarget = AsyncMock(return_value={"windowId": 7})
    root.send.Browser.setWindowBounds = AsyncMock()
    root.send.Emulation.setUserAgentOverride = AsyncMock()
    root.send.Emulation.setDeviceMetricsOverride = AsyncMock()

    await session._apply_stealth(root, "session-id", "target-id")

    metadata = root.send.Emulation.setUserAgentOverride.await_args.kwargs["params"]["userAgentMetadata"]
    assert metadata["fullVersion"] == "158.0.8127.108"
    assert metadata["fullVersionList"][0]["version"] == "158.0.8127.108"
    assert metadata["platformVersion"] == "26.6.0"


def _stealth_root(permission: dict) -> MagicMock:
    root = MagicMock()
    root.send.Runtime.evaluate = AsyncMock(
        side_effect=[
            {"result": {"value": "Mozilla/5.0 HeadlessChrome/158.0.8127.108 Safari/537.36"}},
            {
                "result": {
                    "value": {
                        "uaFullVersion": "158.0.8127.108",
                        "fullVersionList": [
                            {"brand": "Chromium", "version": "158.0.8127.108"},
                            {"brand": "Not.A/Brand", "version": "24.0.0.0"},
                            {"brand": "Google Chrome", "version": "158.0.8127.108"},
                        ],
                        "platformVersion": "26.6.0",
                        "architecture": "arm",
                        "bitness": "64",
                    }
                }
            },
            {"result": {"value": permission}},
        ]
    )
    root.send.Browser.getVersion = AsyncMock(return_value={"product": "Chrome/158.0.8127.108"})
    root.send.Browser.getWindowForTarget = AsyncMock(return_value={"windowId": 7})
    root.send.Browser.setWindowBounds = AsyncMock()
    root.send.Browser.setPermission = AsyncMock()
    root.send.Emulation.setUserAgentOverride = AsyncMock()
    root.send.Emulation.setDeviceMetricsOverride = AsyncMock()
    return root


@pytest.mark.asyncio
async def test_apply_stealth_restores_denied_notification_permission():
    session = _session(headless=True)
    root = _stealth_root({"notification": "denied", "state": "denied"})

    await session._apply_stealth(root, "session-id", "target-id")

    root.send.Browser.setPermission.assert_awaited_once_with(
        params={"permission": {"name": "notifications"}, "setting": "prompt"}
    )


@pytest.mark.asyncio
async def test_apply_stealth_preserves_granted_notification_permission():
    session = _session(headless=True)
    root = _stealth_root({"notification": "granted", "state": "granted"})

    await session._apply_stealth(root, "session-id", "target-id")

    root.send.Browser.setPermission.assert_not_awaited()


@pytest.mark.asyncio
async def test_prepare_stealth_permission_sets_origin_prompt():
    session = _session(headless=True)
    root = MagicMock()
    root.send.Browser.setPermission = AsyncMock()
    session._cdp_client_root = root

    await session._prepare_stealth_permission_for_url("https://example.com/path?q=1")

    root.send.Browser.setPermission.assert_awaited_once_with(
        params={
            "permission": {"name": "notifications"},
            "setting": "prompt",
            "origin": "https://example.com",
        }
    )


@pytest.mark.asyncio
async def test_prepare_stealth_permission_skips_non_http_and_opt_out(monkeypatch):
    session = _session(headless=True)
    root = MagicMock()
    root.send.Browser.setPermission = AsyncMock()
    session._cdp_client_root = root

    await session._prepare_stealth_permission_for_url("about:blank")
    root.send.Browser.setPermission.assert_not_awaited()

    monkeypatch.setenv("OPENBROWSER_STEALTH_NOTIFICATIONS", "0")
    await session._prepare_stealth_permission_for_url("https://example.com/")
    root.send.Browser.setPermission.assert_not_awaited()


def test_without_stealth_unsafe_features_matrix_keeps_safe_features():
    from itertools import product

    from openbrowser.browser.chrome_args import (
        CHROME_STEALTH_UNSAFE_FEATURES,
        without_stealth_unsafe_features,
    )

    def broken(args):
        return [arg for arg in args if not arg.startswith("--disable-features=")]

    safe = ("Alpha", "Beta", "Translate")
    for mask in product((False, True), repeat=len(safe) + len(CHROME_STEALTH_UNSAFE_FEATURES)):
        features = [
            feature for feature, present in zip(safe + CHROME_STEALTH_UNSAFE_FEATURES, mask, strict=True) if present
        ]
        args = [f"--disable-features={','.join(features)}", "--no-first-run"]
        result = without_stealth_unsafe_features(args)
        disabled = {
            feature
            for argument in result
            if argument.startswith("--disable-features=")
            for feature in argument.split("=", 1)[1].split(",")
        }
        assert not (disabled & set(CHROME_STEALTH_UNSAFE_FEATURES))
        assert disabled == set(features) - set(CHROME_STEALTH_UNSAFE_FEATURES)
        assert "--no-first-run" in result
        if set(features) - set(CHROME_STEALTH_UNSAFE_FEATURES):
            assert result != broken(args)


def test_build_stealth_metadata_uses_chrome_159_grease_tuple():
    ua = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    )
    metadata = BrowserSession._build_stealth_metadata(ua)
    assert metadata is not None
    assert metadata["brands"] == [
        {"brand": "Google Chrome", "version": "159"},
        {"brand": "Not/A)Brand", "version": "8"},
        {"brand": "Chromium", "version": "159"},
    ]
    assert metadata["fullVersionList"] == [
        {"brand": "Google Chrome", "version": "159.0.0.0"},
        {"brand": "Not/A)Brand", "version": "8.0.0.0"},
        {"brand": "Chromium", "version": "159.0.0.0"},
    ]


def test_build_stealth_metadata_preserves_real_brand_order_and_grease():
    high = {
        "uaFullVersion": "159.0.8154.113",
        "brands": [
            {"brand": "Google Chrome", "version": "159"},
            {"brand": "Not/A)Brand", "version": "8"},
            {"brand": "Chromium", "version": "159"},
        ],
        "fullVersionList": [
            {"brand": "Google Chrome", "version": "159.0.8154.113"},
            {"brand": "Not/A)Brand", "version": "8.0.0.0"},
            {"brand": "Chromium", "version": "159.0.8154.113"},
        ],
    }
    metadata = BrowserSession._build_stealth_metadata(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
        high,
    )
    assert metadata is not None
    assert metadata["brands"] == high["brands"]
    assert metadata["fullVersionList"] == high["fullVersionList"]


def test_build_stealth_metadata_drops_headless_brands_from_real_payload():
    high = {
        "uaFullVersion": "159.0.8154.113",
        "brands": [
            {"brand": "HeadlessChrome", "version": "159"},
            {"brand": "Google Chrome", "version": "159"},
        ],
        "fullVersionList": [
            {"brand": "HeadlessChrome", "version": "159.0.8154.113"},
            {"brand": "Google Chrome", "version": "159.0.8154.113"},
        ],
    }
    metadata = BrowserSession._build_stealth_metadata(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
        high,
    )
    assert metadata is not None
    assert "HeadlessChrome" not in str(metadata)
    assert metadata["brands"] == [{"brand": "Google Chrome", "version": "159"}]


@pytest.mark.parametrize("major", range(120, 181))
def test_chrome_brand_lists_are_internally_consistent(major: int):
    from openbrowser.browser.stealth import chrome_brand_version_lists

    full_version = f"{major}.0.8000.100"
    low, full = chrome_brand_version_lists(major, full_version)
    assert len(low) == len(full) == 3
    assert [item["brand"] for item in low] == [item["brand"] for item in full]
    assert all("Headless" not in item["brand"] for item in low + full)
    for low_item, full_item in zip(low, full, strict=True):
        assert low_item["version"] == full_item["version"].split(".")[0]


def test_build_stealth_metadata_rebuilds_brands_from_the_full_list_on_mismatch():
    high = {
        "uaFullVersion": "159.0.8154.113",
        "brands": [
            {"brand": "Chromium", "version": "159"},
            {"brand": "Google Chrome", "version": "159"},
        ],
        "fullVersionList": [
            {"brand": "Google Chrome", "version": "159.0.8154.113"},
            {"brand": "Not/A)Brand", "version": "8.0.0.0"},
            {"brand": "Chromium", "version": "159.0.8154.113"},
        ],
    }
    metadata = BrowserSession._build_stealth_metadata(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
        high,
    )
    assert metadata is not None
    assert metadata["brands"] == [
        {"brand": "Google Chrome", "version": "159"},
        {"brand": "Not/A)Brand", "version": "8"},
        {"brand": "Chromium", "version": "159"},
    ]


@pytest.mark.asyncio
async def test_apply_stealth_enables_focus_emulation_headless(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    session = _session(headless=True)
    root = MagicMock()
    root.send.Runtime.evaluate = AsyncMock(
        return_value={"result": {"value": "Mozilla/5.0 HeadlessChrome/158.0.8127.108 Safari/537.36"}}
    )
    root.send.Browser.getWindowForTarget = AsyncMock(return_value={"windowId": 7})
    root.send.Browser.setWindowBounds = AsyncMock()
    root.send.Emulation.setUserAgentOverride = AsyncMock()
    root.send.Emulation.setDeviceMetricsOverride = AsyncMock()
    root.send.Emulation.setFocusEmulationEnabled = AsyncMock()

    await session._apply_stealth(root, "session-id", "target-id")

    call = root.send.Emulation.setFocusEmulationEnabled.await_args
    assert call.kwargs["params"] == {"enabled": True}
    assert call.kwargs["session_id"] == "session-id"


@pytest.mark.asyncio
async def test_apply_stealth_skips_focus_emulation_headed(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    session = _session(headless=False, stealth_mode=True)
    root = MagicMock()
    root.send.Runtime.evaluate = AsyncMock(
        return_value={"result": {"value": "Mozilla/5.0 Chrome/158.0.8127.108 Safari/537.36"}}
    )
    root.send.Browser.getWindowForTarget = AsyncMock(return_value={"windowId": 7})
    root.send.Browser.setWindowBounds = AsyncMock()
    root.send.Emulation.setUserAgentOverride = AsyncMock()
    root.send.Emulation.setDeviceMetricsOverride = AsyncMock()
    root.send.Emulation.setFocusEmulationEnabled = AsyncMock()

    await session._apply_stealth(root, "session-id", "target-id")

    root.send.Emulation.setFocusEmulationEnabled.assert_not_awaited()
