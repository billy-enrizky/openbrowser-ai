"""Pure-Python Chromium launch flag constants and argument normalization.

Kept free of Pydantic and browser session imports so early local browser launch
and ``BrowserProfile.get_args()`` share the exact same flag definitions.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

CHROME_DEBUG_PORT = 9242  # use a non-default port to avoid conflicts with other tools / devs using 9222
DOMAIN_OPTIMIZATION_THRESHOLD = 100  # Convert domain lists to sets for O(1) lookup when >= this size

CHROME_DISABLED_COMPONENTS = [
    # Playwright defaults: https://github.com/microsoft/playwright/blob/41008eeddd020e2dee1c540f7c0cdfa337e99637/packages/playwright-core/src/server/chromium/chromiumSwitches.ts#L76
    # See https:#github.com/microsoft/playwright/pull/10380
    "AcceptCHFrame",
    # See https:#github.com/microsoft/playwright/pull/10679
    "AutoExpandDetailsElement",
    # See https:#github.com/microsoft/playwright/issues/14047
    "AvoidUnnecessaryBeforeUnloadCheckSync",
    # See https:#github.com/microsoft/playwright/pull/12992
    "CertificateTransparencyComponentUpdater",
    "DestroyProfileOnBrowserClose",
    # See https:#github.com/microsoft/playwright/pull/13854
    "DialMediaRouteProvider",
    # Disabled in https:#chromium-review.googlesource.com/c/chromium/src/+/6265903.
    "ExtensionManifestV2Disabled",
    "GlobalMediaControls",
    # See https:#github.com/microsoft/playwright/pull/27605
    "HttpsUpgrades",
    "ImprovedCookieControls",
    "LazyFrameLoading",
    # Hides the Lens feature in the URL address bar. Its not working in unofficial builds.
    "LensOverlay",
    # See https:#github.com/microsoft/playwright/pull/8162
    "MediaRouter",
    # See https:#github.com/microsoft/playwright/issues/28023
    "PaintHolding",
    # See https:#github.com/microsoft/playwright/issues/32230
    "ThirdPartyStoragePartitioning",
    # See https://github.com/microsoft/playwright/issues/16126
    "Translate",
    # Added by us:
    "AutomationControlled",
    "BackForwardCache",
    "OptimizationHints",
    "ProcessPerSiteUpToMainFrameThreshold",
    "InterestFeedContentSuggestions",
    "CalculateNativeWinOcclusion",
    "HeavyAdPrivacyMitigations",
    "PrivacySandboxSettings4",
    "AutofillServerCommunication",
    "CrashReporting",
    "OverscrollHistoryNavigation",
    "InfiniteSessionRestore",
    "ExtensionDisableUnsupportedDeveloper",
    "ExtensionManifestV2Unsupported",
]

CHROME_HEADLESS_ARGS = [
    "--headless=new",
]

CHROME_HEADLESS_DISABLED_FEATURES = [
    # Headless sessions do not present the WebUI omnibox popup. Chromium falls
    # back to the native OmniboxPopupViewViews, so the unused top-chrome WebUI
    # renderer is not created. Set OPENBROWSER_HEADLESS_WEBUI_OMNIBOX=1 to keep
    # the WebUI popup in headless launches.
    "WebUIOmniboxPopup",
]

CHROME_MACOS_ARGS = [
    "--use-mock-keychain",
]

CHROME_NO_SANDBOX_ARGS = [
    "--no-sandbox",
    "--disable-gpu-sandbox",
    "--disable-setuid-sandbox",
]

CHROME_CONTAINER_RESOURCE_ARGS = [
    "--disable-dev-shm-usage",
    "--no-xshm",
    "--no-zygote",
]

CHROME_DOCKER_ARGS = [
    *CHROME_NO_SANDBOX_ARGS,
    *CHROME_CONTAINER_RESOURCE_ARGS,
]

CHROME_DISABLE_SECURITY_ARGS = [
    "--disable-site-isolation-trials",
    "--disable-web-security",
    "--disable-features=IsolateOrigins,site-per-process",
    "--allow-running-insecure-content",
    "--ignore-certificate-errors",
    "--ignore-ssl-errors",
    "--ignore-certificate-errors-spki-list",
]

CHROME_DETERMINISTIC_RENDERING_ARGS = [
    "--deterministic-mode",
    "--js-flags=--random-seed=1157259159",
    "--force-device-scale-factor=2",
    "--enable-webgl",
    "--font-render-hinting=none",
    "--force-color-profile=srgb",
]

CHROME_LIGHTWEIGHT_ARGS = [
    "--blink-settings=imagesEnabled=false",
    "--disable-remote-fonts",
    "--disable-gpu",
    "--disable-accelerated-2d-canvas",
    "--disable-accelerated-video-decode",
    "--mute-audio",
    "--autoplay-policy=user-gesture-required",
]

CHROME_DEFAULT_ARGS = [
    "--disable-field-trial-config",
    "--disable-background-networking",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-back-forward-cache",
    "--disable-breakpad",
    "--disable-client-side-phishing-detection",
    "--disable-component-extensions-with-background-pages",
    "--disable-component-update",
    "--no-default-browser-check",
    "--disable-dev-shm-usage",
    "--disable-hang-monitor",
    "--disable-ipc-flooding-protection",
    "--disable-popup-blocking",
    "--disable-prompt-on-repost",
    "--disable-renderer-backgrounding",
    "--metrics-recording-only",
    "--no-first-run",
    "--no-service-autorun",
    "--export-tagged-pdf",
    "--disable-search-engine-choice-screen",
    "--unsafely-disable-devtools-self-xss-warnings",
    "--enable-features=NetworkService,NetworkServiceInProcess",
    "--enable-network-information-downlink-max",
    "--test-type=gpu",
    "--disable-sync",
    "--allow-legacy-extension-manifests",
    "--allow-pre-commit-input",
    "--disable-blink-features=AutomationControlled",
    "--install-autogenerated-theme=0,0,0",
    "--log-level=2",
    "--disable-focus-on-load",
    "--disable-window-activation",
    "--generate-pdf-document-outline",
    "--no-pings",
    "--ash-no-nudges",
    "--disable-infobars",
    '--simulate-outdated-no-au="Tue, 31 Dec 2099 23:59:59 GMT"',
    "--hide-crash-restore-bubble",
    "--suppress-message-center-popups",
    "--disable-domain-reliability",
    "--disable-datasaver-prompt",
    "--disable-speech-synthesis-api",
    "--disable-speech-api",
    "--disable-print-preview",
    "--safebrowsing-disable-auto-update",
    "--disable-external-intent-requests",
    "--disable-desktop-notifications",
    "--noerrdialogs",
    "--silent-debugger-extension-api",
    "--disable-extensions-http-throttling",
    "--extensions-on-chrome-urls",
    "--disable-default-apps",
    f"--disable-features={','.join(CHROME_DISABLED_COMPONENTS)}",
]


def args_as_dict(args: list[str]) -> dict[str, str]:
    """Return launch CLI args as a deduplicated key->value mapping."""
    args_dict: dict[str, str] = {}
    for arg in args:
        key, value, *_ = [*arg.split("=", 1), "", "", ""]
        args_dict[key.strip().lstrip("-")] = value.strip()
    return args_dict


def args_as_list(args: dict[str, str]) -> list[str]:
    """Convert a normalized arg mapping back into Chrome CLI flags."""
    return [f"--{key.lstrip('-')}={value}" if value else f"--{key.lstrip('-')}" for key, value in args.items()]


def merge_and_dedupe_chrome_args(pre_conversion_args: list[str]) -> list[str]:
    """Merge --disable-features flags and deduplicate remaining Chrome args."""
    disable_features_values: list[str] = []
    non_disable_features_args: list[str] = []

    for arg in pre_conversion_args:
        if arg.startswith("--disable-features="):
            features = arg.split("=", 1)[1]
            disable_features_values.extend(features.split(","))
        else:
            non_disable_features_args.append(arg)

    if disable_features_values:
        unique_features: list[str] = []
        seen: set[str] = set()
        for feature in disable_features_values:
            feature = feature.strip()
            if feature and feature not in seen:
                unique_features.append(feature)
                seen.add(feature)
        non_disable_features_args.append(f"--disable-features={','.join(unique_features)}")

    return args_as_list(args_as_dict(non_disable_features_args))


def headless_disabled_feature_args(env: Mapping[str, str] | None = None) -> list[str]:
    """Return headless-only --disable-features args, honoring the opt-out."""
    values = os.environ if env is None else env
    override = str(values.get("OPENBROWSER_HEADLESS_WEBUI_OMNIBOX", "")).strip().lower()
    if override in ("1", "true", "yes"):
        return []
    return [f"--disable-features={','.join(CHROME_HEADLESS_DISABLED_FEATURES)}"]


def headless_gpu_args(env: Mapping[str, str] | None = None) -> list[str]:
    """Return headless GPU flags, honoring OPENBROWSER_HEADLESS_GPU=1."""
    values = os.environ if env is None else env
    override = str(values.get("OPENBROWSER_HEADLESS_GPU", "")).strip().lower()
    if override in ("1", "true", "yes", "on"):
        return []
    return ["--disable-gpu"]
