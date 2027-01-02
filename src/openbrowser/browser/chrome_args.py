"""Pure-Python Chromium launch flag constants and argument normalization.

Kept free of Pydantic and browser session imports so early local browser launch
and ``BrowserProfile.get_args()`` share the exact same flag definitions.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path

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
    # Playwright 1.5x startup wins: skip startup network work that no page needs.
    "NetworkTimeServiceQuerying",
    "AimEnabled",
    "PreconnectToSearch",
    "AvoidCorsURLLoaderRestartOnRedirect",
    "TcpPortRandomizationWin",
    "msForceBrowserSignIn",
    "msEdgeUpdateLaunchServicesPreferredVersion",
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
    "--optimization-guide-performance-class=8",
    "--disable-stack-profiler",
    "--no-first-run",
    "--no-service-autorun",
    "--export-tagged-pdf",
    "--disable-search-engine-choice-screen",
    "--unsafely-disable-devtools-self-xss-warnings",
    "--enable-features=NetworkService,NetworkServiceInProcess,SkipListAccountsWithoutGaiaCookies",
    "--enable-network-information-downlink-max",
    "--test-type=gpu",
    "--disable-sync",
    "--allow-legacy-extension-manifests",
    "--allow-pre-commit-input",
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

# These are automation defaults, not normal Chrome behavior. Rebrowser detects
# both: pages can open popups without a user gesture, and more than 200 rapid
# history.replaceState calls are accepted inside the throttling window. Drop
# them from the generated defaults when stealth is active, while still honoring
# an explicit user-provided copy in BrowserProfile.args.
CHROME_STEALTH_UNSAFE_DEFAULT_ARGS = (
    "--disable-ipc-flooding-protection",
    "--disable-popup-blocking",
)

# Disabling third-party storage partitioning is a headless automation signal.
# Keep the feature enabled in stealth defaults so a cross-site iframe receives
# the same partitioned storage boundary as a normal Chrome profile.
CHROME_STEALTH_UNSAFE_FEATURES = ("ThirdPartyStoragePartitioning",)


def without_stealth_unsafe_defaults(args: list[str]) -> list[str]:
    """Return launch defaults without the automation-only bot signals."""
    unsafe = set(CHROME_STEALTH_UNSAFE_DEFAULT_ARGS)
    return [arg for arg in args if arg not in unsafe]


def without_stealth_unsafe_features(args: list[str]) -> list[str]:
    """Remove automation-only feature disables from generated defaults."""
    unsafe = set(CHROME_STEALTH_UNSAFE_FEATURES)
    result: list[str] = []
    for arg in args:
        if not arg.startswith("--disable-features="):
            result.append(arg)
            continue
        features = [feature for feature in arg.split("=", 1)[1].split(",") if feature and feature not in unsafe]
        if features:
            result.append(f"--disable-features={','.join(features)}")
    return result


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


def headless_gpu_args(env: Mapping[str, str] | None = None, *, stealth: bool = False) -> list[str]:
    """Return headless GPU and software WebGL flags, honoring OPENBROWSER_HEADLESS_GPU.

    Stealth mode keeps the GPU enabled on macOS, where Metal gives a real WebGL
    fingerprint at roughly +15 to 30 MiB RSS and no startup cost. Linux stays
    disabled unless the operator opts in, because containers often have no GPU.
    """
    import sys

    values = os.environ if env is None else env
    override = str(values.get("OPENBROWSER_HEADLESS_GPU", "")).strip().lower()

    def software_webgl() -> list[str]:
        # Chrome 137+ blocks the automatic SwiftShader fallback. Without this
        # flag Linux headless has no WebGL context at all, which is a stronger
        # automation signal than a software renderer. The flag only permits the
        # fallback; a real GPU still wins.
        if stealth and sys.platform.startswith("linux"):
            return ["--enable-unsafe-swiftshader"]
        return []

    if override in ("1", "true", "yes", "on"):
        return [*software_webgl()]
    if override in ("0", "false", "no", "off"):
        return ["--disable-gpu", *software_webgl()]
    if stealth and sys.platform == "darwin":
        return []
    return ["--disable-gpu", *software_webgl()]


_VERSION_CACHE: dict[tuple[str, int], str | None] = {}


def chrome_version_from_executable(executable_path: str) -> str | None:
    """Return the Chrome/Chromium version without paying a subprocess cost on macOS.

    macOS app bundles expose the version in Info.plist. Other installs are asked
    for ``--version`` once per executable inode and cached. A missing or
    unreadable executable returns None so the caller keeps the existing path.
    """
    import re
    import subprocess
    import sys
    from pathlib import Path

    path = Path(executable_path)
    try:
        stat = path.stat()
        cache_key = (str(path.resolve()), stat.st_mtime_ns)
    except OSError:
        cache_key = (str(path), 0)
    if cache_key in _VERSION_CACHE:
        return _VERSION_CACHE[cache_key]

    version: str | None = None
    if sys.platform == "darwin":
        for parent in path.parents:
            if parent.suffix != ".app":
                continue
            info = parent / "Contents" / "Info.plist"
            if not info.is_file():
                break
            try:
                import plistlib

                with info.open("rb") as handle:
                    data = plistlib.load(handle)
                value = data.get("CFBundleShortVersionString")
                if isinstance(value, str) and value.strip():
                    version = value.strip()
            except Exception:
                pass
            break

    if version is None:
        try:
            proc = subprocess.run(
                [str(path), "--version"],
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            proc = None
        if proc is not None:
            match = re.search(
                r"(?:Chrome|Chromium|HeadlessChrome)(?: for Testing)?[ /](\d+(?:\.\d+){1,3})",
                f"{proc.stdout}\n{proc.stderr}",
            )
            if match:
                version = match.group(1)

    _VERSION_CACHE[cache_key] = version
    return version


def stealth_user_agent(executable_path: str | None, *, version: str | None = None) -> str | None:
    """Build a launch-level UA that covers SharedWorker and ServiceWorker scopes.

    Per-target CDP overrides normalize the page and dedicated workers but not
    SharedWorker or ServiceWorker globals. A launch-level --user-agent applies
    to every renderer and worker type, so the same normalized string is used
    everywhere. Returns None when the version cannot be read. A caller that
    already resolved the executable version passes it as ``version`` so the
    helper does not probe the browser again.
    """
    if not executable_path:
        return None
    resolved = version if version else chrome_version_from_executable(executable_path)
    if not resolved:
        return None
    import platform
    import sys

    if sys.platform == "darwin":
        platform_token = "Macintosh; Intel Mac OS X 10_15_7"
    elif sys.platform.startswith("win"):
        platform_token = "Windows NT 10.0; Win64; x64"
    else:
        machine = platform.machine().lower()
        arch = "aarch64" if machine in ("arm64", "aarch64") else "x86_64"
        platform_token = f"X11; Linux {arch}"
    major = resolved.split(".", 1)[0]
    ua_version = f"{major}.0.0.0" if major.isdigit() else resolved
    return f"Mozilla/5.0 ({platform_token}) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{ua_version} Safari/537.36"


def with_stealth_user_agent(
    args: list[str], executable_path: str | None, *, version: str | None = None
) -> list[str]:
    """Append one launch-level UA when stealth is enabled and none is set."""
    if any(arg.startswith("--user-agent=") for arg in args):
        return args
    user_agent = stealth_user_agent(executable_path, version=version)
    if not user_agent:
        return args
    return [*args, f"--user-agent={user_agent}"]


def stealth_enabled(profile_stealth_mode: bool | None, headless: bool, env: Mapping[str, str] | None = None) -> bool:
    """Resolve the stealth switch consistently for profile, prelaunch, and watchdog."""
    values = os.environ if env is None else env
    override = str(values.get("OPENBROWSER_STEALTH", "")).strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    if profile_stealth_mode is not None:
        return bool(profile_stealth_mode)
    return bool(headless)


def startup_preferences_allow_blank_page(
    user_data_dir: str | Path,
    profile_directory: str = "Default",
) -> bool:
    """Return True when a non-pristine profile cannot restore startup tabs.

    Chrome opens the positional ``about:blank`` instead of ``chrome://newtab``,
    which saves roughly 90 ms of WebUI startup and avoids the cross-process
    swap. That is only safe while the profile does not ask Chrome to restore a
    previous session or a startup URL list.
    """
    profile_root = Path(user_data_dir)
    if profile_root.is_symlink():
        return False
    preferences = profile_root / (profile_directory or "Default") / "Preferences"
    try:
        info = preferences.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_size > 4 * 1024 * 1024:
        return False
    try:
        data = json.loads(preferences.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    session = data.get("session") if isinstance(data, dict) else None
    if not isinstance(session, dict):
        return True
    if session.get("startup_urls"):
        return False
    restore = session.get("restore_on_startup")
    # 0/default and 5 both open the new tab page. 1 restores the last session
    # and 4 opens a configured URL list. Unknown values stay conservative.
    return restore is None or restore in (0, 5)
