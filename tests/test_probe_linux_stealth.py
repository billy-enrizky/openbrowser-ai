"""The Linux stealth probe fails only on core automation invariants."""

from __future__ import annotations

from scripts.ci.probe_linux_stealth import RENDERER_PROFILES, renderer_override_script, summarize


def _fingerprint(**overrides):
    value = {
        "ua": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
        "webdriver": False,
        "webglVendor": "Google Inc. (Google)",
        "webglRenderer": "ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device), SwiftShader driver)",
        "brands": [
            {"brand": "Google Chrome", "version": "159"},
            {"brand": "Not/A)Brand", "version": "8"},
            {"brand": "Chromium", "version": "159"},
        ],
        "high": {
            "fullVersionList": [
                {"brand": "Google Chrome", "version": "159.0.8154.59"},
                {"brand": "Not/A)Brand", "version": "8.0.0.0"},
                {"brand": "Chromium", "version": "159.0.8154.59"},
            ]
        },
    }
    value.update(overrides)
    return value


def test_clean_fingerprint_passes():
    result = summarize(_fingerprint())
    assert result["passed"] is True
    assert all(result["checks"].values())


def test_headless_ua_fails():
    result = summarize(_fingerprint(ua="Mozilla/5.0 HeadlessChrome/159.0.0.0"))
    assert result["checks"]["ua_not_headless"] is False
    assert result["passed"] is False


def test_webdriver_true_fails():
    result = summarize(_fingerprint(webdriver=True))
    assert result["checks"]["webdriver_false"] is False
    assert result["passed"] is False


def test_brand_mismatch_fails():
    result = summarize(
        _fingerprint(brands=[{"brand": "Chromium", "version": "159"}, {"brand": "Google Chrome", "version": "159"}])
    )
    assert result["checks"]["brand_strings_match"] is False
    assert result["passed"] is False


def test_headless_brand_fails():
    result = summarize(
        _fingerprint(
            brands=[{"brand": "HeadlessChrome", "version": "159"}],
            high={"fullVersionList": [{"brand": "HeadlessChrome", "version": "159.0.8154.59"}]},
        )
    )
    assert result["checks"]["no_headless_brand"] is False
    assert result["passed"] is False


def test_missing_webgl_fails():
    result = summarize(_fingerprint(webglVendor="", webglRenderer=""))
    assert result["checks"]["webgl_present"] is False
    assert result["passed"] is False


def test_native_renderer_has_no_override_script():
    assert renderer_override_script("native") == ""


def test_renderer_profiles_patch_vendor_and_renderer():
    for profile in ("intel", "amd", "nvidia"):
        script = renderer_override_script(profile)
        assert RENDERER_PROFILES[profile]["vendor"] in script
        assert RENDERER_PROFILES[profile]["renderer"] in script
        assert "WebGL2RenderingContext.prototype.getParameter = patched" in script
        assert "function getParameter() { [native code] }" in script
        assert "__obWebglProbe" in script


def test_renderer_profile_names_are_stable():
    assert set(RENDERER_PROFILES) == {"native", "intel", "amd", "nvidia"}
