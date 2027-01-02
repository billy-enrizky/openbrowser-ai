"""Focused tests for the native launch-spec emitter helpers."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from benchmarks.interactive.adapters import native_spec
from benchmarks.interactive.adapters.native_spec import (
    NativeSpecError,
    canonical_sha256,
    emit_mcp_spec,
    emit_native_spec,
    spec_sha256,
    verify_spec_file,
)
from openbrowser.browser import chrome_args


def test_canonical_vectors_match_the_rust_implementation() -> None:
    # Vectors are copied from src/openbrowser/native_client/rust/src/canonical.rs tests.
    assert (
        canonical_sha256({"b": 1, "a": [True, None, "x"]}) == hashlib.sha256(b'{"a":[true,null,"x"],"b":1}').hexdigest()
    )
    assert canonical_sha256({"k": "\u00e9\n\x01"}) == hashlib.sha256(b'{"k":"\\u00e9\\n\\u0001"}').hexdigest()
    assert canonical_sha256("\U0001f600") == hashlib.sha256(b'"\\ud83d\\ude00"').hexdigest()


def test_spec_digest_ignores_only_the_digest_field() -> None:
    spec = {"schema": "s", "argv": ["--a"], "blank_page": True, "spec_sha256": "x" * 64}
    expected = canonical_sha256({"schema": "s", "argv": ["--a"], "blank_page": True})
    assert spec_sha256(spec) == expected


def test_verify_spec_file_accepts_a_matching_declaration(tmp_path) -> None:
    spec = {"schema": "s", "argv": ["--a"], "blank_page": False}
    spec["spec_sha256"] = spec_sha256(spec)
    path = tmp_path / "native-spec.json"
    path.write_text(json.dumps(spec))
    result = verify_spec_file(path)
    assert result["verified"] is True
    assert result["sha256"] == spec["spec_sha256"]


def test_verify_spec_file_rejects_tampering(tmp_path) -> None:
    spec = {"schema": "s", "argv": ["--a"], "blank_page": False}
    spec["spec_sha256"] = spec_sha256(spec)
    spec["argv"] = ["--b"]
    path = tmp_path / "native-spec.json"
    path.write_text(json.dumps(spec))
    result = verify_spec_file(path)
    assert result["verified"] is False
    assert result["declared_sha256"] != result["sha256"]


def test_verify_spec_file_rejects_non_objects(tmp_path) -> None:
    path = tmp_path / "native-spec.json"
    path.write_text("[]")
    with pytest.raises(NativeSpecError):
        verify_spec_file(path)


def _fake_profile(tmp_path, *, headless: bool = True, stealth: bool = True):
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir(exist_ok=True)
    profile = SimpleNamespace(
        headless=headless,
        user_data_dir=str(profile_dir),
        executable_path="/fake/chrome",
        downloads_path=None,
        viewport=SimpleNamespace(width=1280, height=800),
        window_size={"width": 1280, "height": 800},
        device_scale_factor=1.0,
        no_viewport=False,
        storage_state=None,
        user_agent=None,
        locale=None,
        timezone_id=None,
        stealth_enabled=lambda: stealth,
    )
    profile.get_args = lambda: [
        "--headless=new",
        f"--user-data-dir={profile.user_data_dir}",
        "--use-mock-keychain",
    ]
    return profile


def _ctx(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    return SimpleNamespace(root=tmp_path, config=config, downloads=tmp_path / "downloads")


def test_emit_native_spec_adds_launch_ua_and_cdp_stealth_block(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path)
    ua = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    )
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)
    monkeypatch.setattr(chrome_args, "stealth_user_agent", lambda executable, version=None: ua)
    monkeypatch.setattr(chrome_args, "chrome_version_from_executable", lambda executable: "159.0.8154.6")

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome", "OPENBROWSER_STEALTH_NOTIFICATIONS": "1"},
        blank_page_policy="pristine",
    )
    spec = emitted["spec"]

    assert any(argument == f"--user-agent={ua}" for argument in spec["argv"])
    stealth = spec["stealth"]
    assert stealth["viewport_width"] == 1280
    assert stealth["viewport_height"] == 800
    assert stealth["window_width"] == 1280
    assert stealth["window_height"] == 860
    assert stealth["screen_width"] == 1920
    assert stealth["screen_height"] == 1200
    assert stealth["set_viewport"] is True
    assert stealth["normalize_notifications"] is True
    assert stealth["user_agent"] == ua
    assert stealth["user_agent_metadata"]["brands"] == [
        {"brand": "Google Chrome", "version": "159"},
        {"brand": "Not/A)Brand", "version": "8"},
        {"brand": "Chromium", "version": "159"},
    ]
    assert spec["spec_sha256"] == spec_sha256(spec)
    assert verify_spec_file(emitted["path"])["verified"] is True


def test_emit_native_spec_reuses_the_primed_lane_chrome_version_without_probing(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path)
    ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    seen: list[str | None] = []

    def fake_ua(executable: str | None, *, version: str | None = None) -> str:
        seen.append(version)
        return ua

    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)
    monkeypatch.setattr(chrome_args, "stealth_user_agent", fake_ua)
    monkeypatch.setattr(
        chrome_args,
        "chrome_version_from_executable",
        lambda executable: pytest.fail("worker probed Chrome although the lane primed the version"),
    )

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome", "OPENBROWSER_BENCH_CHROME_VERSION": "159.0.8154.112"},
        blank_page_policy="pristine",
    )

    assert seen == ["159.0.8154.112"]
    assert any(argument == f"--user-agent={ua}" for argument in emitted["spec"]["argv"])
    metadata = emitted["spec"]["stealth"]["user_agent_metadata"]
    assert {"brand": "Google Chrome", "version": "159.0.8154.112"} in metadata["fullVersionList"]


def test_emit_native_spec_ignores_a_malformed_primed_chrome_version(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path)
    ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)
    monkeypatch.setattr(chrome_args, "stealth_user_agent", lambda executable, version=None: ua)
    monkeypatch.setattr(chrome_args, "chrome_version_from_executable", lambda executable: "159.0.8154.112")

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome", "OPENBROWSER_BENCH_CHROME_VERSION": "chrome latest"},
        blank_page_policy="pristine",
    )

    metadata = emitted["spec"]["stealth"]["user_agent_metadata"]
    assert {"brand": "Google Chrome", "version": "159.0.8154.112"} in metadata["fullVersionList"]


def test_emit_native_spec_honors_explicit_headful_stealth(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path, headless=False, stealth=True)
    ua = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    )
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)
    monkeypatch.setattr(chrome_args, "stealth_user_agent", lambda executable, version=None: ua)
    monkeypatch.setattr(chrome_args, "chrome_version_from_executable", lambda executable: "159.0.8154.6")

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome", "OPENBROWSER_STEALTH_NOTIFICATIONS": "1"},
        blank_page_policy="pristine",
    )

    stealth = emitted["spec"]["stealth"]
    assert stealth["user_agent"] == ua
    assert stealth["normalize_notifications"] is False


def test_emit_native_spec_omits_stealth_when_disabled(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path, stealth=False)
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome"},
        blank_page_policy="pristine",
    )

    assert "stealth" not in emitted["spec"]
    assert not any(argument.startswith("--user-agent=") for argument in emitted["spec"]["argv"])


def test_emit_native_spec_carries_locale_and_timezone(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path, stealth=False)
    profile.locale = "ja-JP"
    profile.timezone_id = "Asia/Tokyo"
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome"},
        blank_page_policy="pristine",
    )

    assert emitted["spec"]["emulation"] == {"locale": "ja-JP", "timezone_id": "Asia/Tokyo"}
    assert verify_spec_file(emitted["path"])["verified"] is True


def test_emit_mcp_spec_carries_locale_and_timezone(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path, stealth=False)
    profile.locale = "de-DE"
    profile.timezone_id = "Europe/Berlin"
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)
    monkeypatch.setattr(native_spec, "_measured_server_version", lambda binary: "0.1.236")

    emitted = emit_mcp_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome"},
        owner_id="b" * 12,
    )

    assert emitted["spec"]["emulation"] == {"locale": "de-DE", "timezone_id": "Europe/Berlin"}
    assert verify_spec_file(emitted["path"])["verified"] is True


def test_emit_native_spec_carries_private_network_policy(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path, stealth=False)
    profile.block_private_networks = True
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome"},
        blank_page_policy="pristine",
    )

    assert emitted["spec"]["block_private_networks"] is True
    assert verify_spec_file(emitted["path"])["verified"] is True


def test_emit_mcp_spec_adds_stealth_block_and_managed_profile(tmp_path, monkeypatch):
    profile = _fake_profile(tmp_path)
    ua = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    )
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)
    monkeypatch.setattr(chrome_args, "stealth_user_agent", lambda executable, version=None: ua)
    monkeypatch.setattr(chrome_args, "chrome_version_from_executable", lambda executable: "159.0.8154.6")
    monkeypatch.setattr(native_spec, "_measured_server_version", lambda binary: "0.1.81.dev34")

    emitted = emit_mcp_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": "/fake/chrome", "OPENBROWSER_STEALTH_NOTIFICATIONS": "1"},
        owner_id="a" * 12,
    )
    spec = emitted["spec"]

    assert spec["surface"] == "mcp"
    assert spec["profile_dir"].endswith("/profiles/mcp-" + "a" * 12)
    assert any(argument == f"--user-agent={ua}" for argument in spec["argv"])
    assert spec["stealth"]["user_agent_metadata"]["brands"] == [
        {"brand": "Google Chrome", "version": "159"},
        {"brand": "Not/A)Brand", "version": "8"},
        {"brand": "Chromium", "version": "159"},
    ]
    assert verify_spec_file(emitted["path"])["verified"] is True


def test_emit_native_spec_canonicalizes_chrome_bin_engine_pin(tmp_path, monkeypatch):
    real = tmp_path / "real-chrome"
    real.write_text("")
    link = tmp_path / "chrome-link"
    link.symlink_to(real)
    profile = _fake_profile(tmp_path, stealth=False)
    profile.executable_path = str(link)
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)

    emitted = emit_native_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": str(link)},
        blank_page_policy="pristine",
    )

    assert emitted["spec"]["chrome_executable"] == str(real.resolve())
    assert emitted["spec"]["engine_pin"]["CHROME_BIN"] == str(real.resolve())


def test_emit_mcp_spec_canonicalizes_chrome_bin_engine_pin(tmp_path, monkeypatch):
    real = tmp_path / "real-chrome"
    real.write_text("")
    link = tmp_path / "chrome-link"
    link.symlink_to(real)
    profile = _fake_profile(tmp_path, stealth=False)
    profile.executable_path = str(link)
    monkeypatch.setattr(native_spec, "_resolve_profile", lambda ctx, env: profile)
    monkeypatch.setattr(native_spec, "_measured_server_version", lambda binary: "0.1.152")

    emitted = emit_mcp_spec(
        _ctx(tmp_path),
        env={"CHROME_BIN": str(link)},
        owner_id="b" * 12,
    )

    assert emitted["spec"]["chrome_executable"] == str(real.resolve())
    assert emitted["spec"]["engine_pin"]["CHROME_BIN"] == str(real.resolve())
