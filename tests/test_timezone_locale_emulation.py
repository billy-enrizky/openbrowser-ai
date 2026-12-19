"""Locale and timezone alignment: profile validation, launch flags, and CDP calls."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from openbrowser.browser import BrowserProfile, BrowserSession


class _Recorder:
    def __init__(self, failures: dict[str, str] | None = None):
        self.calls: list[tuple[str, dict, str]] = []
        self.failures = failures or {}
        self.send = self
        self.Emulation = self

    async def _record(self, name: str, params: dict, session_id: str) -> None:
        if name in self.failures:
            raise RuntimeError(self.failures[name])
        self.calls.append((name, params, session_id))

    async def setUserAgentOverride(self, params: dict, session_id: str) -> None:
        await self._record("ua", params, session_id)

    async def setLocaleOverride(self, params: dict, session_id: str) -> None:
        await self._record("locale", params, session_id)

    async def setTimezoneOverride(self, params: dict, session_id: str) -> None:
        await self._record("tz", params, session_id)


def _session(**kwargs) -> BrowserSession:
    return BrowserSession(browser_profile=BrowserProfile(headless=True, **kwargs))


def test_profile_locale_timezone_defaults_none(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOCALE", raising=False)
    monkeypatch.delenv("OPENBROWSER_TIMEZONE", raising=False)
    profile = BrowserProfile(headless=True)
    assert profile.locale is None
    assert profile.timezone_id is None


def test_profile_env_overrides_and_locale_normalization(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_LOCALE", "ja_JP")
    monkeypatch.setenv("OPENBROWSER_TIMEZONE", "Asia/Tokyo")
    profile = BrowserProfile(headless=True)
    assert profile.locale == "ja-JP"
    assert profile.timezone_id == "Asia/Tokyo"


def test_profile_rejects_invalid_locale_and_timezone(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOCALE", raising=False)
    monkeypatch.delenv("OPENBROWSER_TIMEZONE", raising=False)
    with pytest.raises(ValidationError, match="Invalid locale"):
        BrowserProfile(headless=True, locale="bad locale!")
    with pytest.raises(ValidationError, match="Invalid timezone_id"):
        BrowserProfile(headless=True, timezone_id="Mars/Olympus")


def test_get_args_adds_locale_flags_after_user_args(tmp_path):
    profile = BrowserProfile(
        headless=True,
        user_data_dir=str(tmp_path / "data"),
        locale="ja-JP",
        args=["--lang=en-US", "--accept-lang=en-US"],
    )
    args = profile.get_args()
    assert "--lang=ja-JP" in args
    assert "--accept-lang=ja-JP" in args
    assert "--lang=en-US" not in args
    assert "--accept-lang=en-US" not in args


def test_get_args_omits_locale_flags_without_locale(tmp_path):
    profile = BrowserProfile(headless=True, user_data_dir=str(tmp_path / "data"))
    args = profile.get_args()
    assert not any(arg.startswith("--lang=") for arg in args)
    assert not any(arg.startswith("--accept-lang=") for arg in args)


async def test_context_emulation_order_and_payloads(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOCALE", raising=False)
    monkeypatch.delenv("OPENBROWSER_TIMEZONE", raising=False)
    session = _session(locale="ja-JP", timezone_id="Asia/Tokyo")
    root = _Recorder()
    await session._apply_context_emulation(root, "S1")
    assert root.calls == [
        ("ua", {"userAgent": "", "acceptLanguage": "ja-JP"}, "S1"),
        ("locale", {"locale": "ja-JP"}, "S1"),
        ("tz", {"timezoneId": "Asia/Tokyo"}, "S1"),
    ]


async def test_context_emulation_tolerates_shared_renderer_duplicates(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOCALE", raising=False)
    monkeypatch.delenv("OPENBROWSER_TIMEZONE", raising=False)
    session = _session(locale="ja-JP", timezone_id="Asia/Tokyo")
    root = _Recorder(
        failures={
            "locale": "Another locale override is already in effect",
            "tz": "Timezone override is already in effect",
        }
    )
    await session._apply_context_emulation(root, "S1")
    assert [call[0] for call in root.calls] == ["ua"]


async def test_worker_emulation_noop_without_configuration(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOCALE", raising=False)
    monkeypatch.delenv("OPENBROWSER_TIMEZONE", raising=False)
    session = _session()
    root = _Recorder()
    await session._apply_worker_emulation(root, "W1")
    assert root.calls == []


async def test_stealth_keeps_accept_language_on_user_agent_override(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_LOCALE", raising=False)
    monkeypatch.delenv("OPENBROWSER_TIMEZONE", raising=False)
    session = _session(locale="ja-JP", timezone_id="Asia/Tokyo", stealth_mode=True)
    session._stealth_user_agent = "Mozilla/5.0 Chrome/159.0.0.0 Safari/537.36"
    session._stealth_metadata = {"brands": []}

    async def noop_notifications(root, session_id):
        return None

    monkeypatch.setattr(session, "_normalize_notification_permission", noop_notifications)

    class StealthRoot(_Recorder):
        async def getVersion(self):
            return {"product": "Chrome/159.0.0.0"}

        async def getWindowForTarget(self, params):
            return {"windowId": 1}

        async def setWindowBounds(self, params):
            return {}

        async def setDeviceMetricsOverride(self, params, session_id):
            self.calls.append(("metrics", params, session_id))

    root = StealthRoot()
    await session._apply_stealth(root, "S1", "T1")
    user_agent_calls = [call for call in root.calls if call[0] == "ua"]
    assert len(user_agent_calls) == 2
    assert user_agent_calls[-1][1]["acceptLanguage"] == "ja-JP"
    assert "HeadlessChrome" not in user_agent_calls[-1][1]["userAgent"]
