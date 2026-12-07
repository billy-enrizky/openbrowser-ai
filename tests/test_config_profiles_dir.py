"""OPENBROWSER_PROFILES_DIR controls the managed-profile root."""

from __future__ import annotations

from openbrowser.config import CONFIG


def test_profiles_dir_env_overrides_config_dir(monkeypatch, tmp_path):
    target = (tmp_path / "custom-profiles").resolve()
    monkeypatch.setenv("OPENBROWSER_PROFILES_DIR", str(target))

    assert target == CONFIG.OPENBROWSER_PROFILES_DIR
    assert target.is_dir()
