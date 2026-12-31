"""Tests for the bundled init templates that let `openbrowser-ai init` run offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

import openbrowser.init_cmd as init_cmd_mod

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _bundle() -> dict:
    return json.loads(init_cmd_mod.BUNDLED_TEMPLATES_PATH.read_text(encoding="utf-8"))


def test_bundled_manifest_matches_examples_manifest():
    assert _bundle()["templates"] == json.loads((EXAMPLES / "templates.json").read_text(encoding="utf-8"))


def test_bundled_files_match_examples_files():
    bundle = _bundle()
    for info in bundle["templates"].values():
        expected = (EXAMPLES / info["file"]).read_text(encoding="utf-8")
        assert bundle["files"][info["file"]] == expected


def test_bundled_files_cover_every_manifest_file():
    bundle = _bundle()
    assert set(bundle["files"]) == {info["file"] for info in bundle["templates"].values()}


def test_wheel_force_includes_the_bundle():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert (
        '"src/openbrowser/cli_templates/bundled_templates.json" = "openbrowser/cli_templates/bundled_templates.json"'
        in pyproject
    )


def test_get_template_list_reads_the_bundle_without_network(monkeypatch):
    def fail() -> dict:
        raise AssertionError("network template list must not run when the bundle exists")

    monkeypatch.setattr(init_cmd_mod, "_fetch_template_list", fail)
    assert init_cmd_mod._get_template_list() == _bundle()["templates"]


def test_get_template_list_falls_back_to_network_without_bundle(monkeypatch):
    remote = {"solo": {"file": "solo.py", "description": "Remote template"}}
    calls: list[int] = []

    def fetch() -> dict:
        calls.append(1)
        return remote

    monkeypatch.setattr(init_cmd_mod, "_load_bundled_templates", lambda: None)
    monkeypatch.setattr(init_cmd_mod, "_fetch_template_list", fetch)
    assert init_cmd_mod._get_template_list() == remote
    assert calls == [1]


def test_get_template_list_raises_when_bundle_and_network_fail(monkeypatch):
    monkeypatch.setattr(init_cmd_mod, "_load_bundled_templates", lambda: None)
    monkeypatch.setattr(init_cmd_mod, "_fetch_template_list", lambda: None)
    with pytest.raises(FileNotFoundError, match="Could not fetch templates from GitHub"):
        init_cmd_mod._get_template_list()


def test_get_template_content_reads_the_bundle_without_network(monkeypatch):
    def fail(_path: str) -> str:
        raise AssertionError("network template content must not run when the bundle carries the file")

    monkeypatch.setattr(init_cmd_mod, "_fetch_from_github", fail)
    expected = (EXAMPLES / "simple.py").read_text(encoding="utf-8")
    assert init_cmd_mod._get_template_content("simple.py") == expected


def test_get_template_content_falls_back_to_network_for_an_unbundled_file(monkeypatch):
    calls: list[str] = []

    def fetch(path: str) -> str:
        calls.append(path)
        return "print('remote')\n"

    monkeypatch.setattr(init_cmd_mod, "_fetch_from_github", fetch)
    assert init_cmd_mod._get_template_content("getting_started/99_unknown.py") == "print('remote')\n"
    assert calls == ["getting_started/99_unknown.py"]


def test_get_template_content_raises_when_bundle_and_network_miss(monkeypatch):
    monkeypatch.setattr(init_cmd_mod, "_fetch_from_github", lambda _path: None)
    with pytest.raises(FileNotFoundError, match="Could not fetch template from GitHub"):
        init_cmd_mod._get_template_content("getting_started/99_unknown.py")


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        "{}",
        '{"templates": {}, "files": {}}',
        '{"templates": [], "files": {}}',
        '{"templates": {"a": {"file": "a.py"}}, "files": []}',
        '{"templates": {"a": "not-a-dict"}, "files": {}}',
        '{"templates": {"a": {"file": 7}}, "files": {}}',
        '{"templates": {"a": {"file": "a.py"}}, "files": {"a.py": 7}}',
    ],
)
def test_load_bundled_templates_rejects_a_malformed_bundle(tmp_path, monkeypatch, payload):
    path = tmp_path / "bundled_templates.json"
    path.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(init_cmd_mod, "BUNDLED_TEMPLATES_PATH", path)
    assert init_cmd_mod._load_bundled_templates() is None


def test_load_bundled_templates_returns_none_when_the_bundle_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(init_cmd_mod, "BUNDLED_TEMPLATES_PATH", tmp_path / "missing.json")
    assert init_cmd_mod._load_bundled_templates() is None


def test_init_list_prints_the_bundled_templates_offline(monkeypatch):
    def fail() -> dict:
        raise AssertionError("init --list must not fetch the template list over the network")

    monkeypatch.setattr(init_cmd_mod, "_fetch_template_list", fail)
    result = CliRunner().invoke(init_cmd_mod.main, ["--list"])
    assert result.exit_code == 0, result.output
    for name in _bundle()["templates"]:
        assert name in result.output
    assert "Available templates:" in result.output


def test_init_template_writes_the_bundled_file_offline(tmp_path, monkeypatch):
    def fail(_path: str) -> str:
        raise AssertionError("init --template must not fetch template content over the network")

    monkeypatch.setattr(init_cmd_mod, "_fetch_from_github", fail)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(init_cmd_mod.main, ["--template", "default", "--force"])
    assert result.exit_code == 0, result.output
    written = tmp_path / "default" / "main.py"
    assert written.is_file()
    assert written.read_text(encoding="utf-8") == (EXAMPLES / "simple.py").read_text(encoding="utf-8")


def test_get_template_list_never_opens_urlopen(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("urllib.request.urlopen must not run for a bundled template list")

    monkeypatch.setattr(init_cmd_mod.request, "urlopen", fail)
    assert init_cmd_mod._get_template_list() == _bundle()["templates"]
