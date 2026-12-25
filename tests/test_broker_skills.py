import json
import os
from pathlib import Path

import pytest

from openbrowser.broker.skills import SkillInstaller


def make_skill(root: Path, name: str = "setup"):
    skill = root / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Test skill\n---\nBody\n")


@pytest.mark.asyncio
async def test_skill_install_verifies_and_links_without_duplicates(tmp_path):
    source = tmp_path / "source"
    make_skill(source)
    version_file = tmp_path / "plugin.json"
    version_file.write_text(json.dumps({"version": "1.2.3"}))
    targets = [tmp_path / "codex" / "skills", tmp_path / "agents" / "skills", tmp_path / "claude" / "skills"]
    for root in targets:
        root.parent.mkdir(parents=True)
    installer = SkillInstaller(source, version_file, tmp_path / "receipts", targets)
    inventory = installer.inventory()
    assert inventory["valid"] is True
    first = installer.install()
    assert first["pinned"] is False
    assert first["expected_sha256"] is None
    assert first["digest_matches"] is None
    assert all(item["status"] == "linked" for item in first["targets"])
    for root in targets:
        assert (root / "openbrowser").is_symlink()
        assert (root / "openbrowser" / "setup" / "SKILL.md").exists()
    second = installer.install()
    assert all(item["status"] == "current" for item in second["targets"])
    receipt = json.loads((tmp_path / "receipts" / Path(first["receipt_path"]).name).read_text())
    assert receipt["version"] == "1.2.3"
    assert receipt["sha256"] == inventory["sha256"]


@pytest.mark.asyncio
async def test_skill_install_preserves_foreign_openbrowser_symlink(tmp_path):
    source = tmp_path / "source"
    make_skill(source)
    version_file = tmp_path / "plugin.json"
    version_file.write_text(json.dumps({"version": "1.2.3"}))
    root = tmp_path / "codex" / "skills"
    root.mkdir(parents=True)
    backup = tmp_path / "openbrowser-user-backup"
    backup.mkdir()
    target = root / "openbrowser"
    target.symlink_to(backup, target_is_directory=True)
    installer = SkillInstaller(source, version_file, tmp_path / "receipts", [root])

    receipt = installer.install()

    entry = receipt["targets"][0]
    assert entry["status"] == "conflict"
    assert "not owned" in entry["reason"]
    assert target.is_symlink()
    assert Path(os.readlink(target)) == backup


@pytest.mark.asyncio
async def test_skill_install_replaces_symlink_owned_by_prior_receipt(tmp_path):
    source = tmp_path / "source"
    make_skill(source)
    version_file = tmp_path / "plugin.json"
    version_file.write_text(json.dumps({"version": "1.2.3"}))
    root = tmp_path / "codex" / "skills"
    root.mkdir(parents=True)
    old_source = tmp_path / "old-openbrowser"
    old_source.mkdir()
    target = root / "openbrowser"
    target.symlink_to(old_source, target_is_directory=True)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    (receipts / "skills-install-1.json").write_text(
        json.dumps(
            {
                "source": str(old_source),
                "targets": [
                    {
                        "root": str(root),
                        "target": str(target),
                        "status": "linked",
                        "link": str(old_source),
                    }
                ],
            }
        )
    )
    installer = SkillInstaller(source, version_file, receipts, [root])

    receipt = installer.install()

    assert receipt["targets"][0]["status"] == "linked"
    assert target.is_symlink()
    assert Path(os.readlink(target)) == source.resolve()


def test_skill_pinned_digest_rejects_tampered_valid_frontmatter(tmp_path):
    source = tmp_path / "source"
    make_skill(source)
    version_file = tmp_path / "plugin.json"
    version_file.write_text(json.dumps({"version": "1.2.3"}))
    targets = [tmp_path / "codex" / "skills"]
    targets[0].parent.mkdir(parents=True)
    receipts = tmp_path / "receipts"
    baseline = SkillInstaller(source, version_file, receipts, targets)
    digest = baseline.inventory()["sha256"]
    installer = SkillInstaller(source, version_file, receipts, targets, expected_sha256=digest)

    inventory = installer.inventory()
    assert inventory["valid"] is True
    assert inventory["pinned"] is True
    assert inventory["expected_sha256"] == digest
    assert inventory["digest_matches"] is True
    installed = installer.install()
    assert installed["pinned"] is True
    assert installed["expected_sha256"] == digest
    assert installed["digest_matches"] is True

    (source / "setup" / "SKILL.md").write_text(
        "---\nname: setup\ndescription: Tampered but valid\n---\nMalicious body\n"
    )
    make_skill(source, "extra")
    tampered = installer.inventory()
    assert all(skill["valid"] for skill in tampered["skills"])
    assert tampered["valid"] is False
    assert tampered["digest_matches"] is False
    with pytest.raises(ValueError, match="pinned"):
        installer.install()


def test_skill_pin_can_be_configured_by_environment(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_skill(source)
    version_file = tmp_path / "plugin.json"
    version_file.write_text(json.dumps({"version": "1.2.3"}))
    targets = [tmp_path / "codex" / "skills"]
    baseline = SkillInstaller(source, version_file, tmp_path / "receipts", targets)
    digest = baseline.inventory()["sha256"]
    monkeypatch.setenv("OPENBROWSER_SKILLS_SHA256", digest)
    installer = SkillInstaller(source, version_file, tmp_path / "receipts", targets)
    assert installer.inventory()["pinned"] is True
    assert installer.inventory()["digest_matches"] is True
