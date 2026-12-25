import asyncio
import json
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from openbrowser.broker.projects import ProjectRegistry


def git(repo: Path, *args):
    return subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=True)


def test_worktree_create_archive_and_cleanup(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    registry = ProjectRegistry(repo)
    created = registry.create_worktree(str(repo), "task-one", "agent/task-one")
    target = Path(created["path"])
    assert target.is_dir()
    (target / "dirty.txt").write_text("unique work\n")
    archive_dir = tmp_path / "archives"
    result = registry.cleanup_worktree(str(repo), str(target), archive_dir)
    assert result["removed"] is True
    assert result["dirty"] is True
    assert result["branch_preserved"] is True
    assert not target.exists()
    archive = Path(result["archive"])
    assert (archive / "untracked" / "dirty.txt").read_text() == "unique work\n"
    assert (archive / "changes.patch").exists()
    branches = subprocess.run(["git", "branch", "--list", "agent/task-one"], cwd=repo, text=True, capture_output=True)
    assert "agent/task-one" in branches.stdout


def test_git_hooks_and_external_diff_are_not_executed(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    marker = tmp_path / "hook-ran"
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    external = tmp_path / "external-diff.sh"
    external.write_text(f"#!/bin/sh\ntouch {marker}\n")
    external.chmod(0o755)
    git(repo, "config", "diff.external", str(external))
    git(repo, "config", "core.fsmonitor", str(external))
    registry = ProjectRegistry(repo)
    registry.diff(str(repo))
    registry.create_worktree(str(repo), "safe-task", "agent/safe-task")
    assert not marker.exists()


def test_worktree_archive_is_private_and_quarantines_secrets(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    (repo / ".env").write_text("BASE_ENV=1\n")
    (repo / ".gitignore").write_text(".env.local\nprivate.pem\nnested/credentials.json\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    registry = ProjectRegistry(repo)
    created = registry.create_worktree(str(repo), "dirty-task", "agent/dirty-task")
    target = Path(created["path"])
    (target / "README.md").write_text("hello\nunique tracked work\n")
    (target / ".env").write_text("OPENBROWSER_ARCHIVE_SECRET=do-not-copy\n")
    (target / ".env.local").write_text("OPENBROWSER_LOCAL_SECRET=do-not-copy\n")
    (target / "dirty.txt").write_text("unique work\n")
    (target / "private.pem").write_text("-----BEGIN PRIVATE KEY-----\nsecret\n")
    (target / "nested").mkdir()
    (target / "nested" / "notes.txt").write_text("keep me\n")
    (target / "nested" / "credentials.json").write_text('{"token": "do-not-copy"}\n')
    archive_dir = tmp_path / "archives"
    result = registry.cleanup_worktree(str(repo), str(target), archive_dir)
    archive = Path(result["archive"])

    assert stat.S_IMODE(archive_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(archive.stat().st_mode) == 0o700
    for relative in (
        "changes.patch",
        "status.txt",
        "manifest.json",
        "untracked",
        "untracked/dirty.txt",
        "untracked/nested",
        "untracked/nested/notes.txt",
    ):
        path = archive / relative
        expected = 0o700 if path.is_dir() else 0o600
        assert stat.S_IMODE(path.stat().st_mode) == expected, relative

    manifest = json.loads((archive / "manifest.json").read_text())
    assert ".env" in manifest["excluded_secrets"]
    assert ".env.local" in manifest["excluded_secrets"]
    assert "private.pem" in manifest["excluded_secrets"]
    assert "nested/credentials.json" in manifest["excluded_secrets"]
    assert "dirty.txt" not in manifest["excluded_secrets"]
    assert (archive / "untracked" / "dirty.txt").read_text() == "unique work\n"
    assert (archive / "untracked" / "nested" / "notes.txt").read_text() == "keep me\n"
    assert not (archive / "untracked" / ".env").exists()
    assert not (archive / "untracked" / ".env.local").exists()
    assert not (archive / "untracked" / "private.pem").exists()
    assert not (archive / "untracked" / "nested" / "credentials.json").exists()
    assert (archive / "secrets" / ".env").read_text() == "OPENBROWSER_ARCHIVE_SECRET=do-not-copy\n"
    assert (archive / "secrets" / ".env.local").read_text() == "OPENBROWSER_LOCAL_SECRET=do-not-copy\n"
    assert (archive / "secrets" / "private.pem").read_text() == "-----BEGIN PRIVATE KEY-----\nsecret\n"
    assert (archive / "secrets" / "nested" / "credentials.json").read_text() == '{"token": "do-not-copy"}\n'
    assert manifest["quarantined_secrets"] == [
        "secrets/.env",
        "secrets/.env.local",
        "secrets/nested/credentials.json",
        "secrets/private.pem",
    ]
    assert result["quarantined_secrets"] == manifest["quarantined_secrets"]

    patch = (archive / "changes.patch").read_text()
    assert "unique tracked work" in patch
    assert "OPENBROWSER_ARCHIVE_SECRET" not in patch
    assert "OPENBROWSER_LOCAL_SECRET" not in patch
    for path in archive.rglob("*"):
        if path.is_file() and "secrets" not in path.relative_to(archive).parts:
            contents = path.read_bytes()
            assert b"OPENBROWSER_ARCHIVE_SECRET" not in contents
            assert b"OPENBROWSER_LOCAL_SECRET" not in contents
            assert b"PRIVATE KEY" not in contents
            assert b"do-not-copy" not in contents
    for path in (archive / "secrets").rglob("*"):
        if path.is_file():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_worktree_create_creates_missing_git_info_exclude(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    info = repo / ".git" / "info"
    shutil.rmtree(info)
    registry = ProjectRegistry(repo)
    created = registry.create_worktree(str(repo), "ignore-task", "agent/ignore-task")
    exclude = info / "exclude"
    assert exclude.exists()
    assert ".worktrees/" in exclude.read_text().splitlines()
    check = subprocess.run(["git", "check-ignore", "-q", ".worktrees/"], cwd=repo)
    assert check.returncode == 0
    assert Path(created["path"]).is_dir()


def test_worktree_create_fails_closed_when_exclude_cannot_be_written(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    exclude = repo / ".git" / "info" / "exclude"
    exclude.unlink()
    exclude.mkdir()
    registry = ProjectRegistry(repo)
    with pytest.raises(PermissionError, match="cannot be ignored"):
        registry.create_worktree(str(repo), "blocked-task", "agent/blocked-task")
    assert not (repo / ".worktrees").exists()


def test_worktree_create_adopts_registered_retry_and_rejects_unrelated_path(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    registry = ProjectRegistry(repo)

    target = repo / ".worktrees" / "retry-task"
    git(repo, "worktree", "add", "-b", "agent/retry-task", str(target), "HEAD")
    adopted = registry.create_worktree(str(repo), "retry-task", "agent/retry-task")
    assert adopted == {
        "root": str(repo),
        "path": str(target),
        "branch": "agent/retry-task",
        "created": True,
    }
    assert registry.create_worktree(str(repo), "retry-task", "agent/retry-task") == adopted

    unrelated = repo / ".worktrees" / "unrelated"
    unrelated.mkdir(parents=True)
    with pytest.raises(ValueError, match="not the requested worktree"):
        registry.create_worktree(str(repo), "unrelated", "agent/unrelated")


def test_diff_success_error_is_none_and_failure_keeps_text(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    registry = ProjectRegistry(repo)
    assert registry.diff(str(repo))["error"] is None

    plain = tmp_path / "plain"
    plain.mkdir()
    failure = ProjectRegistry(plain).diff(str(plain))
    assert failure["error"]
    assert "not a git repository" in failure["error"].lower()


def test_cleanup_quarantines_ignored_secret(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    (repo / ".gitignore").write_text(".env\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    registry = ProjectRegistry(repo)
    created = registry.create_worktree(str(repo), "ignored-secret", "agent/ignored-secret")
    target = Path(created["path"])
    (target / ".env").write_text("OPENBROWSER_IGNORED_SECRET=do-not-copy\n")

    result = registry.cleanup_worktree(str(repo), str(target), tmp_path / "archives")

    assert result["dirty"] is True
    archive = Path(result["archive"])
    manifest = json.loads((archive / "manifest.json").read_text())
    assert manifest["excluded_secrets"] == [".env"]
    assert manifest["quarantined_secrets"] == ["secrets/.env"]
    assert not (archive / "untracked" / ".env").exists()
    assert (archive / "secrets" / ".env").read_text() == "OPENBROWSER_IGNORED_SECRET=do-not-copy\n"
    for path in archive.rglob("*"):
        if path.is_file() and "secrets" not in path.relative_to(archive).parts:
            assert b"OPENBROWSER_IGNORED_SECRET" not in path.read_bytes()


def test_diff_excludes_tracked_secret_contents(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    (repo / ".env").write_text("TOKEN=old\n")
    (repo / "credentials.json").write_text('{"token": "old"}\n')
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    registry = ProjectRegistry(repo)
    (repo / "README.md").write_text("hello\nvisible change\n")
    (repo / ".env").write_text("TOKEN=OPENBROWSER_DIFF_SECRET\n")
    (repo / "credentials.json").write_text('{"token": "OPENBROWSER_CREDENTIAL_SECRET"}\n')
    result = registry.diff(str(repo))
    assert "visible change" in result["diff"]
    assert "OPENBROWSER_DIFF_SECRET" not in result["diff"]
    assert "OPENBROWSER_CREDENTIAL_SECRET" not in result["diff"]


@pytest.mark.asyncio
async def test_cleanup_refuses_worktree_with_active_terminal(tmp_path):
    from openbrowser.broker.server import BrokerServer

    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    server = BrokerServer(
        data_dir=tmp_path / "broker-data",
        host="127.0.0.1",
        port=1,
        extension_id="testextension",
        pairing_secret="secret",
        secret_store=__import__("broker_test_utils").MemorySecretStore(),
    )
    server.projects = ProjectRegistry(repo)
    created = server.projects.create_worktree(str(repo), "active-task", "agent/active-task")
    target = Path(created["path"])
    request = server.terminals.request(
        {
            "argv": ["/bin/sh", "-c", "sleep 30"],
            "cwd": str(target),
            "env_keys": [],
            "permission_mode": "supervised",
            "provenance": {"kind": "test"},
            "timeout_seconds": 60,
        }
    )
    request.decision = "approved"
    terminal = await server.terminals.start(request.request_id)
    try:
        with pytest.raises(PermissionError, match="active terminal"):
            await server.handle_rpc(
                None,
                "client",
                {
                    "type": "worktree.cleanup",
                    "payload": {"root": str(repo), "path": str(target), "operation_id": "cleanup-active"},
                },
            )
        assert await asyncio.to_thread(target.exists)
    finally:
        await server.terminals.stop(terminal.terminal_id)
    result = await server.handle_rpc(
        None,
        "client",
        {
            "type": "worktree.cleanup",
            "payload": {"root": str(repo), "path": str(target), "operation_id": "cleanup-active"},
        },
    )
    assert result["removed"] is True
    assert not await asyncio.to_thread(target.exists)


def test_worktree_creation_rejects_symlinked_worktrees_root(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("hello\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo / ".worktrees").symlink_to(outside, target_is_directory=True)
    registry = ProjectRegistry(repo)
    with pytest.raises(PermissionError, match="symbolic link"):
        registry.create_worktree(str(repo), "escape", "agent/escape")
    assert list(outside.iterdir()) == []
