"""Read-only project, worktree, file, diff, and PR inspection."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

from .protocol import now_ms

MAX_FILE_BYTES = 512 * 1024
MAX_DIFF_BYTES = 512 * 1024
SKIP_DIRS = {".git", "node_modules", ".venv", "dist", "build", "__pycache__", ".next", ".worktrees"}
SECRET_FILE_NAMES = frozenset(
    {
        ".envrc",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
    }
)
SECRET_FILE_SUFFIXES = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".keystore",
    ".jks",
    ".ppk",
    ".kdbx",
    ".asc",
    ".gpg",
)
SECRET_PATHSPEC_GLOBS = (
    "**/.env",
    "**/.env.*",
    "**/.envrc",
    "**/.netrc",
    "**/.npmrc",
    "**/.pypirc",
    "**/credentials",
    "**/credentials.json",
    "**/secrets.json",
    "**/secrets.yaml",
    "**/secrets.yml",
    "**/id_rsa",
    "**/id_dsa",
    "**/id_ecdsa",
    "**/id_ed25519",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.pfx",
    "**/*.keystore",
    "**/*.jks",
    "**/*.ppk",
    "**/*.kdbx",
    "**/*.asc",
    "**/*.gpg",
    "**/*secret*",
    "**/*credential*",
)


GIT_SAFE_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "/bin/false",
    "GIT_EXTERNAL_DIFF": "",
    "GIT_PAGER": "cat",
    "LC_ALL": "C",
}
GIT_SAFE_ARGS = [
    "git",
    "--no-pager",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "diff.external=",
    "-c",
    "submodule.recurse=false",
]


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    env.update(GIT_SAFE_ENV)
    return env


def _run(argv: list[str], cwd: Path, timeout: int = 15) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=cwd, text=True, capture_output=True, timeout=timeout, env=_environment())


def _git(args: list[str], cwd: Path, timeout: int = 15) -> subprocess.CompletedProcess:
    return _run([*GIT_SAFE_ARGS, *args], cwd, timeout=timeout)


def _contained(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _is_secret_path(relative: str) -> bool:
    for part in PurePosixPath(relative).parts:
        lowered = part.lower()
        if lowered == ".env" or lowered.startswith(".env.") or lowered in SECRET_FILE_NAMES:
            return True
        if lowered.endswith(SECRET_FILE_SUFFIXES):
            return True
        if "secret" in lowered or "credential" in lowered:
            return True
    return False


def _secret_pathspecs() -> list[str]:
    return [f":(exclude,icase,glob){pattern}" for pattern in SECRET_PATHSPEC_GLOBS]


def _secret_include_pathspecs() -> list[str]:
    patterns = [*SECRET_PATHSPEC_GLOBS, "**/*secret*/**", "**/*credential*/**"]
    return [f":(icase,glob){pattern}" for pattern in patterns]


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _write_private(path: Path, data: bytes) -> None:
    _ensure_private_dir(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)


class ProjectRegistry:
    def __init__(self, default_root: Path, config_path: Path | None = None) -> None:
        self.default_root = default_root.resolve()
        self.config_path = config_path
        self.roots: dict[str, Path] = {}
        self.refresh()

    def refresh(self) -> None:
        self.roots = {str(self.default_root): self.default_root}
        configured: list[str] = []
        if self.config_path and self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text())
                if isinstance(raw, list):
                    configured = [item for item in raw if isinstance(item, str)]
            except ValueError:
                configured = []
        for item in configured:
            path = Path(item).expanduser()
            if path.is_dir():
                self.roots[str(path.resolve())] = path.resolve()
        for root in list(self.roots.values()):
            result = _git(["worktree", "list", "--porcelain"], root)
            if result.returncode != 0:
                continue
            try:
                managed_root = self._managed_worktrees_root(root)
            except PermissionError:
                continue
            for line in result.stdout.splitlines():
                if line.startswith("worktree "):
                    path = Path(line.removeprefix("worktree ")).expanduser()
                    if not path.is_dir():
                        continue
                    resolved = path.resolve()
                    if resolved == managed_root or managed_root in resolved.parents:
                        self.roots[str(resolved)] = resolved

    def list(self) -> list[dict[str, Any]]:
        self.refresh()
        projects = []
        for root in self.roots.values():
            branch = _git(["branch", "--show-current"], root)
            status = _git(["status", "--porcelain=v1"], root)
            head = _git(["rev-parse", "HEAD"], root)
            projects.append(
                {
                    "path": str(root),
                    "name": root.name,
                    "branch": branch.stdout.strip() if branch.returncode == 0 else "",
                    "head": head.stdout.strip() if head.returncode == 0 else "",
                    "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
                    "changed_files": len(status.stdout.splitlines()) if status.returncode == 0 else None,
                    "is_default": root == self.default_root,
                }
            )
        return projects

    def _managed_worktrees_root(self, root: Path, create: bool = False) -> Path:
        candidate = root / ".worktrees"
        if candidate.is_symlink():
            raise PermissionError("worktrees directory must not be a symbolic link")
        if create:
            candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
        resolved = candidate.resolve()
        if resolved != candidate.absolute() and root.resolve() not in resolved.parents:
            raise PermissionError("worktrees directory escapes the project root")
        if root.resolve() not in resolved.parents and resolved != root.resolve():
            raise PermissionError("worktrees directory escapes the project root")
        return resolved

    def _root(self, raw: str) -> Path:
        root = Path(raw).expanduser().resolve()
        if str(root) not in self.roots:
            raise PermissionError("project root is not registered")
        return root

    def files(self, raw_root: str, relative: str = "") -> dict[str, Any]:
        root = self._root(raw_root)
        target = (root / relative).resolve() if relative else root
        if not _contained(root, target) or not target.is_dir():
            raise PermissionError("directory is outside the project root")
        entries = []
        for entry in sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())):
            if entry.name in SKIP_DIRS:
                continue
            try:
                stat = entry.lstat()
            except OSError:
                continue
            entries.append(
                {
                    "name": entry.name,
                    "path": entry.relative_to(root).as_posix(),
                    "type": "directory" if entry.is_dir() else "symlink" if entry.is_symlink() else "file",
                    "bytes": stat.st_size,
                }
            )
            if len(entries) >= 500:
                break
        return {
            "root": str(root),
            "path": target.relative_to(root).as_posix() if target != root else "",
            "entries": entries,
            "truncated": len(entries) >= 500,
        }

    def read(self, raw_root: str, relative: str) -> dict[str, Any]:
        root = self._root(raw_root)
        target = (root / relative).resolve()
        if not _contained(root, target) or not target.is_file():
            raise PermissionError("file is outside the project root")
        if target.is_symlink():
            raise PermissionError("symbolic links are not read through the file API")
        data = target.read_bytes()
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("file is too large for the editor")
        try:
            text = data.decode("utf-8")
            binary = False
        except UnicodeDecodeError:
            text = ""
            binary = True
        import hashlib

        return {
            "root": str(root),
            "path": target.relative_to(root).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "binary": binary,
            "content": text,
        }

    def diff(self, raw_root: str) -> dict[str, Any]:
        root = self._root(raw_root)
        status = _git(["status", "--porcelain=v1", "-b"], root)
        if _git(["rev-parse", "--git-dir"], root).returncode == 0:
            diff = _git(
                ["diff", "HEAD", "--no-ext-diff", "--no-textconv", "--unified=3", "--", ".", *_secret_pathspecs()],
                root,
                timeout=30,
            )
        else:
            diff = _git(["diff", "HEAD", "--no-ext-diff", "--no-textconv", "--unified=3"], root, timeout=30)
        text = diff.stdout if diff.returncode == 0 else ""
        return {
            "root": str(root),
            "status": status.stdout,
            "diff": text[:MAX_DIFF_BYTES],
            "truncated": len(text) > MAX_DIFF_BYTES,
            "error": diff.stderr.strip() if diff.returncode != 0 else None,
        }

    def pull_request(self, raw_root: str) -> dict[str, Any]:
        root = self._root(raw_root)
        gh = shutil.which("gh")
        if not gh:
            return {"available": False, "reason": "GitHub CLI is not installed"}
        fields = "number,title,state,url,headRefName,baseRefName,reviewDecision,statusCheckRollup"
        result = _run([gh, "pr", "view", "--json", fields], root, timeout=30)
        if result.returncode != 0:
            return {"available": False, "reason": result.stderr.strip()[:1000] or "No pull request for this branch"}
        try:
            return {"available": True, "pull_request": json.loads(result.stdout)}
        except ValueError:
            return {"available": False, "reason": "GitHub CLI returned invalid JSON"}

    def _worktree_exclude_path(self, root: Path) -> Path:
        common = _git(["rev-parse", "--git-common-dir"], root)
        if common.returncode == 0 and common.stdout.strip():
            directory = Path(common.stdout.strip()).expanduser()
            if not directory.is_absolute():
                directory = root / directory
            return directory / "info" / "exclude"
        return root / ".git" / "info" / "exclude"

    def _ensure_worktrees_ignored(self, root: Path) -> None:
        probe = ".worktrees/"
        check = _git(["check-ignore", "-q", probe], root)
        if check.returncode == 0:
            return
        exclude = self._worktree_exclude_path(root)
        try:
            exclude.parent.mkdir(parents=True, exist_ok=True)
            content = exclude.read_text() if exclude.exists() else ""
            if ".worktrees/" not in {line.strip() for line in content.splitlines()}:
                prefix = "" if not content or content.endswith("\n") else "\n"
                with exclude.open("a") as handle:
                    handle.write(f"{prefix}.worktrees/\n")
        except OSError as error:
            raise PermissionError(f".worktrees/ cannot be ignored: {error}") from error
        verify = _git(["check-ignore", "-q", probe], root)
        if verify.returncode != 0:
            raise PermissionError(".worktrees/ is not ignored; refusing to create a worktree")

    def _registered_worktree_branch(self, root: Path, target: Path) -> str | None:
        result = _git(["worktree", "list", "--porcelain"], root)
        if result.returncode != 0:
            return None
        try:
            resolved_target = target.resolve()
        except OSError:
            return None
        matches = False
        for line in result.stdout.splitlines():
            if line.startswith("worktree "):
                candidate = Path(line.removeprefix("worktree ")).expanduser()
                try:
                    matches = candidate.resolve() == resolved_target
                except OSError:
                    matches = False
            elif matches and line.startswith("branch "):
                return line.removeprefix("branch ").removeprefix("refs/heads/")
            elif matches and line == "detached":
                return None
        return None

    def create_worktree(
        self, raw_root: str, name: str, branch: str | None = None, base: str = "HEAD"
    ) -> dict[str, Any]:
        root = self._root(raw_root)
        import re

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}", name):
            raise ValueError("worktree name must be a safe slug")
        branch_name = branch or f"agent/{name}"
        if not re.fullmatch(r"[A-Za-z0-9._/-]{1,120}", branch_name) or ".." in branch_name:
            raise ValueError("branch name is invalid")
        if _git(["rev-parse", "--verify", base], root).returncode != 0:
            raise ValueError("base ref is invalid")
        self._managed_worktrees_root(root)
        self._ensure_worktrees_ignored(root)
        worktrees_root = self._managed_worktrees_root(root, create=True)
        target = worktrees_root / name
        if worktrees_root not in target.resolve().parents:
            raise PermissionError("worktree target escapes the managed directory")
        if target.exists() or target.is_symlink():
            if self._registered_worktree_branch(root, target) == branch_name:
                return {"root": str(root), "path": str(target), "branch": branch_name, "created": True}
            raise ValueError("worktree path already exists and is not the requested worktree")
        branch_exists = _git(["show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"], root).returncode == 0
        if branch_exists:
            result = _git(["worktree", "add", str(target), branch_name], root, timeout=60)
        else:
            result = _git(["worktree", "add", "-b", branch_name, str(target), base], root, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "git worktree add failed")
        if not target.is_dir() or worktrees_root not in target.resolve().parents:
            raise PermissionError("created worktree escapes the managed directory")
        return {"root": str(root), "path": str(target), "branch": branch_name, "created": True}

    def cleanup_worktree(self, raw_root: str, raw_target: str, archive_dir: Path) -> dict[str, Any]:
        root = self._root(raw_root)
        target = Path(raw_target).expanduser().resolve()
        worktrees_root = self._managed_worktrees_root(root)
        if target == worktrees_root or worktrees_root not in target.parents:
            raise PermissionError("cleanup target is outside the managed worktrees directory")
        if not target.exists():
            return {"removed": True, "already_absent": True, "path": str(target)}
        status = _git(["-C", str(target), "status", "--porcelain=v1"], root)
        untracked = _git(["-C", str(target), "ls-files", "--others", "--exclude-standard"], root)
        if untracked.returncode != 0:
            raise RuntimeError(untracked.stderr.strip() or "git ls-files failed while archiving worktree")
        ignored_secrets = _git(
            [
                "-C",
                str(target),
                "ls-files",
                "--others",
                "--ignored",
                "--exclude-standard",
                "--",
                *_secret_include_pathspecs(),
            ],
            root,
        )
        if ignored_secrets.returncode != 0:
            raise RuntimeError(ignored_secrets.stderr.strip() or "git ls-files failed while scanning secrets")
        untracked_paths = untracked.stdout.splitlines()
        ignored_secret_paths = [path for path in ignored_secrets.stdout.splitlines() if _is_secret_path(path)]
        dirty = bool(status.stdout.strip() or ignored_secret_paths)
        archive_path = None
        if dirty:
            if archive_dir.is_symlink():
                raise PermissionError("archive directory must not be a symbolic link")
            _ensure_private_dir(archive_dir)
            stamp = now_ms()
            archive_path = archive_dir / f"{target.name}-{stamp}"
            if archive_path.is_symlink():
                raise PermissionError("archive path must not be a symbolic link")
            _ensure_private_dir(archive_path)
            patch = _git(
                [
                    "-C",
                    str(target),
                    "diff",
                    "HEAD",
                    "--binary",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--",
                    ".",
                    *_secret_pathspecs(),
                ],
                root,
                timeout=60,
            )
            if patch.returncode != 0:
                raise RuntimeError(patch.stderr.strip() or "git diff failed while archiving worktree")
            changed = _git(["-C", str(target), "diff", "--name-only", "HEAD"], root)
            changed_paths = changed.stdout.splitlines() if changed.returncode == 0 else []
            excluded_secrets = sorted(
                {path for path in [*changed_paths, *untracked_paths, *ignored_secret_paths] if _is_secret_path(path)}
            )
            _write_private(archive_path / "changes.patch", patch.stdout.encode())
            _write_private(archive_path / "status.txt", status.stdout.encode())
            archived_files = ["changes.patch", "status.txt"]
            quarantined_secrets = []
            for relative in excluded_secrets:
                source = target / relative
                destination = archive_path / "secrets" / relative
                if not _contained(archive_path, destination):
                    continue
                if source.is_symlink():
                    _ensure_private_dir(destination.parent)
                    os.symlink(os.readlink(source), destination)
                elif source.is_file():
                    _write_private(destination, source.read_bytes())
                else:
                    continue
                quarantined_secrets.append(destination.relative_to(archive_path).as_posix())
            for relative in untracked_paths:
                if _is_secret_path(relative):
                    continue
                source = target / relative
                if not source.is_file() or source.is_symlink():
                    continue
                destination = archive_path / "untracked" / relative
                if not _contained(archive_path, destination):
                    continue
                _write_private(destination, source.read_bytes())
                archived_files.append(destination.relative_to(archive_path).as_posix())
            manifest = {
                "source": str(target),
                "archived_at_ms": stamp,
                "dirty": True,
                "excluded": excluded_secrets,
                "excluded_secrets": excluded_secrets,
                "excluded_secret_paths": excluded_secrets,
                "quarantined_secrets": sorted(quarantined_secrets),
                "archived_files": sorted(archived_files),
                "directory_mode": "0700",
                "file_mode": "0600",
            }
            _write_private(archive_path / "manifest.json", (json.dumps(manifest, indent=1) + "\n").encode())
        result = _git(["worktree", "remove", "--force", str(target)], root, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "git worktree remove failed")
        return {
            "removed": True,
            "path": str(target),
            "dirty": dirty,
            "archive": str(archive_path) if archive_path else None,
            "quarantined_secrets": sorted(quarantined_secrets) if archive_path else [],
            "branch_preserved": True,
        }
