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
    "GIT_ASKPASS": "/usr/bin/false" if os.path.exists("/usr/bin/false") else "/bin/false",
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

    def _default_projects_base(self) -> Path:
        # Never default into macOS TCC-protected Documents or Desktop: the broker is a
        # separate process and would trigger a system permission prompt on first project.
        return Path.home() / "Projects"

    def _resolve_new_project_path(self, target: str, name: str) -> Path:
        raw = target.strip() or name.strip()
        if not raw:
            raise ValueError("enter a project name or folder path")
        if "\x00" in raw:
            raise ValueError("path must not contain NUL bytes")
        candidate = Path(raw).expanduser()
        if ".." in candidate.parts:
            raise ValueError("path must not contain '..' traversal segments")
        if candidate.parent == candidate:
            raise ValueError("the filesystem root cannot be used as a project folder")
        if candidate.is_absolute():
            return candidate
        return self._default_projects_base() / candidate

    def _persist_registered_root(self, resolved: Path) -> None:
        self.roots[str(resolved)] = resolved
        if not self.config_path:
            return
        configured: list[str] = []
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text())
                if isinstance(raw, list):
                    configured = [item for item in raw if isinstance(item, str)]
            except ValueError:
                configured = []
        path_str = str(resolved)
        if path_str not in configured:
            configured.append(path_str)
            _write_private(self.config_path, (json.dumps(configured, indent=1) + "\n").encode())

    def add_source_preview(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_kind = str(payload.get("source_kind") or "auto")
        target = str(payload.get("target") or "").strip()
        name_hint = str(payload.get("name") or "").strip()
        effective = target or name_hint
        kind = raw_kind
        if kind == "auto":
            if effective.startswith(("https://", "git@")):
                kind = "git_url"
            elif effective and Path(effective).expanduser().is_dir():
                kind = "local_folder"
            else:
                kind = "new_project"
        if kind == "local_folder":
            if not effective:
                return {
                    "source_kind": kind,
                    "target": effective,
                    "valid": False,
                    "reason": "Select a local folder or enter a directory path.",
                    "prerequisites": [],
                    "requires_confirmation": False,
                }
            candidate = Path(effective).expanduser()
            if "\x00" in effective or ".." in candidate.parts:
                return {
                    "source_kind": kind,
                    "target": effective,
                    "valid": False,
                    "reason": "path must not contain '..' traversal segments",
                    "prerequisites": [],
                    "requires_confirmation": False,
                }
            if not candidate.exists():
                return {
                    "source_kind": kind,
                    "target": effective,
                    "valid": False,
                    "reason": "Local folder does not exist.",
                    "prerequisites": [],
                    "requires_confirmation": False,
                }
            if not candidate.is_dir():
                return {
                    "source_kind": kind,
                    "target": effective,
                    "valid": False,
                    "reason": "Selected path is a file, not a folder.",
                    "prerequisites": [],
                    "requires_confirmation": False,
                }
            resolved = candidate.resolve()
            if resolved.parent == resolved:
                return {
                    "source_kind": kind,
                    "target": effective,
                    "valid": False,
                    "reason": "The filesystem root cannot be opened as a project folder.",
                    "prerequisites": [],
                    "requires_confirmation": False,
                }
            is_git = (resolved / ".git").exists()
            branch_res = _git(["rev-parse", "--abbrev-ref", "HEAD"], resolved) if is_git else None
            branch = branch_res.stdout.strip() if branch_res and branch_res.returncode == 0 else None
            return {
                "source_kind": kind,
                "target": effective,
                "resolved_path": str(resolved),
                "name": name_hint or resolved.name or "project",
                "exists": True,
                "will_create": False,
                "is_git_repo": is_git,
                "branch": branch,
                "valid": True,
                "prerequisites": [],
                "requires_confirmation": False,
            }
        if kind == "new_project":
            try:
                resolved = self._resolve_new_project_path(target, name_hint)
            except ValueError as err:
                return {
                    "source_kind": kind,
                    "target": effective,
                    "valid": False,
                    "reason": str(err),
                    "prerequisites": [],
                    "requires_confirmation": False,
                }
            if resolved.exists() and not resolved.is_dir():
                return {
                    "source_kind": kind,
                    "target": effective,
                    "resolved_path": str(resolved),
                    "valid": False,
                    "reason": "A file already exists at that path.",
                    "prerequisites": [],
                    "requires_confirmation": False,
                }
            return {
                "source_kind": kind,
                "target": effective,
                "resolved_path": str(resolved),
                "name": name_hint or resolved.name or "project",
                "exists": resolved.exists(),
                "will_create": not resolved.exists(),
                "is_git_repo": (resolved / ".git").exists(),
                "valid": True,
                "prerequisites": [],
                "requires_confirmation": False,
            }
        if kind == "git_url":
            if not effective.startswith(("https://", "git@")):
                return {
                    "source_kind": kind,
                    "target": effective,
                    "valid": False,
                    "reason": "Git URL must start with https:// or git@.",
                    "prerequisites": ["git CLI available"],
                    "requires_confirmation": False,
                }
            repo_name = effective.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1].removesuffix(".git")
            dest = self._default_projects_base() / repo_name
            return {
                "source_kind": kind,
                "target": effective,
                "clone_url": effective,
                "resolved_path": str(dest),
                "name": name_hint or repo_name,
                "will_create": not dest.exists(),
                "valid": bool(repo_name and repo_name not in (".", "..")),
                "prerequisites": ["git CLI available"],
                "requires_confirmation": False,
            }
        if kind == "github_repo":
            valid = bool(effective and "/" in effective and " " not in effective and ".." not in effective)
            repo_name = effective.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git") if valid else ""
            dest = str(self._default_projects_base() / repo_name) if valid and repo_name else None
            return {
                "source_kind": kind,
                "target": effective,
                "resolved_path": dest,
                "name": name_hint or repo_name,
                "valid": valid,
                "reason": None if valid else "Enter owner/repository (for example, org/repo).",
                "setup_required": True,
                "prerequisites": ["GitHub OAuth or CLI auth disclosed before clone; no token in URL"],
                "requires_confirmation": False,
            }
        raise ValueError("unsupported source_kind")

    def add_source_commit(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not bool(payload.get("confirmed")):
            raise ValueError("explicit confirmation is required to register a project source")
        preview = self.add_source_preview(payload)
        if not preview.get("valid"):
            raise ValueError(str(preview.get("reason") or "invalid project source"))
        kind = str(preview["source_kind"])
        resolved_path = Path(str(preview["resolved_path"]))
        if kind == "new_project":
            if resolved_path.exists() and not resolved_path.is_dir():
                raise ValueError("target path exists and is a file, not a directory")
            if not resolved_path.exists():
                resolved_path.mkdir(parents=True, exist_ok=True)
                if not (resolved_path / ".git").exists():
                    init = _git(["init", "-b", "main"], resolved_path)
                    if init.returncode != 0:
                        _git(["init"], resolved_path)
            resolved_path = resolved_path.resolve()
        elif kind == "local_folder":
            resolved_path = resolved_path.resolve()
            if not resolved_path.is_dir():
                raise ValueError("target must be a directory")
            if resolved_path.parent == resolved_path:
                raise ValueError("the filesystem root cannot be opened as a project folder")
        elif kind in ("git_url", "github_repo"):
            target = str(preview["target"])
            clone_url = (
                f"https://github.com/{target}.git"
                if kind == "github_repo" and not target.startswith(("https://", "git@"))
                else target
            )
            if not resolved_path.exists():
                resolved_path.parent.mkdir(parents=True, exist_ok=True)
                clone = _run(
                    [*GIT_SAFE_ARGS, "clone", "--", clone_url, str(resolved_path)],
                    resolved_path.parent,
                    timeout=120,
                )
                if clone.returncode != 0:
                    raise RuntimeError(clone.stderr.strip() or "git clone failed")
            resolved_path = resolved_path.resolve()
        self._persist_registered_root(resolved_path)
        branch_res = _git(["rev-parse", "--abbrev-ref", "HEAD"], resolved_path)
        branch = branch_res.stdout.strip() if branch_res.returncode == 0 else "main"
        return {
            "id": str(resolved_path),
            "name": str(preview.get("name") or resolved_path.name or "project"),
            "path": str(resolved_path),
            "branch": branch,
            "source_kind": kind,
            "worktrees": [],
            "created_at_ms": now_ms(),
        }

    def pick_local_folder(self, initial_dir: str | None = None, prompt: str | None = None) -> dict[str, Any]:
        import sys

        title = (prompt or "").strip() or "Choose a project folder"
        start = Path(initial_dir).expanduser() if initial_dir else self.default_root
        if not start.is_dir():
            start = Path.home()
        picked: str | None = None
        if sys.platform == "darwin":
            script = (
                "on run argv\n"
                "  set promptText to item 1 of argv\n"
                "  set defaultDir to item 2 of argv\n"
                "  try\n"
                '    if defaultDir is not "" then\n'
                "      set chosenFolder to choose folder with prompt promptText "
                "default location (POSIX file defaultDir)\n"
                "    else\n"
                "      set chosenFolder to choose folder with prompt promptText\n"
                "    end if\n"
                "    return POSIX path of chosenFolder\n"
                "  on error number -128\n"
                '    return "__OPENBROWSER_CANCELLED__"\n'
                "  end try\n"
                "end run\n"
            )
            proc = subprocess.run(
                ["/usr/bin/osascript", "-e", script, "--", title, str(start)],
                text=True,
                capture_output=True,
                timeout=300,
                check=False,
            )
            out = proc.stdout.strip()
            if out and out != "__OPENBROWSER_CANCELLED__":
                picked = out
        elif sys.platform == "win32":
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$d.Description = $env:OB_PICK_TITLE; $d.ShowNewFolderButton = $true; "
                "if ($env:OB_PICK_DIR -and (Test-Path -LiteralPath $env:OB_PICK_DIR)) "
                "{ $d.SelectedPath = $env:OB_PICK_DIR }; "
                "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) "
                "{ [Console]::Out.WriteLine($d.SelectedPath) }"
            )
            env = {**os.environ, "OB_PICK_TITLE": title, "OB_PICK_DIR": str(start)}
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps],
                text=True,
                capture_output=True,
                timeout=300,
                env=env,
                check=False,
            )
            if proc.stdout.strip():
                picked = proc.stdout.strip()
        else:
            filename_arg = f"--filename={str(start).rstrip('/')}/"
            for cmd in (
                ["zenity", "--file-selection", "--directory", f"--title={title}", filename_arg],
                ["kdialog", "--getexistingdirectory", str(start), "--title", title],
                ["yad", "--file", "--directory", f"--title={title}", filename_arg],
            ):
                if shutil.which(cmd[0]):
                    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=300, check=False)
                    if proc.returncode == 0 and proc.stdout.strip():
                        picked = proc.stdout.strip()
                    break
        if not picked:
            return {"cancelled": True, "path": None}
        resolved = Path(picked.rstrip("/\\") or picked).resolve()
        if not resolved.is_dir():
            raise ValueError("selected path is not a directory")
        is_git = (resolved / ".git").exists()
        branch_res = _git(["rev-parse", "--abbrev-ref", "HEAD"], resolved) if is_git else None
        branch = branch_res.stdout.strip() if branch_res and branch_res.returncode == 0 else None
        return {
            "cancelled": False,
            "path": str(resolved),
            "name": resolved.name or "project",
            "is_git_repo": is_git,
            "branch": branch,
        }
