"""Verified OpenBrowser skill installation into agent skill directories."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .protocol import now_ms

EXPECTED_SHA256_ENV = "OPENBROWSER_SKILLS_SHA256"
EXPECTED_SHA256_ENV_ALIASES = (
    EXPECTED_SHA256_ENV,
    "OPENBROWSER_SKILL_SOURCE_SHA256",
    "OPENBROWSER_SKILLS_EXPECTED_SHA256",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _frontmatter(path: Path) -> dict[str, str]:
    text = path.read_text(errors="replace")
    if not text.startswith("---"):
        return {}
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}
    result: dict[str, str] = {}
    for line in parts[1].splitlines():
        match = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if match:
            result[match.group(1)] = match.group(2).strip().strip('"')
    return result


class SkillInstaller:
    def __init__(
        self,
        source: Path,
        version_file: Path,
        receipt_dir: Path,
        target_roots: list[Path] | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        self.source = source.resolve()
        self.version_file = version_file
        self.receipt_dir = receipt_dir
        self.target_roots = target_roots or [
            Path.home() / ".codex" / "skills",
            Path.home() / ".agents" / "skills",
            Path.home() / ".claude" / "skills",
        ]
        configured = expected_sha256
        if configured is None:
            for name in EXPECTED_SHA256_ENV_ALIASES:
                configured = os.environ.get(name)
                if configured is not None:
                    break
        self.expected_sha256 = configured.strip().lower() if configured is not None else None

    def _version(self) -> str:
        try:
            return str(json.loads(self.version_file.read_text()).get("version", "unknown"))
        except (OSError, ValueError):
            return "unknown"

    def _hash(self) -> str:
        digest = hashlib.sha256()
        for path in sorted(self.source.rglob("*")):
            if path.is_file():
                digest.update(path.relative_to(self.source).as_posix().encode())
                digest.update(b"\0")
                digest.update(path.read_bytes())
                digest.update(b"\0")
        return digest.hexdigest()

    @staticmethod
    def _link_destination(target: Path, raw: str | Path) -> Path:
        destination = Path(raw)
        if not destination.is_absolute():
            destination = target.parent / destination
        try:
            return destination.resolve()
        except OSError:
            return destination

    def _owned_links(self) -> dict[str, set[str]]:
        owned: dict[str, set[str]] = {}
        for path in sorted(self.receipt_dir.glob("skills-install-*.json")):
            try:
                receipt = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(receipt, dict):
                continue
            source = receipt.get("source")
            entries = receipt.get("targets")
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict) or entry.get("status") not in {"linked", "current"}:
                    continue
                target = entry.get("target")
                link = entry.get("link") or source
                if isinstance(target, str) and isinstance(link, str):
                    owned.setdefault(target, set()).add(link)
        return owned

    def inventory(self) -> dict[str, Any]:
        skills = []
        for path in sorted(self.source.glob("*/SKILL.md")):
            meta = _frontmatter(path)
            skills.append(
                {
                    "path": path.relative_to(self.source).as_posix(),
                    "name": meta.get("name"),
                    "has_description": bool(meta.get("description")),
                    "valid": bool(meta.get("name") and meta.get("description")),
                }
            )
        actual_sha256 = self._hash()
        pinned = self.expected_sha256 is not None
        digest_matches = actual_sha256 == self.expected_sha256 if pinned else None
        frontmatter_valid = all(skill["valid"] for skill in skills) and bool(skills)
        owned_links = self._owned_links()
        targets = []
        for root in self.target_roots:
            target = root / "openbrowser"
            entry = {
                "root": str(root),
                "target": str(target),
                "root_exists": root.exists(),
                "exists": target.exists() or target.is_symlink(),
            }
            if target.is_symlink():
                raw_link = os.readlink(target)
                destination = self._link_destination(target, raw_link)
                current = destination == self.source
                entry["symlink"] = raw_link
                entry["current"] = current
                if not current:
                    owned = any(
                        self._link_destination(target, recorded) == destination
                        for recorded in owned_links.get(str(target), set())
                    )
                    entry["owned"] = owned
                    if not owned:
                        entry["conflict"] = "symlink is not owned by OpenBrowser"
            elif target.exists():
                entry["symlink"] = None
                entry["current"] = False
                entry["conflict"] = "target exists and is not a symlink"
            targets.append(entry)
        return {
            "source": str(self.source),
            "version": self._version(),
            "sha256": actual_sha256,
            "pinned": pinned,
            "expected_sha256": self.expected_sha256,
            "digest_matches": digest_matches,
            "skills": skills,
            "valid": frontmatter_valid and (not pinned or bool(digest_matches)),
            "targets": targets,
        }

    def install(self) -> dict[str, Any]:
        inventory = self.inventory()
        if inventory["pinned"] and not inventory["digest_matches"]:
            raise ValueError("canonical skill source digest does not match the pinned expected sha256")
        if not inventory["valid"]:
            raise ValueError("canonical skill frontmatter is invalid")
        owned_links = self._owned_links()
        results = []
        for root in self.target_roots:
            target = root / "openbrowser"
            if not root.parent.exists():
                results.append({"root": str(root), "status": "skipped", "reason": "parent directory does not exist"})
                continue
            root.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                raw_link = os.readlink(target)
                destination = self._link_destination(target, raw_link)
                if destination == self.source:
                    results.append(
                        {
                            "root": str(root),
                            "target": str(target),
                            "status": "current",
                            "link": str(self.source),
                        }
                    )
                    continue
                owned = any(
                    self._link_destination(target, recorded) == destination
                    for recorded in owned_links.get(str(target), set())
                )
                if not owned:
                    results.append(
                        {
                            "root": str(root),
                            "target": str(target),
                            "status": "conflict",
                            "reason": "symlink is not owned by OpenBrowser",
                            "link": raw_link,
                        }
                    )
                    continue
            elif target.exists():
                results.append(
                    {
                        "root": str(root),
                        "target": str(target),
                        "status": "conflict",
                        "reason": "target exists and is not a symlink",
                    }
                )
                continue
            temporary = root / f".openbrowser.tmp-{os.getpid()}"
            if temporary.exists() or temporary.is_symlink():
                temporary.unlink()
            temporary.symlink_to(self.source, target_is_directory=True)
            os.replace(temporary, target)
            results.append({"root": str(root), "target": str(target), "status": "linked", "link": str(self.source)})
        receipt = {
            "generated_at_ms": now_ms(),
            "source": str(self.source),
            "version": inventory["version"],
            "sha256": inventory["sha256"],
            "pinned": inventory["pinned"],
            "expected_sha256": inventory["expected_sha256"],
            "digest_matches": inventory["digest_matches"],
            "skills": inventory["skills"],
            "targets": results,
        }
        self.receipt_dir.mkdir(parents=True, exist_ok=True)
        path = self.receipt_dir / f"skills-install-{now_ms()}.json"
        path.write_text(json.dumps(receipt, indent=1))
        receipt["receipt_path"] = str(path)
        return receipt
