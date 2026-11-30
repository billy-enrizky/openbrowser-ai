"""Hash complete installed payload trees and reject snapshot-time mutation."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import stat
from collections.abc import Mapping
from pathlib import Path

_READ_SIZE = 1024 * 1024
_NOFOLLOW = getattr(os, "O_NOFOLLOW", None)
_DIRECTORY = getattr(os, "O_DIRECTORY", None)


def _fail(reason: str) -> None:
    raise RuntimeError(f"payload_snapshot_failed:{reason}")


def _signature(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _mode(value: os.stat_result) -> int:
    return stat.S_IMODE(value.st_mode)


def _read_hash(fd: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while data := os.read(fd, _READ_SIZE):
        digest.update(data)
        size += len(data)
    return digest.hexdigest(), size


def _normalized_link_target(root: Path, link_path: str, target: str) -> str:
    if not target or "\x00" in target:
        _fail("symlink_target_invalid")
    if os.path.isabs(target):
        absolute = os.path.abspath(target)
        try:
            if os.path.commonpath((str(root), absolute)) != str(root):
                _fail("symlink_escape")
            relative = os.path.relpath(absolute, root)
        except (OSError, ValueError):
            _fail("symlink_escape")
    else:
        relative = posixpath.normpath(posixpath.join(posixpath.dirname(link_path), target))
    relative = relative.replace(os.sep, "/")
    if relative in {"", ".", ".."} or relative.startswith("../") or relative.startswith("/"):
        _fail("symlink_escape")
    return relative


def _open_directory(parent_fd: int, name: str, before: os.stat_result) -> int:
    flags = os.O_RDONLY | _DIRECTORY | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISDIR(opened.st_mode) or _signature(opened) != _signature(before):
            _fail("directory_changed")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_parent(root_fd: int, relative: str) -> tuple[int, str]:
    parts = relative.split("/")
    if not parts or any(part in {"", ".", ".."} for part in parts):
        _fail("path_invalid")
    parent_fd = os.dup(root_fd)
    try:
        for name in parts[:-1]:
            before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISDIR(before.st_mode):
                _fail("directory_symlink_or_non_directory")
            child_fd = _open_directory(parent_fd, name, before)
            os.close(parent_fd)
            parent_fd = child_fd
        return parent_fd, parts[-1]
    except BaseException:
        os.close(parent_fd)
        raise


def _read_regular_relative(
    root: Path,
    root_fd: int,
    relative: str,
    seen: frozenset[str] = frozenset(),
) -> tuple[str, int, int]:
    """Read a regular file through no-follow directory descriptors."""
    if relative in seen:
        _fail("symlink_cycle")
    parent_fd, name = _open_parent(root_fd, relative)
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISLNK(before.st_mode):
            target = os.readlink(name, dir_fd=parent_fd)
            target_relative = _normalized_link_target(root, relative, target)
            result = _read_regular_relative(root, root_fd, target_relative, seen | {relative})
            after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if _signature(before) != _signature(after) or os.readlink(name, dir_fd=parent_fd) != target:
                _fail("symlink_changed")
            return result
        if not stat.S_ISREG(before.st_mode):
            _fail("symlink_target_not_regular")
        flags = os.O_RDONLY | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(name, flags, dir_fd=parent_fd)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or _signature(opened) != _signature(before):
                _fail("file_changed_before_read")
            digest, size = _read_hash(fd)
            finished = os.fstat(fd)
            current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if _signature(opened) != _signature(finished) or _signature(opened) != _signature(current):
                _fail("file_changed_during_read")
            if size != opened.st_size:
                _fail("file_size_changed")
            return digest, size, _mode(opened)
        finally:
            os.close(fd)
    finally:
        os.close(parent_fd)


def _scan_directory(
    root: Path,
    root_fd: int,
    directory_fd: int,
    relative: str,
    entries: list[dict],
    metadata: dict[str, dict],
) -> None:
    before = os.fstat(directory_fd)
    if not stat.S_ISDIR(before.st_mode):
        _fail("directory_changed")
    try:
        names = sorted(os.listdir(directory_fd))
    except OSError as error:
        raise RuntimeError("payload_snapshot_failed:directory_unreadable") from error
    metadata[relative] = {"kind": "directory", "stat": _signature(before), "children": names}
    entries.append({"path": relative, "kind": "directory", "mode": _mode(before)})
    for name in names:
        if name in {"", ".", ".."} or "/" in name or "\x00" in name:
            _fail("entry_name_invalid")
        child = name if relative == "." else f"{relative}/{name}"
        value = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISDIR(value.st_mode):
            child_fd = _open_directory(directory_fd, name, value)
            try:
                _scan_directory(root, root_fd, child_fd, child, entries, metadata)
                current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                if _signature(value) != _signature(current):
                    _fail("directory_entry_changed")
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(value.st_mode):
            digest, size, mode = _read_regular_relative(root, root_fd, child)
            metadata[child] = {"kind": "file", "stat": _signature(value)}
            entries.append({"path": child, "kind": "file", "mode": mode, "bytes": size, "sha256": digest})
        elif stat.S_ISLNK(value.st_mode):
            target = os.readlink(name, dir_fd=directory_fd)
            target_relative = _normalized_link_target(root, child, target)
            digest, size, mode = _read_regular_relative(root, root_fd, target_relative)
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if _signature(value) != _signature(current) or os.readlink(name, dir_fd=directory_fd) != target:
                _fail("symlink_changed")
            metadata[child] = {"kind": "symlink", "stat": _signature(value), "target": target}
            entries.append(
                {
                    "path": child,
                    "kind": "symlink",
                    "mode": mode,
                    "bytes": size,
                    "sha256": digest,
                    "target_sha256": hashlib.sha256(os.fsencode(target_relative)).hexdigest(),
                }
            )
        else:
            _fail("special_file")
    after = os.fstat(directory_fd)
    if _signature(before) != _signature(after) or sorted(os.listdir(directory_fd)) != names:
        _fail("directory_changed_during_scan")


def _verify_directory(directory_fd: int, relative: str, metadata: dict[str, dict]) -> None:
    expected = metadata.get(relative)
    if expected is None or expected["kind"] != "directory":
        _fail("directory_inventory_changed")
    before = os.fstat(directory_fd)
    if _signature(before) != expected["stat"]:
        _fail("directory_changed_after_scan")
    names = sorted(os.listdir(directory_fd))
    if names != expected["children"]:
        _fail("directory_inventory_changed")
    for name in names:
        child = name if relative == "." else f"{relative}/{name}"
        saved = metadata.get(child)
        if saved is None:
            _fail("entry_added_after_scan")
        current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if _signature(current) != saved["stat"]:
            _fail("entry_changed_after_scan")
        if saved["kind"] == "directory":
            child_fd = _open_directory(directory_fd, name, current)
            try:
                _verify_directory(child_fd, child, metadata)
            finally:
                os.close(child_fd)
            if _signature(os.stat(name, dir_fd=directory_fd, follow_symlinks=False)) != saved["stat"]:
                _fail("directory_entry_changed_after_scan")
        elif saved["kind"] == "file":
            flags = os.O_RDONLY | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(name, flags, dir_fd=directory_fd)
            try:
                if _signature(os.fstat(fd)) != saved["stat"]:
                    _fail("file_changed_after_scan")
            finally:
                os.close(fd)
        elif saved["kind"] == "symlink":
            if os.readlink(name, dir_fd=directory_fd) != saved["target"]:
                _fail("symlink_target_changed_after_scan")
        else:
            _fail("entry_kind_changed_after_scan")
    if _signature(os.fstat(directory_fd)) != expected["stat"] or sorted(os.listdir(directory_fd)) != names:
        _fail("directory_changed_after_scan")


def _scan_root(path: Path) -> tuple[dict, Path, Path, dict[str, dict]]:
    if _NOFOLLOW is None or _DIRECTORY is None:
        _fail("secure_open_unavailable")
    try:
        raw_root = os.fspath(path)
        root_path = Path(os.path.abspath(raw_root))
        root_entry = os.lstat(root_path)
        if stat.S_ISLNK(root_entry.st_mode):
            _fail("root_symlink")
        root = root_path.resolve(strict=True)
        entries: list[dict] = []
        metadata: dict[str, dict] = {}
        flags = os.O_RDONLY | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
        root_fd = os.open(root, flags | (_DIRECTORY if stat.S_ISDIR(root_entry.st_mode) else 0))
        try:
            opened = os.fstat(root_fd)
            if _signature(opened) != _signature(root_entry):
                _fail("root_changed_before_scan")
            if stat.S_ISDIR(opened.st_mode):
                _scan_directory(root, root_fd, root_fd, ".", entries, metadata)
                _verify_directory(root_fd, ".", metadata)
            elif stat.S_ISREG(opened.st_mode):
                digest, size = _read_hash(root_fd)
                finished = os.fstat(root_fd)
                current = os.lstat(root)
                if _signature(opened) != _signature(finished) or _signature(opened) != _signature(current):
                    _fail("root_file_changed")
                if size != opened.st_size:
                    _fail("root_file_size_changed")
                metadata["."] = {"kind": "file", "stat": _signature(opened)}
                entries.append({"path": ".", "kind": "file", "mode": _mode(opened), "bytes": size, "sha256": digest})
            else:
                _fail("root_not_regular_or_directory")
            if (
                _signature(os.fstat(root_fd)) != _signature(root_entry)
                or _signature(os.lstat(root)) != _signature(root_entry)
                or _signature(os.lstat(root_path)) != _signature(root_entry)
            ):
                _fail("root_changed_after_scan")
        finally:
            os.close(root_fd)
    except (OSError, TypeError, ValueError) as error:
        if isinstance(error, RuntimeError):
            raise
        raise RuntimeError("payload_snapshot_failed:filesystem_error") from error
    entries.sort(key=lambda item: item["path"])
    manifest_bytes = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return (
        {
            "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "manifest": entries,
            "file_count": sum(entry["kind"] in {"file", "symlink"} for entry in entries),
            "bytes": sum(entry.get("bytes", 0) for entry in entries),
        },
        root,
        root_path,
        metadata,
    )


def _verify_saved_root(root: Path, root_path: Path, metadata: dict[str, dict]) -> None:
    try:
        saved = metadata["."]
        flags = os.O_RDONLY | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
        if saved["kind"] == "directory":
            fd = os.open(root, flags | _DIRECTORY)
            try:
                if (
                    _signature(os.fstat(fd)) != saved["stat"]
                    or _signature(os.lstat(root)) != saved["stat"]
                    or _signature(os.lstat(root_path)) != saved["stat"]
                ):
                    _fail("root_changed_after_other_roots")
                _verify_directory(fd, ".", metadata)
            finally:
                os.close(fd)
        elif saved["kind"] == "file":
            fd = os.open(root, flags)
            try:
                if (
                    _signature(os.fstat(fd)) != saved["stat"]
                    or _signature(os.lstat(root)) != saved["stat"]
                    or _signature(os.lstat(root_path)) != saved["stat"]
                ):
                    _fail("root_file_changed_after_other_roots")
            finally:
                os.close(fd)
        else:
            _fail("root_kind_invalid")
    except OSError as error:
        raise RuntimeError("payload_snapshot_failed:root_changed_after_other_roots") from error


def snapshot_payload(roots: Mapping[str, str | os.PathLike[str]]) -> dict[str, dict]:
    """Return relocation-stable per-root content manifests, failing closed.

    The manifest includes all regular-file bytes, file-symlink target bytes,
    executable modes and empty directories. It excludes absolute paths and
    timestamps. This is a bounded pre/post snapshot, not a proof against an
    actor that changes and restores payload between observations.
    """
    if not isinstance(roots, Mapping):
        raise TypeError("roots must be a label-to-path mapping")
    labels = list(roots)
    if any(not isinstance(label, str) or not label or "/" in label or "\x00" in label for label in labels):
        _fail("root_label_invalid")
    result = {}
    pending = []
    for label in sorted(labels):
        value, root, root_path, metadata = _scan_root(Path(roots[label]))
        result[label] = value
        pending.append((root, root_path, metadata))
    for root, root_path, metadata in pending:
        _verify_saved_root(root, root_path, metadata)
    return result
