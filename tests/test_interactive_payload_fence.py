"""Installed-payload fencing against fake filesystem trees, with no providers."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
from pathlib import Path

import pytest


def snapshot(roots):
    # Import in the test call so the missing implementation produces test failures.
    return importlib.import_module("benchmarks.interactive.payload_fence").snapshot_payload(roots)


@pytest.fixture
def payload(tmp_path):
    root = tmp_path / "installed"
    root.mkdir(mode=0o755)
    (root / "empty").mkdir(mode=0o755)
    (root / "__pycache__").mkdir(mode=0o755)
    for name, content, mode in (
        ("__pycache__/provider.cpython-312.pyc", b"bytecode", 0o644),
        ("provider.py", b"raise AssertionError('never import provider')\n", 0o644),
        ("resource.bin", b"\x00\xffpayload", 0o644),
        ("run", b"#!/bin/false\n", 0o755),
        ("zero", b"", 0o644),
    ):
        path = root / name
        path.write_bytes(content)
        path.chmod(mode)
    return root


def after_read(monkeypatch, path, change, *, eof=False):
    """Make a real filesystem change at a deterministic point in a streamed read."""
    inode = path.stat().st_ino
    read = os.read
    called = []

    def racing_read(fd, size):
        data = read(fd, size)
        if not called and os.fstat(fd).st_ino == inode and (not eof or not data):
            called.append(True)
            change()
        return data

    monkeypatch.setattr(os, "read", racing_read)
    return called


def test_full_manifest_is_sorted_and_counts_all_bytes_including_bytecode(payload):
    result = snapshot({"dependency": payload})["dependency"]
    manifest = result["manifest"]
    assert [entry["path"] for entry in manifest] == [
        ".",
        "__pycache__",
        "__pycache__/provider.cpython-312.pyc",
        "empty",
        "provider.py",
        "resource.bin",
        "run",
        "zero",
    ]
    assert result["file_count"] == 5
    assert result["bytes"] == sum(path.stat().st_size for path in payload.rglob("*") if path.is_file())
    assert manifest[0] == {"path": ".", "kind": "directory", "mode": 0o755}
    for entry in manifest:
        assert not Path(entry["path"]).is_absolute()
        assert ".." not in Path(entry["path"]).parts
        if entry["kind"] == "file":
            data = (payload / entry["path"]).read_bytes()
            assert entry["bytes"] == len(data)
            assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert next(entry for entry in manifest if entry["path"] == "run")["mode"] == 0o755
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert result["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert str(payload) not in json.dumps(result)


def test_order_location_and_timestamps_are_not_content(payload, tmp_path, monkeypatch):
    copied = tmp_path / "relocated"
    shutil.copytree(payload, copied)
    original = snapshot({"z": payload, "a": copied})
    for path in [copied, *copied.rglob("*")]:
        os.utime(path, ns=(1_000_000_000, 2_000_000_000))
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda path: list(reversed(listdir(path))))
    reordered = snapshot({"a": copied, "z": payload})
    assert list(original) == ["a", "z"]
    assert original == reordered
    assert original["a"] == original["z"]


@pytest.mark.parametrize("mutation", ["content", "bytecode", "executable", "rename", "add", "remove", "empty_dir"])
def test_manifest_changes_for_every_payload_change(payload, mutation):
    before = snapshot({"dependency": payload})["dependency"]
    if mutation == "content":
        (payload / "resource.bin").write_bytes(b"\x00\xffchanged")
    elif mutation == "bytecode":
        (payload / "__pycache__/provider.cpython-312.pyc").write_bytes(b"replaced")
    elif mutation == "executable":
        (payload / "run").chmod(0o644)
    elif mutation == "rename":
        (payload / "zero").rename(payload / "renamed")
    elif mutation == "add":
        (payload / "new.pyc").write_bytes(b"")
    elif mutation == "remove":
        (payload / "zero").unlink()
    else:
        (payload / "another_empty").mkdir()
    after = snapshot({"dependency": payload})["dependency"]
    assert before["sha256"] != after["sha256"]
    assert before["manifest"] != after["manifest"]


def test_empty_roots_and_regular_file_roots(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    file = tmp_path / "one.bin"
    file.write_bytes(b"one")
    result = snapshot({"empty": empty, "file": file})
    assert snapshot({}) == {}
    assert result["empty"]["file_count"] == result["empty"]["bytes"] == 0
    assert result["empty"]["manifest"] == [{"path": ".", "kind": "directory", "mode": 0o755}]
    assert result["file"]["file_count"] == 1
    assert result["file"]["bytes"] == 3
    assert result["file"]["manifest"][0]["path"] == "."


@pytest.mark.parametrize("absolute", [False, True])
def test_file_symlinks_include_resolved_content_and_mode_without_target_paths(payload, absolute):
    target = payload / "run"
    (payload / "alias").symlink_to(target if absolute else "run")
    result = snapshot({"dep": payload})["dep"]
    alias = next(entry for entry in result["manifest"] if entry["path"] == "alias")
    assert alias == {
        "path": "alias",
        "kind": "symlink",
        "mode": 0o755,
        "bytes": target.stat().st_size,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "target_sha256": hashlib.sha256(b"run").hexdigest(),
    }
    assert result["file_count"] == 6
    assert result["bytes"] == sum(path.stat().st_size for path in payload.rglob("*") if path.is_file())
    assert str(payload) not in json.dumps(result)


def test_absolute_symlinks_are_relocation_independent(payload, tmp_path):
    (payload / "alias").symlink_to(payload / "run")
    copied = tmp_path / "relocated"
    shutil.copytree(payload, copied, symlinks=True)
    (copied / "alias").unlink()
    (copied / "alias").symlink_to(copied / "run")
    assert snapshot({"dep": payload}) == snapshot({"dep": copied})


@pytest.mark.parametrize("mutation", ["target", "content", "mode"])
def test_symlink_target_bytes_and_mode_are_fenced(payload, mutation):
    target = payload / "run"
    duplicate = payload / "duplicate"
    shutil.copy2(target, duplicate)
    link = payload / "alias"
    link.symlink_to("run")
    before = snapshot({"dep": payload})["dep"]
    if mutation == "target":
        link.unlink()
        link.symlink_to("duplicate")
    elif mutation == "content":
        target.write_bytes(b"different bytes")
    else:
        target.chmod(0o644)
    after = snapshot({"dep": payload})["dep"]
    assert before["sha256"] != after["sha256"]
    assert next(e for e in before["manifest"] if e["path"] == "alias") != next(
        e for e in after["manifest"] if e["path"] == "alias"
    )


def test_nested_file_symlink_chain(payload):
    (payload / "empty" / "alias").symlink_to("../run")
    (payload / "alias").symlink_to("empty/alias")
    result = snapshot({"dep": payload})["dep"]
    assert result["file_count"] == 7
    aliases = [entry for entry in result["manifest"] if entry["kind"] == "symlink"]
    assert len(aliases) == 2
    assert all(entry["sha256"] == hashlib.sha256((payload / "run").read_bytes()).hexdigest() for entry in aliases)


@pytest.mark.parametrize("case", ["missing_root", "dangling", "cycle", "directory", "escape", "sibling_prefix"])
def test_missing_or_unsafe_links_fail_closed(payload, tmp_path, case):
    root = payload
    if case == "missing_root":
        root = payload / "absent"
    elif case == "dangling":
        (payload / "alias").symlink_to("absent")
    elif case == "cycle":
        (payload / "alias").symlink_to("other")
        (payload / "other").symlink_to("alias")
    elif case == "directory":
        (payload / "alias").symlink_to("empty", target_is_directory=True)
    else:
        outside = tmp_path / ("installed-other" if case == "sibling_prefix" else "outside")
        outside.mkdir()
        (outside / "secret").write_bytes(b"out of scope")
        (payload / "alias").symlink_to(outside / "secret")
    with pytest.raises(RuntimeError):
        snapshot({"dep": root})


def test_directory_symlink_in_target_path_fails_closed(payload):
    (payload / "shortcut").symlink_to("__pycache__", target_is_directory=True)
    (payload / "alias").symlink_to("shortcut/provider.cpython-312.pyc")
    with pytest.raises(RuntimeError):
        snapshot({"dep": payload})


def test_directory_symlink_root_fails_closed(payload, tmp_path):
    link = tmp_path / "linked-root"
    link.symlink_to(payload, target_is_directory=True)
    with pytest.raises(RuntimeError):
        snapshot({"dep": link})


def test_special_file_fails_closed_without_opening_it(payload, monkeypatch):
    os.mkfifo(payload / "fifo")
    open_fd = os.open

    def guarded_open(path, flags, *args, **kwargs):
        assert Path(path).name != "fifo", "special files must not be opened for reading"
        return open_fd(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", guarded_open)
    with pytest.raises(RuntimeError):
        snapshot({"dep": payload})


@pytest.mark.parametrize("operation", ["open", "listdir"])
def test_unreadable_payload_fails_closed(payload, monkeypatch, operation):
    original = getattr(os, operation)

    def denied(*args, **kwargs):
        if operation == "listdir" or Path(args[0]).name == "run":
            raise PermissionError("unreadable fake payload")
        return original(*args, **kwargs)

    monkeypatch.setattr(os, operation, denied)
    with pytest.raises(RuntimeError):
        snapshot({"dep": payload})


def test_hashes_stream_in_bounded_reads(payload, monkeypatch):
    content = b"x" * (3 * 1024 * 1024 + 17)
    (payload / "large.bin").write_bytes(content)
    read = os.read
    sizes = []

    def bounded_read(fd, size):
        assert 0 < size <= 1024 * 1024
        sizes.append(size)
        return read(fd, size)

    def no_read_bytes(path):
        pytest.fail("payload hashing must stream rather than materialize whole files")

    monkeypatch.setattr(os, "read", bounded_read)
    monkeypatch.setattr(Path, "read_bytes", no_read_bytes)
    result = snapshot({"dep": payload})["dep"]
    assert len(sizes) > 3
    assert (
        next(e for e in result["manifest"] if e["path"] == "large.bin")["sha256"] == hashlib.sha256(content).hexdigest()
    )


@pytest.mark.parametrize("mutation", ["bytes", "mode", "replace", "delete", "add_dir", "delete_other", "link"])
def test_in_read_changes_fail_closed(payload, monkeypatch, mutation):
    path = payload / "run"
    (payload / "alias").symlink_to("run")
    before = path.stat()

    def change():
        if mutation == "bytes":
            path.write_bytes(b"x" * before.st_size)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        elif mutation == "mode":
            path.chmod(0o644)
        elif mutation == "replace":
            replacement = payload / "replacement"
            replacement.write_bytes(b"x" * before.st_size)
            replacement.replace(path)
        elif mutation == "delete":
            path.unlink()
        elif mutation == "add_dir":
            (payload / "new_empty").mkdir()
        elif mutation == "delete_other":
            (payload / "zero").unlink()
        else:
            (payload / "alias").unlink()
            (payload / "alias").symlink_to("zero")

    called = after_read(monkeypatch, path, change)
    with pytest.raises(RuntimeError):
        snapshot({"dep": payload})
    assert called


def test_replacement_after_eof_fails_path_identity_check(payload, monkeypatch):
    path = payload / "run"

    def change():
        replacement = payload / "replacement"
        shutil.copy2(path, replacement)
        replacement.replace(path)

    called = after_read(monkeypatch, path, change, eof=True)
    with pytest.raises(RuntimeError):
        snapshot({"dep": payload})
    assert called


def test_changes_to_an_already_hashed_root_are_rejected(payload, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    trigger = other / "last"
    trigger.write_bytes(b"trigger")
    called = after_read(monkeypatch, trigger, lambda: (payload / "run").write_bytes(b"changed earlier root"))
    with pytest.raises(RuntimeError):
        snapshot({"a": payload, "z": other})
    assert called


def test_directory_swap_to_external_symlink_is_not_followed(payload, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_bytes(b"never read")
    original = os.open
    swapped = []

    def racing_open(path, flags, *args, **kwargs):
        if Path(path).name == "empty" and not swapped:
            swapped.append(True)
            (payload / "empty").rmdir()
            (payload / "empty").symlink_to(outside, target_is_directory=True)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    with pytest.raises(RuntimeError):
        snapshot({"dep": payload})
    assert swapped
