"""Behavior tests for the storage-state pre-load and pre-save snapshots."""

from __future__ import annotations

from pathlib import Path

from openbrowser.browser.storage_state import (
    StorageStatePhase,
    StorageStateSavePhase,
    load_snapshot_for_configuration,
    save_snapshot_for_configuration,
)


def test_load_not_configured() -> None:
    for configured in (None, ""):
        assert load_snapshot_for_configuration(configured).phase is StorageStatePhase.NOT_CONFIGURED


def test_load_in_memory_is_skipped() -> None:
    snapshot = load_snapshot_for_configuration({"cookies": [], "origins": []})
    assert snapshot.phase is StorageStatePhase.SKIPPED
    assert "in-memory" in (snapshot.detail or "")


def test_load_wrong_type_is_failed() -> None:
    snapshot = load_snapshot_for_configuration(42)
    assert snapshot.phase is StorageStatePhase.FAILED
    assert "Unsupported storage-state source type: int" in (snapshot.error or "")


def test_load_missing_path_is_skipped(tmp_path: Path) -> None:
    snapshot = load_snapshot_for_configuration(tmp_path / "missing.json")
    assert snapshot.phase is StorageStatePhase.SKIPPED
    assert "does not exist" in (snapshot.detail or "")


def test_load_existing_file_is_pending(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text('{"cookies": []}', encoding="utf-8")
    snapshot = load_snapshot_for_configuration(path)
    assert snapshot.phase is StorageStatePhase.PENDING
    assert snapshot.bytes == path.stat().st_size


def test_load_directory_is_skipped(tmp_path: Path) -> None:
    snapshot = load_snapshot_for_configuration(tmp_path)
    assert snapshot.phase is StorageStatePhase.SKIPPED
    assert snapshot.detail == "storage-state path is not a regular file"


def test_save_not_configured() -> None:
    for configured in (None, ""):
        assert save_snapshot_for_configuration(configured).phase is StorageStateSavePhase.NOT_CONFIGURED


def test_save_in_memory_is_skipped() -> None:
    snapshot = save_snapshot_for_configuration({"cookies": []})
    assert snapshot.phase is StorageStateSavePhase.SKIPPED
    assert "in-memory" in (snapshot.detail or "")


def test_save_wrong_type_is_failed() -> None:
    snapshot = save_snapshot_for_configuration(42)
    assert snapshot.phase is StorageStateSavePhase.FAILED
    assert "Unsupported storage-state source type: int" in (snapshot.error or "")


def test_save_missing_path_is_idle(tmp_path: Path) -> None:
    snapshot = save_snapshot_for_configuration(tmp_path / "new.json")
    assert snapshot.phase is StorageStateSavePhase.IDLE
    assert snapshot.path


def test_save_existing_file_is_idle(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("{}", encoding="utf-8")
    snapshot = save_snapshot_for_configuration(path)
    assert snapshot.phase is StorageStateSavePhase.IDLE


def test_save_directory_is_failed(tmp_path: Path) -> None:
    snapshot = save_snapshot_for_configuration(tmp_path)
    assert snapshot.phase is StorageStateSavePhase.FAILED
    assert snapshot.error == "storage-state path is not a regular file"
    assert snapshot.detail == "storage_state must be a file path or a new file path"
