"""Offline conversion from split agent-run storage to the legacy full-map format."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .agent_runs import ACTIVE_STATUSES, RUN_INDEX_SCHEMA, RUN_RECORD_SCHEMA
from .store import SCHEMA_VERSION, ensure_private_dir, write_versioned

_RUN_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _safe_run_id(value: Any) -> str:
    if not isinstance(value, str) or not _RUN_ID.fullmatch(value) or value in (".", ".."):
        raise ValueError("malformed agent run id")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_envelope(path: Path) -> Any:
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise ValueError(f"missing state file: {path}") from error
    except ValueError as error:
        raise ValueError(f"malformed JSON in {path}") from error
    if not isinstance(raw, dict) or not isinstance(raw.get("schema_version"), int):
        raise ValueError(f"{path} is not a versioned envelope")
    version = int(raw["schema_version"])
    if version > SCHEMA_VERSION:
        raise ValueError(f"{path} has unsupported schema version {version}")
    if "data" not in raw:
        raise ValueError(f"{path} has no data member")
    return raw["data"]


def _write_private_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1, sort_keys=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _quarantine_path(data_dir: Path, requested: Path | None) -> Path:
    if requested is not None:
        path = requested.expanduser().resolve()
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = data_dir / f"run-storage-quarantine-{stamp}"
    if path.exists():
        raise ValueError(f"quarantine path already exists: {path}")
    return path


def convert_split_runs_to_legacy(
    data_dir: Path,
    *,
    quarantine_dir: Path | None = None,
) -> dict[str, Any]:
    """Convert split v2 run storage to a legacy full-map runs.json.

    The broker must be stopped before this offline maintenance command runs.
    Active runs are refused. The original index and record directory are copied
    or moved into a private quarantine directory before the legacy file is
    committed, and the new file is read back before the record directory moves.
    """
    source = Path(data_dir).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"data directory not found: {source}")
    index_path = source / "runs.json"
    records_dir = source / "runs.d"
    if not index_path.exists():
        return {
            "status": "absent",
            "changed": False,
            "data_dir": str(source),
            "run_count": 0,
        }
    index_data = _read_envelope(index_path)
    if isinstance(index_data, dict) and index_data.get("schema") == RUN_INDEX_SCHEMA:
        entries = index_data.get("runs")
        if not isinstance(entries, list):
            raise ValueError("split run index has no runs array")
        indexed_ids: list[str] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("split run index contains a non-object entry")
            run_id = _safe_run_id(entry.get("run_id"))
            if entry.get("status") in ACTIVE_STATUSES:
                raise ValueError(f"active run must finish before rollback: {run_id}")
            indexed_ids.append(run_id)
        if len(set(indexed_ids)) != len(indexed_ids):
            raise ValueError("split run index contains duplicate run ids")

        if records_dir.is_symlink():
            raise ValueError(f"refusing to convert symlinked record directory: {records_dir}")
        if records_dir.exists() and not records_dir.is_dir():
            raise ValueError(f"record path is not a directory: {records_dir}")
        actual_files = (
            {path.stem: path for path in records_dir.glob("*.json") if path.is_file()} if records_dir.is_dir() else {}
        )
        indexed_set = set(indexed_ids)
        extra = sorted(set(actual_files) - indexed_set)
        if extra:
            raise ValueError(f"unindexed run records present: {', '.join(extra[:5])}")
        missing = sorted(indexed_set - set(actual_files))
        if missing:
            raise ValueError(f"indexed run records missing: {', '.join(missing[:5])}")

        legacy: dict[str, dict[str, Any]] = {}
        record_hashes: dict[str, str] = {}
        for run_id in sorted(indexed_ids):
            record_path = actual_files[run_id]
            record_data = _read_envelope(record_path)
            if not isinstance(record_data, dict) or record_data.get("schema") != RUN_RECORD_SCHEMA:
                raise ValueError(f"malformed run record envelope: {run_id}")
            record = record_data.get("run")
            if not isinstance(record, dict) or record.get("run_id") != run_id:
                raise ValueError(f"run record id mismatch: {run_id}")
            if record.get("status") in ACTIVE_STATUSES:
                raise ValueError(f"active run must finish before rollback: {run_id}")
            legacy[run_id] = record
            record_hashes[run_id] = _sha256(record_path)

        if quarantine_dir is not None:
            quarantine = quarantine_dir.expanduser().resolve()
            if quarantine.exists():
                if not quarantine.is_dir() or (quarantine / "runs.d").exists():
                    raise ValueError(f"quarantine path is not reusable: {quarantine}")
                ensure_private_dir(quarantine)
            else:
                ensure_private_dir(quarantine)
        else:
            quarantine = _quarantine_path(source, None)
            ensure_private_dir(quarantine)
        backup_index = quarantine / "runs.json.v2"
        shutil.copy2(index_path, backup_index)
        os.chmod(backup_index, 0o600)
        staged_index = index_path.with_name("runs.json.legacy-staged")
        write_versioned(staged_index, legacy)
        staged = _read_envelope(staged_index)
        if staged != legacy:
            with contextlib.suppress(OSError):
                staged_index.unlink()
            raise RuntimeError("legacy run map verification failed before replace")
        try:
            os.replace(staged_index, index_path)
        except Exception:
            with contextlib.suppress(OSError):
                staged_index.unlink()
            raise
        try:
            verified = _read_envelope(index_path)
            if verified != legacy:
                raise RuntimeError("legacy run map verification failed after replace")
        except Exception:
            with contextlib.suppress(Exception):
                write_versioned(index_path, index_data)
            with contextlib.suppress(OSError):
                staged_index.unlink()
            raise
        if records_dir.exists():
            shutil.move(str(records_dir), str(quarantine / "runs.d"))
        return {
            "status": "converted",
            "changed": True,
            "data_dir": str(source),
            "run_count": len(legacy),
            "index_sha256": _sha256(backup_index),
            "legacy_sha256": _sha256(index_path),
            "record_sha256": record_hashes,
            "quarantine_dir": str(quarantine),
        }

    if not isinstance(index_data, dict):
        raise ValueError("runs.json is neither a split index nor a legacy run map")
    for run_id, record in index_data.items():
        _safe_run_id(run_id)
        if not isinstance(record, dict) or record.get("run_id") != run_id:
            raise ValueError(f"malformed legacy run record: {run_id}")
    orphan_detected = records_dir.exists() or records_dir.is_symlink()
    quarantine_path: Path | None = None
    recovered = False
    if orphan_detected:
        if records_dir.is_symlink():
            raise ValueError(f"refusing to quarantine symlinked record directory: {records_dir}")
        if not records_dir.is_dir():
            raise ValueError(f"record path is not a directory: {records_dir}")
        if quarantine_dir is not None and quarantine_dir.expanduser().resolve().exists():
            quarantine_path = ensure_private_dir(quarantine_dir.expanduser().resolve())
        else:
            quarantine_path = _quarantine_path(source, quarantine_dir)
            ensure_private_dir(quarantine_path)
        target_records = quarantine_path / "runs.d"
        if target_records.exists():
            raise ValueError(f"quarantine already contains runs.d: {target_records}")
        shutil.move(str(records_dir), str(target_records))
        recovered = True
    return {
        "status": "recovered_quarantine" if recovered else "already_legacy",
        "changed": recovered,
        "data_dir": str(source),
        "run_count": len(index_data),
        "legacy_sha256": _sha256(index_path),
        "orphan_records_dir": records_dir.exists(),
        "quarantine_dir": str(quarantine_path) if quarantine_path is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--quarantine", default=None)
    parser.add_argument("--receipt", default=None)
    args = parser.parse_args(argv)
    report = convert_split_runs_to_legacy(
        Path(args.data_dir),
        quarantine_dir=Path(args.quarantine) if args.quarantine else None,
    )
    if args.receipt:
        _write_private_json(Path(args.receipt).expanduser().resolve(), report)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
