#!/usr/bin/env python3
"""Read-only rollback compatibility check for a populated broker data directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from openbrowser.broker.agent_runs import (
    ACTIVE_STATUSES,
    RUN_INDEX_SCHEMA,
    RUN_RECORD_SCHEMA,
    AgentRunManager,
)
from openbrowser.broker.automations import AutomationStore
from openbrowser.broker.connectors import ConnectorStore
from openbrowser.broker.projects import ProjectRegistry
from openbrowser.broker.skills import SkillInstaller
from openbrowser.broker.store import (
    SCHEMA_VERSION,
    EventStore,
    HostIdentity,
    OutboxStore,
    SessionStore,
)
from openbrowser.broker.terminal import TerminalManager
from openbrowser.broker.threads import ThreadStore


class EmptySecretStore:
    def has(self, account: str) -> bool:
        return False

    def get(self, account: str) -> str | None:
        return None


VERSIONED = [
    "host.json",
    "sessions.json",
    "automations.json",
    "connectors.json",
    "terminals.json",
    "terminal-results.json",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root: Path) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "mode": stat.S_IMODE(path.stat().st_mode),
            }
    return result


def check_runs(root: Path, thread_store, terminals, redactor) -> dict[str, object]:
    path = root / "runs.json"
    if not path.exists():
        return {"present": False, "runs": 0, "storage": None}
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("schema_version"), int) or "data" not in raw:
        raise ValueError("runs.json is not a versioned envelope")
    version = int(raw["schema_version"])
    if version > SCHEMA_VERSION:
        raise ValueError(f"runs.json has future schema {version}")
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise ValueError(f"runs.json mode {oct(mode)} is group/world accessible")
    data = raw["data"]
    result: dict[str, object] = {
        "present": True,
        "schema_version": version,
        "mode": oct(mode),
    }
    if isinstance(data, dict) and data.get("schema") == RUN_INDEX_SCHEMA:
        entries = data.get("runs")
        if not isinstance(entries, list):
            raise ValueError("split run index has no runs array")
        record_dir = root / "runs.d"
        record_ids = set()
        missing: list[str] = []
        invalid: list[str] = []
        active: list[str] = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("run_id"), str):
                raise ValueError("split run index has an invalid entry")
            run_id = entry["run_id"]
            if entry.get("status") in ACTIVE_STATUSES:
                active.append(run_id)
            record_path = record_dir / f"{run_id}.json"
            if not record_path.exists():
                missing.append(run_id)
                continue
            record_raw = json.loads(record_path.read_text())
            if (
                not isinstance(record_raw, dict)
                or not isinstance(record_raw.get("schema_version"), int)
                or record_raw.get("data", {}).get("schema") != RUN_RECORD_SCHEMA
                or record_raw.get("data", {}).get("run", {}).get("run_id") != run_id
            ):
                invalid.append(run_id)
                continue
            record_ids.add(run_id)
            if stat.S_IMODE(record_path.stat().st_mode) & 0o077:
                invalid.append(run_id)
        extra = (
            sorted(
                path.stem
                for path in record_dir.glob("*.json")
                if path.stem not in {entry["run_id"] for entry in entries}
            )
            if record_dir.is_dir()
            else []
        )
        result.update(
            {
                "storage": "split",
                "index_runs": len(entries),
                "record_files": len(record_ids),
                "missing_records": missing,
                "invalid_records": invalid,
                "extra_records": extra,
                "active_runs": active,
            }
        )
    elif isinstance(data, dict):
        invalid_legacy = [
            run_id for run_id, record in data.items() if not isinstance(record, dict) or record.get("run_id") != run_id
        ]
        if invalid_legacy:
            raise ValueError(f"malformed legacy run records: {', '.join(invalid_legacy[:5])}")
        result.update(
            {
                "storage": "legacy",
                "runs": len(data),
                "active_runs": [run_id for run_id, record in data.items() if record.get("status") in ACTIVE_STATUSES],
            }
        )
    else:
        raise ValueError("runs.json is neither a split index nor a legacy run map")
    manager = AgentRunManager(
        state_path=path,
        emit=None,
        thread_store=thread_store,
        registry=None,
        terminals=terminals,
        redactor=redactor,
    )
    result["loaded_runs"] = len(manager.runs)
    result["reconciled_runs"] = len(manager.reconciled_ids)
    return result


def check_versioned(path: Path) -> dict[str, object]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("schema_version"), int):
        raise ValueError(f"{path.name} is not a versioned envelope")
    version = int(raw["schema_version"])
    if version > SCHEMA_VERSION:
        raise ValueError(f"{path.name} has future schema {version}")
    if "data" not in raw:
        raise ValueError(f"{path.name} has no data member")
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise ValueError(f"{path.name} mode {oct(mode)} is group/world accessible")
    return {"schema_version": version, "mode": oct(mode), "data_type": type(raw["data"]).__name__}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    source = Path(args.data_dir).expanduser().resolve()
    receipt_path = Path(args.receipt).expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(f"data directory not found: {source}")
    before = inventory(source)
    report: dict[str, object] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "data_dir": str(source),
        "files": before,
        "checks": {},
    }
    ok = True
    journal_mode = before.get("events.jsonl", {}).get("mode")
    if journal_mode is None:
        report["checks"]["events.jsonl"] = {"present": False}
    elif int(journal_mode) & 0o077:
        ok = False
        report["checks"]["events.jsonl"] = {
            "present": True,
            "mode": oct(int(journal_mode)),
            "error": "group/world accessible",
        }
    else:
        report["checks"]["events.jsonl"] = {"present": True, "mode": oct(int(journal_mode))}
    with tempfile.TemporaryDirectory(prefix="openbrowser-rollback-", dir="/tmp") as tmp:
        copy = Path(tmp) / "data"
        shutil.copytree(source, copy)
        try:
            events = EventStore(copy / "events.jsonl")
            report["checks"]["events"] = {
                "sequence": events.sequence,
                "chain_hash": events.chain_hash,
                "sha256": events.sha256(),
                "meta_healthy": events.meta_healthy,
            }
        except Exception as error:
            ok = False
            report["checks"]["events"] = {"error": str(error)}
        store_checks = {}
        try:
            sessions = SessionStore(copy / "sessions.json")
            host = HostIdentity(copy / "host.json")
            outbox = OutboxStore(events, redactor=None)
            terminals = TerminalManager(
                lambda *args: None,
                type("R", (), {"text": staticmethod(lambda value: value)})(),
                state_path=copy / "terminals.json",
            )
            thread_store = ThreadStore(events)
            automations = AutomationStore(copy / "automations.json", lambda *args: None, thread_store, terminals)
            connectors = ConnectorStore(copy / "connectors.json", EmptySecretStore(), None)
            projects = ProjectRegistry(copy, copy / "projects.json")
            skills = SkillInstaller(
                Path(__file__).resolve().parents[1] / "plugin" / "skills",
                Path(__file__).resolve().parents[1] / "plugin" / ".claude-plugin" / "plugin.json",
                copy / "receipts",
                target_roots=[copy / "skill-targets"],
            )
            store_checks = {
                "sessions": {"count": len(sessions.sessions)},
                "host": {"host_id": host.host_id},
                "outbox": {"effects": len(outbox.list()), "sha256": outbox.sha256()},
                "terminals": {
                    "records": len(terminals.records),
                    "stop_results": len(terminals.stop_results),
                },
                "automations": {"count": len(automations.list())},
                "connectors": {"count": len(connectors.list())},
                "projects": {"roots": len(projects.roots)},
                "skills": {"valid": skills.inventory()["valid"], "version": skills.inventory()["version"]},
            }
            try:
                report["checks"]["runs.json"] = check_runs(
                    copy,
                    thread_store,
                    terminals,
                    type("R", (), {"value": staticmethod(lambda value: value)})(),
                )
            except Exception as error:
                ok = False
                report["checks"]["runs.json"] = {"error": str(error)}
        except Exception as error:
            ok = False
            store_checks = {"error": str(error)}
        report["checks"]["stores"] = store_checks
        for name in VERSIONED:
            path = copy / name
            if not path.exists():
                report["checks"][name] = {"present": False}
                continue
            try:
                report["checks"][name] = {"present": True, **check_versioned(path)}
            except Exception as error:
                ok = False
                report["checks"][name] = {"present": True, "error": str(error)}
        projects = copy / "projects.json"
        if projects.exists():
            try:
                raw = json.loads(projects.read_text())
                if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
                    raise ValueError("projects.json is not a string array")
                report["checks"]["projects.json"] = {"present": True, "roots": len(raw)}
            except Exception as error:
                ok = False
                report["checks"]["projects.json"] = {"present": True, "error": str(error)}
        receipts = copy / "receipts"
        receipt_rows = []
        if receipts.is_dir():
            for path in sorted(receipts.glob("*.json")):
                try:
                    raw = json.loads(path.read_text())
                    required = {"source", "version", "sha256", "targets"}
                    if not required.issubset(raw):
                        raise ValueError("skill receipt missing source/version/sha256/targets")
                    receipt_rows.append({"path": path.name, "sha256": sha256(path), "valid": True})
                except Exception as error:
                    ok = False
                    receipt_rows.append({"path": path.name, "valid": False, "error": str(error)})
        report["checks"]["skill_receipts"] = receipt_rows
    after = inventory(source)
    report["source_unchanged"] = before == after
    if before != after:
        ok = False
    report["ok"] = ok
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(report, indent=1, sort_keys=True))
    print(
        json.dumps(
            {"ok": ok, "receipt": str(receipt_path), "source_unchanged": report["source_unchanged"]},
            indent=1,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
