import json
import subprocess
import sys
from pathlib import Path

from openbrowser.broker.agent_runs import RUN_INDEX_SCHEMA, RUN_RECORD_SCHEMA
from openbrowser.broker.run_rollback import convert_split_runs_to_legacy
from openbrowser.broker.store import EventStore, HostIdentity, OutboxStore, SessionStore, write_versioned

ROOT = Path(__file__).resolve().parents[1]


def populate(root: Path) -> None:
    root.mkdir(parents=True)
    events = EventStore(root / "events.jsonl")
    events.append("thread.created", {"thread": {"thread_id": "t1", "title": "Rollback"}})
    SessionStore(root / "sessions.json").create("client-1", "owner-1")
    HostIdentity(root / "host.json")
    outbox = OutboxStore(events)
    outbox.create("test", {}, "test:key")
    write_versioned(root / "automations.json", [])
    write_versioned(root / "connectors.json", {})
    write_versioned(root / "terminals.json", {})
    write_versioned(root / "terminal-results.json", {})
    (root / "projects.json").write_text("[]")
    (root / "receipts").mkdir()
    (root / "receipts" / "skill.json").write_text(
        json.dumps({"source": "plugin/skills", "version": "1", "sha256": "abc", "targets": []})
    )


def run_check(data_dir: Path, receipt: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "extension_rollback_check.py"),
            "--data-dir",
            str(data_dir),
            "--receipt",
            str(receipt),
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def test_rollback_check_opens_real_stores_and_rejects_future_schema(tmp_path):
    data = tmp_path / "data"
    populate(data)
    receipt = tmp_path / "receipt.json"
    result = run_check(data, receipt)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(receipt.read_text())
    assert payload["ok"] is True
    assert payload["source_unchanged"] is True
    assert payload["checks"]["runs.json"]["present"] is False
    assert set(payload["checks"]["stores"]) == {
        "sessions",
        "host",
        "outbox",
        "terminals",
        "automations",
        "connectors",
        "projects",
        "skills",
    }

    (data / "automations.json").write_text(json.dumps({"schema_version": 999, "data": []}))
    failed = run_check(data, receipt)
    assert failed.returncode == 1
    assert json.loads(receipt.read_text())["ok"] is False


def test_event_journal_and_data_directory_are_owner_only(tmp_path):
    import stat

    data = tmp_path / "data"
    data.mkdir(mode=0o755)
    journal = data / "events.jsonl"
    journal.write_text("")
    journal.chmod(0o644)
    EventStore(journal)
    assert stat.S_IMODE(data.stat().st_mode) == 0o700
    assert stat.S_IMODE(journal.stat().st_mode) == 0o600
    meta = data / "events.jsonl.meta"
    assert stat.S_IMODE(meta.stat().st_mode) == 0o600


def test_rollback_check_reports_split_and_legacy_runs(tmp_path):
    data = tmp_path / "data"
    populate(data)
    records = data / "runs.d"
    records.mkdir(mode=0o700)
    run_id = "run-rollback"
    write_versioned(
        data / "runs.json",
        {
            "schema": RUN_INDEX_SCHEMA,
            "runs": [{"run_id": run_id, "status": "completed", "thread_id": None, "terminal_id": None}],
        },
    )
    write_versioned(
        records / f"{run_id}.json",
        {
            "schema": RUN_RECORD_SCHEMA,
            "run": {
                "run_id": run_id,
                "thread_id": None,
                "status": "completed",
                "created_at_ms": 1,
                "terminal_id": None,
            },
        },
    )
    receipt = tmp_path / "split-receipt.json"
    split_result = run_check(data, receipt)
    assert split_result.returncode == 0, split_result.stdout + split_result.stderr
    split_payload = json.loads(receipt.read_text())
    assert split_payload["checks"]["runs.json"]["storage"] == "split"
    assert split_payload["checks"]["runs.json"]["loaded_runs"] == 1

    conversion = convert_split_runs_to_legacy(data, quarantine_dir=tmp_path / "quarantine")
    assert conversion["status"] == "converted"
    legacy_receipt = tmp_path / "legacy-receipt.json"
    legacy_result = run_check(data, legacy_receipt)
    assert legacy_result.returncode == 0, legacy_result.stdout + legacy_result.stderr
    legacy_payload = json.loads(legacy_receipt.read_text())
    assert legacy_payload["checks"]["runs.json"]["storage"] == "legacy"
    assert legacy_payload["checks"]["runs.json"]["loaded_runs"] == 1
