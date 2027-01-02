"""Unit contracts for the warm-session resource harness. No native I/O."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import queue
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from benchmarks.interactive import resource_compare, resource_provenance
from benchmarks.interactive import warm_resource_compare as warm
from benchmarks.interactive.adapters.service_roots import ServiceIdentity
from benchmarks.interactive.arms import KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT
from benchmarks.interactive.fixtures.server import BENCH_PASSWORD, REPORT_BYTES
from benchmarks.interactive.resource_compare import ProcessTreeSampler, cleanup_owned

COMBINED_STATE = {
    "wizard_submissions": [
        {
            "name": "Alice Bench",
            "email": "alice@example.com",
            "country": "CA",
            "province": "ON",
            "plan": "pro",
            "seats": 5,
            "terms": True,
            "quote": "Q-1",
        }
    ],
    "wizard_step1": 1,
    "wizard_step2": 1,
    "wizard_submits": 1,
    "modal_events": [
        {"event": "open"},
        {"event": "escape"},
        {"event": "open"},
        {"event": "select", "value": "Project Atlas", "escapes": 1},
    ],
    "download_requests": 1,
    "download_completed": 1,
    "tab_events": [
        {"event": "detail_loaded", "opener": True},
        {"event": "approve"},
        {"event": "status", "status": "approved:42"},
        {"event": "detail_closed"},
    ],
}

REPORTED = {
    "wizard": {"quote": "Q-1"},
    "modal": {"selected": "Project Atlas"},
    "tabs": {"original_title": "Tabs Bench"},
    "download": {},
}


class FakeState:
    def __init__(self, state: dict) -> None:
        self.state = dict(state)

    def snapshot(self) -> dict:
        return dict(self.state)


class FakeServer:
    base_url = "http://127.0.0.1:9999"

    def __init__(self, state: dict = COMBINED_STATE) -> None:
        self.state = FakeState(state)


class FakeNativeRead:
    def __init__(self, eligible: bool = True, proof: dict | None = None) -> None:
        self.eligible = eligible
        self.failure = None
        self.public_proof = proof


class FakeNativeRoot:
    def __init__(
        self,
        arm: str,
        ready: dict,
        scope,
        controller: ServiceIdentity,
        worker: ServiceIdentity,
        *,
        ready_eligible: bool = True,
        before_eligible: bool = True,
        after_eligible: bool = True,
    ) -> None:
        self.arm = arm
        self.ready = ready
        self.scope = scope
        self.controller = controller
        self.worker = worker
        self._ready_eligible = ready_eligible
        self._before_eligible = before_eligible
        self._after_eligible = after_eligible
        self.ready_read = FakeNativeRead(ready_eligible, self._public(ready_eligible).get("proof"))

    @property
    def ready_eligible(self) -> bool:
        return self._ready_eligible

    def verify_before(self) -> FakeNativeRead:
        return FakeNativeRead(self._before_eligible, self._public(self._before_eligible).get("proof"))

    def verify_after(self, before) -> FakeNativeRead:
        return FakeNativeRead(self._after_eligible, self._public(self._after_eligible).get("proof"))

    def _public(self, eligible: bool) -> dict:
        return {
            "eligible": eligible,
            "failure": None if eligible else "fake_failure",
            "proof": (
                {
                    "pid": 7000 + int(hashlib.sha256(self.arm.encode()).hexdigest()[:4], 16),
                    "created_at": 1.0,
                    "source": "popen",
                    "executable_basename": "fake",
                    "scope_digest": hashlib.sha256(self.arm.encode()).hexdigest(),
                }
                if eligible
                else None
            ),
        }

    def public_ready(self) -> dict:
        return self._public(self._ready_eligible)

    def public_before(self, read) -> dict:
        return self._public(getattr(read, "eligible", False) is True)

    def public_after(self, read) -> dict:
        return self._public(getattr(read, "eligible", False) is True)

    def evidence_ready(self) -> dict:
        return {
            "phase": "ready",
            "arm": self.arm,
            "sentinel": ["raw-ready"],
            "eligible": self._ready_eligible,
        }

    def evidence_before(self, read) -> dict:
        return {"phase": "before", "arm": self.arm, "sentinel": ["raw-before"], "eligible": read.eligible}

    def evidence_after(self, read) -> dict:
        return {"phase": "after", "arm": self.arm, "sentinel": ["raw-after"], "eligible": read.eligible}


class FakeSampler:
    def __init__(self, script: list[dict], *, unverified: int = 0) -> None:
        self.script = script
        self.values: list[dict] = []
        self.events: list[str] = []
        self.unverified = unverified
        self.native_controller: ServiceIdentity | None = None
        self.native_enrolled = False
        self.native_proof: dict = {}

    def set_native_controller(self, identity: ServiceIdentity) -> None:
        self.native_controller = identity

    def enroll_native_service(self, read, *, controller: ServiceIdentity) -> None:
        self.native_enrolled = getattr(read, "eligible", False) is True
        self.native_proof = getattr(read, "public_proof", None) or {}

    def discover_orphans(self) -> None:
        self.events.append("discover")

    def sample(self) -> None:
        self.events.append("sample")
        index = min(len(self.values), len(self.script) - 1)
        self.values.append(self.script[index])

    def result(self) -> dict:
        if not self.values:
            return {}
        footprints = [item["footprint"] for item in self.values]
        return {
            "samples": len(self.values),
            "sampler_method_version": resource_compare.SAMPLER_METHOD_VERSION,
            "peak_tree_rss_bytes": max(item["rss"] for item in self.values),
            "peak_worker_rss_bytes": 100,
            "peak_child_tree_rss_bytes": max(item["rss"] for item in self.values),
            "peak_child_footprint_bytes": max(footprints) if all(value is not None for value in footprints) else None,
            "observed_tree_cpu_seconds": max(item["cpu"] for item in self.values) + 0.5,
            "observed_child_cpu_seconds": max(item["cpu"] for item in self.values),
            "processes": [
                {
                    "pid": self.native_proof.get("pid"),
                    "created_at": self.native_proof.get("created_at"),
                    "role": "child",
                    "peak_rss_bytes": 10,
                    "observed_cpu_seconds": 0.5,
                }
            ],
            "observed_child_processes": 1,
            "observed_browser_processes": 1,
            "observed_browser_during_native_run": 1,
            "unverified_processes": self.unverified,
            "read_errors": 0,
            "fatal_read_errors": 0,
            "read_error_details_truncated": 0,
            "footprint_status": "observed" if all(value is not None for value in footprints) else "unavailable",
            "native_service_method_version": resource_compare.NATIVE_SERVICE_METHOD_VERSION,
            "native_service_roots": [{**self.native_proof, "observed": True}] if self.native_enrolled else [],
            "native_service_roots_observed": self.native_enrolled,
            "native_controller_excluded": True if self.native_controller is not None else None,
        }


class ScriptedResultSampler(FakeSampler):
    """Return each scripted resource result in order, not a running max."""

    def __init__(self, results: list[dict]) -> None:
        super().__init__([])
        self.results = results

    def sample(self) -> None:
        self.events.append("sample")
        index = min(len(self.values), len(self.results) - 1)
        self.values.append(self.results[index])

    def result(self) -> dict:
        return dict(self.values[-1]) if self.values else {}


class ZeroBrowserSampler(FakeSampler):
    def result(self) -> dict:
        value = super().result()
        if value:
            value["observed_browser_processes"] = 0
            value["observed_browser_during_native_run"] = 0
        return value


class FakeSession:
    instances: ClassVar[list[FakeSession]] = []

    def __init__(
        self,
        arm: str,
        workdir: Path,
        *,
        record_override: dict | None = None,
        proactive_fatal: bool = False,
        ready_timeout: bool = False,
        bad_nonce: bool = False,
        bad_record: bool = False,
        bad_root: bool = False,
        wrong_record_path: bool = False,
        sibling_root: bool = False,
        wrong_downloads: bool = False,
        event_log: list[str] | None = None,
        no_native_done: bool = False,
        no_verify: bool = False,
        bad_native_nonce: bool = False,
        bad_done_nonce: bool = False,
        ready_extra: dict | None = None,
    ) -> None:
        self.arm = arm
        self.workdir = Path(workdir)
        self.pid = 5000 + len(FakeSession.instances)
        self.inbox: queue.Queue[dict] = queue.Queue()
        self.sent: list[dict] = []
        self.received: list[dict] = []
        self.closed = False
        self.receive_timeouts: list[float] = []
        self.task_downloads: list[Path] = []
        self.marker_seen_at_task: list[bool] = []
        self.record_override = record_override or {}
        self.event_log = event_log
        self.no_native_done = no_native_done
        self.no_verify = no_verify
        self.bad_native_nonce = bad_native_nonce
        self.bad_done_nonce = bad_done_nonce
        self.pending_records: dict[str, Path] = {}
        self.pending_downloads: dict[str, Path] = {}
        self.proactive_fatal = proactive_fatal
        self.ready_timeout = ready_timeout
        self.bad_nonce = bad_nonce
        self.bad_record = bad_record
        self.wrong_record_path = wrong_record_path
        if bad_root:
            self.root = Path("/tmp/not-owned")
        elif sibling_root:
            self.root = (Path(workdir).parent / "warm-sibling").resolve()
        else:
            self.root = Path(workdir).resolve()
        self.downloads = self.root / ("other-downloads" if wrong_downloads else "downloads")
        if not bad_root:
            self.downloads.mkdir(parents=True, exist_ok=True)
        if not ready_timeout:
            ready = {
                "type": "ready",
                "payload": {"browser_version": "Test"},
                "warmup_ms": 1.0,
                "root": str(self.root),
                "downloads": str(self.downloads),
            }
            ready.update(ready_extra or {})
            self.inbox.put(ready)
        FakeSession.instances.append(self)

    def _log(self, value: str) -> None:
        if self.event_log is not None:
            self.event_log.append(value)

    def send(self, message: dict) -> None:
        self.sent.append(message)
        self._log(f"send:{message.get('type')}")
        if message.get("type") == "task":
            nonce = message.get("nonce")
            message_nonce = "wrong" if self.bad_nonce else nonce
            self.task_downloads.append(Path(message["downloads"]))
            self.marker_seen_at_task.append((Path(message["downloads"]) / "stale.tmp").exists())
            self.pending_records[str(nonce)] = Path(message["record"])
            self.pending_downloads[str(nonce)] = Path(message["downloads"])
            self.inbox.put(
                {
                    "type": "started",
                    "arm": self.arm,
                    "task": message["task"],
                    "sample": message["sample"],
                    "nonce": message_nonce,
                    "before": {"status": "valid", "eligible": True},
                }
            )
            if self.proactive_fatal:
                self.inbox.put({"type": "fatal", "error": "boom"})
                return
        elif message.get("type") == "capture":
            nonce = message.get("nonce")
            path = self.pending_records[str(nonce)]
            path.parent.mkdir(parents=True, exist_ok=True)
            emitted = path.with_name(path.stem + "-foreign.json") if self.wrong_record_path else path
            record = {
                "task": message["task"],
                "arm": "stale" if self.bad_record else self.arm,
                "sample": message["sample"],
                "nonce": nonce,
                "ok": True,
                "adapter_ok": True,
                "keychain_verified": True,
                "reported": REPORTED[message["task"]],
                **self.record_override,
            }
            emitted.write_text(json.dumps(record))
            if message["task"] == "download":
                downloads = self.pending_downloads[str(nonce)]
                downloads.mkdir(parents=True, exist_ok=True)
                (downloads / "report.csv").write_bytes(REPORT_BYTES)
            if not self.no_native_done:
                self.inbox.put(
                    {
                        "type": "native_done",
                        "arm": self.arm,
                        "task": message["task"],
                        "sample": message["sample"],
                        "nonce": "wrong" if (self.bad_nonce or self.bad_native_nonce) else nonce,
                    }
                )
        elif message.get("type") == "verify":
            nonce = message.get("nonce")
            if self.no_verify:
                return
            path = Path(self.pending_records[str(nonce)])
            emitted = path.with_name(path.stem + "-foreign.json") if self.wrong_record_path else path
            self.inbox.put(
                {
                    "type": "done",
                    "arm": self.arm,
                    "task": message["task"],
                    "sample": message["sample"],
                    "nonce": "wrong" if (self.bad_nonce or self.bad_done_nonce) else nonce,
                    "record": str(emitted),
                }
            )
        elif message.get("type") == "finish":
            self.inbox.put({"type": "finished"})

    def receive(self, timeout: float) -> dict:
        self.receive_timeouts.append(timeout)
        if self.ready_timeout:
            raise TimeoutError("fake session timeout")
        try:
            message = self.inbox.get(timeout=timeout)
        except queue.Empty as error:
            raise TimeoutError("fake session timeout") from error
        self.received.append(message)
        return message

    def wait(self, timeout: float) -> int:
        return 0

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _no_native_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("fake test attempted native I/O")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(warm, "source_manifest", lambda: {"source_digest": "same"})
    monkeypatch.setattr(
        warm,
        "binding_snapshot",
        lambda arms: {
            "verified": True,
            "entry_sha256": "e",
            "actual_app_digest": "a",
            "expected_app_digest": "a",
            "dist_version": "1",
        },
    )
    monkeypatch.setattr(warm, "arm_versions", lambda arms: {arm: "test" for arm in arms})
    monkeypatch.setattr(
        warm, "cleanup_owned", lambda sampler, **kwargs: {"verified": True, "remaining": [], "errors": []}
    )


def run_lane(
    tmp_path: Path,
    *,
    arms=("a", "b"),
    tasks=("wizard",),
    samples=1,
    session_options: dict | None = None,
    session_factory=None,
    sampler_factory=None,
    cleanup=None,
    fixture_factory=None,
    fixture_stop=None,
    worker_timeout=5.0,
    native_root_factory=None,
    controller_identity=None,
    worker_identity_factory=None,
    ready_extra_factory=None,
):
    output = tmp_path / "warm-resource.jsonl"
    sessions: list[FakeSession] = []

    def factory(arm, workdir, diagnostics):
        options = dict(session_options or {})
        if ready_extra_factory is not None:
            options["ready_extra"] = ready_extra_factory(arm)
        session = FakeSession(arm, Path(workdir), **options)
        sessions.append(session)
        return session

    def sampler(pid, marker):
        return FakeSampler(
            [
                {"cpu": 1.0, "rss": 100, "footprint": 50},
                {"cpu": 2.0, "rss": 120, "footprint": 60},
            ]
        )

    records = warm.run_warm_lane(
        list(arms),
        list(tasks),
        samples,
        output,
        workdir=tmp_path,
        interval=0.01,
        worker_timeout=worker_timeout,
        session_factory=session_factory or factory,
        fixture_factory=fixture_factory or (lambda: (FakeServer(), None)),
        fixture_stop=fixture_stop or (lambda server, thread: None),
        sampler_factory=sampler_factory or sampler,
        cleanup=cleanup or (lambda sampler, **kwargs: {"verified": True, "remaining": [], "errors": []}),
        native_root_factory=native_root_factory or FakeNativeRoot,
        controller_identity=controller_identity or ServiceIdentity(999, 999.0),
        worker_identity_factory=worker_identity_factory
        or (lambda session: ServiceIdentity(session.pid, float(session.pid))),
    )
    return output, records, sessions


def test_warm_plan_rotates_every_arm_through_each_position():
    arms = [f"arm{i}" for i in range(7)]
    plan = warm.warm_plan(arms, ["wizard", "modal", "download", "tabs"], 7)
    assert len(plan) == 196
    for task in ("wizard", "modal", "download", "tabs"):
        positions = {arm: set() for arm in arms}
        for entry in plan:
            if entry.task == task:
                positions[entry.arm].add(entry.position)
        assert all(values == set(range(7)) for values in positions.values())


def test_all_four_warm_tasks_record_eligible_metrics(tmp_path):
    output, records, sessions = run_lane(tmp_path, tasks=("wizard", "modal", "download", "tabs"))
    assert len(records) == 8
    assert all(
        record["ok"] and record["oracle_ok"] and record["keychain_verified"] is True and record["resource_ok"]
        for record in records
    )
    assert all(record["warm_peak_tree_rss_bytes"] == 120 for record in records)
    assert all(record["warm_peak_worker_rss_bytes"] == 100 for record in records)
    assert all(record["warm_peak_child_footprint_bytes"] == 60 for record in records)
    assert all(record["warm_task_tree_cpu_delta_seconds"] == 1.0 for record in records)
    assert all(record["warm_worker_task_cpu_delta_seconds"] == 0.0 for record in records)
    assert all(record["native_service_method_version"] == 1 for record in records)
    assert all(record["warm_native_roots_observed"] is True for record in records)
    assert all(record["warm_native_controller_excluded"] is True for record in records)
    assert all(record["native_service_before"]["eligible"] is True for record in records)
    assert all(record["native_service_after"]["eligible"] is True for record in records)
    assert all(record["latency_claim_allowed"] is False for record in records)
    lines = [json.loads(line) for line in output.read_text().splitlines()]
    terminal = lines[-1]
    assert terminal["valid"] is True
    assert terminal["cleanup_verified"] is True
    assert terminal["provenance_verified"] is True
    assert terminal["observations"] == 8
    assert terminal["sampler_method_version"] == warm.SAMPLER_METHOD_VERSION == 23
    assert terminal["native_service_method_version"] == warm.NATIVE_SERVICE_METHOD_VERSION == 1
    assert lines[0]["sampler_method_version"] == 23
    assert lines[0]["native_service_method_version"] == 1
    assert all(record["sampler_method_version"] == 23 for record in records)
    assert all(record["native_service_method_version"] == 1 for record in records)
    assert all(session.closed for session in sessions)


def test_ready_arrives_before_any_task(tmp_path):
    _output, _records, sessions = run_lane(tmp_path)
    for session in sessions:
        assert session.received[0]["type"] == "ready"
        assert session.sent[0]["type"] == "task"


def canonical_ready(arm: str) -> dict:
    index = list(warm.DEFAULT_RESOURCE_ARMS).index(arm)
    if arm in warm._POPEN_ARMS or arm == "playwright-cli":
        native = {"kind": "popen", "pid": 7000 + index, "created_at": 10.0 + index}
    else:
        native = {"kind": "pid_file"}
    return {"session": f"s{index}", "native": native, "binary": f"/fake/{arm}"}


def test_all_default_native_roots_follow_ready_protocol(tmp_path):
    roots = []

    def native_factory(*args):
        root = FakeNativeRoot(*args)
        roots.append(root)
        return root

    output, records, sessions = run_lane(
        tmp_path,
        arms=warm.DEFAULT_RESOURCE_ARMS,
        tasks=("wizard",),
        samples=1,
        native_root_factory=native_factory,
        ready_extra_factory=canonical_ready,
    )
    lines = [json.loads(line) for line in output.read_text().splitlines()]
    terminal = lines[-1]

    assert len(warm.DEFAULT_RESOURCE_ARMS) == 9
    assert len(records) == 9
    assert {root.arm for root in roots} == set(warm.DEFAULT_RESOURCE_ARMS)
    assert "ego-lite" not in warm.DEFAULT_RESOURCE_ARMS
    assert all(root.controller == ServiceIdentity(999, 999.0) for root in roots)
    assert all(root.worker.pid > 0 and root.worker.created_at == float(root.worker.pid) for root in roots)
    assert all(record["resource_ok"] is True for record in records)
    assert all(record["native_service_method_version"] == 1 for record in records)
    assert all(record["warm_native_roots_observed"] is True for record in records)
    assert all(record["warm_native_controller_excluded"] is True for record in records)
    assert all(record["native_service_before"]["eligible"] is True for record in records)
    assert all(record["native_service_after"]["eligible"] is True for record in records)
    assert all(terminal["warmups"][arm]["native_service"]["eligible"] is True for arm in warm.DEFAULT_RESOURCE_ARMS)
    assert terminal["native_service_method_version"] == 1
    assert terminal["valid"] is True
    assert warm.lane_valid(
        records,
        terminal,
        arms=warm.DEFAULT_RESOURCE_ARMS,
        tasks=("wizard",),
        samples=1,
    )
    assert all(session.closed for session in sessions)


def test_paired_compare_accepts_explicit_ego_lite_opt_in(tmp_path, monkeypatch):
    from benchmarks.interactive import paired_compare

    def parsed(*args, **kwargs):
        raise RuntimeError("paired compare parsed explicit ego lite opt-in")

    monkeypatch.setattr(paired_compare, "make_arm", parsed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paired-compare",
            "--arms",
            "ego-lite",
            "browser-use",
            "--task",
            "tabs",
            "--samples",
            "2",
            "--workdir",
            str(tmp_path / "runs"),
            "--output",
            str(tmp_path / "paired.jsonl"),
        ],
    )

    with pytest.raises(RuntimeError, match="parsed explicit ego lite opt-in"):
        paired_compare.main()


def test_private_native_evidence_retains_distinct_before_and_after(tmp_path):
    output, records, _sessions = run_lane(tmp_path, arms=("a",))
    row = records[0]
    diagnostics = output.parent / f"{output.stem}.diagnostics"
    before_path = diagnostics / row["native_service_before_evidence_artifact"]
    after_path = diagnostics / row["native_service_after_evidence_artifact"]
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())

    assert before["sentinel"] == ["raw-before"]
    assert after["sentinel"] == ["raw-after"]
    assert before["eligible"] is True and after["eligible"] is True
    assert row["native_service_before_evidence_sha256"] == hashlib.sha256(before_path.read_bytes()).hexdigest()
    assert row["native_service_after_evidence_sha256"] == hashlib.sha256(after_path.read_bytes()).hexdigest()
    assert row["native_service_before_evidence_sha256"] != row["native_service_after_evidence_sha256"]
    assert str(diagnostics) not in json.dumps(row)

    terminal = json.loads(output.read_text().splitlines()[-1])
    ready = terminal["warmups"]["a"]["native_service"]
    ready_path = diagnostics / ready["evidence_artifact"]
    assert ready["evidence_sha256"] == hashlib.sha256(ready_path.read_bytes()).hexdigest()
    assert json.loads(ready_path.read_text())["phase"] == "ready"


def test_ineligible_native_ready_blocks_lane(tmp_path):
    def native_factory(*args):
        return FakeNativeRoot(*args, ready_eligible=False)

    output, records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        native_root_factory=native_factory,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert terminal["setup_error"] == "ValueError"
    assert terminal["cleanup_verified"] is False
    assert terminal["aborted"] is True
    assert terminal["cleanup"]["a"]["verified"] is False
    assert terminal["cleanup"]["a"]["scope_preserved"] is True
    assert terminal["native_root_pending"]["a"]["scope_preserved"] is True
    assert terminal["valid"] is False
    assert all(session.closed for session in sessions)


def test_failed_ready_proof_retains_private_evidence(tmp_path):
    def native_factory(*args):
        return FakeNativeRoot(*args, ready_eligible=False)

    output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        native_root_factory=native_factory,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    diagnostics = output.parent / f"{output.stem}.diagnostics"
    failure = terminal["native_ready_failures"]["a"]
    ready_path = diagnostics / failure["evidence_artifact"]
    ready = json.loads(ready_path.read_text())

    assert records == []
    assert ready["phase"] == "ready"
    assert ready["eligible"] is False
    assert failure["evidence_sha256"] == hashlib.sha256(ready_path.read_bytes()).hexdigest()
    assert terminal["cleanup"]["a"]["evidence"] == failure
    assert terminal["cleanup"]["a"]["scope_preserved"] is True
    assert terminal["cleanup_verified"] is False
    assert terminal["aborted"] is True
    assert terminal["valid"] is False
    assert "/" not in failure["evidence_artifact"]


@pytest.mark.parametrize(
    "option,message,row_key,expected_eligible",
    [
        ({"before_eligible": False}, "native_service_before", "native_service_before", False),
        ({"after_eligible": False}, "native_service_after", "native_service_after", False),
    ],
)
def test_failed_before_or_after_proof_retains_private_evidence(tmp_path, option, message, row_key, expected_eligible):
    def native_factory(*args):
        return FakeNativeRoot(*args, **option)

    output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        native_root_factory=native_factory,
    )
    row = records[0]
    diagnostics = output.parent / f"{output.stem}.diagnostics"
    artifact_key = f"{row_key}_evidence_artifact"
    digest_key = f"{row_key}_evidence_sha256"
    evidence_path = diagnostics / row[artifact_key]
    evidence = json.loads(evidence_path.read_text())

    assert message in row["error"]
    assert row["resource_ok"] is False
    assert row[row_key]["eligible"] is expected_eligible
    assert evidence["phase"] == row_key.removeprefix("native_service_")
    assert evidence["eligible"] is expected_eligible
    assert row[digest_key] == hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    assert str(diagnostics) not in json.dumps(row)
    if row_key == "native_service_after":
        assert row["native_service_before"]["eligible"] is True
        assert row["native_service_before_evidence_sha256"] is not None
    else:
        assert row["native_service_after"] is None
        assert row["native_service_after_evidence_sha256"] is None


def test_cleanup_verified_requires_no_pending_native_root(tmp_path):
    def factory(arm, workdir, diagnostics):
        if arm == "b":
            raise RuntimeError("session factory unavailable")
        return FakeSession(arm, Path(workdir))

    output, records, _sessions = run_lane(
        tmp_path,
        arms=("a", "b"),
        session_factory=factory,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert records == []
    assert terminal["setup_error"] == "RuntimeError"
    assert terminal["cleanup"]["a"]["verified"] is True
    assert terminal["native_root_pending"]["b"]["scope_preserved"] is True
    assert terminal["cleanup_verified"] is False
    assert terminal["aborted"] is True
    assert terminal["valid"] is False


@pytest.mark.parametrize(
    "option,message",
    [({"before_eligible": False}, "native_service_before"), ({"after_eligible": False}, "native_service_after")],
)
def test_native_proof_failure_poisons_the_row(tmp_path, option, message):
    def native_factory(*args):
        return FakeNativeRoot(*args, **option)

    output, records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        native_root_factory=native_factory,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert len(records) == 1
    assert records[0]["ok"] is False
    assert message in records[0]["error"]
    assert records[0]["resource_ok"] is False
    assert terminal["valid"] is False
    assert all(session.closed for session in sessions)


class NullNativeSampler(FakeSampler):
    def result(self) -> dict:
        result = super().result()
        if result:
            result["native_service_roots_observed"] = False
            result["native_controller_excluded"] = None
        return result


def test_null_native_roots_cannot_pass_the_resource_gate(tmp_path):
    def sampler_factory(pid, marker):
        return NullNativeSampler([{"cpu": 1.0, "rss": 100, "footprint": 50}, {"cpu": 2.0, "rss": 120, "footprint": 60}])

    _output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        sampler_factory=sampler_factory,
    )
    assert records[0]["resource_ok"] is False
    assert records[0]["warm_native_roots_observed"] is False


def test_fake_io_guard_cannot_be_swallowed_as_capture_uncertainty():
    sampler = SimpleNamespace(sample=lambda: subprocess.Popen(["unused-native-guard-sentinel"]))
    capture = warm._ResourceCapture(sampler)
    with pytest.raises(pytest.fail.Exception, match="fake test attempted native I/O"):
        capture.sample()
    assert capture.error is None


def test_downloads_directory_is_stable_and_cleaned(tmp_path):
    _output, _records, sessions = run_lane(tmp_path, samples=2)
    session = sessions[0]
    assert len(set(session.task_downloads)) == 1
    assert session.task_downloads[0] == session.downloads
    assert all(seen is False for seen in session.marker_seen_at_task)


def test_sampler_discovers_orphans_before_every_sample(tmp_path):
    samplers: list[FakeSampler] = []

    def sampler(pid, marker):
        value = FakeSampler(
            [
                {"cpu": 1.0, "rss": 100, "footprint": 50},
                {"cpu": 1.5, "rss": 120, "footprint": 60},
                {"cpu": 2.0, "rss": 110, "footprint": 55},
            ]
        )
        samplers.append(value)
        return value

    run_lane(tmp_path, sampler_factory=sampler)
    for value in samplers:
        assert value.events[0] == "discover"
        for index, event in enumerate(value.events):
            if event == "sample":
                assert "discover" in value.events[:index]


def test_unknown_footprint_is_null(tmp_path):
    def sampler(pid, marker):
        return FakeSampler(
            [
                {"cpu": 1.0, "rss": 100, "footprint": None},
                {"cpu": 1.5, "rss": 120, "footprint": 60},
                {"cpu": 2.0, "rss": 110, "footprint": 55},
            ]
        )

    _output, records, _ = run_lane(tmp_path, sampler_factory=sampler)
    assert records[0]["warm_peak_child_footprint_bytes"] is None
    assert records[0]["warm_footprint_status"] == "unavailable"


def test_failed_observation_is_retained(tmp_path):
    _output, records, _ = run_lane(tmp_path, session_options={"proactive_fatal": True})
    assert all(record["ok"] is False for record in records)
    terminal = json.loads((tmp_path / "warm-resource.jsonl").read_text().splitlines()[-1])
    assert terminal["failures"] == 1
    assert terminal["observations"] == len(records) == 1
    assert terminal["expected_observations"] == 2
    assert terminal["aborted"] is True
    assert terminal["cleanup_verified"] is False
    assert terminal["valid"] is False


def test_ready_timeout_closes_spawned_session_and_writes_terminal(tmp_path):
    output, records, sessions = run_lane(tmp_path, session_options={"ready_timeout": True})
    assert records == []
    assert all(session.closed for session in sessions)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["valid"] is False
    assert terminal["cleanup_verified"] is False
    assert terminal["aborted"] is True
    assert "a" in terminal["native_root_pending"]
    assert "setup_error" in terminal


def test_root_outside_workdir_is_rejected(tmp_path):
    output, records, sessions = run_lane(tmp_path, session_options={"bad_root": True})
    assert records == []
    assert all(session.closed for session in sessions)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["valid"] is False
    assert "setup_error" in terminal


def test_sibling_ready_root_is_rejected(tmp_path):
    output, records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"sibling_root": True},
        worker_timeout=0.05,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert terminal["setup_error"] == "ValueError"
    assert all(session.closed for session in sessions)


def test_wrong_ready_downloads_is_rejected(tmp_path):
    output, records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"wrong_downloads": True},
        worker_timeout=0.05,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert terminal["setup_error"] == "ValueError"
    assert all(session.closed for session in sessions)


def test_wrong_nonce_and_stale_record_are_rejected(tmp_path):
    _output, records, _ = run_lane(tmp_path, session_options={"bad_nonce": True})
    assert all(record["ok"] is False for record in records)
    _output, records, _ = run_lane(tmp_path / "stale", session_options={"bad_record": True})
    assert all(record["ok"] is False for record in records)


def test_foreign_record_path_is_rejected(tmp_path):
    _output, records, _ = run_lane(tmp_path, session_options={"wrong_record_path": True})
    assert all(record["ok"] is False for record in records)
    assert all("record path" in (record["error"] or "") for record in records)


def test_task_downloads_must_match_warmed_context(tmp_path):
    ctx = warm.make_owned_context(tmp_path / "owned", "a")
    assert warm._task_downloads({"downloads": str(ctx.downloads)}, ctx) == ctx.downloads
    with pytest.raises(ValueError):
        warm._task_downloads({"downloads": str(tmp_path / "other")}, ctx)
    with pytest.raises(ValueError):
        warm._task_downloads({}, ctx)


def test_main_returns_nonzero_for_invalid_lane(tmp_path, monkeypatch):
    monkeypatch.delenv("CHROME_BIN", raising=False)
    output = tmp_path / "warm-resource.jsonl"
    reference_output, records, _ = run_lane(tmp_path / "reference", arms=("a",))
    sample = records[0]
    terminal = json.loads(reference_output.read_text().splitlines()[-1])

    def write_lane(records, end):
        def fake_run(arms, tasks, samples, path, **kwargs):
            path.write_text("\n".join(json.dumps(item) for item in [{"record_type": "run"}, *records, end]) + "\n")
            return records

        return fake_run

    monkeypatch.setattr(warm, "run_warm_lane", write_lane([sample], terminal))
    assert warm.main(["--arms", "a", "--tasks", "wizard", "--samples", "1", "--output", str(output)]) == 0

    invalid = {**terminal, "valid": False, "failures": 1}
    monkeypatch.setattr(warm, "run_warm_lane", write_lane([{**sample, "resource_ok": False}], invalid))
    assert warm.main(["--arms", "a", "--tasks", "wizard", "--samples", "1", "--output", str(output)]) == 1


def test_existing_output_is_rejected(tmp_path):
    output = tmp_path / "warm-resource.jsonl"
    output.write_text("existing\n")
    with pytest.raises(FileExistsError):
        warm.run_warm_lane(
            ["a"],
            ["wizard"],
            1,
            output,
            workdir=tmp_path,
            interval=0.01,
            worker_timeout=5.0,
            session_factory=lambda arm, workdir, diagnostics: FakeSession(arm, Path(workdir)),
            fixture_factory=lambda: (FakeServer(), None),
            fixture_stop=lambda server, thread: None,
            sampler_factory=lambda pid, marker: FakeSampler([{"cpu": 1.0, "rss": 1, "footprint": 1}]),
            cleanup=lambda sampler, **kwargs: {"verified": True},
        )


def test_unverified_cleanup_aborts_lane(tmp_path):
    output, _records, _ = run_lane(
        tmp_path, cleanup=lambda sampler, **kwargs: {"verified": False, "errors": ["survivor"]}
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["aborted"] is True
    assert terminal["cleanup_verified"] is False
    assert terminal["valid"] is False


def test_provenance_mismatch_withholds_verified(tmp_path, monkeypatch):
    calls = {"count": 0}

    def source():
        calls["count"] += 1
        return {"source_digest": "before" if calls["count"] == 1 else "after"}

    monkeypatch.setattr(warm, "source_manifest", source)
    output, _records, _ = run_lane(tmp_path)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["provenance_verified"] is False
    assert terminal["valid"] is False


def test_warm_header_keeps_warm_method_when_source_manifest_returns_cold_method(tmp_path, monkeypatch):
    cold_method = "fresh worker plus owned descendants, through native runner cleanup"
    monkeypatch.setattr(warm, "source_manifest", lambda: {"source_digest": "same", "method": cold_method})
    monkeypatch.setattr(warm, "binding_snapshot", lambda arms: {"verified": True})
    monkeypatch.setattr(warm, "arm_versions", lambda arms: {name: {"version": "x"} for name in arms})

    output, _records, _ = run_lane(tmp_path)
    header = json.loads(output.read_text().splitlines()[0])

    assert header["method"] == warm.METHOD == "warm-session-resources-v3"
    assert header["sampler_method_version"] == warm.SAMPLER_METHOD_VERSION == 23
    assert header["native_service_method_version"] == warm.NATIVE_SERVICE_METHOD_VERSION == 1


def test_preflight_failure_writes_terminal_footer(tmp_path, monkeypatch):
    def broken():
        raise RuntimeError("preflight failed")

    monkeypatch.setattr(warm, "source_manifest", broken)
    output = tmp_path / "warm-resource.jsonl"
    records = warm.run_warm_lane(
        ["a"],
        ["wizard"],
        1,
        output,
        workdir=tmp_path,
        interval=0.01,
        worker_timeout=5.0,
        session_factory=lambda arm, workdir, diagnostics: FakeSession(arm, Path(workdir)),
        fixture_factory=lambda: (FakeServer(), None),
        fixture_stop=lambda server, thread: None,
        sampler_factory=lambda pid, marker: FakeSampler([{"cpu": 1.0, "rss": 1, "footprint": 1}]),
        cleanup=lambda sampler, **kwargs: {"verified": True},
        controller_identity=ServiceIdentity(999, 999.0),
    )
    assert records == []
    lines = [json.loads(line) for line in output.read_text().splitlines()]
    assert lines[0]["preflight_error"] == "RuntimeError"
    assert lines[0]["method"] == warm.METHOD == "warm-session-resources-v3"
    assert lines[0]["sampler_method_version"] == warm.SAMPLER_METHOD_VERSION == 23
    assert lines[0]["native_service_method_version"] == warm.NATIVE_SERVICE_METHOD_VERSION == 1
    assert lines[-1]["valid"] is False
    assert lines[-1]["sampler_method_version"] == 23
    assert lines[-1]["native_service_method_version"] == 1


def test_unverified_identity_and_invalid_metrics_reject_resource(tmp_path):
    def unverified(pid, marker):
        return FakeSampler([{"cpu": 1.0, "rss": 100, "footprint": 50}], unverified=1)

    _output, records, _ = run_lane(tmp_path, sampler_factory=unverified)
    assert records[0]["resource_ok"] is False
    assert records[0]["warm_unverified_processes"] == 1

    def zero_rss(pid, marker):
        return FakeSampler(
            [
                {"cpu": 1.0, "rss": 0, "footprint": 50},
                {"cpu": 1.5, "rss": 0, "footprint": 60},
                {"cpu": 2.0, "rss": 0, "footprint": 55},
            ]
        )

    _output, records, _ = run_lane(tmp_path / "zero", sampler_factory=zero_rss)
    assert records[0]["resource_ok"] is False

    def reset_cpu(pid, marker):
        base = {
            "peak_tree_rss_bytes": 100,
            "peak_worker_rss_bytes": 10,
            "peak_child_tree_rss_bytes": 100,
            "peak_child_footprint_bytes": 50,
            "observed_child_cpu_seconds": 2.0,
            "observed_child_processes": 1,
            "observed_browser_during_native_run": 1,
            "unverified_processes": 0,
            "read_errors": 0,
            "fatal_read_errors": 0,
            "footprint_status": "observed",
            "native_service_method_version": 1,
            "native_service_roots_observed": True,
            "native_controller_excluded": True,
        }
        return ScriptedResultSampler(
            [
                {**base, "observed_tree_cpu_seconds": 2.0, "observed_child_cpu_seconds": 2.0},
                {**base, "observed_tree_cpu_seconds": 1.5, "observed_child_cpu_seconds": 1.5},
                {**base, "observed_tree_cpu_seconds": 1.0, "observed_child_cpu_seconds": 1.0},
            ]
        )

    _output, records, _ = run_lane(tmp_path / "reset", sampler_factory=reset_cpu)
    assert records[0]["warm_task_tree_cpu_delta_seconds"] is None
    assert records[0]["warm_cpu_delta_error"] == "invalid_counter"
    assert records[0]["resource_ok"] is False


def test_terminal_counts_keychain_failure(tmp_path):
    output, _records, _ = run_lane(tmp_path, session_options={"record_override": {"keychain_verified": False}})
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["failures"] == 2
    assert terminal["valid"] is False


@pytest.fixture
def valid_lane_bundle(tmp_path):
    output, records, _ = run_lane(tmp_path, arms=("a",))
    terminal = json.loads(output.read_text().splitlines()[-1])
    return records, terminal


def lightweight_warm_receipt() -> dict:
    return {
        "schema": "openbrowser-native-runtime-receipt-v4",
        "engine": "lightweight-interactive",
        "recognizer_version": "native-program-v2",
        "program_sha256": "a" * 64,
        "program_template_sha256": "b" * 64,
        "binary_sha256": "c" * 64,
        "spec_sha256": "d" * 64,
        "native_executed": True,
        "fallback_reason": None,
        "surface": "cli",
    }


def lightweight_warm_options() -> dict:
    receipt = lightweight_warm_receipt()
    return {
        "record_override": {
            "reported": {**REPORTED["wizard"], "_native_runtime": receipt},
            "keychain_verified": None,
            "keychain_status": KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT["openbrowser-fast"],
            "native_spec": {"sha256": "d" * 64},
            "native_receipts": [{"role": "execute", "receipt": receipt}],
            "native_invocation_roles": ["execute"],
        }
    }


def zero_browser_sampler(pid, marker):
    return ZeroBrowserSampler(
        [
            {"cpu": 1.0, "rss": 100, "footprint": 50},
            {"cpu": 2.0, "rss": 120, "footprint": 60},
        ]
    )


def test_lightweight_warm_row_accepts_zero_browser_only_with_validated_v4_receipt(tmp_path):
    output, records, _sessions = run_lane(
        tmp_path,
        arms=("openbrowser-fast",),
        tasks=("wizard",),
        session_options=lightweight_warm_options(),
        sampler_factory=zero_browser_sampler,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert records[0]["resource_ok"] is True
    assert records[0]["warm_observed_browser_during_native_run"] == 0
    assert terminal["valid"] is True
    assert warm.lane_valid(
        records,
        terminal,
        arms=("openbrowser-fast",),
        tasks=("wizard",),
        samples=1,
    )


def test_chrome_warm_row_with_zero_browser_still_fails(tmp_path):
    output, records, _sessions = run_lane(
        tmp_path,
        arms=("openbrowser-fast",),
        tasks=("wizard",),
        sampler_factory=zero_browser_sampler,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert records[0]["resource_ok"] is False
    assert terminal["valid"] is False
    assert warm.lane_valid(records, terminal) is False


def test_lightweight_warm_row_rejects_an_observed_browser(tmp_path):
    output, records, _sessions = run_lane(
        tmp_path,
        arms=("openbrowser-fast",),
        tasks=("wizard",),
        session_options=lightweight_warm_options(),
    )
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert records[0]["resource_ok"] is False
    assert records[0]["warm_observed_browser_during_native_run"] == 1
    assert terminal["valid"] is False


def test_lightweight_warm_row_still_requires_the_native_root_proof(tmp_path):
    def ineligible_before(*args):
        return FakeNativeRoot(*args, before_eligible=False)

    output, records, _sessions = run_lane(
        tmp_path,
        arms=("openbrowser-fast",),
        tasks=("wizard",),
        session_options=lightweight_warm_options(),
        sampler_factory=zero_browser_sampler,
        native_root_factory=ineligible_before,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert records and records[0]["ok"] is False
    assert terminal["valid"] is False
    assert warm.lane_valid(records, terminal) is False


def test_lane_valid_requires_every_gate(valid_lane_bundle):
    records, terminal = valid_lane_bundle
    assert warm.lane_valid(records, terminal) is True
    assert warm.lane_valid(records, {**terminal, "valid": False}) is False
    assert warm.lane_valid(records, {**terminal, "terminal": False}) is False
    assert warm.lane_valid(records, {**terminal, "failures": 1}) is False
    assert warm.lane_valid(records, {**terminal, "observations": 0}) is False
    assert warm.lane_valid(records, {**terminal, "provenance_verified": False}) is False
    assert warm.lane_valid(records, {**terminal, "cleanup_verified": False}) is False
    assert warm.lane_valid(records, {**terminal, "native_root_pending": {"a": {}}}) is False
    assert warm.lane_valid(records, {**terminal, "native_root_pending": {}}) is True
    assert warm.lane_valid(records, {**terminal, "native_ready_failures": {"a": {}}}) is False
    assert warm.lane_valid(records, {**terminal, "setup_error": "boom"}) is False
    assert warm.lane_valid(records, {**terminal, "fixture_errors": [{"phase": "stop"}]}) is False
    assert warm.lane_valid([], terminal) is False
    assert warm.lane_valid("not-a-list", terminal) is False  # pyright: ignore[reportArgumentType]
    assert warm.lane_valid([{**records[0], "arm": ""}], terminal) is False
    duplicate_terminal = {**terminal, "observations": 2, "expected_observations": 2}
    assert warm.lane_valid([*records, *records], duplicate_terminal) is False
    assert warm.lane_valid(records, terminal, arms=("a",), tasks=("wizard",), samples=1) is True
    assert warm.lane_valid(records, terminal, arms=("b",), tasks=("wizard",), samples=1) is False
    assert warm.lane_valid(records, terminal, arms=("a",), tasks=("modal",), samples=1) is False
    assert warm.lane_valid(records, terminal, arms=("a",), tasks=("wizard",), samples=2) is False


class ExitedPopen:
    def __init__(self):
        self.pid = 123456
        self.stdin = __import__("io").StringIO()
        self.stdout = iter([])
        self.stderr = None

    def poll(self):
        return 0

    def terminate(self):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        return None


def test_process_session_fails_fast_when_worker_exited(tmp_path, monkeypatch):
    fake = ExitedPopen()
    monkeypatch.setattr(warm.subprocess, "Popen", lambda *args, **kwargs: fake)
    session = warm.ProcessSession(
        ["python", "-c", "pass"],
        cwd=tmp_path,
        stderr_path=tmp_path / "worker.stderr.log",
        env={},
    )
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited"):
        session.receive(1.0)
    assert time.monotonic() - started < 0.5


def test_ready_failure_preserves_preallocated_owned_scope(tmp_path):
    sessions = []
    samplers = []
    cleanups = []

    def factory(arm, workdir, diagnostics):
        session = FakeSession(arm, Path(workdir), ready_timeout=True)
        sessions.append(session)
        return session

    def sampler_factory(pid, marker):
        sampler = FakeSampler([{"cpu": 1.0, "rss": 1, "footprint": 1}])
        samplers.append((marker, sampler))
        return sampler

    def cleanup(sampler, **kwargs):
        cleanups.append(sampler)
        return {"verified": True, "errors": []}

    output, records, _ = run_lane(
        tmp_path,
        arms=("a",),
        session_factory=factory,
        sampler_factory=sampler_factory,
        cleanup=cleanup,
        worker_timeout=0.05,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert len(samplers) == 1
    marker, _sampler = samplers[0]
    assert marker == str(sessions[0].workdir.resolve())
    assert sessions[0].workdir.name.startswith("warm-")
    assert len(sessions[0].workdir.name) == len("warm-") + 10
    assert cleanups == []
    assert terminal["cleanup_verified"] is False
    assert terminal["cleanup"]["a"]["scope_preserved"] is True
    assert terminal["cleanup"]["a"]["scope"] == str(sessions[0].workdir.resolve())
    assert terminal["native_root_pending"]["a"]["scope"] == str(sessions[0].workdir.resolve())
    assert terminal["setup_error"] is not None
    assert terminal["valid"] is False


def test_preallocated_marker_cleans_reparented_descendant(tmp_path, monkeypatch):
    owned = (tmp_path / "warm-a-marker").resolve()
    owned.mkdir()

    class Descendant:
        pid = 200

        def __init__(self):
            self.alive = True
            self.terminated = False
            self.killed = False

        def create_time(self):
            return 2.0

        def is_running(self):
            return self.alive

        def status(self):
            return "running" if self.alive else "zombie"

        def ppid(self):
            return 1

        def children(self, recursive=True):
            return []

        def memory_info(self):
            return SimpleNamespace(rss=1024)

        def cpu_times(self):
            return SimpleNamespace(user=0.0, system=0.0)

        def name(self):
            return "chrome-headless-shell"

        def exe(self):
            return "chrome-headless-shell"

        def cmdline(self):
            return [f"--user-data-dir={owned}"]

        def terminate(self):
            self.terminated = True
            self.alive = False

        def kill(self):
            self.killed = True
            self.alive = False

    class ProcessInfo:
        pid = 200
        info: ClassVar[dict] = {
            "pid": 200,
            "cmdline": [f"--user-data-dir={owned}"],
            "create_time": 2.0,
        }

        def cmdline(self):
            return self.info["cmdline"]

        def create_time(self):
            return self.info["create_time"]

        def ppid(self):
            return 1

        def uids(self):
            return SimpleNamespace(effective=resource_compare.os.geteuid())

    child = Descendant()

    def factory(pid):
        if pid == 200:
            return child
        raise resource_compare.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(resource_compare.psutil, "process_iter", lambda attrs=None: [ProcessInfo()])
    sampler = ProcessTreeSampler(
        100,
        process_factory=factory,
        footprint_reader=lambda pid: None,
        footprint_supported=False,
        ownership_marker=str(owned),
    )
    report = cleanup_owned(sampler, interval=0.01, timeout=0.2)
    assert report["verified"] is True
    assert report["initial_leftovers"] == 1
    assert child.terminated is True
    assert report["remaining"] == []


def test_owned_context_has_no_nested_timestamp(tmp_path):
    owned = tmp_path / "warm-abcdef1234"
    ctx = warm.make_owned_context(owned, "playwright-mcp")
    assert ctx.root == owned.resolve()
    assert ctx.downloads.parent == ctx.root
    assert ctx.profile.parent == ctx.root
    assert ctx.tmp.parent == ctx.root
    assert sorted(path.name for path in ctx.root.iterdir()) == [
        "config",
        "downloads",
        "home",
        "profile",
        "tmp",
    ]


def _executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    path.chmod(0o755)
    return path


def test_expected_executable_for_openbrowser_python_launcher(tmp_path):
    interpreter = _executable(tmp_path / "real" / "python3.12")
    invocation = tmp_path / "bin" / "python3.12"
    invocation.parent.mkdir(parents=True)
    invocation.symlink_to(interpreter)
    launcher = tmp_path / "openbrowser-ai"
    launcher.write_text(f"#!{invocation}\n{resource_provenance._SIMPLE_ENTRY}")
    launcher.chmod(0o755)

    assert warm._expected_service_executable("openbrowser-fast", str(launcher)) == str(interpreter.resolve())


def test_expected_executable_for_native_openbrowser_uses_fixed_python_backend(tmp_path):
    interpreter = _executable(tmp_path / "real" / "python3.12")
    invocation = tmp_path / "bin" / "python3.12"
    invocation.parent.mkdir(parents=True)
    invocation.symlink_to(interpreter)
    binary = tmp_path / "openbrowser-ai"
    binary.write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 12)
    binary.chmod(0o755)
    backend = tmp_path / "openbrowser-ai-py"
    backend.write_text(f"#!{invocation}\n{resource_provenance._SIMPLE_ENTRY}")
    backend.chmod(0o755)

    assert warm._expected_service_executable("openbrowser-mcp-fast", str(binary)) == str(interpreter.resolve())


def test_expected_executable_for_browser_use_shebang(tmp_path):
    interpreter = _executable(tmp_path / "real" / "python")
    invocation = tmp_path / "venv" / "bin" / "python"
    invocation.parent.mkdir(parents=True)
    invocation.symlink_to(interpreter)
    launcher = tmp_path / "browser-use"
    launcher.write_text(f"#!{invocation}\nprint('native')\n")
    launcher.chmod(0o755)

    assert warm._expected_service_executable("browser-use", str(launcher)) == str(interpreter.resolve())


def test_expected_executable_for_node_arms_uses_which_and_resolve(tmp_path, monkeypatch):
    node = _executable(tmp_path / "cellar" / "node" / "bin" / "node")
    link = tmp_path / "bin" / "node"
    link.parent.mkdir(parents=True)
    link.symlink_to(node)
    monkeypatch.setattr(warm.shutil, "which", lambda name, path=None: str(link))

    for arm in ("playwright-mcp", "playwright-cli", "chrome-devtools-mcp"):
        assert warm._expected_service_executable(arm, "/fake/launcher") == str(node.resolve())


def test_expected_executable_for_agent_binary_resolves_symlink(tmp_path):
    native = _executable(tmp_path / "native" / "agent-browser-darwin-arm64")
    link = tmp_path / "bin" / "agent-browser"
    link.parent.mkdir(parents=True)
    link.symlink_to(native)

    assert warm._expected_service_executable("agent-browser", str(link)) == str(native.resolve())


def test_playwright_cli_daemon_entry_comes_from_declared_package(tmp_path):
    node_modules = tmp_path / "node_modules"
    cli = node_modules / "@playwright" / "cli" / "playwright-cli.js"
    cli.parent.mkdir(parents=True)
    cli.write_text("#!/usr/bin/env node\n")
    daemon = node_modules / "playwright-core" / "lib" / "entry" / "cliDaemon.js"
    daemon.parent.mkdir(parents=True)
    daemon.write_text("// daemon\n")
    link = node_modules / ".bin" / "playwright-cli"
    link.parent.mkdir(parents=True)
    link.symlink_to(cli)

    assert warm._playwright_cli_daemon_entry(str(link)) == str(daemon.resolve())


def test_expected_executable_rejects_unknown_arm(tmp_path):
    with pytest.raises(ValueError, match="native_service_arm"):
        warm._expected_service_executable("unknown", str(tmp_path / "binary"))


def test_native_request_maps_all_eight_native_sources(monkeypatch):
    monkeypatch.setattr(warm, "_expected_service_executable", lambda arm, binary, service="python": "/expected/native")
    monkeypatch.setattr(warm, "_playwright_cli_daemon_entry", lambda binary: "/expected/cliDaemon.js")
    scope = warm._native_run_scope("/tmp/owned", "session-1")
    for arm in warm.DEFAULT_RESOURCE_ARMS:
        kind = "popen" if arm in warm._POPEN_ARMS else "native_status" if arm == "playwright-cli" else "pid_file"
        native: dict[str, object] = {"kind": kind, "binary": "/declared/launcher"}
        if arm not in warm._FILE_SERVICE_ARMS:
            native.update(pid=123, created_at=10.5)
        ready = {"native": native}
        request = warm._native_request(arm, ready, scope)
        if arm in warm._FILE_SERVICE_ARMS:
            assert request.native_identity is None
        else:
            assert request.native_identity == ServiceIdentity(123, 10.5)
        assert request.executable == "/expected/native"
        assert request.daemon_entry == ("/expected/cliDaemon.js" if arm == "playwright-cli" else None)


@pytest.mark.parametrize("arm", sorted(set(warm.DEFAULT_RESOURCE_ARMS) - warm._FILE_SERVICE_ARMS))
def test_native_request_requires_direct_pid_and_create_time(arm, monkeypatch):
    monkeypatch.setattr(warm, "_expected_service_executable", lambda arm, binary, service="python": "/expected/native")
    monkeypatch.setattr(warm, "_playwright_cli_daemon_entry", lambda binary: "/expected/cliDaemon.js")
    scope = warm._native_run_scope("/tmp/owned", "session-1")
    kind = "popen" if arm in warm._MCP_ARMS else "native_status"
    with pytest.raises(ValueError, match="native_service_source"):
        warm._native_request(
            arm,
            {"native": {"kind": kind, "binary": "/declared/launcher"}},
            scope,
        )


def test_worker_native_source_serializes_mcp_popen(monkeypatch):
    arm = SimpleNamespace(binary="/fake/server", _client=SimpleNamespace(process=SimpleNamespace(pid=123)))
    monkeypatch.setattr(
        warm.psutil,
        "Process",
        lambda pid: SimpleNamespace(pid=pid, create_time=lambda: 10.5),
    )

    source = warm._worker_native_source("openbrowser-mcp-fast", arm)

    assert source == {"kind": "popen", "binary": "/fake/server", "pid": 123, "created_at": 10.5, "service": "python"}


def test_worker_native_source_serializes_playwright_cli(monkeypatch):
    arm = SimpleNamespace(binary="/fake/playwright-cli", session_pid=456)
    monkeypatch.setattr(
        warm.psutil,
        "Process",
        lambda pid: SimpleNamespace(pid=pid, create_time=lambda: 11.25),
    )

    source = warm._worker_native_source("playwright-cli", arm)

    assert source == {"kind": "native_status", "binary": "/fake/playwright-cli", "pid": 456, "created_at": 11.25}


def test_worker_native_source_leaves_file_sources_for_parent_reader():
    arm = SimpleNamespace(binary="/fake/agent-browser")

    assert warm._worker_native_source("agent-browser", arm) == {
        "kind": "pid_file",
        "service": "python",
        "binary": "/fake/agent-browser",
    }


def test_worker_warmup_failure_emits_fatal_and_cleans(tmp_path, monkeypatch):
    messages = []
    cleaned = []

    class Arm:
        def warmup(self, ctx):
            raise RuntimeError(f"warmup exploded {BENCH_PASSWORD}")

        def cleanup(self, ctx):
            cleaned.append(True)

    monkeypatch.setattr(warm, "make_arm", lambda name: Arm())
    monkeypatch.setattr(warm, "_emit", messages.append)
    assert warm.run_worker("a", tmp_path) == 2
    assert len(messages) == 1
    assert messages[0]["type"] == "fatal"
    assert messages[0]["error"] == "warmup failed: RuntimeError"
    assert BENCH_PASSWORD not in messages[0]["error"]
    assert cleaned == [True]


def test_fixture_start_failure_is_recorded_and_workers_closed(tmp_path):
    def broken_fixture():
        raise RuntimeError("fixture start failed")

    output, records, sessions = run_lane(tmp_path, fixture_factory=broken_fixture)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert terminal["fixture_errors"][0]["phase"] == "start"
    assert terminal["valid"] is False
    assert all(session.closed for session in sessions)


def test_fixture_stop_failure_invalidates_lane(tmp_path):
    def broken_stop(server, thread):
        raise RuntimeError("fixture stop failed")

    output, records, _ = run_lane(tmp_path, fixture_stop=broken_stop)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert len(records) == 2
    assert all(item["phase"] == "stop" for item in terminal["fixture_errors"])
    assert terminal["valid"] is False


def test_fixture_setup_error_stops_fixture(tmp_path):
    stops = []
    calls = []

    def sampler_factory(pid, marker):
        calls.append(marker)
        if len(calls) > 1:
            raise RuntimeError("sampler setup failed")
        return FakeSampler([{"cpu": 1.0, "rss": 100, "footprint": 50}])

    def stop(server, thread):
        stops.append(True)

    output, records, _ = run_lane(
        tmp_path,
        arms=("a",),
        sampler_factory=sampler_factory,
        fixture_stop=stop,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert stops == [True]
    assert terminal["fixture_errors"][0]["phase"] == "setup"
    assert terminal["valid"] is False


class SecretErrorSession(FakeSession):
    def receive(self, timeout: float) -> dict:
        self.receive_timeouts.append(timeout)
        raise RuntimeError(f"secret {BENCH_PASSWORD}")


def test_setup_error_is_type_only(tmp_path):
    def factory(arm, workdir, diagnostics):
        return SecretErrorSession(arm, Path(workdir))

    output, records, _ = run_lane(
        tmp_path,
        arms=("a",),
        session_factory=factory,
        worker_timeout=0.05,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert terminal["setup_error"] == "RuntimeError"
    assert BENCH_PASSWORD not in json.dumps(terminal)


def test_finish_receive_is_bounded(tmp_path):
    output, records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"ready_timeout": True},
        worker_timeout=180.0,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert records == []
    assert sessions[0].receive_timeouts
    assert sessions[0].receive_timeouts[-1] <= warm.FINISH_GRACE_SECONDS
    assert terminal["valid"] is False


def test_default_sampler_retries_once(monkeypatch):
    calls = []

    def flaky(pid, marker):
        calls.append((pid, marker))
        if len(calls) == 1:
            raise RuntimeError("transient sampler failure")
        return FakeSampler([{"cpu": 1.0, "rss": 1, "footprint": 1}])

    monkeypatch.setattr(warm, "_default_sampler", flaky)
    sampler = warm._make_owned_sampler(123, "/tmp/owned-marker", warm._default_sampler)
    assert len(calls) == 2
    assert isinstance(sampler, FakeSampler)


def test_non_default_sampler_failure_does_not_retry():
    calls = []

    def broken(pid, marker):
        calls.append((pid, marker))
        raise RuntimeError("persistent sampler failure")

    with pytest.raises(RuntimeError, match="persistent"):
        warm._make_owned_sampler(123, "/tmp/owned-marker", broken)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "changed_key", ["backend_entry_sha256", "native_manifest_sha256", "native_source_digest", "native_target"]
)
def test_warm_lane_rejects_any_native_binding_change(monkeypatch, tmp_path, changed_key):
    before = {
        "verified": True,
        "entry_sha256": "entry",
        "actual_app_digest": "app",
        "expected_app_digest": "app",
        "dist_version": "v",
        changed_key: "before",
    }
    bindings = iter([before, {**before, changed_key: "after"}])
    monkeypatch.setattr(warm, "binding_snapshot", lambda arms: next(bindings))
    output, records, _ = run_lane(tmp_path, arms=("a",))
    end = json.loads(output.read_text().splitlines()[-1])
    assert end["binding_unchanged"] is False
    assert end["provenance_verified"] is False
    assert end["valid"] is False
    assert all(row["provenance_verified"] is False for row in records)


class BarrierSampler(FakeSampler):
    def __init__(self, log: list[str]):
        super().__init__([{"cpu": 1.0, "rss": 100, "footprint": 50}, {"cpu": 2.0, "rss": 120, "footprint": 60}])
        self.log = log

    def sample(self) -> None:
        self.log.append("sample")
        super().sample()


def test_barriers_place_baseline_after_started_and_final_before_verify(tmp_path):
    log: list[str] = []
    _output, records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"event_log": log},
        sampler_factory=lambda pid, marker: BarrierSampler(log),
    )
    assert [session.sent[0]["type"] for session in sessions] == ["task"]
    assert sessions[0].sent[1]["type"] == "capture"
    assert sessions[0].sent[2]["type"] == "verify"
    assert log == ["sample", "send:task", "sample", "send:capture", "sample", "send:verify", "send:finish"]
    assert records[0]["warm_task_tree_cpu_delta_seconds"] == 1.0
    assert records[0]["resource_ok"] is True


def test_method_marks_the_corrected_boundary(tmp_path):
    output, _records, _sessions = run_lane(tmp_path, arms=("a",))
    header = json.loads(output.read_text().splitlines()[0])
    assert header["method"] == "warm-session-resources-v3"
    assert header["native_service_method_version"] == 1


def test_native_done_timeout_is_retained_as_failure(tmp_path):
    output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"no_native_done": True},
        worker_timeout=0.05,
    )
    assert records[0]["ok"] is False
    assert records[0]["resource_ok"] is False
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["valid"] is False


def test_parent_rejects_native_done_binding(tmp_path):
    _output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"bad_native_nonce": True},
    )
    assert records[0]["ok"] is False


def test_parent_rejects_done_binding(tmp_path):
    _output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"bad_done_nonce": True},
    )
    assert records[0]["ok"] is False


def test_verify_timeout_is_retained_as_failure(tmp_path):
    output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"no_verify": True},
        worker_timeout=0.05,
    )
    assert records[0]["ok"] is False
    assert records[0]["resource_ok"] is False
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["valid"] is False


class WorkerArm:
    def __init__(self, events: list[str], *, fail: bool = False, invalid_before=None) -> None:
        self.binary = ""
        self.events = events
        self.fail = fail
        self.invalid_before = invalid_before

    def warmup(self, ctx):
        self.events.append("warmup")
        return {"ok": True, "browser_version": "fake"}, 0.0

    def run(self, ctx, *, cleanup=True):
        self.events.append("native")
        if self.invalid_before is not None:
            raise AssertionError("native must not run")
        if self.fail:
            raise RuntimeError("task failed")
        return warm.ArmResult(ok=True, reported={"quote": "Q-1"}, keychain_verified=True)

    def cleanup(self, ctx):
        self.events.append("cleanup")


class WorkerEngine:
    def __init__(self, events: list[str], *, valid: bool = True) -> None:
        self.events = events
        self.valid = valid

    def capture_warm(self, arm, ctx):
        return SimpleNamespace(public_proof=lambda: {"status": "valid"}, eligible=True, status="valid")

    def verify_warm(self, arm, ctx):
        self.events.append("proof")
        if self.valid:
            return SimpleNamespace(
                eligible=True,
                status="valid",
                keychain_verified=True,
                public_proof=lambda: {"status": "valid", "eligible": True},
            )
        return SimpleNamespace(
            eligible=False,
            status="matched_engine_before",
            keychain_verified=None,
            public_proof=lambda: {"status": "matched_engine_before", "eligible": False},
        )

    def stamp(self, row, after, *, before=None):
        verified = bool(after.eligible and (before is None or before.eligible))
        row["engine"] = {"verified": verified}
        row["ok"] = row.get("ok") is True and verified
        if not verified:
            row["error"] = "; ".join(value for value in (row.get("error", ""), "matched_engine") if value)


def _worker_task(workdir: Path, record: Path, nonce: str = "n") -> dict:
    ctx = warm.make_owned_context(workdir, "a")
    return {
        "type": "task",
        "arm": "a",
        "task": "wizard",
        "sample": 0,
        "base_url": "http://fixture.invalid",
        "downloads": str(ctx.downloads),
        "record": str(record),
        "nonce": nonce,
    }


def _worker_messages(task: dict, *types: str) -> str:
    lines = [json.dumps(task)]
    for kind in types:
        lines.append(
            json.dumps(
                {
                    "type": kind,
                    "arm": "a",
                    "task": "wizard",
                    "sample": 0,
                    "nonce": task["nonce"],
                }
            )
        )
    return "\n".join(lines) + "\n"


def test_worker_task_exception_still_completes_handshake(tmp_path, monkeypatch):
    events: list[str] = []
    emitted: list[dict] = []
    record = tmp_path / "record.json"
    task = _worker_task(tmp_path, record)
    arm = WorkerArm(events, fail=True)
    monkeypatch.setattr(warm, "make_arm", lambda name: arm)
    monkeypatch.setattr(warm, "EngineSession", lambda pin: WorkerEngine(events))
    monkeypatch.setattr(warm, "configured_engine_pin", lambda: "pin")
    monkeypatch.setattr(warm, "_emit", emitted.append)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_worker_messages(task, "capture", "verify")))
    assert warm.run_worker("a", tmp_path) == 0
    assert events == ["warmup", "proof", "native", "proof", "cleanup"]
    assert [item["type"] for item in emitted] == ["ready", "started", "native_done", "done"]
    row = json.loads(record.read_text())
    assert row["ok"] is False
    assert "RuntimeError" in row["error"]
    assert row["engine"]["verified"] is True


def test_worker_invalid_before_skips_native_but_completes_handshake(tmp_path, monkeypatch):
    events: list[str] = []
    emitted: list[dict] = []
    record = tmp_path / "record.json"
    task = _worker_task(tmp_path, record)
    arm = WorkerArm(events, invalid_before=False)
    engine = WorkerEngine(events, valid=False)
    monkeypatch.setattr(warm, "make_arm", lambda name: arm)
    monkeypatch.setattr(warm, "EngineSession", lambda pin: engine)
    monkeypatch.setattr(warm, "configured_engine_pin", lambda: "pin")
    monkeypatch.setattr(warm, "_emit", emitted.append)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_worker_messages(task, "capture", "verify")))
    assert warm.run_worker("a", tmp_path) == 0
    assert "native" not in events
    assert [item["type"] for item in emitted] == ["ready", "started", "native_done", "done"]
    row = json.loads(record.read_text())
    assert row["ok"] is False
    assert "matched_engine_before" in row["error"]


def test_worker_capture_gate_timeout_is_bounded(tmp_path, monkeypatch):
    events: list[str] = []
    emitted: list[dict] = []
    task = _worker_task(tmp_path, tmp_path / "record.json")
    monkeypatch.setattr(warm, "make_arm", lambda name: WorkerArm(events))
    monkeypatch.setattr(warm, "EngineSession", lambda pin: WorkerEngine(events))
    monkeypatch.setattr(warm, "configured_engine_pin", lambda: "pin")
    monkeypatch.setattr(warm, "_emit", emitted.append)
    monkeypatch.setattr(warm, "WORKER_GATE_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(task) + "\n"))
    assert warm.run_worker("a", tmp_path) == 2
    assert emitted[-1]["type"] == "fatal"
    assert "capture" in emitted[-1]["error"]
    assert "cleanup" in events


def test_worker_verify_gate_timeout_is_bounded(tmp_path, monkeypatch):
    events: list[str] = []
    emitted: list[dict] = []
    task = _worker_task(tmp_path, tmp_path / "record.json")
    monkeypatch.setattr(warm, "make_arm", lambda name: WorkerArm(events))
    monkeypatch.setattr(warm, "EngineSession", lambda pin: WorkerEngine(events))
    monkeypatch.setattr(warm, "configured_engine_pin", lambda: "pin")
    monkeypatch.setattr(warm, "_emit", emitted.append)
    monkeypatch.setattr(warm, "WORKER_GATE_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_worker_messages(task, "capture")))
    assert warm.run_worker("a", tmp_path) == 2
    assert "native" in events
    assert emitted[-1]["type"] == "fatal"
    assert "verify" in emitted[-1]["error"]
    assert "cleanup" in events


def test_worker_rejects_stale_verify_binding(tmp_path, monkeypatch):
    events: list[str] = []
    emitted: list[dict] = []
    task = _worker_task(tmp_path, tmp_path / "record.json")
    monkeypatch.setattr(warm, "make_arm", lambda name: WorkerArm(events))
    monkeypatch.setattr(warm, "EngineSession", lambda pin: WorkerEngine(events))
    monkeypatch.setattr(warm, "configured_engine_pin", lambda: "pin")
    monkeypatch.setattr(warm, "_emit", emitted.append)
    stale = {
        "type": "verify",
        "arm": "a",
        "task": "wizard",
        "sample": 0,
        "nonce": "other",
    }
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(_worker_messages(task, "capture") + json.dumps(stale) + "\n"),
    )
    assert warm.run_worker("a", tmp_path) == 2
    assert "native" in events
    assert emitted[-1]["type"] == "fatal"
    assert "verify" in emitted[-1]["error"]


def test_worker_gate_timeout_is_closed_and_bounded(monkeypatch):
    emitted: list[dict] = []
    monkeypatch.setattr(warm, "_emit", emitted.append)

    class TimeoutChannel:
        def next(self, timeout):
            raise TimeoutError("timeout")

    assert (
        warm._gate_message(
            TimeoutChannel(),  # pyright: ignore[reportArgumentType]
            "capture",
            arm_name="a",
            task="wizard",
            sample=0,
            nonce="n",
        )
        is None
    )
    assert emitted[-1] == {"type": "fatal", "error": "capture gate timeout"}


def test_worker_rejects_stale_capture_binding(tmp_path, monkeypatch):
    events: list[str] = []
    emitted: list[dict] = []
    task = _worker_task(tmp_path, tmp_path / "record.json")
    monkeypatch.setattr(warm, "make_arm", lambda name: WorkerArm(events))
    monkeypatch.setattr(warm, "EngineSession", lambda pin: WorkerEngine(events))
    monkeypatch.setattr(warm, "configured_engine_pin", lambda: "pin")
    monkeypatch.setattr(warm, "_emit", emitted.append)
    stale = {
        "type": "capture",
        "arm": "a",
        "task": "wizard",
        "sample": 0,
        "nonce": "other",
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(task) + "\n" + json.dumps(stale) + "\n"))
    assert warm.run_worker("a", tmp_path) == 2
    assert "native" not in events
    assert emitted[-1]["type"] == "fatal"


@pytest.mark.parametrize("fault", ["baseline_sample", "baseline_result", "native_poll", "final_sample", "final_result"])
def test_sampling_failure_preserves_handshake_and_next_task(tmp_path, fault):
    samplers = []
    sessions = []

    class FaultSampler(FakeSampler):
        def __init__(self, broken):
            super().__init__([{"cpu": 1.0, "rss": 100, "footprint": 50}, {"cpu": 2.0, "rss": 120, "footprint": 60}])
            self.broken = broken
            self.sample_calls = 0
            self.result_calls = 0

        def sample(self):
            self.sample_calls += 1
            target = 1 if fault == "baseline_sample" else 2
            if self.broken and fault.endswith(("sample", "poll")) and self.sample_calls == target:
                raise OSError(0, f"inspection {BENCH_PASSWORD}")
            super().sample()

        def result(self):
            self.result_calls += 1
            target = 1 if fault == "baseline_result" else 2
            if self.broken and fault.endswith("result") and self.result_calls == target:
                raise ValueError(f"result {BENCH_PASSWORD}")
            return super().result()

    class PollSession(FakeSession):
        delayed = False

        def receive(self, timeout):
            if (
                fault == "native_poll"
                and not self.delayed
                and self.inbox.queue
                and self.inbox.queue[0].get("type") == "native_done"
            ):
                self.delayed = True
                raise TimeoutError("poll again")
            return super().receive(timeout)

    def sampler_factory(pid, marker):
        sampler = FaultSampler(broken=len(samplers) == 1)
        samplers.append(sampler)
        return sampler

    def session_factory(arm, workdir, diagnostics):
        session = PollSession(arm, workdir)
        sessions.append(session)
        return session

    output, rows, _ = run_lane(
        tmp_path,
        arms=("a",),
        tasks=("wizard", "modal"),
        sampler_factory=sampler_factory,
        session_factory=session_factory,
    )
    first, second = rows
    assert first["ok"] is first["adapter_ok"] is first["oracle_ok"] is True
    assert first["resource_ok"] is False
    for key in (
        "warm_peak_tree_rss_bytes",
        "warm_peak_child_footprint_bytes",
        "warm_task_tree_cpu_delta_seconds",
        "warm_unverified_processes",
        "warm_read_errors",
        "warm_fatal_read_errors",
    ):
        assert first[key] is None
    expected_phase = "native_run" if fault == "native_poll" else fault.split("_")[0]
    assert first["warm_sampling_error"] == {
        "phase": expected_phase,
        "operation": "result" if fault.endswith("result") else "sample",
        "error_type": "ValueError" if fault.endswith("result") else "OSError",
        "errno": None if fault.endswith("result") else 0,
    }
    assert BENCH_PASSWORD not in json.dumps(first)
    assert second["ok"] is second["oracle_ok"] is second["resource_ok"] is True
    assert second["warm_sampling_error"] is None
    assert [message["type"] for message in sessions[0].sent] == [
        "task",
        "capture",
        "verify",
        "task",
        "capture",
        "verify",
        "finish",
    ]
    assert samplers[1].sample_calls == (1 if fault.startswith("baseline") else 2)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["observations"] == 2
    assert terminal["failures"] == 1
    assert terminal["valid"] is False
    assert terminal["cleanup_verified"] is True


def test_protocol_failure_retires_only_its_worker_without_rewarm(tmp_path):
    sessions = {}
    cleanups = []

    class CheckedSession(FakeSession):
        def send(self, message):
            if self.closed and message.get("type") == "task":
                raise AssertionError("task sent to retired worker")
            super().send(message)

    def session_factory(arm, workdir, diagnostics):
        assert arm not in sessions
        session = CheckedSession(arm, workdir, bad_native_nonce=arm == "a")
        sessions[arm] = session
        return session

    def cleanup(sampler, **kwargs):
        cleanups.append(sampler)
        return {"verified": True, "remaining": [], "errors": []}

    def sampler_factory(pid, marker):
        assert not any(session.pid == pid and session.closed for session in sessions.values())
        return FakeSampler([{"cpu": 1.0, "rss": 100, "footprint": 50}, {"cpu": 2.0, "rss": 120, "footprint": 60}])

    output, rows, _ = run_lane(
        tmp_path,
        tasks=("wizard", "modal"),
        session_factory=session_factory,
        sampler_factory=sampler_factory,
        cleanup=cleanup,
    )
    assert len(sessions) == 2
    assert len(rows) == 1
    assert len([m for m in sessions["a"].sent if m["type"] == "task"]) == 1
    assert len([m for m in sessions["b"].sent if m["type"] == "task"]) == 0
    assert all(not row["ok"] and not row["resource_ok"] for row in rows if row["arm"] == "a")
    assert not any(row["arm"] == "b" for row in rows)
    assert len(cleanups) == 2
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["failures"] == 1
    assert terminal["expected_observations"] == 4
    assert terminal["aborted"] is True
    assert terminal["cleanup_verified"] is False
    assert terminal["valid"] is False
    assert set(terminal["retired_workers"]) == {"a"}
    assert terminal["retired_workers"]["a"]["cleanup"]["verified"] is False
    assert terminal["retired_workers"]["a"]["cleanup"]["observed_cleanup"]["verified"] is True


def test_orphan_discovery_exception_keeps_capture_and_verify_in_sync(tmp_path):
    created = []

    class BrokenDiscovery(FakeSampler):
        def discover_orphans(self):
            raise OSError(0, "sysctl(KERN_PROCARGS2)")

    def sampler_factory(pid, marker):
        kind = BrokenDiscovery if len(created) == 1 else FakeSampler
        sampler = kind([{"cpu": 1.0, "rss": 100, "footprint": 50}, {"cpu": 2.0, "rss": 120, "footprint": 60}])
        created.append(sampler)
        return sampler

    _output, rows, sessions = run_lane(
        tmp_path, arms=("a",), tasks=("wizard", "modal"), sampler_factory=sampler_factory
    )
    assert rows[0]["ok"] is rows[0]["oracle_ok"] is True
    assert rows[0]["resource_ok"] is False
    assert rows[0]["warm_peak_tree_rss_bytes"] is None
    assert rows[0]["warm_sampling_error"]["phase"] == "baseline"
    assert rows[0]["warm_sampling_error"]["error_type"] == "OSError"
    assert rows[1]["ok"] is rows[1]["resource_ok"] is True
    assert [message["type"] for message in sessions[0].sent].count("capture") == 2
    assert [message["type"] for message in sessions[0].sent].count("verify") == 2


def test_unverified_retirement_cleanup_aborts_before_other_native_tasks(tmp_path):
    sessions = {}
    cleanups = []

    def session_factory(arm, workdir, diagnostics):
        session = FakeSession(arm, workdir, bad_native_nonce=arm == "a")
        sessions[arm] = session
        return session

    def cleanup(sampler, **kwargs):
        cleanups.append(sampler)
        return {"verified": len(cleanups) != 1, "remaining": [], "errors": []}

    output, rows, _ = run_lane(tmp_path, tasks=("wizard", "modal"), session_factory=session_factory, cleanup=cleanup)
    assert len(rows) == 1
    assert not any(message["type"] == "task" for message in sessions["b"].sent)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["aborted"] is True
    assert terminal["valid"] is False
    assert terminal["retired_workers"]["a"]["cleanup"]["verified"] is False


def test_raw_warm_rows_retain_complete_resource_snapshots(tmp_path):
    baseline = {
        "sampler_method_version": 6,
        "samples": 1,
        "peak_tree_rss_bytes": 100,
        "peak_child_footprint_bytes": 50,
        "observed_tree_cpu_seconds": 1.0,
        "observed_child_processes": 1,
        "observed_browser_during_native_run": 1,
        "unverified_processes": 0,
        "read_errors": 0,
        "fatal_read_errors": 0,
        "footprint_status": "observed",
        "read_error_details": [],
        "read_error_details_truncated": 0,
        "fatal_read_identities": [],
        "discovery_uid_stats": {"same_uid": 2, "foreign_uid": 1, "unknown_uid": 0},
        "processes": [{"pid": 7000, "created_at": 2.0, "role": "child", "observed_cpu_seconds": 1.0}],
    }
    final = {
        **baseline,
        "samples": 2,
        "observed_tree_cpu_seconds": 2.0,
        "unverified_processes": 1,
        "read_errors": 1,
        "fatal_read_errors": 1,
        "read_error_details": [
            {
                "pid": 7001,
                "created_at": None,
                "operation": "cmdline",
                "phase": "orphan_discovery",
                "error_type": "OSError",
                "errno": 0,
                "effective_uid": 501,
                "resolution": "unknown",
                "resolution_source": "discovery_scan",
            }
        ],
        "fatal_read_identities": [{"pid": 7001, "created_at": None}],
        "discovery_uid_stats": {"same_uid": 2, "foreign_uid": 1, "unknown_uid": 1},
        "processes": [{"pid": 7000, "created_at": 2.0, "role": "child", "observed_cpu_seconds": 2.0}],
    }
    output, records, _ = run_lane(
        tmp_path, arms=("a",), sampler_factory=lambda pid, marker: ScriptedResultSampler([baseline, final])
    )
    raw = [json.loads(line) for line in output.read_text().splitlines()]
    assert records[0]["ok"] is records[0]["oracle_ok"] is True
    assert records[0]["resource_ok"] is False
    assert raw[1]["warm_baseline_resources"] == baseline
    assert raw[1]["warm_final_resources"] == final
    assert raw[-1]["failures"] == 1 and raw[-1]["valid"] is False


@pytest.mark.parametrize("poll_native", [False, True])
@pytest.mark.parametrize("end_fails", [False, True])
def test_discovery_diagnostics_follow_capture_phases_without_repairing_failure(tmp_path, poll_native, end_fails):
    log = []
    samplers = []

    class DiagnosticSampler(FakeSampler):
        def __init__(self):
            super().__init__([{"cpu": 1.0, "rss": 100, "footprint": 50}, {"cpu": 2.0, "rss": 120, "footprint": 60}])
            self.phase = "outside_capture"
            self.phases = []
            self.errors = []
            self.fences = []

        def set_capture_phase(self, phase):
            self.phase = phase
            self.phases.append(phase)

        def sample(self):
            log.append("sample:" + self.phase)
            if self.phase == "baseline":
                self.errors.append({"capture_phase": self.phase, "resolution": "unknown"})
            super().sample()

        def record_discovery_end_fences(self):
            log.append("end:" + self.phase)
            if end_fails:
                raise OSError(0, f"probe {BENCH_PASSWORD}")
            self.fences.append({"capture_phase": self.phase, "resolution": "gone"})

        def result(self):
            value = super().result()
            value.update(
                read_errors=len(self.errors),
                fatal_read_errors=len(self.errors),
                unverified_processes=len(self.errors),
                read_error_details=list(self.errors),
                discovery_end_fences=list(self.fences),
            )
            return value

    class PollSession(FakeSession):
        delayed = False

        def receive(self, timeout):
            if poll_native and not self.delayed and self.inbox.queue and self.inbox.queue[0]["type"] == "native_done":
                self.delayed = True
                raise TimeoutError("native polling tick")
            return super().receive(timeout)

    def sampler_factory(pid, marker):
        sampler = DiagnosticSampler()
        samplers.append(sampler)
        return sampler

    output, rows, _ = run_lane(
        tmp_path,
        arms=("a",),
        sampler_factory=sampler_factory,
        session_factory=lambda arm, root, diagnostics: PollSession(arm, root, event_log=log),
    )
    row = rows[0]
    expected = ["baseline", "native_run", "final"] if poll_native else ["baseline", "final"]
    assert samplers[1].phases == expected
    assert log.count("end:final") == 1
    assert log.index("sample:final") < log.index("end:final") < log.index("send:verify")
    assert row["ok"] is row["oracle_ok"] is True
    assert row["resource_ok"] is False
    assert row["warm_baseline_resources"]["discovery_end_fences"] == []
    if end_fails:
        assert row["warm_final_resources"] is None
        assert row["warm_sampling_error"]["operation"] == "end_probe"
        assert BENCH_PASSWORD not in json.dumps(row)
    else:
        assert row["warm_fatal_read_errors"] == 1
        assert row["warm_final_resources"]["read_error_details"] == [
            {"capture_phase": "baseline", "resolution": "unknown"}
        ]
        assert row["warm_final_resources"]["discovery_end_fences"] == [{"capture_phase": "final", "resolution": "gone"}]
    assert json.loads(output.read_text().splitlines()[-1])["valid"] is False


@pytest.mark.parametrize(
    "field",
    [
        "ok",
        "adapter_ok",
        "oracle_ok",
        "keychain_verified",
        "resource_ok",
        "warm_native_roots_observed",
        "warm_native_controller_excluded",
    ],
)
@pytest.mark.parametrize("value", [False, None, 1, "true"])
def test_lane_rejects_failed_row_despite_successful_footer(valid_lane_bundle, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0][field] = value
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize("container", ["row", "terminal", "baseline", "final"])
@pytest.mark.parametrize(
    "field, value",
    [
        ("native_service_method_version", True),
        ("native_service_method_version", 0),
        ("sampler_method_version", True),
        ("sampler_method_version", 6),
    ],
)
def test_lane_rejects_wrong_or_bool_versions(valid_lane_bundle, container, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    target = {
        "row": records[0],
        "terminal": terminal,
        "baseline": records[0]["warm_baseline_resources"],
        "final": records[0]["warm_final_resources"],
    }[container]
    target[field] = value
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize(
    "field, value",
    [
        ("warm_peak_tree_rss_bytes", None),
        ("warm_peak_tree_rss_bytes", 0),
        ("warm_peak_tree_rss_bytes", float("nan")),
        ("warm_peak_tree_rss_bytes", 2**2000),
        ("warm_peak_worker_rss_bytes", True),
        ("warm_task_tree_cpu_delta_seconds", -1),
        ("warm_task_tree_cpu_delta_seconds", float("inf")),
        ("warm_task_tree_cpu_delta_seconds", None),
        ("warm_task_tree_cpu_delta_seconds", 1.1),
        ("warm_peak_tree_rss_bytes", 121),
        ("warm_peak_child_footprint_bytes", 61),
        ("warm_fatal_read_errors", 1),
        ("warm_unverified_processes", 1),
        ("warm_observed_child_processes", 0),
        ("warm_observed_browser_during_native_run", 0),
        ("warm_sampling_error", {}),
        ("warm_cpu_delta_error", "invalid_counter"),
        ("latency_claim_allowed", True),
    ],
)
def test_lane_rejects_missing_or_inconsistent_metrics(valid_lane_bundle, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0][field] = value
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize("phase", ["baseline", "final"])
@pytest.mark.parametrize(
    "field, value",
    [
        ("samples", 0),
        ("peak_child_tree_rss_bytes", None),
        ("peak_worker_rss_bytes", 0),
        ("observed_child_processes", 0),
        ("observed_browser_processes", 0),
        ("observed_child_cpu_seconds", -1),
        ("observed_child_cpu_seconds", True),
        ("native_service_roots_observed", False),
        ("native_controller_excluded", False),
        ("native_service_roots", []),
    ],
)
def test_lane_rejects_incomplete_resource_snapshots(valid_lane_bundle, phase, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0][f"warm_{phase}_resources"][field] = value
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize("phase", ["ready", "before", "after", "baseline", "final", "summary"])
@pytest.mark.parametrize(
    "field, value",
    [
        ("pid", True),
        ("pid", 7001),
        ("created_at", True),
        ("created_at", 2.0),
        ("source", "unknown"),
        ("scope_digest", "1" * 64),
        ("executable_basename", "foreign"),
    ],
)
def test_lane_rejects_spliced_or_malformed_native_proofs(valid_lane_bundle, phase, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    if phase == "ready":
        target = terminal["warmups"]["a"]["native_service"]["proof"]
    elif phase in {"before", "after"}:
        target = row[f"native_service_{phase}"]["proof"]
    elif phase == "summary":
        target = row["warm_native_service_roots"][0]
    else:
        target = row[f"warm_{phase}_resources"]["native_service_roots"][0]
    target[field] = value
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize("phase", ["ready", "before", "after"])
@pytest.mark.parametrize(
    "field, value",
    [
        ("evidence_sha256", None),
        ("evidence_sha256", "z" * 64),
        ("evidence_artifact", "../escape.json"),
        ("evidence_artifact", "/absolute.json"),
        ("evidence_artifact", ""),
    ],
)
def test_lane_requires_hash_linked_private_evidence(valid_lane_bundle, phase, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    if phase == "ready":
        terminal["warmups"]["a"]["native_service"][field] = value
    else:
        records[0][f"native_service_{phase}_{field}"] = value
    assert not warm.lane_valid(records, terminal)


def test_lane_accepts_unknown_footprint_and_zero_cpu(valid_lane_bundle):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    row.update(
        warm_peak_child_footprint_bytes=None, warm_footprint_status="unsupported", warm_task_tree_cpu_delta_seconds=0.0
    )
    for phase in ("baseline", "final"):
        row[f"warm_{phase}_resources"].update(
            peak_child_footprint_bytes=None,
            footprint_status="unsupported",
            observed_child_cpu_seconds=1.0,
            observed_tree_cpu_seconds=1.5,
        )
    assert warm.lane_valid(records, terminal)


def test_lane_keeps_pending_baseline_exit_resolution_for_final_policy(valid_lane_bundle):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0]["warm_baseline_resources"].update(fatal_read_errors=1, unverified_processes=1)
    assert warm.lane_valid(records, terminal)


def test_lane_rejects_the_original_minimal_false_positive():
    terminal = dict(
        terminal=True,
        valid=True,
        failures=0,
        expected_observations=1,
        observations=1,
        provenance_verified=True,
        cleanup_verified=True,
        native_service_method_version=1,
    )
    row = dict(
        arm="openbrowser-fast",
        task="wizard",
        sample=0,
        native_service_method_version=1,
        warm_native_roots_observed=True,
    )
    assert not warm.lane_valid([row], terminal)


@pytest.mark.parametrize(
    "field", ["source_unchanged", "binding_unchanged", "method", "sampler_method_version", "warmups", "cleanup"]
)
def test_lane_rejects_missing_footer_binding(valid_lane_bundle, field):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    terminal.pop(field)
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize("phase", ["ready", "before", "after"])
@pytest.mark.parametrize("field, value", [("eligible", 1), ("eligible", False), ("failure", "denied"), ("proof", None)])
def test_lane_requires_eligible_native_proof(valid_lane_bundle, phase, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    target = terminal["warmups"]["a"]["native_service"] if phase == "ready" else records[0][f"native_service_{phase}"]
    target[field] = value
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize(
    "field, value",
    [
        ("fatal_read_errors", 1),
        ("unverified_processes", 1),
        ("read_error_details_truncated", 1),
        ("footprint_status", []),
        ("samples", 1),
    ],
)
def test_lane_rejects_final_fatal_or_malformed_snapshot(valid_lane_bundle, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0]["warm_final_resources"][field] = value
    assert not warm.lane_valid(records, terminal)


def test_lane_rejects_duplicate_plan_entries(valid_lane_bundle):
    records, terminal = valid_lane_bundle
    assert not warm.lane_valid(records, terminal, arms=["a", "a"], tasks=["wizard"], samples=1)


def test_main_rejects_failed_sample_even_with_success_footer(tmp_path, monkeypatch, valid_lane_bundle):
    monkeypatch.delenv("CHROME_BIN", raising=False)
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0]["resource_ok"] = False

    def fake_run(arms, tasks, samples, path, **kwargs):
        path.write_text("\n".join(json.dumps(item) for item in [{"record_type": "run"}, *records, terminal]) + "\n")
        return records

    monkeypatch.setattr(warm, "run_warm_lane", fake_run)
    assert (
        warm.main(["--arms", "a", "--tasks", "wizard", "--samples", "1", "--output", str(tmp_path / "out.jsonl")]) == 1
    )


@pytest.mark.parametrize("phase", ["baseline", "final"])
@pytest.mark.parametrize("value", [None, [], [{"pid": 7001, "created_at": 1.0, "role": "child"}]])
def test_lane_requires_registered_root_in_raw_inventory(valid_lane_bundle, phase, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0][f"warm_{phase}_resources"]["processes"] = value
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize(
    "field,value",
    [
        ("provenance_verified", False),
        ("provenance_verified", None),
        ("order", 99),
        ("order", True),
        ("arm_order", ["foreign"]),
    ],
)
def test_lane_rejects_row_provenance_and_rotation_mutations(valid_lane_bundle, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0][field] = value
    assert not warm.lane_valid(records, terminal)


def test_emitted_rows_bind_preflight_provenance(tmp_path):
    output, _records, _ = run_lane(tmp_path, arms=("a",))
    raw = [json.loads(line) for line in output.read_text().splitlines()]
    assert raw[1]["provenance_verified"] is True
    assert warm.lane_valid(raw[1:-1], raw[-1])


@pytest.mark.parametrize("phase", ["ready", "after"])
def test_lane_rejects_reused_phase_artifact(valid_lane_bundle, phase):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    if phase == "ready":
        target = terminal["warmups"]["a"]["native_service"]
        target["evidence_artifact"] = row["native_service_before_evidence_artifact"]
        target["evidence_sha256"] = row["native_service_before_evidence_sha256"]
    else:
        row["native_service_after_evidence_artifact"] = row["native_service_before_evidence_artifact"]
        row["native_service_after_evidence_sha256"] = row["native_service_before_evidence_sha256"]
    assert not warm.lane_valid(records, terminal)


def test_lane_rejects_cross_arm_full_clone(tmp_path):
    output, records, _ = run_lane(tmp_path, arms=("a", "b"))
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert warm.lane_valid(records, terminal, arms=["a", "b"], tasks=["wizard"], samples=1)
    records[1] = copy.deepcopy(records[0])
    records[1].update(arm="b", order=1)
    terminal["warmups"]["b"] = copy.deepcopy(terminal["warmups"]["a"])
    assert not warm.lane_valid(records, terminal, arms=["a", "b"], tasks=["wizard"], samples=1)


def test_lane_rejects_phase_artifact_reuse_across_rows(tmp_path):
    output, records, _ = run_lane(tmp_path, arms=("a",), samples=2)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert warm.lane_valid(records, terminal)
    for key in ("native_service_before_evidence_artifact", "native_service_before_evidence_sha256"):
        records[1][key] = records[0][key]
    assert not warm.lane_valid(records, terminal)


def test_quantized_cpu_counters_yield_zero_worker_delta(tmp_path):
    class QuantizedCpuSampler(FakeSampler):
        def result(self):
            value = super().result()
            if len(self.values) == 1:
                value["observed_tree_cpu_seconds"] = 1.4200000000000002
                value["observed_child_cpu_seconds"] = 1.26
            else:
                value["observed_tree_cpu_seconds"] = 2.6799999999999997
                value["observed_child_cpu_seconds"] = 2.52
            return value

    def factory(pid, marker):
        return QuantizedCpuSampler(
            [{"cpu": 1.26, "rss": 100, "footprint": 50}, {"cpu": 2.52, "rss": 120, "footprint": 60}]
        )

    output, records, _ = run_lane(tmp_path, arms=("a",), sampler_factory=factory)
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert records[0]["warm_task_tree_cpu_delta_seconds"] == 1.26
    assert records[0]["warm_worker_task_cpu_delta_seconds"] == 0.0
    assert terminal["valid"] is True
    assert warm.lane_valid(records, terminal) is True


def test_lane_accepts_quantized_counters_through_row_validation(valid_lane_bundle):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    row["warm_baseline_resources"].update(observed_tree_cpu_seconds=1.4200000000000002, observed_child_cpu_seconds=1.26)
    row["warm_final_resources"].update(observed_tree_cpu_seconds=2.6799999999999997, observed_child_cpu_seconds=2.52)
    row["warm_task_tree_cpu_delta_seconds"] = 1.26
    row["warm_worker_task_cpu_delta_seconds"] = 0.0
    assert warm.lane_valid(records, terminal)

    row["warm_final_resources"]["observed_tree_cpu_seconds"] = 2.681
    row["warm_task_tree_cpu_delta_seconds"] = 1.26
    row["warm_worker_task_cpu_delta_seconds"] = 0.001
    assert warm.lane_valid(records, terminal)

    row["warm_worker_task_cpu_delta_seconds"] = 0.0
    assert not warm.lane_valid(records, terminal)


def test_cpu_counter_helpers_remove_residue_and_keep_real_deltas():
    assert warm._cpu_counter_delta(2.6799999999999997, 1.4200000000000002) == 1.26
    assert warm._worker_cpu_delta(2.6799999999999997, 1.4200000000000002, 2.52, 1.26) == 0.0
    assert warm._worker_cpu_delta(2.681, 1.42, 2.52, 1.26) == 0.001
    assert warm._worker_cpu_delta(1.97, 1.36, 1.97, 1.21) == -0.15


@pytest.mark.parametrize("field,value", [("warm_worker_task_cpu_delta_seconds", -1e-06)])
def test_lane_rejects_genuine_negative_worker_delta(valid_lane_bundle, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0][field] = value
    assert not warm.lane_valid(records, terminal)


def test_lane_rejects_genuine_negative_worker_counters(valid_lane_bundle):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    row["warm_baseline_resources"].update(observed_tree_cpu_seconds=1.36, observed_child_cpu_seconds=1.21)
    row["warm_final_resources"].update(observed_tree_cpu_seconds=1.97, observed_child_cpu_seconds=1.97)
    row["warm_task_tree_cpu_delta_seconds"] = 0.76
    row["warm_worker_task_cpu_delta_seconds"] = -0.15
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize(
    "field,value",
    [
        ("warm_worker_task_cpu_delta_seconds", 999.0),
        ("warm_worker_task_cpu_delta_seconds", -1),
        ("warm_worker_task_cpu_delta_seconds", float("nan")),
        ("warm_worker_cpu_delta_error", "unknown"),
    ],
)
def test_lane_rejects_inconsistent_worker_diagnostic(valid_lane_bundle, field, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    records[0][field] = value
    assert not warm.lane_valid(records, terminal)


def test_lane_accepts_unknown_worker_diagnostic(valid_lane_bundle):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    row.update(warm_worker_task_cpu_delta_seconds=None, warm_worker_cpu_delta_error="invalid_counter")
    row["warm_baseline_resources"]["observed_tree_cpu_seconds"] = None
    assert warm.lane_valid(records, terminal)


@pytest.mark.parametrize("phase", ["baseline", "final"])
@pytest.mark.parametrize("value", [-1, True, 0.0, float("nan"), float("inf"), "1.5", 2**2000])
def test_lane_rejects_malformed_tree_cpu_instead_of_calling_it_unknown(valid_lane_bundle, phase, value):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    row[f"warm_{phase}_resources"]["observed_tree_cpu_seconds"] = value
    row.update(warm_worker_task_cpu_delta_seconds=None, warm_worker_cpu_delta_error="invalid_counter")
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize("phase", ["baseline", "final"])
def test_lane_requires_explicit_unknown_tree_cpu(valid_lane_bundle, phase):
    records, terminal = copy.deepcopy(valid_lane_bundle)
    row = records[0]
    row[f"warm_{phase}_resources"].pop("observed_tree_cpu_seconds")
    row.update(warm_worker_task_cpu_delta_seconds=None, warm_worker_cpu_delta_error="invalid_counter")
    assert not warm.lane_valid(records, terminal)


@pytest.mark.parametrize("phase", ["before", "after"])
def test_native_continuity_loss_prevents_verified_cleanup(tmp_path, phase):
    def factory(*args):
        return FakeNativeRoot(*args, **{phase + "_eligible": False})

    output, rows, _ = run_lane(tmp_path, arms=("a",), native_root_factory=factory)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert rows[0]["ok"] is False
    assert terminal["valid"] is False
    assert terminal["cleanup_verified"] is False
    assert terminal["cleanup"]["a"]["scope_preserved"] is True
    assert terminal["cleanup"]["a"]["observed_cleanup"]["verified"] is True
    assert terminal["retired_workers"]["a"]["cleanup"]["verified"] is False
    assert terminal["native_root_pending"]["a"]["scope_preserved"] is True


@pytest.mark.parametrize("phase", ["before", "after"])
def test_native_continuity_exception_preserves_scope(tmp_path, phase):
    class BrokenProof(FakeNativeRoot):
        def verify_before(self):
            if phase == "before":
                raise OSError("fake proof read failure")
            return super().verify_before()

        def verify_after(self, before):
            raise OSError("fake proof read failure")

    output, rows, _ = run_lane(tmp_path, arms=("a",), native_root_factory=BrokenProof)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert rows[0]["ok"] is False
    assert terminal["cleanup_verified"] is False
    assert terminal["cleanup"]["a"]["scope_preserved"] is True
    assert terminal["aborted"] is True


def test_protocol_failure_without_closing_native_proof_keeps_uncertainty(tmp_path):
    output, rows, _ = run_lane(tmp_path, arms=("a",), session_options={"bad_nonce": True})
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert rows[0]["native_service_after"] is None
    assert terminal["cleanup_verified"] is False
    assert terminal["cleanup"]["a"]["observed_cleanup"]["verified"] is True


def test_record_failure_with_complete_native_proofs_can_verify_cleanup(tmp_path):
    output, rows, _ = run_lane(tmp_path, arms=("a",), session_options={"bad_record": True})
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert rows[0]["native_service_before"]["eligible"] is True
    assert rows[0]["native_service_after"]["eligible"] is True
    assert rows[0]["ok"] is False
    assert terminal["cleanup_verified"] is True
    assert not terminal.get("native_root_pending")


def test_unknown_native_continuity_aborts_later_tasks(tmp_path):
    def factory(*args):
        return FakeNativeRoot(*args, before_eligible=False)

    output, rows, sessions = run_lane(tmp_path, arms=("a", "b"), tasks=("wizard", "modal"), native_root_factory=factory)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert len(rows) == 1
    assert sum(message["type"] == "task" for session in sessions for message in session.sent) == 1
    assert all(session.closed for session in sessions)
    assert terminal["expected_observations"] == 4
    assert terminal["observations"] == 1
    assert terminal["aborted"] is True
    assert terminal["cleanup_verified"] is False


def test_native_request_rejects_kind_mismatch(monkeypatch):
    monkeypatch.setattr(warm, "_expected_service_executable", lambda arm, binary, service="python": "/expected/native")
    scope = warm._native_run_scope("/tmp/owned", "session-1")
    with pytest.raises(ValueError, match="native_service_source"):
        warm._native_request(
            "openbrowser-fast",
            {"native": {"kind": "popen", "binary": "/declared/launcher"}},
            scope,
        )


def test_native_request_nested_binary_wins_over_top_level(monkeypatch):
    seen = {}

    def capture(arm, binary, service="python"):
        seen["binary"] = binary
        return "/expected/native"

    monkeypatch.setattr(warm, "_expected_service_executable", capture)
    scope = warm._native_run_scope("/tmp/owned", "session-1")
    request = warm._native_request(
        "openbrowser-fast",
        {
            "binary": "/wrong/top-level",
            "native": {"kind": "pid_file", "binary": "/right/nested"},
        },
        scope,
    )
    assert seen["binary"] == "/right/nested"
    assert request.executable == "/expected/native"


_SIMPLE_ENTRY = """
import sys
from openbrowser.cli_entry import cli
if __name__ == "__main__":
    sys.exit(cli())
"""


def _roundtrip_paths(tmp_path: Path, arm: str, node: Path):
    if arm == "ego-lite":
        app = "/Applications/ego lite.app/Contents/MacOS/ego lite"
        return app, app, None
    if arm in warm._OPENBROWSER_ARMS:
        interpreter = tmp_path / "python3"
        interpreter.write_bytes(b"")
        interpreter.chmod(0o755)
        binary = tmp_path / f"{arm}-bin"
        binary.write_text(f"#!{interpreter}\n{_SIMPLE_ENTRY}")
        binary.chmod(0o755)
        return str(binary.resolve()), str(interpreter.resolve()), None
    if arm == "browser-use":
        interpreter = tmp_path / f"{arm}-interpreter"
        interpreter.write_bytes(b"")
        interpreter.chmod(0o755)
        binary = tmp_path / f"{arm}-bin"
        binary.write_text(f"#!{interpreter}\n")
        binary.chmod(0o755)
        return str(binary.resolve()), str(interpreter.resolve()), None
    if arm in {"agent-browser", "blood-browser", "bareweb"}:
        binary = tmp_path / f"{arm}-bin"
        binary.write_bytes(b"")
        binary.chmod(0o755)
        return str(binary.resolve()), str(binary.resolve()), None
    if arm == "playwright-cli":
        base = tmp_path / "pw"
        binary = base / "a/b/c/playwright-cli"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"")
        daemon = base / "a/playwright-core/lib/entry/cliDaemon.js"
        daemon.parent.mkdir(parents=True)
        daemon.write_bytes(b"")
        return str(binary.resolve()), str(node.resolve()), str(daemon.resolve())
    binary = tmp_path / f"{arm}-bin"
    binary.write_bytes(b"")
    return str(binary.resolve()), str(node.resolve()), None


@pytest.mark.parametrize("arm", warm.DEFAULT_RESOURCE_ARMS)
def test_run_worker_ready_roundtrips_through_native_request(tmp_path, monkeypatch, capsys, arm):
    node = tmp_path / "node"
    node.write_bytes(b"")
    node.chmod(0o755)
    binary, expected_executable, expected_daemon = _roundtrip_paths(tmp_path, arm, node)

    class Arm:
        def __init__(self):
            self.binary = binary
            if arm in warm._MCP_ARMS or arm == "blood-browser":
                self._client = SimpleNamespace(process=SimpleNamespace(pid=1234))
            if arm == "bareweb":
                self._session = SimpleNamespace(process=SimpleNamespace(pid=1234))
            if arm == "ego-lite":
                self.app_pid = 1234
            if arm == "playwright-cli":
                self.session_pid = 1234

        def warmup(self, ctx):
            return {"browser_version": "test"}, 1.0

        def cleanup(self, ctx):
            return None

    class Engine:
        def __init__(self, pin):
            self.pin = pin

        def capture_warm(self, arm, ctx):
            return None

    class Inbox:
        def next(self):
            return {"type": "finish"}

    ctx = SimpleNamespace(
        root=Path(tmp_path),
        downloads=Path(tmp_path) / "downloads",
        config=Path(tmp_path) / "config",
        home=Path(tmp_path) / "home",
        profile=Path(tmp_path) / "profile",
        session="session-1",
        task="",
        sample=0,
        base_url="",
    )
    monkeypatch.setattr(warm, "make_arm", lambda name: Arm())
    monkeypatch.setattr(warm, "make_owned_context", lambda workdir, name: ctx)
    monkeypatch.setattr(warm, "EngineSession", Engine)
    monkeypatch.setattr(warm, "_WorkerInbox", Inbox)
    monkeypatch.setattr(warm.psutil, "Process", lambda pid: SimpleNamespace(create_time=lambda: 10.5))
    monkeypatch.setattr(warm.shutil, "which", lambda name, path=None: str(node))

    assert warm.run_worker(arm, tmp_path) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    ready = next(line for line in lines if line.get("type") == "ready")
    scope = warm._native_run_scope(ready["root"], ready["session"])
    request = warm._native_request(arm, ready, scope)

    assert request.executable == expected_executable
    assert request.daemon_entry == expected_daemon
    if arm in warm._FILE_SERVICE_ARMS:
        assert request.native_identity is None
    else:
        assert request.native_identity == ServiceIdentity(1234, 10.5)


def test_fatal_ready_envelope_and_worker_fact_are_retained(tmp_path):
    class FatalSession(FakeSession):
        def __init__(self, arm, workdir, **kwargs):
            super().__init__(arm, workdir, **kwargs)
            self.inbox.queue.clear()
            self.inbox.put({"type": "fatal", "error": "boom"})

    created = []

    def factory(arm, workdir, diagnostics):
        session = FatalSession(arm, Path(workdir))
        created.append(session)
        return session

    output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_factory=factory,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    envelope = terminal["worker_envelopes"]["a"]
    artifact = output.parent / f"{output.stem}.diagnostics" / envelope["artifact"]
    fact = terminal["worker_facts"]["a"]

    assert records == []
    assert terminal["setup_error"] == "RuntimeError"
    assert envelope["type"] == "fatal"
    assert envelope["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    identity_artifact = output.parent / f"{output.stem}.diagnostics" / fact["artifact"]
    assert fact["pid"] == created[0].pid
    assert fact["created_at"] == float(created[0].pid)
    assert fact["sha256"] == hashlib.sha256(identity_artifact.read_bytes()).hexdigest()
    assert terminal["native_root_pending"]["a"]["scope_preserved"] is True
    assert terminal["cleanup"]["a"]["scope_preserved"] is True


def test_worker_identity_create_time_failure_retains_known_pid(tmp_path):
    def broken(session):
        raise OSError("create time read failed")

    output, _records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        worker_identity_factory=broken,
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    fact = terminal["worker_facts"]["a"]
    payload = json.loads((output.parent / f"{output.stem}.diagnostics" / fact["artifact"]).read_text())

    assert terminal["setup_error"] == "ValueError"
    assert fact["pid"] == sessions[0].pid
    assert fact["created_at"] is None
    assert fact["error"] == "OSError"
    assert payload == {"pid": sessions[0].pid, "created_at": None, "error": "OSError"}
    assert terminal["worker_envelopes"]["a"]["type"] == "ready"


@pytest.mark.parametrize("handle_pid", [None, True, -1, 0, "42", 42.0])
def test_worker_identity_payload_nulls_malformed_handle_pid(handle_pid):
    session = SimpleNamespace(pid=handle_pid)
    payload = warm._worker_identity_payload(session, None, "OSError")
    assert payload == {"pid": None, "created_at": None, "error": "OSError"}


def test_missing_binary_envelope_is_retained_with_pending_scope(tmp_path):
    output, records, _sessions = run_lane(
        tmp_path,
        arms=("openbrowser-fast",),
        native_root_factory=warm._default_native_root,
        ready_extra_factory=lambda arm: {"native": {"kind": "pid_file", "binary": None}},
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    envelope = terminal["worker_envelopes"]["openbrowser-fast"]
    artifact = output.parent / f"{output.stem}.diagnostics" / envelope["artifact"]

    assert records == []
    assert terminal["setup_error"] == "ValueError"
    assert envelope["type"] == "ready"
    assert envelope["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert terminal["native_root_pending"]["openbrowser-fast"]["scope_preserved"] is True
    assert terminal["cleanup"]["openbrowser-fast"]["scope_preserved"] is True


def test_valid_ready_passes_worker_identity_and_nested_descriptor(tmp_path):
    captured = {}

    def factory(arm, ready, scope, controller, worker):
        captured["worker"] = worker
        captured["ready"] = ready
        return FakeNativeRoot(arm, ready, scope, controller, worker)

    output, _records, sessions = run_lane(
        tmp_path,
        arms=("a",),
        native_root_factory=factory,
        ready_extra_factory=lambda arm: {"native": {"kind": "pid_file", "binary": "/fake/native"}},
    )
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert captured["worker"] == ServiceIdentity(sessions[0].pid, float(sessions[0].pid))
    assert captured["ready"]["native"] == {"kind": "pid_file", "binary": "/fake/native"}
    assert terminal["worker_facts"]["a"]["pid"] == sessions[0].pid
    assert terminal["worker_envelopes"]["a"]["type"] == "ready"


def test_malformed_ready_envelope_is_archived_before_type_check(tmp_path):
    class MalformedSession(FakeSession):
        def receive(self, timeout):
            return ["not-a-dict"]

    output, records, _sessions = run_lane(
        tmp_path,
        arms=("a",),
        session_factory=lambda arm, workdir, diagnostics: MalformedSession(arm, Path(workdir)),
    )
    terminal = json.loads(output.read_text().splitlines()[-1])
    envelope = terminal["worker_envelopes"]["a"]
    artifact = output.parent / f"{output.stem}.diagnostics" / envelope["artifact"]

    assert records == []
    assert terminal["setup_error"] == "ValueError"
    assert envelope["present"] is True
    assert envelope["type"] is None
    assert envelope["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert json.loads(artifact.read_text()) == ["not-a-dict"]
    assert terminal["native_root_pending"]["a"]["scope_preserved"] is True


def test_warm_native_root_supplies_the_browser_use_start_fingerprint_reader(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import native_service_readers as readers

    captured = {}

    def fake_capture(request, host, *, controller, worker):
        captured["host"] = host
        raise RuntimeError("stop after host capture")

    monkeypatch.setattr(warm, "capture_native_service", fake_capture)
    binary = tmp_path / "browser-use"
    binary.write_text(f"#!{sys.executable}\nprint('x')\n")
    binary.chmod(0o755)
    ready = {
        "root": str(tmp_path / "owned"),
        "session": "abc123",
        "native": {"kind": "pid_file", "service": "python", "binary": str(binary)},
    }
    scope = warm._native_run_scope(ready["root"], ready["session"])

    with pytest.raises(RuntimeError):
        warm._WarmNativeRoot(
            "browser-use",
            ready,
            scope,
            ServiceIdentity(11, 1.0),
            ServiceIdentity(12, 2.0),
        )

    assert captured["host"].start_reader is readers.process_start_fingerprint


def test_warm_lane_accepts_a_task_failure_with_an_intact_observation(tmp_path):
    output, records, _ = run_lane(
        tmp_path,
        arms=("a",),
        session_options={"record_override": {"ok": False, "adapter_ok": False, "error": "no tab control"}},
        fixture_factory=lambda: (FakeServer({}), None),
    )
    record = records[0]
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert record["ok"] is record["adapter_ok"] is record["oracle_ok"] is False
    assert record["resource_ok"] is True
    assert terminal["failures"] == 0
    assert terminal["task_failures"] == 1
    assert terminal["valid"] is True
    assert warm.lane_valid(records, terminal, arms=["a"], tasks=["wizard"], samples=1) is True


def test_warm_lane_accepts_an_oracle_failure_with_a_successful_adapter(tmp_path):
    output, records, _ = run_lane(
        tmp_path,
        arms=("a",),
        fixture_factory=lambda: (FakeServer({}), None),
    )
    record = records[0]
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert record["ok"] is record["adapter_ok"] is True
    assert record["oracle_ok"] is False
    assert record["resource_ok"] is True
    assert terminal["failures"] == 0
    assert terminal["task_failures"] == 1
    assert terminal["valid"] is True


def test_warm_lane_rejects_an_inconsistent_ok_pair(tmp_path):
    output, records, _ = run_lane(tmp_path, arms=("a",), session_options={"record_override": {"ok": False}})
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert records[0]["adapter_ok"] is True
    assert terminal["failures"] == 1
    assert terminal["valid"] is False


def test_warm_lane_requires_an_observed_browser_only_when_the_adapter_succeeds(tmp_path):
    def no_browser_sampler(pid, marker):
        class NoBrowserSampler(FakeSampler):
            def result(self):
                data = super().result()
                data["observed_browser_during_native_run"] = 0
                return data

        return NoBrowserSampler([{"cpu": 1.0, "rss": 100, "footprint": 50}, {"cpu": 2.0, "rss": 120, "footprint": 60}])

    failed_output, failed_records, _ = run_lane(
        tmp_path / "task-failure",
        arms=("a",),
        session_options={"record_override": {"ok": False, "adapter_ok": False, "error": "no tab control"}},
        fixture_factory=lambda: (FakeServer({}), None),
        sampler_factory=no_browser_sampler,
    )
    failed_terminal = json.loads(failed_output.read_text().splitlines()[-1])
    assert failed_records[0]["warm_observed_browser_during_native_run"] == 0
    assert failed_records[0]["resource_ok"] is True
    assert failed_terminal["failures"] == 0
    assert failed_terminal["task_failures"] == 1
    assert failed_terminal["valid"] is True

    ok_output, ok_records, _ = run_lane(
        tmp_path / "adapter-ok",
        arms=("a",),
        sampler_factory=no_browser_sampler,
    )
    ok_terminal = json.loads(ok_output.read_text().splitlines()[-1])
    assert ok_records[0]["ok"] is True
    assert ok_records[0]["resource_ok"] is False
    assert ok_terminal["failures"] == 1
    assert ok_terminal["valid"] is False


def test_lane_valid_requires_the_terminal_task_failure_count_to_match(tmp_path):
    output, records, _ = run_lane(tmp_path, arms=("a",), fixture_factory=lambda: (FakeServer({}), None))
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert terminal["task_failures"] == 1
    assert warm.lane_valid(records, terminal) is True
    assert warm.lane_valid(records, {**terminal, "task_failures": 0}) is False
    assert warm.lane_valid(records, {**terminal, "task_failures": True}) is False
