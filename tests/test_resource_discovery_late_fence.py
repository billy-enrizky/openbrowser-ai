"""Post-barrier discovery read failures must be fenced with the same validated-exit proof."""

from __future__ import annotations

import os

import psutil
import pytest

from benchmarks.interactive.resource_compare import ProcessTreeSampler, _IdentityProbe

MARKER = "/tmp/ob-late-fence-fixture-run"


def _sampler() -> ProcessTreeSampler:
    sampler = ProcessTreeSampler(os.getpid(), ownership_marker=MARKER)
    sampler._capture_phase = "final"
    sampler._discovery_finalized = True
    return sampler


def _before(pid: int) -> _IdentityProbe:
    return _IdentityProbe(ctime=123.0, status="running", running=True, error_type=None, errno=None, pid=pid)


def _gone(pid: int) -> _IdentityProbe:
    return _IdentityProbe(
        ctime=None,
        status=None,
        running=False,
        error_type="NoSuchProcess",
        errno=None,
        pid=pid,
        error_pid=pid,
        error_pid_present=True,
        error_pid_valid=True,
        error_pid_match=True,
    )


def _alive(pid: int) -> _IdentityProbe:
    return _IdentityProbe(ctime=123.0, status="running", running=True, error_type=None, errno=None, pid=pid)


def _note(sampler: ProcessTreeSampler, pid: int) -> int:
    error = psutil.AccessDenied(pid=pid)
    detail = sampler._note_discovery_error(
        error,
        operation="cmdline",
        identity=(pid, None),
        effective_uid=os.geteuid(),
        current_effective_uid=os.geteuid(),
        discovery_probe_id=7,
        discovery_probe={"before": {"ctime": 123.0, "status": "running", "running": True, "error_type": None}},
    )
    assert detail is not None
    return detail


def _queue(
    sampler: ProcessTreeSampler,
    pid: int,
    detail: int,
    *,
    immediate_state: str | None = "same_alive",
    immediate_same_identity: bool | None = True,
) -> None:
    sampler._queue_discovery_end_fence(
        probe_id=7,
        pid=pid,
        before=_before(pid),
        immediate_state=immediate_state,
        immediate_same_identity=immediate_same_identity,
        failed_at=0.0,
        operation="cmdline",
        error=psutil.AccessDenied(pid=pid),
        effective_uid=os.geteuid(),
        current_effective_uid=os.geteuid(),
        detail_index=detail,
    )


def test_late_probe_resolves_when_the_identity_is_provably_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    pid = 999_999
    sampler = _sampler()
    detail = _note(sampler, pid)
    assert sampler._ledger.fatal_read_errors == 1
    monkeypatch.setattr(sampler, "_probe_identity", lambda value: _gone(value))
    _queue(sampler, pid, detail)
    assert sampler._ledger.fatal_read_errors == 0
    assert sampler._ledger.discovery_lifecycle_resolutions[0]["exit_signal"] == "exit_exception"


def test_late_probe_stays_fatal_while_the_identity_is_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    pid = 999_998
    sampler = _sampler()
    detail = _note(sampler, pid)
    monkeypatch.setattr(sampler, "_probe_identity", lambda value: _alive(value))
    _queue(sampler, pid, detail)
    assert sampler._ledger.fatal_read_errors == 1
    assert sampler._ledger.discovery_lifecycle_resolutions == []


def test_late_probe_without_a_final_phase_stays_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    pid = 999_997
    sampler = _sampler()
    sampler._capture_phase = "native_run"
    detail = _note(sampler, pid)
    monkeypatch.setattr(sampler, "_probe_identity", lambda value: _gone(value))
    _queue(sampler, pid, detail)
    assert sampler._ledger.fatal_read_errors == 1


def _reused(pid: int, created_at: float = 99.0) -> _IdentityProbe:
    return _IdentityProbe(
        ctime=created_at,
        status="running",
        running=True,
        error_type=None,
        errno=None,
        pid=pid,
    )


def test_late_probe_keeps_fatal_after_immediate_reuse_even_with_matching_final_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = 999_996
    sampler = _sampler()
    detail = _note(sampler, pid)
    monkeypatch.setattr(sampler, "_probe_identity", lambda value: _reused(value))
    _queue(
        sampler,
        pid,
        detail,
        immediate_state="reused",
        immediate_same_identity=False,
    )
    assert sampler._ledger.fatal_read_errors == 1
    assert sampler._ledger.discovery_lifecycle_resolutions == []


def test_late_probe_clock_discontinuity_latches_the_clock_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.interactive.resource_compare as resource_compare

    pid = 999_995
    sampler = _sampler()
    detail = _note(sampler, pid)
    anchor = sampler._clock_anchor
    assert anchor is not None
    drifted = (anchor[0] - 100.0, anchor[1], anchor[2])
    calls = {"count": 0}

    def clock():
        calls["count"] += 1
        if calls["count"] == 1:
            return anchor
        return drifted

    monkeypatch.setattr(resource_compare, "_clock_reading", clock)
    monkeypatch.setattr(sampler, "_probe_identity", lambda value: _alive(value))
    _queue(sampler, pid, detail)

    assert sampler._clock_fault_latched is True
    assert sampler.result()["clock_boundary_fault_latched"] is True
    assert sampler.result()["cleanup_unverified_processes"] >= 1
