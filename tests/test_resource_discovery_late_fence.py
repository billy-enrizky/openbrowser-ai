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


def _queue(sampler: ProcessTreeSampler, pid: int, detail: int) -> None:
    sampler._queue_discovery_end_fence(
        probe_id=7,
        pid=pid,
        before=_before(pid),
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
