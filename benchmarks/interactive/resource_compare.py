"""Isolated interactive resource lane, using the unchanged native task oracles.

Resource snapshots retain worker diagnostics and owned native processes. Summed
RSS can count shared pages more than once. CPU totals are sampled lower bounds.
The latency lane supplies timing comparisons.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import ctypes.util
import hashlib
import json
import logging
import math
import os
import platform
import re
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from .adapters.base import openbrowser_pid_path
from .adapters.native_service_readers import ServiceRead, read_bounded_pid_file
from .adapters.service_roots import NativeServiceProof, ServiceIdentity, ServiceSource
from .arms import DEFAULT_ARMS as DEFAULT_EXECUTION_ARMS
from .arms import engine_process_rule
from .engine_preflight import configured_engine_pin
from .measurement import MEASUREMENT_METHOD

ROOT = Path(__file__).resolve().parents[2]
MODULE = "benchmarks.interactive.resource_compare"
LOGGER = logging.getLogger(__name__)
DEFAULT_WORKDIR = Path("/tmp") if os.name != "nt" else Path(tempfile.gettempdir())
SAMPLE_PREFIX = "r-"
# 23 adds the direct-child watcher so a short-lived engine CLI is read between full tree
# samples while the observation gate still requires a nonzero child count;
# 22 proves an out-of-tree enumerated child that is still live by a run-scoped ownership
# marker in its environment or command line after a fresh identity and closing fence, so a
# descendant reparented by an exiting intermediate parent is adopted without trusting an
# unmarked process, while an unmarked child still latches;
# 21 reconciles an out-of-tree enumerated child through the bounded exit fence when it is
# proven gone or zombie and records the rejected child probe, so an unknown transient child
# that exits mid-read does not latch the sample;
# 20 skips the lineage walk for already-admitted or excluded child identities, so a known
# child reparented to pid 1 between enumeration and its ppid read does not latch the sample;
# 19 records the rejected child-identity check, gives an ambiguous exit fence a 100 ms bound,
# and accepts a reparented enumerated child only when its PID and create time are unchanged;
# 18 proves an exiting child through raw /proc when psutil fails before returning a process;
# 17 re-probes a child whose identity read fails mid-exit before it latches unknown;
# 16 fails closed on inconsistent running rechecks, prunes incomplete discovery reuse,
# rejects invalid service create times, and measures every cleanup orphan before signaling;
# do not mix with v22 evidence.
SAMPLER_METHOD_VERSION = 23
NATIVE_SERVICE_METHOD_VERSION = 1
_NATIVE_LIVE_STATUSES = frozenset(
    {"running", "sleeping", "disk-sleep", "idle", "waking", "parked", "locked", "waiting"}
)
MAX_READ_ERROR_DETAILS = 32
MAX_CHILD_LINEAGE_ADOPTION_RECORDS = 32
MAX_DISCOVERY_END_FENCES = 32
MAX_PRUNED_KNOWN_IDENTITIES = 64
_CAPTURE_PHASES = frozenset({"baseline", "native_run", "final"})
_PROCESS_STATUSES = frozenset(
    {
        "running",
        "sleeping",
        "disk-sleep",
        "stopped",
        "tracing-stop",
        "zombie",
        "dead",
        "wake-kill",
        "waking",
        "idle",
        "locked",
        "waiting",
        "suspended",
        "parked",
    }
)
_RESOLUTION_SOURCES = frozenset({"read_exception", "identity_fence", "memory_task_fence", "discovery_scan"})
_CHILD_IDENTITY_STAGES = frozenset(
    {
        "child_pid_invalid",
        "child_ppid_invalid",
        "child_create_time_invalid",
        "child_recheck_pid_mismatch",
        "child_recheck_ppid_invalid",
        "child_recheck_create_time_invalid",
        "child_recheck_create_time_changed",
        "child_lineage_out_of_tree",
    }
)
_PROBE_STAGES = frozenset({"identity", "memory"})
_PROBE_OPERATIONS = frozenset(
    {"expected_pid", "expected_ctime", "factory", "factory_pid", "is_running", "create_time", "status", "memory_info"}
)
_MEMORY_TASK_VERIFICATIONS = frozenset(
    {
        "not_run",
        "no_such_process",
        "zombie_process",
        "success",
        "access_denied",
        "oserror",
        "pid_mismatch",
        "pid_reused",
        "malformed_identity",
        "unknown",
    }
)
_DISCOVERY_UID_STAT_KEYS = (
    "same_uid",
    "foreign_uid",
    "unknown_uid",
    "pid_zero_skipped",
    "invalid_pid",
    "unfiltered",
)
_DISCOVERY_OWNERSHIP_STAT_KEYS = (
    "root_boundary_available",
    "boundary_unavailable",
    "clock_boundary_unavailable",
    "identity_unknown",
    "known_parent_precohort",
    "precohort_skipped",
    "cohort_or_newer",
)
_CLOCK_BOUNDARY_TOLERANCE_SECONDS = 0.05
# Between reconciliation scans, a native-run sample scans for marked orphans at most
# this often. Final and cleanup samples and owed reconciliation debt always scan.
_DISCOVERY_CADENCE_SECONDS = 0.5
_CHILD_IDENTITY_EXIT_PROBE_ATTEMPTS = 21
_CHILD_IDENTITY_EXIT_PROBE_DELAY_SECONDS = 0.005
_RAW_PROC_STAT_MAX_BYTES = 8192
_RAW_PROC_LIVE_STATES = frozenset({b"R", b"S", b"D", b"T", b"t", b"I", b"K", b"W", b"P"})
_MAX_PID = (1 << 31) - 1
ReadIdentity = tuple[int | None, float | None]


def _read_identity_sort_key(identity: ReadIdentity) -> tuple[bool, int, bool, float]:
    pid, created_at = identity
    try:
        created_order = float(created_at) if created_at is not None else 0.0
    except (OverflowError, TypeError, ValueError):
        created_order = 0.0
    if not math.isfinite(created_order):
        created_order = 0.0
    return (pid is None, pid if pid is not None else 0, created_at is None, created_order)


DEFAULT_ARMS = list(DEFAULT_EXECUTION_ARMS)
METRICS = (
    "peak_tree_rss_bytes",
    "peak_worker_rss_bytes",
    "peak_child_tree_rss_bytes",
    "peak_child_footprint_bytes",
    "observed_tree_cpu_seconds",
    "observed_child_cpu_seconds",
)


@dataclass(frozen=True)
class ProcessReading:
    pid: int
    created_at: float
    rss_bytes: int
    cpu_seconds: float
    footprint_bytes: int | None
    name: str | None = None
    browser_main: bool = False

    @property
    def identity(self) -> tuple[int, float]:
        return self.pid, self.created_at


@dataclass(frozen=True)
class _IdentityProbe:
    ctime: int | float | None
    status: str | None
    running: bool | None
    error_type: str | None
    errno: int | None
    pid: int | None = None
    error_pid: int | None = None
    error_pid_present: bool = False
    error_pid_valid: bool = False
    factory_pid: int | None = None
    error_pid_match: bool | None = None

    def as_dict(self) -> dict:
        return {
            "ctime": self.ctime,
            "status": self.status,
            "running": self.running,
            "error_type": self.error_type,
            "errno": self.errno,
            "pid": self.pid,
            "error_pid": self.error_pid,
            "error_pid_present": self.error_pid_present,
            "error_pid_valid": self.error_pid_valid,
            "factory_pid": self.factory_pid,
            "error_pid_match": self.error_pid_match,
        }


@dataclass(frozen=True)
class _PendingDiscoveryFailure:
    probe_id: int
    pid: int
    capture_phase: str
    sample_index: int
    failed_at: float
    before: _IdentityProbe
    operation: str
    error_type: str
    error_pid: int | None
    error_pid_present: bool
    error_pid_valid: bool
    error_pid_match: bool | None
    effective_uid: int | None
    current_effective_uid: int | None
    detail_index: int | None
    before_valid: bool
    same_user: bool
    immediate_state: str | None
    immediate_same_identity: bool | None


@dataclass(frozen=True)
class _DiscoveryEndFence:
    probe_id: int
    pid: int
    capture_phase: str
    sample_index: int
    elapsed_s: float
    same_identity: bool | None
    state: str
    fence: _IdentityProbe
    barrier_phase: str
    barrier_sample_index: int
    barrier_epoch: int
    validated_exit: bool
    exit_signal: str
    error_type: str
    error_pid: int | None
    error_pid_present: bool
    error_pid_valid: bool
    error_pid_match: bool | None
    effective_uid: int | None
    current_effective_uid: int | None

    def as_dict(self) -> dict:
        return {
            "probe_id": self.probe_id,
            "pid": self.pid,
            "capture_phase": self.capture_phase,
            "sample_index": self.sample_index,
            "elapsed_s": self.elapsed_s,
            "same_identity": self.same_identity,
            "state": self.state,
            "fence": self.fence.as_dict(),
            "barrier_phase": self.barrier_phase,
            "barrier_sample_index": self.barrier_sample_index,
            "barrier_epoch": self.barrier_epoch,
            "validated_exit": self.validated_exit,
            "exit_signal": self.exit_signal,
            "error_type": self.error_type,
            "error_pid": self.error_pid,
            "error_pid_present": self.error_pid_present,
            "error_pid_valid": self.error_pid_valid,
            "error_pid_match": self.error_pid_match,
            "effective_uid": self.effective_uid,
            "current_effective_uid": self.current_effective_uid,
        }


class ResourceLedger:
    """Accumulate only identity-fenced readings from one worker's cohort."""

    def __init__(self, root_identity: tuple[int, float], *, footprint_supported: bool):
        self.root_identity = root_identity
        self.footprint_supported = footprint_supported
        self._cpu: dict[tuple[int, float], float] = {}
        self._details: dict[tuple[int, float], dict] = {}
        self._peak_tree_rss = 0
        self._peak_worker_rss = 0
        self._peak_child_rss = 0
        self._peak_child_footprint = 0
        self._children: set[tuple[int, float]] = set()
        self._missing_footprint = False
        self.samples = 0
        self.read_errors = 0
        self.fatal_read_errors = 0
        self.raw_fatal_read_errors = 0
        self.expected_exit_races = 0
        self.read_error_types: dict[str, int] = {}
        self.read_resolutions: dict[str, int] = {}
        self.read_error_details: list[dict] = []
        self.read_error_details_truncated = 0
        self.fatal_read_identities: set[ReadIdentity] = set()
        self.raw_fatal_read_identities: set[ReadIdentity] = set()
        self.discovery_lifecycle_resolutions: list[dict] = []
        self._resolved_discovery_probes: set[int] = set()
        self._fatal_identity_refcounts: dict[ReadIdentity, int] = {}

    def note_read_error(
        self,
        error: BaseException,
        *,
        identity: ReadIdentity | None,
        operation: str,
        phase: str,
        sample_index: int,
        effective_uid: int | None = None,
        discovery_probe_id: int | None = None,
        discovery_probe: dict | None = None,
        resolution: str = "unknown",
        resolution_error: BaseException | None = None,
        resolution_source: str = "identity_fence",
        memory_task_verification: str = "not_run",
        error_pid: int | None = None,
        error_pid_present: bool = False,
        error_pid_valid: bool = False,
        error_pid_match: bool | None = None,
        current_effective_uid: int | None = None,
        resolution_probe: dict | None = None,
        memory_probe: dict | None = None,
    ) -> bool:
        self.read_errors += 1
        identity = (None, None) if identity is None else identity
        name = type(error).__name__
        errno_value = getattr(error, "errno", None)
        if isinstance(errno_value, bool) or not isinstance(errno_value, int):
            errno_value = None
        if resolution_source not in _RESOLUTION_SOURCES:
            raise ValueError(f"Unsupported resolution source: {resolution_source}")
        if memory_task_verification not in _MEMORY_TASK_VERIFICATIONS:
            raise ValueError(f"Unsupported memory task verification: {memory_task_verification}")
        effective_uid_value = effective_uid if type(effective_uid) is int and effective_uid >= 0 else None
        error_stage = getattr(error, "ob_stage", None)
        if error_stage not in _CHILD_IDENTITY_STAGES:
            error_stage = None
        self.read_error_types[name] = self.read_error_types.get(name, 0) + 1
        self.read_resolutions[resolution] = self.read_resolutions.get(resolution, 0) + 1
        resolution_error_type = type(resolution_error).__name__ if resolution_error is not None else None
        resolution_errno = getattr(resolution_error, "errno", None) if resolution_error is not None else None
        if isinstance(resolution_errno, bool) or not isinstance(resolution_errno, int):
            resolution_errno = None
        if len(self.read_error_details) < MAX_READ_ERROR_DETAILS:
            self.read_error_details.append(
                {
                    "pid": identity[0],
                    "created_at": identity[1],
                    "operation": operation,
                    "phase": phase,
                    "sample_index": sample_index,
                    "error_type": name,
                    "error_stage": error_stage,
                    "errno": errno_value,
                    "error_pid": error_pid if _valid_pid(error_pid) else None,
                    "error_pid_present": bool(error_pid_present),
                    "error_pid_valid": bool(error_pid_valid),
                    "error_pid_match": error_pid_match,
                    "effective_uid": effective_uid_value,
                    "current_effective_uid": (
                        current_effective_uid
                        if type(current_effective_uid) is int and current_effective_uid >= 0
                        else None
                    ),
                    "discovery_probe_id": discovery_probe_id,
                    "discovery_probe": copy.deepcopy(discovery_probe) if discovery_probe is not None else None,
                    "resolution": resolution,
                    "resolution_source": resolution_source,
                    "memory_task_verification": memory_task_verification,
                    "resolution_error_type": resolution_error_type,
                    "resolution_errno": resolution_errno,
                    "resolution_probe": copy.deepcopy(resolution_probe) if resolution_probe is not None else None,
                    "memory_probe": copy.deepcopy(memory_probe) if memory_probe is not None else None,
                }
            )
        else:
            self.read_error_details_truncated += 1
        if resolution in {"gone", "zombie", "replaced"}:
            self.expected_exit_races += 1
            return False
        self.fatal_read_errors += 1
        self.raw_fatal_read_errors += 1
        self.fatal_read_identities.add(identity)
        self.raw_fatal_read_identities.add(identity)
        self._fatal_identity_refcounts[identity] = self._fatal_identity_refcounts.get(identity, 0) + 1
        return True

    def resolve_discovery_event(self, probe_id: int, *, detail_index: int | None, proof: dict) -> bool:
        """Append one linked resolution without rewriting the original read."""
        if probe_id in self._resolved_discovery_probes:
            return False
        if detail_index is None or detail_index < 0 or detail_index >= len(self.read_error_details):
            return False
        detail = self.read_error_details[detail_index]
        if detail.get("discovery_probe_id") != probe_id:
            return False
        if detail.get("resolution") != "unknown":
            return False
        identity: ReadIdentity = (detail.get("pid"), detail.get("created_at"))
        refcount = self._fatal_identity_refcounts.get(identity, 0)
        if refcount <= 0 or self.fatal_read_errors <= 0:
            return False
        self._resolved_discovery_probes.add(probe_id)
        self.fatal_read_errors -= 1
        remaining = refcount - 1
        if remaining:
            self._fatal_identity_refcounts[identity] = remaining
        else:
            self._fatal_identity_refcounts.pop(identity, None)
            self.fatal_read_identities.discard(identity)
        before = (detail.get("discovery_probe") or {}).get("before") or {}
        self.discovery_lifecycle_resolutions.append(
            {
                "probe_id": probe_id,
                "read_error_index": detail_index,
                "pid": identity[0],
                "before_ctime": before.get("ctime"),
                "resolution": "original_ended_before_capture_close",
                "barrier_phase": proof.get("barrier_phase"),
                "barrier_sample_index": proof.get("barrier_sample_index"),
                "barrier_epoch": proof.get("barrier_epoch"),
                "failure_phase": proof.get("capture_phase"),
                "validated_exit": proof.get("validated_exit"),
                "resolved_state": proof.get("state"),
                "exit_signal": proof.get("exit_signal"),
                "error_type": proof.get("error_type"),
                "error_pid": proof.get("error_pid"),
                "error_pid_present": proof.get("error_pid_present"),
                "error_pid_valid": proof.get("error_pid_valid"),
                "error_pid_match": proof.get("error_pid_match"),
                "effective_uid": proof.get("effective_uid"),
                "current_effective_uid": proof.get("current_effective_uid"),
                "proof": copy.deepcopy(proof),
            }
        )
        return True

    def observe(self, readings: list[ProcessReading], *, phase: str = "native_run") -> None:
        self.samples += 1
        unique = {reading.identity: reading for reading in readings}
        children = [item for key, item in unique.items() if key != self.root_identity]
        self._children.update(item.identity for item in children)
        for key, item in unique.items():
            self._cpu[key] = max(self._cpu.get(key, 0.0), item.cpu_seconds)
            previous = self._details.get(key, {})
            self._details[key] = {
                "pid": item.pid,
                "created_at": item.created_at,
                "name": item.name,
                "role": "worker" if key == self.root_identity else "child",
                "peak_rss_bytes": max(previous.get("peak_rss_bytes", 0), item.rss_bytes),
                "observed_cpu_seconds": self._cpu[key],
                "footprint_observed": previous.get("footprint_observed", False) or item.footprint_bytes is not None,
                "browser_main": previous.get("browser_main", False) or item.browser_main,
                "observed_during_native_run": previous.get("observed_during_native_run", False)
                or phase == "native_run",
            }
        self._peak_tree_rss = max(self._peak_tree_rss, sum(item.rss_bytes for item in unique.values()))
        self._peak_child_rss = max(self._peak_child_rss, sum(item.rss_bytes for item in children))
        root = unique.get(self.root_identity)
        if root is not None:
            self._peak_worker_rss = max(self._peak_worker_rss, root.rss_bytes)
        if any(item.footprint_bytes is None for item in children):
            self._missing_footprint = True
        self._peak_child_footprint = max(
            self._peak_child_footprint,
            sum(item.footprint_bytes or 0 for item in children),
        )

    def result(self) -> dict:
        footprint_status = "unsupported"
        if self.footprint_supported:
            footprint_status = "unavailable" if self._missing_footprint or not self._children else "observed"
        return {
            "samples": self.samples,
            "observed_processes": len(self._cpu),
            "observed_child_processes": len(self._children),
            "observed_browser_processes": sum(
                item["browser_main"] for item in self._details.values() if item["role"] == "child"
            ),
            "observed_browser_during_native_run": sum(
                item["browser_main"] and item["observed_during_native_run"]
                for item in self._details.values()
                if item["role"] == "child"
            ),
            "processes": [item for _, item in sorted(self._details.items())],
            "peak_tree_rss_bytes": self._peak_tree_rss if self._cpu else None,
            "peak_worker_rss_bytes": self._peak_worker_rss if self.root_identity in self._cpu else None,
            "peak_child_tree_rss_bytes": self._peak_child_rss if self._children else None,
            "observed_tree_cpu_seconds": sum(self._cpu.values()) if self._cpu else None,
            "observed_child_cpu_seconds": sum(value for key, value in self._cpu.items() if key in self._children)
            if self._children
            else None,
            "peak_child_footprint_bytes": self._peak_child_footprint if footprint_status == "observed" else None,
            "footprint_status": footprint_status,
            "cpu_accounting": "sampled_lower_bound",
            "read_errors": self.read_errors,
            "fatal_read_errors": self.fatal_read_errors,
            "raw_fatal_read_errors": self.raw_fatal_read_errors,
            "expected_exit_races": self.expected_exit_races,
            "read_error_types": dict(sorted(self.read_error_types.items())),
            "read_resolutions": dict(sorted(self.read_resolutions.items())),
            "sampler_method_version": SAMPLER_METHOD_VERSION,
            "read_error_details": copy.deepcopy(self.read_error_details),
            "read_error_details_truncated": self.read_error_details_truncated,
            "fatal_read_identities": [
                {"pid": pid, "created_at": created_at}
                for pid, created_at in sorted(self.fatal_read_identities, key=_read_identity_sort_key)
            ],
            "raw_fatal_read_identities": [
                {"pid": pid, "created_at": created_at}
                for pid, created_at in sorted(self.raw_fatal_read_identities, key=_read_identity_sort_key)
            ],
            "discovery_lifecycle_resolutions": copy.deepcopy(self.discovery_lifecycle_resolutions),
            "rss_accounting": "sampled_sum_includes_worker_shared_pages_may_repeat",
        }


class RUsageInfoV0(ctypes.Structure):
    """The stable rusage_info_v0 ABI in Apple's sys/resource.h."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        *[
            (name, ctypes.c_uint64)
            for name in (
                "ri_user_time",
                "ri_system_time",
                "ri_pkg_idle_wkups",
                "ri_interrupt_wkups",
                "ri_pageins",
                "ri_wired_size",
                "ri_resident_size",
                "ri_phys_footprint",
                "ri_proc_start_abstime",
                "ri_proc_exit_abstime",
            )
        ],
    ]


def make_footprint_reader(*, platform_name: str | None = None) -> Callable[[int], int | None] | None:
    if (platform_name or sys.platform) != "darwin":
        return None
    try:
        function = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
        function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        function.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None

    def read(pid: int) -> int | None:
        information = RUsageInfoV0()
        if function(pid, 0, ctypes.byref(information)) != 0:
            return None
        return int(information.ri_phys_footprint)

    return read


def _valid_pid(value: object) -> bool:
    return type(value) is int and 0 < value <= _MAX_PID


def _valid_uid(value: object) -> bool:
    return type(value) is int and value >= 0


def _owned_service_homes(marker: Path) -> list[Path]:
    """Return run-owned home directories under the sampler ownership marker."""
    try:
        root = marker.resolve(strict=True)
    except OSError:
        return []
    homes: list[Path] = []
    candidates = [marker / "home", *sorted(marker.glob("*/home")), *sorted(marker.glob("*/*/home"))]
    for home in candidates:
        try:
            if home.is_symlink() or not home.is_dir():
                continue
            resolved = home.resolve(strict=True)
        except OSError:
            continue
        if resolved.is_relative_to(root) and resolved not in homes:
            homes.append(resolved)
    return homes


def _service_pid_path_trusted(pid_path: Path, marker: Path) -> bool:
    """Accept only marker-owned or private per-user daemon PID paths."""
    try:
        root = marker.resolve(strict=True)
        parent = pid_path.parent.resolve(strict=True)
    except OSError:
        return False
    if parent.is_relative_to(root):
        return True
    geteuid = getattr(os, "geteuid", None)
    if not callable(geteuid):
        return False
    uid = geteuid()
    if parent.name != f"openbrowser-{uid}":
        return False
    try:
        info = parent.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == uid and (info.st_mode & 0o077) == 0


def _safe_errno(error: BaseException) -> int | None:
    value = getattr(error, "errno", None)
    return value if type(value) is int else None


def _exit_error_for_pid(error: BaseException, pid: int) -> bool:
    error_pid = getattr(error, "pid", None)
    return (
        _valid_pid(error_pid) and error_pid == pid and isinstance(error, (psutil.NoSuchProcess, psutil.ZombieProcess))
    )


def _discovery_cause_tag(error: BaseException) -> str:
    if isinstance(error, psutil.AccessDenied):
        return "access_denied_underlying_cause_unavailable"
    if isinstance(error, OSError):
        return "oserror"
    return "exception"


def _identity_state(before: _IdentityProbe, after: _IdentityProbe) -> tuple[bool | None, str]:
    same_identity = None
    if before.ctime is not None and after.ctime is not None:
        same_identity = before.ctime == after.ctime
    if same_identity is False:
        return False, "reused"
    if after.running is False or after.status in {"zombie", "dead"}:
        return same_identity, "gone"
    if same_identity is True and after.running is True and after.status is not None and after.error_type is None:
        return True, "same_alive"
    return same_identity, "unknown"


def _validated_discovery_close(before: _IdentityProbe, after: _IdentityProbe) -> tuple[bool, str]:
    if after.error_pid_present and (not after.error_pid_valid or after.error_pid_match is not True):
        return False, "mismatched_or_malformed_closing_pid"
    if after.error_type in {"NoSuchProcess", "ZombieProcess"} and after.error_pid_match is True:
        return True, "exit_exception"
    if after.status in {"zombie", "dead"} and (
        after.ctime is None or (before.ctime is not None and after.ctime == before.ctime)
    ):
        return True, "observed_zombie"
    if before.ctime is not None and after.ctime is not None and after.ctime != before.ctime:
        return True, "replaced"
    if after.running is False and after.error_type is None:
        return True, "not_running"
    return False, "unproven"


@dataclass(frozen=True)
class _ExceptionPidFact:
    present: bool
    valid: bool
    value: int | None
    match: bool | None


def _exception_pid(error: BaseException) -> int | None:
    value = getattr(error, "pid", None)
    return value if _valid_pid(value) else None


def _exception_pid_fact(error: BaseException, pid: int) -> _ExceptionPidFact:
    present = hasattr(error, "pid")
    raw = getattr(error, "pid", None)
    valid = _valid_pid(raw)
    value = raw if valid else None
    if not present:
        return _ExceptionPidFact(False, False, None, None)
    return _ExceptionPidFact(True, valid, value, valid and value == pid)


def _positive_time_value(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return value if math.isfinite(number) and number > 0 else None


def _valid_create_time(value: object) -> bool:
    return _positive_time_value(value) is not None


def _raw_proc_exit_state(pid: int, *, procfs_path: str | None = None) -> str | None:
    """Prove a PID gone or zombie from a bounded raw /proc stat read.

    Linux psutil reads /proc/<pid>/stat inside Process.__init__. A child that
    exits mid-read can raise ValueError before a Process object exists, so
    psutil's own exception classes cannot prove the exit. This fence accepts
    only a missing stat file or an explicit Z/X/x state. A live, unreadable,
    malformed, or oversized record stays unknown and fails closed.
    """
    if not _valid_pid(pid):
        return None
    if procfs_path is None:
        configured = getattr(psutil, "PROCFS_PATH", None)
        if isinstance(configured, str) and configured:
            procfs_path = configured
        elif sys.platform.startswith("linux"):
            procfs_path = "/proc"
        else:
            return None
    if not isinstance(procfs_path, str) or not os.path.isabs(procfs_path):
        return None
    try:
        if not os.path.isdir(procfs_path):
            return None
        if procfs_path == "/proc" and not os.path.isfile(os.path.join(procfs_path, "self", "stat")):
            return None
        stat_path = os.path.join(procfs_path, str(pid), "stat")
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(stat_path, flags)
        except (FileNotFoundError, ProcessLookupError):
            return "gone"
        except OSError:
            return None
        try:
            with os.fdopen(descriptor, "rb") as handle:
                data = handle.read(_RAW_PROC_STAT_MAX_BYTES + 1)
        except (OSError, ValueError):
            return None
    except OSError:
        return None
    if len(data) > _RAW_PROC_STAT_MAX_BYTES:
        return None
    left = data.find(b"(")
    right = data.rfind(b")")
    if left <= 0 or right <= left or right + 3 > len(data) or data[right + 1 : right + 2] != b" ":
        return None
    raw_pid = data[:left].strip()
    if not raw_pid.isdigit() or int(raw_pid) != pid:
        return None
    fields = data[right + 2 :].split()
    if len(fields) < 22:
        return None
    state = fields[0]
    if state == b"Z":
        return "zombie"
    if state in {b"X", b"x"}:
        return "gone"
    if state in _RAW_PROC_LIVE_STATES:
        return "alive"
    return None


def _clock_reading() -> tuple[float, float, float] | None:
    """Capture wall, monotonic, and boot time for boundary continuity checks."""
    try:
        wall = float(time.time())
        monotonic = float(time.monotonic())
        boot_time = _positive_time_value(psutil.boot_time())
    except (OSError, OverflowError, RuntimeError, TypeError, ValueError):
        return None
    if not (math.isfinite(wall) and math.isfinite(monotonic)) or boot_time is None:
        return None
    return wall, monotonic, float(boot_time)


def _safe_clock_reading() -> tuple[float, float, float] | None:
    """Read the clock boundary without letting an introspection error escape."""
    try:
        return _clock_reading()
    except Exception:
        return None


def _clock_boundary_stable(
    anchor: tuple[float, float, float] | None,
    current: tuple[float, float, float] | None,
) -> bool:
    """Return true when wall and boot time have not diverged from monotonic time."""
    if anchor is None or current is None:
        return False
    anchor_wall, anchor_monotonic, anchor_boot = anchor
    current_wall, current_monotonic, current_boot = current
    if anchor_boot != current_boot or current_monotonic < anchor_monotonic:
        return False
    wall_delta = current_wall - anchor_wall
    monotonic_delta = current_monotonic - anchor_monotonic
    if not (math.isfinite(wall_delta) and math.isfinite(monotonic_delta)):
        return False
    return abs(wall_delta - monotonic_delta) <= _CLOCK_BOUNDARY_TOLERANCE_SECONDS


def _canonical_path_text(value: str) -> str:
    normalized = os.path.normcase(value)
    return normalized.replace("\\", "/") if os.name == "nt" else normalized


def _safe_realpath_text(value: str) -> str | None:
    try:
        return _canonical_path_text(os.path.realpath(value))
    except (OSError, ValueError):
        return None


def _path_within_directory(value: object, root: str) -> bool:
    """Return true when a canonical value is strictly inside a canonical root."""
    if not isinstance(value, str) or not value or "\x00" in value or not os.path.isabs(value):
        return False
    canonical_root = _safe_realpath_text(root)
    canonical_value = _safe_realpath_text(value)
    if canonical_root is None or canonical_value is None:
        return False
    try:
        return (
            os.path.commonpath([canonical_root, canonical_value]) == canonical_root
            and canonical_value != canonical_root
        )
    except ValueError:
        return False


def _command_line_has_marker(command: list[str] | tuple[str, ...], marker: str) -> bool:
    """Return true when the marker appears as a bounded token, including symlink aliases."""

    if not isinstance(marker, str) or not marker:
        return False
    try:
        normalized_marker = _canonical_path_text(os.path.normpath(marker))
    except (OSError, ValueError):
        return False
    marker_variants = {normalized_marker.rstrip("/")}
    resolved_marker = _safe_realpath_text(marker) if os.name == "posix" else None
    if resolved_marker:
        marker_variants.add(resolved_marker.rstrip("/"))
    marker_variants.discard("")
    if not marker_variants:
        return False

    def argument_variants(value: str):
        if not isinstance(value, str):
            return
        base = _canonical_path_text(value)
        yield base
        if os.name != "posix":
            return
        for index, character in enumerate(base):
            if character != "/":
                continue
            before = base[index - 1] if index else ""
            after = base[index + 1] if index + 1 < len(base) else ""
            if before not in {"", "=", ":", "'", '"'} or after == "/":
                continue
            resolved = _safe_realpath_text(base[index:])
            if resolved:
                yield resolved

    for value in command:
        for argument in argument_variants(value):
            for marker_text in marker_variants:
                start = 0
                while True:
                    index = argument.find(marker_text, start)
                    if index < 0:
                        break
                    before = argument[index - 1] if index else ""
                    after_index = index + len(marker_text)
                    after = argument[after_index] if after_index < len(argument) else ""
                    if before in {"", "=", ":", "'", '"'} and after in {"", "/", ":", "'", '"'}:
                        return True
                    start = index + 1
    return False


def _factory_pid_fact(present: bool, raw: object, expected: object) -> _ExceptionPidFact:
    valid = _valid_pid(raw)
    value = raw if valid and isinstance(raw, int) else None
    expected_valid = _valid_pid(expected)
    expected_value = expected if expected_valid and isinstance(expected, int) else None
    match = None if not present or not expected_valid else valid and value == expected_value
    return _ExceptionPidFact(present, valid, value, match)


def _probe_payload(
    *,
    stage: str,
    operation: str,
    expected_pid: object,
    expected_ctime: object,
    factory_fact: _ExceptionPidFact,
    ctime: object,
    status: object,
    running: object,
    error: BaseException | None,
    resolution: str,
    verification: str | None = None,
) -> dict:
    if stage not in _PROBE_STAGES or operation not in _PROBE_OPERATIONS:
        raise ValueError("Unsupported probe stage or operation")
    expected_pid_valid = _valid_pid(expected_pid)
    expected_pid_value = expected_pid if expected_pid_valid and isinstance(expected_pid, int) else None
    expected_ctime_value = _positive_time_value(expected_ctime)
    ctime_value = _positive_time_value(ctime)
    error_fact = (
        _exception_pid_fact(error, expected_pid_value if expected_pid_value is not None else -1)
        if error is not None
        else _ExceptionPidFact(False, False, None, None)
    )
    return {
        "stage": stage,
        "operation": operation,
        "expected_pid": expected_pid_value,
        "expected_pid_present": expected_pid is not None,
        "expected_pid_valid": expected_pid_valid,
        "expected_ctime": expected_ctime_value,
        "expected_ctime_present": expected_ctime is not None,
        "expected_ctime_valid": expected_ctime_value is not None,
        "factory_pid": factory_fact.value,
        "factory_pid_present": factory_fact.present,
        "factory_pid_valid": factory_fact.valid,
        "factory_pid_match": factory_fact.match,
        "ctime": ctime_value,
        "status": status if isinstance(status, str) and status in _PROCESS_STATUSES else None,
        "running": running if type(running) is bool else None,
        "error_type": type(error).__name__ if error is not None else None,
        "errno": _safe_errno(error) if error is not None else None,
        "error_pid": error_fact.value,
        "error_pid_present": error_fact.present,
        "error_pid_valid": error_fact.valid,
        "error_pid_match": error_fact.match,
        "resolution": resolution,
        "verification": verification,
    }


DIRECT_CHILD_WATCH_INTERVAL_SECONDS = 0.004
_MACOS_PROC_LISTCHILDPIDS: Callable[..., int] | None = None
_MACOS_PROC_LISTCHILDPIDS_FAILED = False


def _macos_child_pids(pid: int) -> list[int] | None:
    """List direct children with libproc so macOS does not build a full process map."""
    global _MACOS_PROC_LISTCHILDPIDS, _MACOS_PROC_LISTCHILDPIDS_FAILED
    if _MACOS_PROC_LISTCHILDPIDS_FAILED:
        return None
    if _MACOS_PROC_LISTCHILDPIDS is None:
        try:
            library_name = ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
            function = ctypes.CDLL(library_name).proc_listchildpids
            function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            function.restype = ctypes.c_int
        except (OSError, AttributeError):
            _MACOS_PROC_LISTCHILDPIDS_FAILED = True
            return None
        _MACOS_PROC_LISTCHILDPIDS = function
    capacity = 64
    for _ in range(4):
        buffer = (ctypes.c_int * capacity)()
        count = _MACOS_PROC_LISTCHILDPIDS(pid, buffer, capacity)
        if count < 0:
            return []
        if count < capacity:
            return [value for value in buffer[:count] if _valid_pid(value)]
        capacity *= 4
    return None


def _direct_child_pids(pid: int, *, procfs_path: str | None = None) -> list[int] | None:
    """Return the kernel's direct child PIDs for ``pid``, or None when unavailable.

    Linux exposes the list in ``/proc/<pid>/task/<pid>/children`` and macOS through
    ``proc_listchildpids``. Both stay well under a millisecond, unlike psutil's
    ``children()`` which builds a full parent map from every process on macOS.
    """
    if not _valid_pid(pid):
        return None
    if sys.platform.startswith("linux") or procfs_path is not None:
        proc_root = Path(procfs_path) if procfs_path is not None else Path("/proc")
        task = proc_root / str(pid) / "task" / str(pid)
        try:
            listing = (task / "children").read_text(encoding="ascii")
        except (FileNotFoundError, ProcessLookupError):
            return None if task.exists() else []
        except (OSError, UnicodeDecodeError):
            return None
        return [value for value in (int(token) for token in listing.split() if token.isdigit()) if _valid_pid(value)]
    if sys.platform == "darwin":
        return _macos_child_pids(pid)
    return None


VERSION_PROBE_FLAGS = frozenset({"--version", "-version"})


def _is_version_probe(command: Sequence[str]) -> bool:
    """Return whether a browser-family argv only asks the executable for its version.

    ``chrome --version`` prints the version and exits without starting a browser. The harness itself runs
    that probe on Linux while it resolves the native launch spec, so classifying it as a browser main would
    both fail a lightweight row that never launched a browser and credit a Chrome-arm row whose browser never
    started.
    """
    return len(command) == 2 and str(command[1]).strip() in VERSION_PROBE_FLAGS


def _classify_browser_main(
    name: str,
    process: Any,
    engine_rule: Callable[[object, object], bool] | None,
    *,
    stages: dict[str, str] | None = None,
) -> tuple[bool, bool]:
    """Classify one process as a browser engine main with the sampler's exact rules.

    Returns ``(browser_main, cacheable)``. A generic non-browser name is never cached so
    a later name change is reclassified, matching the sampler's original behavior.
    """

    def stage(operation: str) -> None:
        if stages is not None:
            stages["operation"] = operation

    lowered = name.lower()
    if "helper" in lowered or "crashpad" in lowered:
        return False, True
    if any(token in lowered for token in ("chrome", "chromium", "headless_shell", "brave", "msedge", "ego lite")):
        if len(name) >= 15:
            stage("exe")
            executable_name = Path(process.exe()).name.lower()
            if "helper" in executable_name or "crashpad" in executable_name:
                return False, True
        stage("cmdline")
        command = process.cmdline()
        if _is_version_probe(command):
            return False, True
        return not any(argument.startswith("--type=") for argument in command), True
    if engine_rule is not None:
        stage("cmdline")
        command = process.cmdline()
        return bool(engine_rule(name, command)), True
    return False, False


class DirectChildWatcher:
    """Read the worker's direct children between full tree samples.

    A short-lived engine CLI can be born and exit inside one psutil tree walk, so the
    full sampler misses it. This watcher asks the kernel for the worker's direct child
    PIDs and reads each child with bounded psutil calls, keeping identity and
    browser-role checks identical to the sampler. It never mutates sampler state; the
    sampler drains the readings afterwards on its own thread.
    """

    def __init__(
        self,
        root_pid: int,
        *,
        process_factory: Callable[[int], Any] | None = None,
        footprint_reader: Callable[[int], int | None] | None = None,
        engine_rule: Callable[[object, object], bool] | None = None,
        child_pids: Callable[[int], list[int] | None] | None = None,
        interval: float = DIRECT_CHILD_WATCH_INTERVAL_SECONDS,
    ):
        self._root_pid = root_pid
        self._process = process_factory or psutil.Process
        self._footprint = footprint_reader if footprint_reader is not None else make_footprint_reader()
        self._engine_rule = engine_rule
        self._child_pids = child_pids or _direct_child_pids
        self._interval = interval
        self._lock = threading.Lock()
        self._readings: list[ProcessReading] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._errors = 0
        self._root_created = self._initial_root_created()

    def _initial_root_created(self) -> float | None:
        try:
            created = self._process(self._root_pid).create_time()
        except (psutil.Error, OSError, ValueError, TypeError, AttributeError):
            return None
        return created if _valid_create_time(created) else None

    def poll_once(self) -> list[ProcessReading]:
        """Read every current direct child once. Never raises."""
        if self._root_created is None:
            return []
        try:
            pids = self._child_pids(self._root_pid)
        except Exception:
            return []
        if not pids:
            return []
        readings: list[ProcessReading] = []
        for pid in sorted(set(pids)):
            reading = self._read_child(pid)
            if reading is not None:
                readings.append(reading)
        return readings

    def _read_child(self, pid: int) -> ProcessReading | None:
        if not _valid_pid(pid):
            return None
        try:
            process = self._process(pid)
            if process.ppid() != self._root_pid:
                return None
            created = process.create_time()
            if not _valid_create_time(created):
                return None
            if process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                return None
            rss = process.memory_info().rss
            if type(rss) is not int or rss < 0:
                return None
            cpu = process.cpu_times()
            name = process.name()
            browser_main, _cacheable = _classify_browser_main(name, process, self._engine_rule)
            footprint = self._footprint(pid) if self._footprint is not None else None
            closing = self._process(pid)
            if closing.ppid() != self._root_pid or closing.create_time() != created:
                return None
            return ProcessReading(pid, created, rss, cpu.user + cpu.system, footprint, name, browser_main)
        except (psutil.Error, OSError, ValueError, TypeError, AttributeError):
            return None

    def start(self) -> None:
        if self._root_created is None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="ob-direct-child-watch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                readings = self.poll_once()
            except Exception:
                self._errors += 1
                continue
            if not readings:
                continue
            with self._lock:
                self._readings.extend(readings)

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
            self._thread = None

    def drain(self) -> list[ProcessReading]:
        with self._lock:
            readings = self._readings
            self._readings = []
        return readings


class ProcessTreeSampler:
    """Retain owned descendants after reparenting without following reused PIDs."""

    def __init__(
        self,
        root_pid: int,
        *,
        process_factory: Callable[[int], Any] | None = None,
        footprint_reader: Callable[[int], int | None] | None = None,
        footprint_supported: bool | None = None,
        ownership_marker: str | None = None,
        controller_identity: ServiceIdentity | None = None,
        engine_rule: Callable[[object, object], bool] | None = None,
    ):
        if ownership_marker is not None and (len(ownership_marker) < 12 or not Path(ownership_marker).is_absolute()):
            raise ValueError("The ownership marker must be a private absolute run path")
        if engine_rule is not None and not callable(engine_rule):
            raise ValueError("The engine rule must be callable")
        self._engine_rule = engine_rule
        self._ownership_marker = ownership_marker
        self._marker_unverified: set[int] = set()
        self._child_identity_unverified: set[tuple[int | None, float]] = set()
        self._child_lineage_adoptions: list[dict] = []
        self._child_lineage_adoptions_dropped = 0
        self._service_identities: set[tuple[int, float]] = set()
        self._service_pid_unavailable: set[int] = set()
        self._discovery_unverified = False
        self._clock_fault_latched = False
        self._cleanup_uncertain: dict[tuple[int, float], str] = {}
        self._pruned_known: dict[tuple[int, float], str] = {}
        self._pruned_known_dropped = 0
        self._discovery_uid_stats = dict.fromkeys(_DISCOVERY_UID_STAT_KEYS, 0)
        self._discovery_ownership_stats = dict.fromkeys(_DISCOVERY_OWNERSHIP_STAT_KEYS, 0)
        self._discovery_clock_boundary_stable = False
        self._last_discovery_at: float | None = None
        self._capture_phase = "native_run"
        self._next_discovery_probe_id = 1
        self._pending_discovery_failures: list[_PendingDiscoveryFailure] = []
        self._discovery_end_fences: list[_DiscoveryEndFence] = []
        self._discovery_end_fences_dropped = 0
        self._discovery_pid_unresolved_counts: dict[int, int] = {}
        self._discovery_barrier_epoch = 0
        self._discovery_finalized = False
        self._discovery_late_probes = 0
        self._process = process_factory or psutil.Process
        self._footprint = footprint_reader if footprint_reader is not None else make_footprint_reader()
        clock_before = _safe_clock_reading() if os.name == "posix" else None
        try:
            root_identity = root_pid, self._process(root_pid).create_time()
        except (psutil.Error, OSError, TypeError, ValueError):
            root_identity = root_pid, -1.0
        clock_after = _safe_clock_reading() if os.name == "posix" else None
        if os.name == "posix" and _clock_boundary_stable(clock_before, clock_after):
            self._clock_anchor = clock_after
        else:
            self._clock_anchor = None
            if os.name == "posix":
                self._clock_fault_latched = True
                self._discovery_unverified = True
        self._known = {root_identity}
        self._unverified: set[tuple[int, float]] = set()
        self._children_exit_races = 0
        self._children_exit_reconciled = 0
        self._browser_roles: dict[tuple[int, float], bool] = {}
        self._ledger = ResourceLedger(
            root_identity,
            footprint_supported=self._footprint is not None if footprint_supported is None else footprint_supported,
        )
        self._native_services: dict[tuple[int, int | float], NativeServiceProof] = {}
        self._native_controller: ServiceIdentity | None = None
        self._excluded_identities: set[tuple[int, int | float]] = set()
        if controller_identity is not None:
            self._set_native_controller(controller_identity)

    def set_engine_rule(self, rule: Callable[[object, object], bool] | None) -> None:
        """Install the arm-scoped engine recognizer before any sample is taken."""
        if rule is not None and not callable(rule):
            raise ValueError("engine_rule_not_callable")
        self._engine_rule = rule

    def _set_native_controller(self, identity: ServiceIdentity) -> None:
        if (
            not isinstance(identity, ServiceIdentity)
            or not _valid_pid(identity.pid)
            or not _valid_create_time(identity.created_at)
            or identity.pid == self._ledger.root_identity[0]
        ):
            raise ValueError("native_controller_identity")
        if self._native_controller is not None and self._native_controller != identity:
            raise ValueError("native_controller_changed")
        key = identity.pid, identity.created_at
        if key in self._known or key in self._ledger._details:
            raise ValueError("native_controller_previously_observed")
        self._native_controller = identity
        self._excluded_identities.add(key)

    def enroll_native_service(self, read: ServiceRead, *, controller: ServiceIdentity) -> None:
        """Seed a verified service between samples, retaining its exact identity.

        The caller serializes enrollment and sampling. The host reader proves
        scope ownership; this boundary rejects stale identity or executable
        state before adding the persistent service to the retained tree.
        """
        try:
            proof = read.proof.proof if isinstance(read, ServiceRead) and read.eligible else None
        except Exception as error:
            raise ValueError("native_service_proof") from error
        if (
            not isinstance(proof, NativeServiceProof)
            or not isinstance(proof.identity, ServiceIdentity)
            or not _valid_pid(proof.identity.pid)
            or not _valid_create_time(proof.identity.created_at)
            or not isinstance(proof.source, ServiceSource)
            or not isinstance(proof.executable, str)
            or not Path(proof.executable).is_absolute()
            or not isinstance(proof.scope, str)
            or not Path(proof.scope).is_absolute()
        ):
            raise ValueError("native_service_proof")
        if not _valid_pid(self._ledger.root_identity[0]) or not _valid_create_time(self._ledger.root_identity[1]):
            raise ValueError("native_worker_identity")
        if self._ownership_marker is None or os.path.normcase(
            os.path.normpath(str(read.before.request.scope.root))
        ) != os.path.normcase(os.path.normpath(self._ownership_marker)):
            raise ValueError("native_service_scope")
        self._set_native_controller(controller)
        key = proof.identity.pid, proof.identity.created_at
        if proof.identity.pid in {controller.pid, self._ledger.root_identity[0]}:
            raise ValueError("native_service_excluded")
        try:
            for pid, created in (self._ledger.root_identity, (controller.pid, controller.created_at), key):
                process = self._process(pid)
                current_created = process.create_time()
                current_status = process.status()
                if (
                    type(process.pid) is not int
                    or process.pid != pid
                    or not _valid_create_time(current_created)
                    or current_created != created
                    or process.is_running() is not True
                    or not isinstance(current_status, str)
                    or current_status not in _NATIVE_LIVE_STATUSES
                ):
                    raise ValueError("native_service_identity")
                if (pid, created) == key:
                    executable = process.exe()
                    if (
                        not isinstance(executable, str)
                        or not executable
                        or "\x00" in executable
                        or not os.path.isabs(executable)
                        or os.path.normcase(os.path.normpath(executable)) != proof.executable
                    ):
                        raise ValueError("native_service_executable")
                closing = self._process(pid)
                closing_created = closing.create_time()
                closing_status = closing.status()
                if (
                    type(closing.pid) is not int
                    or closing.pid != pid
                    or not _valid_create_time(closing_created)
                    or closing_created != created
                    or closing.is_running() is not True
                    or not isinstance(closing_status, str)
                    or closing_status not in _NATIVE_LIVE_STATUSES
                ):
                    raise ValueError("native_service_identity")
                if (pid, created) == key:
                    executable = closing.exe()
                    if (
                        not isinstance(executable, str)
                        or not executable
                        or "\x00" in executable
                        or not os.path.isabs(executable)
                        or os.path.normcase(os.path.normpath(executable)) != proof.executable
                    ):
                        raise ValueError("native_service_executable")
        except (psutil.Error, OSError) as error:
            raise ValueError("native_service_unavailable") from error
        previous = self._native_services.get(key)
        if previous is not None and previous != proof:
            raise ValueError("native_service_conflict")
        self._native_services[key] = proof
        self._known.add(key)

    def _identity_resolution(
        self, identity: tuple[int, float], *, probe_sink: list[dict] | None = None
    ) -> tuple[str, BaseException | None]:
        """Classify a failed read using an immediate PID, create-time, and status fence."""
        pid, expected = identity
        factory_fact = _ExceptionPidFact(False, False, None, None)
        ctime: int | float | None = None
        status: str | None = None
        running: bool | None = None

        def raw_exit() -> tuple[str, str | None, bool] | None:
            state = _raw_proc_exit_state(pid)
            if state == "gone":
                return "gone", None, False
            if state == "zombie":
                return "zombie", psutil.STATUS_ZOMBIE, False
            return None

        def finish(
            resolution: str, error: BaseException | None = None, *, operation: str
        ) -> tuple[str, BaseException | None]:
            probe = _probe_payload(
                stage="identity",
                operation=operation,
                expected_pid=pid,
                expected_ctime=expected,
                factory_fact=factory_fact,
                ctime=ctime,
                status=status,
                running=running,
                error=error,
                resolution=resolution,
            )
            if probe_sink is not None:
                probe_sink.append(copy.deepcopy(probe))
            return resolution, error

        if not _valid_pid(pid):
            return finish("unknown", ValueError("invalid identity pid"), operation="expected_pid")
        if not _valid_create_time(expected):
            return finish("unknown", ValueError("invalid expected create time"), operation="expected_ctime")
        try:
            process = self._process(pid)
        except psutil.ZombieProcess as error:
            resolution = "zombie" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="factory")
        except psutil.NoSuchProcess as error:
            resolution = "gone" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="factory")
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            raw = raw_exit()
            if raw is not None:
                resolution, status, running = raw
                return finish(resolution, error, operation="factory")
            return finish("unknown", error, operation="factory")
        try:
            actual_pid = process.pid
        except Exception as error:
            factory_fact = _ExceptionPidFact(False, False, None, None)
            return finish("unknown", error, operation="factory_pid")
        else:
            factory_fact = _factory_pid_fact(True, actual_pid, pid)
        if factory_fact.match is not True:
            return finish("unknown", ValueError("factory pid mismatch"), operation="factory_pid")
        try:
            running_value = process.is_running()
        except psutil.ZombieProcess as error:
            resolution = "zombie" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="is_running")
        except psutil.NoSuchProcess as error:
            resolution = "gone" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="is_running")
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            raw = raw_exit()
            if raw is not None:
                resolution, status, running = raw
                return finish(resolution, error, operation="is_running")
            return finish("unknown", error, operation="is_running")
        running = running_value if type(running_value) is bool else None
        if running is None:
            return finish("unknown", ValueError("invalid running state"), operation="is_running")
        try:
            current = process.create_time()
        except psutil.ZombieProcess as error:
            resolution = "zombie" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="create_time")
        except psutil.NoSuchProcess as error:
            resolution = "gone" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="create_time")
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            raw = raw_exit()
            if raw is not None:
                resolution, status, running = raw
                return finish(resolution, error, operation="create_time")
            return finish("unknown", error, operation="create_time")
        if not _valid_create_time(current):
            return finish("unknown", ValueError("invalid current create time"), operation="create_time")
        ctime = current
        if current != expected:
            return finish("replaced", None, operation="create_time")
        if not running:
            state, fresh_ctime, error = self._confirm_not_running(pid, expected)
            if state == "reused":
                ctime = fresh_ctime
                return finish("replaced", None, operation="create_time")
            if state == "gone":
                return finish("gone", None, operation="is_running")
            if error is None:
                error = ValueError("running recheck failed")
            return finish("unknown", error, operation="is_running")
        try:
            status_value = process.status()
        except psutil.ZombieProcess as error:
            resolution = "zombie" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="status")
        except psutil.NoSuchProcess as error:
            resolution = "gone" if _exit_error_for_pid(error, pid) else "unknown"
            return finish(resolution, error, operation="status")
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            raw = raw_exit()
            if raw is not None:
                resolution, status, running = raw
                return finish(resolution, error, operation="status")
            return finish("unknown", error, operation="status")
        status = status_value if isinstance(status_value, str) and status_value in _PROCESS_STATUSES else None
        if status_value == psutil.STATUS_ZOMBIE:
            return finish("zombie", None, operation="status")
        if status_value == psutil.STATUS_DEAD:
            return finish("gone", None, operation="status")
        return finish("alive", None, operation="status")

    def _memory_task_proof(
        self, identity: tuple[int, float], *, probe_sink: list[dict] | None = None
    ) -> tuple[str, BaseException | None, str, str]:
        """Run one fresh identity check and one same-operation memory read."""
        if probe_sink is None:
            probe_sink = []
        resolution, resolution_error = self._identity_resolution(identity, probe_sink=probe_sink)
        if resolution != "alive":
            return resolution, resolution_error, "identity_fence", "not_run"
        pid, expected = identity
        factory_fact = _ExceptionPidFact(False, False, None, None)
        ctime: int | float | None = None

        def finish(
            resolution: str,
            error: BaseException | None,
            source: str,
            verification: str,
            *,
            operation: str,
            current_ctime: object = None,
        ) -> tuple[str, BaseException | None, str, str]:
            probe = _probe_payload(
                stage="memory",
                operation=operation,
                expected_pid=pid,
                expected_ctime=expected,
                factory_fact=factory_fact,
                ctime=current_ctime,
                status=None,
                running=None,
                error=error,
                resolution=resolution,
                verification=verification,
            )
            probe_sink.append(copy.deepcopy(probe))
            return resolution, error, source, verification

        try:
            process = self._process(pid)
        except psutil.ZombieProcess as error:
            verification = "zombie_process" if _exit_error_for_pid(error, pid) else "pid_mismatch"
            resolution = "zombie" if verification == "zombie_process" else "unknown"
            return finish(resolution, error, "identity_fence", verification, operation="factory")
        except psutil.NoSuchProcess as error:
            verification = "no_such_process" if _exit_error_for_pid(error, pid) else "pid_mismatch"
            resolution = "gone" if verification == "no_such_process" else "unknown"
            return finish(resolution, error, "identity_fence", verification, operation="factory")
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            raw = _raw_proc_exit_state(pid)
            resolution = "zombie" if raw == "zombie" else "gone" if raw == "gone" else "unknown"
            return finish(resolution, error, "identity_fence", "unknown", operation="factory")
        try:
            actual_pid = process.pid
        except Exception as error:
            factory_fact = _ExceptionPidFact(False, False, None, None)
            return finish(
                "unknown",
                error,
                "identity_fence",
                "malformed_identity",
                operation="factory_pid",
            )
        else:
            factory_fact = _factory_pid_fact(True, actual_pid, pid)
        if factory_fact.match is not True:
            return finish(
                "unknown",
                ValueError("factory pid mismatch"),
                "identity_fence",
                "pid_mismatch",
                operation="factory_pid",
            )
        try:
            current = process.create_time()
        except psutil.ZombieProcess as error:
            verification = "zombie_process" if _exit_error_for_pid(error, pid) else "pid_mismatch"
            resolution = "zombie" if verification == "zombie_process" else "unknown"
            return finish(resolution, error, "identity_fence", verification, operation="create_time")
        except psutil.NoSuchProcess as error:
            verification = "no_such_process" if _exit_error_for_pid(error, pid) else "pid_mismatch"
            resolution = "gone" if verification == "no_such_process" else "unknown"
            return finish(resolution, error, "identity_fence", verification, operation="create_time")
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            raw = _raw_proc_exit_state(pid)
            resolution = "zombie" if raw == "zombie" else "gone" if raw == "gone" else "unknown"
            return finish(resolution, error, "identity_fence", "unknown", operation="create_time")
        if not _valid_create_time(current):
            return finish(
                "unknown",
                ValueError("invalid current create time"),
                "identity_fence",
                "malformed_identity",
                operation="create_time",
            )
        ctime = current
        if current != expected:
            return finish(
                "replaced", None, "identity_fence", "pid_reused", operation="create_time", current_ctime=ctime
            )
        try:
            process.memory_info()
        except psutil.ZombieProcess as error:
            verification = "zombie_process" if _exception_pid(error) == pid else "pid_mismatch"
            resolution = "zombie" if verification == "zombie_process" else "alive"
            return finish(
                resolution, error, "memory_task_fence", verification, operation="memory_info", current_ctime=ctime
            )
        except psutil.NoSuchProcess as error:
            verification = "no_such_process" if _exception_pid(error) == pid else "pid_mismatch"
            resolution = "gone" if verification == "no_such_process" else "alive"
            return finish(
                resolution, error, "memory_task_fence", verification, operation="memory_info", current_ctime=ctime
            )
        except psutil.AccessDenied as error:
            # A dying child can deny memory_info while it is still running. Re-probe a bounded window:
            # if it exits or is replaced, resolve the read as an expected exit (its unobserved memory
            # understates the arm, never inflates it); a persistent denial stays fatal.
            last_error: BaseException = error
            deadline = time.monotonic() + 0.05
            while time.monotonic() < deadline:
                time.sleep(0.01)
                resolution, resolution_error = self._identity_resolution(identity, probe_sink=probe_sink)
                if resolution != "alive":
                    return resolution, resolution_error, "identity_fence", "not_run"
                try:
                    process.memory_info()
                except psutil.AccessDenied as again:
                    last_error = again
                    continue
                except psutil.NoSuchProcess as gone:
                    verification = "no_such_process" if _exit_error_for_pid(gone, pid) else "pid_mismatch"
                    return finish(
                        "gone" if verification == "no_such_process" else "alive",
                        gone,
                        "memory_task_fence",
                        verification,
                        operation="memory_info",
                        current_ctime=ctime,
                    )
                except psutil.ZombieProcess as zombie:
                    verification = "zombie_process" if _exit_error_for_pid(zombie, pid) else "pid_mismatch"
                    return finish(
                        "zombie" if verification == "zombie_process" else "alive",
                        zombie,
                        "memory_task_fence",
                        verification,
                        operation="memory_info",
                        current_ctime=ctime,
                    )
                except OSError as other:
                    return finish(
                        "alive", other, "memory_task_fence", "oserror", operation="memory_info", current_ctime=ctime
                    )
                return finish(
                    "alive", None, "memory_task_fence", "success", operation="memory_info", current_ctime=ctime
                )
            return finish(
                "alive",
                last_error,
                "memory_task_fence",
                "access_denied",
                operation="memory_info",
                current_ctime=ctime,
            )
        except OSError as error:
            return finish("alive", error, "memory_task_fence", "oserror", operation="memory_info", current_ctime=ctime)
        except Exception as error:
            return finish(
                "unknown", error, "memory_task_fence", "unknown", operation="memory_info", current_ctime=ctime
            )
        return finish("alive", None, "memory_task_fence", "success", operation="memory_info", current_ctime=ctime)

    def _note_read_error(
        self,
        error: BaseException,
        *,
        identity: tuple[int, float],
        operation: str,
        phase: str,
        sample_index: int,
        resolution_probe_override: dict | None = None,
    ) -> str:
        resolution_source = "identity_fence"
        memory_task_verification = "not_run"
        probe_sink: list[dict] = []
        valid_identity = _valid_pid(identity[0]) and _valid_create_time(identity[1])
        matching_error_pid = _exception_pid(error) == identity[0]
        error_pid_fact = _exception_pid_fact(error, identity[0] if _valid_pid(identity[0]) else -1)
        if (
            operation != "children"
            and valid_identity
            and matching_error_pid
            and isinstance(error, psutil.ZombieProcess)
        ):
            resolution, resolution_error = "zombie", error
            resolution_source = "read_exception"
        elif (
            operation != "children"
            and valid_identity
            and matching_error_pid
            and isinstance(error, psutil.NoSuchProcess)
        ):
            resolution, resolution_error = "gone", error
            resolution_source = "read_exception"
        elif (
            valid_identity
            and matching_error_pid
            and operation == "memory_info"
            and isinstance(error, psutil.AccessDenied)
        ):
            resolution, resolution_error, resolution_source, memory_task_verification = self._memory_task_proof(
                identity, probe_sink=probe_sink
            )
        else:
            resolution, resolution_error = self._identity_resolution(identity, probe_sink=probe_sink)
        resolution_probe = next((probe for probe in probe_sink if probe["stage"] == "identity"), None)
        if resolution_probe_override is not None:
            resolution_probe = resolution_probe_override
        memory_probe = next((probe for probe in probe_sink if probe["stage"] == "memory"), None)
        self._ledger.note_read_error(
            error,
            identity=identity,
            operation=operation,
            phase=phase,
            sample_index=sample_index,
            resolution=resolution,
            resolution_error=resolution_error,
            resolution_source=resolution_source,
            memory_task_verification=memory_task_verification,
            error_pid=error_pid_fact.value,
            error_pid_present=error_pid_fact.present,
            error_pid_valid=error_pid_fact.valid,
            error_pid_match=error_pid_fact.match,
            resolution_probe=resolution_probe,
            memory_probe=memory_probe,
        )
        return resolution

    def set_capture_phase(self, phase: str) -> None:
        if phase not in _CAPTURE_PHASES:
            raise ValueError(f"Unsupported capture phase: {phase}")
        self._capture_phase = phase

    def _confirm_not_running(
        self, pid: int, observed_ctime: int | float | None
    ) -> tuple[str, int | float | None, BaseException | None]:
        """Re-probe a fresh process object after is_running() returns false.

        psutil caches create_time() on a Process object and is_running() returns
        false when it detects PID reuse without refreshing that cached create
        time. A fresh object separates a real exit from a reused PID so reuse is
        never pruned as gone without cleanup uncertainty.
        """
        try:
            fresh = self._process(pid)
        except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
            if _exit_error_for_pid(error, pid):
                return "gone", observed_ctime, None
            return "unknown", observed_ctime, error
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            if _raw_proc_exit_state(pid) in {"gone", "zombie"}:
                return "gone", observed_ctime, None
            return "unknown", observed_ctime, error
        try:
            actual_pid = getattr(fresh, "pid", None)
            if type(actual_pid) is not int or actual_pid != pid:
                return "unknown", observed_ctime, ValueError("running recheck pid mismatch")
            current = fresh.create_time()
            if not _valid_create_time(current):
                return "unknown", observed_ctime, ValueError("invalid running recheck create time")
        except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
            if _exit_error_for_pid(error, pid):
                return "gone", observed_ctime, None
            return "unknown", observed_ctime, error
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            if _raw_proc_exit_state(pid) in {"gone", "zombie"}:
                return "gone", observed_ctime, None
            return "unknown", observed_ctime, error
        if _valid_create_time(observed_ctime) and current != observed_ctime:
            return "reused", current, None
        try:
            status = fresh.status()
        except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
            if _exit_error_for_pid(error, pid):
                return "gone", current, None
            return "unknown", current, error
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            if _raw_proc_exit_state(pid) in {"gone", "zombie"}:
                return "gone", current, None
            return "unknown", current, error
        if type(status) is not str or status not in _PROCESS_STATUSES:
            return "unknown", current, ValueError("invalid running recheck status")
        if status in {"zombie", "dead"}:
            return "gone", current, None
        try:
            running = fresh.is_running()
        except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
            if _exit_error_for_pid(error, pid):
                return "gone", current, None
            return "unknown", current, error
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            if _raw_proc_exit_state(pid) in {"gone", "zombie"}:
                return "gone", current, None
            return "unknown", current, error
        if running is False:
            return "unknown", current, ValueError("live status after false running recheck")
        if running is True:
            return "unknown", current, ValueError("inconsistent running recheck")
        return "unknown", current, ValueError("invalid running recheck state")

    def _probe_identity(self, pid: int) -> _IdentityProbe:
        factory_pid: int | None = None

        def raw_exit(error: BaseException) -> tuple[str | None, bool | None]:
            if _exit_error_for_pid(error, pid):
                return None, False
            state = _raw_proc_exit_state(pid)
            if state == "gone":
                return None, False
            if state == "zombie":
                return psutil.STATUS_ZOMBIE, False
            return None, None

        def result(
            ctime: float | None,
            status: str | None,
            running: bool | None,
            error_type: str | None = None,
            errno: int | None = None,
            fact: _ExceptionPidFact | None = None,
        ) -> _IdentityProbe:
            fact = fact or _ExceptionPidFact(False, False, None, None)
            return _IdentityProbe(
                ctime,
                status,
                running,
                error_type,
                errno,
                pid=pid,
                error_pid=fact.value,
                error_pid_present=fact.present,
                error_pid_valid=fact.valid,
                factory_pid=factory_pid,
                error_pid_match=fact.match,
            )

        try:
            process = self._process(pid)
        except Exception as error:
            fact = _exception_pid_fact(error, pid)
            raw_status, running = raw_exit(error)
            return result(None, raw_status, running, type(error).__name__, _safe_errno(error), fact)
        try:
            actual_pid = process.pid
        except Exception as error:
            fact = _exception_pid_fact(error, pid)
            return result(None, None, None, type(error).__name__, _safe_errno(error), fact)
        if _valid_pid(actual_pid):
            factory_pid = actual_pid
        if not _valid_pid(actual_pid) or actual_pid != pid:
            return result(None, None, None, "ValueError", None)
        try:
            value = process.create_time()
            if not _valid_create_time(value):
                raise ValueError("invalid create time")
            ctime = value
        except Exception as error:
            fact = _exception_pid_fact(error, pid)
            raw_status, running = raw_exit(error)
            return result(None, raw_status, running, type(error).__name__, _safe_errno(error), fact)
        try:
            value = process.status()
            if not isinstance(value, str) or value not in _PROCESS_STATUSES:
                raise ValueError("invalid process status")
            status = value
        except Exception as error:
            fact = _exception_pid_fact(error, pid)
            raw_status, running = raw_exit(error)
            return result(ctime, raw_status, running, type(error).__name__, _safe_errno(error), fact)
        try:
            value = process.is_running()
            if type(value) is not bool:
                raise ValueError("invalid running state")
            running = value
        except Exception as error:
            fact = _exception_pid_fact(error, pid)
            raw_status, running = raw_exit(error)
            if running is False:
                status = raw_status
            return result(ctime, status, running, type(error).__name__, _safe_errno(error), fact)
        if running is False:
            state, fresh_ctime, error = self._confirm_not_running(pid, ctime)
            if state == "reused":
                return result(fresh_ctime, None, False)
            if state == "unknown":
                if error is None:
                    error = ValueError("running recheck failed")
                fact = _exception_pid_fact(error, pid)
                return result(None, None, None, type(error).__name__, _safe_errno(error), fact)
        if status in {"zombie", "dead"}:
            running = False
        return result(ctime, status, running)

    def _queue_discovery_end_fence(
        self,
        *,
        probe_id: int,
        pid: int,
        before: _IdentityProbe,
        immediate_state: str | None,
        immediate_same_identity: bool | None,
        failed_at: float,
        operation: str,
        error: BaseException,
        effective_uid: int | None,
        current_effective_uid: int | None,
        detail_index: int | None,
    ) -> None:
        if self._discovery_finalized:
            self._discovery_late_probes += 1
            self._fence_late_discovery_probe(
                probe_id=probe_id,
                pid=pid,
                before=before,
                immediate_state=immediate_state,
                immediate_same_identity=immediate_same_identity,
                failed_at=failed_at,
                operation=operation,
                error=error,
                effective_uid=effective_uid,
                current_effective_uid=current_effective_uid,
                detail_index=detail_index,
            )
            return
        if len(self._pending_discovery_failures) >= MAX_DISCOVERY_END_FENCES:
            self._discovery_end_fences_dropped += 1
            return
        pid_fact = _exception_pid_fact(error, pid)
        before_valid = (
            _valid_pid(pid)
            and _valid_create_time(before.ctime)
            and before.status in _PROCESS_STATUSES
            and before.running is True
            and before.error_type is None
        )
        self._pending_discovery_failures.append(
            _PendingDiscoveryFailure(
                probe_id=probe_id,
                pid=pid,
                capture_phase=self._capture_phase,
                sample_index=self._ledger.samples,
                failed_at=failed_at,
                before=before,
                operation=operation,
                error_type=type(error).__name__,
                error_pid=pid_fact.value,
                error_pid_present=pid_fact.present,
                error_pid_valid=pid_fact.valid,
                error_pid_match=pid_fact.match,
                effective_uid=effective_uid,
                current_effective_uid=current_effective_uid,
                detail_index=detail_index,
                before_valid=before_valid,
                same_user=current_effective_uid is not None and effective_uid == current_effective_uid,
                immediate_state=immediate_state,
                immediate_same_identity=immediate_same_identity,
            )
        )

    def _discovery_event_eligible(self, item: _PendingDiscoveryFailure, fence: _DiscoveryEndFence) -> bool:
        if item.operation != "cmdline":
            return False
        if item.error_type not in {"AccessDenied", "OSError"}:
            return False
        if not item.before_valid or not item.same_user:
            return False
        if item.immediate_state == "reused" or item.immediate_same_identity is False:
            return False
        if item.effective_uid is None or item.current_effective_uid is None:
            return False
        if item.effective_uid != item.current_effective_uid:
            return False
        if item.error_pid_match is False:
            return False
        if item.error_type == "AccessDenied" and not (
            item.error_pid_present and item.error_pid_valid and item.error_pid_match is True
        ):
            return False
        if (
            item.error_type == "OSError"
            and item.error_pid_present
            and (not item.error_pid_valid or item.error_pid_match is not True)
        ):
            return False
        if not fence.validated_exit:
            return False
        if fence.barrier_phase != "final":
            return False
        if fence.probe_id != item.probe_id or fence.pid != item.pid:
            return False
        if fence.capture_phase != item.capture_phase:
            return False
        return item.detail_index is not None

    def _resolve_discovery_pid(self, pid: int) -> None:
        count = self._discovery_pid_unresolved_counts.get(pid, 0)
        if count <= 1:
            self._discovery_pid_unresolved_counts.pop(pid, None)
            self._marker_unverified.discard(pid)
        else:
            self._discovery_pid_unresolved_counts[pid] = count - 1

    def record_discovery_end_fences(self) -> None:
        if self._capture_phase != "final":
            raise ValueError("Discovery end fences require the final capture phase")
        if self._discovery_finalized:
            return
        if os.name == "posix":
            self._note_clock_boundary()
        self._discovery_finalized = True
        self._discovery_barrier_epoch += 1
        barrier_phase = self._capture_phase
        barrier_sample_index = self._ledger.samples
        barrier_epoch = self._discovery_barrier_epoch
        pending = tuple(self._pending_discovery_failures)
        self._pending_discovery_failures.clear()
        fences: dict[int, _DiscoveryEndFence] = {}
        for item in pending:
            if os.name == "posix":
                self._note_clock_boundary()
            fence = self._probe_identity(item.pid)
            if os.name == "posix":
                self._note_clock_boundary()
            same_identity, state = _identity_state(item.before, fence)
            validated_exit, exit_signal = _validated_discovery_close(item.before, fence)
            record = _DiscoveryEndFence(
                probe_id=item.probe_id,
                pid=item.pid,
                capture_phase=item.capture_phase,
                sample_index=item.sample_index,
                elapsed_s=max(0.0, time.monotonic() - item.failed_at),
                same_identity=same_identity,
                state=state,
                fence=fence,
                barrier_phase=barrier_phase,
                barrier_sample_index=barrier_sample_index,
                barrier_epoch=barrier_epoch,
                validated_exit=validated_exit,
                exit_signal=exit_signal,
                error_type=item.error_type,
                error_pid=item.error_pid,
                error_pid_present=item.error_pid_present,
                error_pid_valid=item.error_pid_valid,
                error_pid_match=item.error_pid_match,
                effective_uid=item.effective_uid,
                current_effective_uid=item.current_effective_uid,
            )
            if len(self._discovery_end_fences) >= MAX_DISCOVERY_END_FENCES:
                self._discovery_end_fences_dropped += 1
                continue
            self._discovery_end_fences.append(record)
            fences[item.probe_id] = record
        for item in pending:
            fence = fences.get(item.probe_id)
            if fence is None or not self._discovery_event_eligible(item, fence):
                continue
            if self._ledger.resolve_discovery_event(
                item.probe_id,
                detail_index=item.detail_index,
                proof=fence.as_dict(),
            ):
                self._resolve_discovery_pid(item.pid)
        if os.name == "posix":
            self._note_clock_boundary()

    def _fence_late_discovery_probe(
        self,
        *,
        probe_id: int,
        pid: int,
        before: _IdentityProbe,
        immediate_state: str | None,
        immediate_same_identity: bool | None,
        failed_at: float,
        operation: str,
        error: BaseException,
        effective_uid: int | None,
        current_effective_uid: int | None,
        detail_index: int | None,
    ) -> None:
        """Fence a discovery read failure that arrived after the finalization barrier.

        The end-fence pass has already run, so a late probe would otherwise become a permanent
        cleanup failure with no resolution path. Apply the same validated-exit proof immediately:
        only a provably ended or replaced identity resolves the event; a persistent unreadable
        identity stays fatal.
        """
        if self._capture_phase != "final":
            return
        pid_fact = _exception_pid_fact(error, pid)
        before_valid = (
            _valid_pid(pid)
            and _valid_create_time(before.ctime)
            and before.status in _PROCESS_STATUSES
            and before.running is True
            and before.error_type is None
        )
        item = _PendingDiscoveryFailure(
            probe_id=probe_id,
            pid=pid,
            capture_phase=self._capture_phase,
            sample_index=self._ledger.samples,
            failed_at=failed_at,
            before=before,
            operation=operation,
            error_type=type(error).__name__,
            error_pid=pid_fact.value,
            error_pid_present=pid_fact.present,
            error_pid_valid=pid_fact.valid,
            error_pid_match=pid_fact.match,
            effective_uid=effective_uid,
            current_effective_uid=current_effective_uid,
            detail_index=detail_index,
            before_valid=before_valid,
            same_user=current_effective_uid is not None and effective_uid == current_effective_uid,
            immediate_state=immediate_state,
            immediate_same_identity=immediate_same_identity,
        )
        for attempt in range(3):
            if os.name == "posix":
                self._note_clock_boundary()
            fence_probe = self._probe_identity(pid)
            if os.name == "posix":
                self._note_clock_boundary()
            validated_exit, exit_signal = _validated_discovery_close(before, fence_probe)
            same_identity, state = _identity_state(before, fence_probe)
            fence = _DiscoveryEndFence(
                probe_id=probe_id,
                pid=pid,
                capture_phase=self._capture_phase,
                sample_index=self._ledger.samples,
                elapsed_s=max(0.0, time.monotonic() - failed_at),
                same_identity=same_identity,
                state=state,
                fence=fence_probe,
                barrier_phase=self._capture_phase,
                barrier_sample_index=self._ledger.samples,
                barrier_epoch=self._discovery_barrier_epoch,
                validated_exit=validated_exit,
                exit_signal=exit_signal,
                error_type=type(error).__name__,
                error_pid=pid_fact.value,
                error_pid_present=pid_fact.present,
                error_pid_valid=pid_fact.valid,
                error_pid_match=pid_fact.match,
                effective_uid=effective_uid,
                current_effective_uid=current_effective_uid,
            )
            if len(self._discovery_end_fences) < MAX_DISCOVERY_END_FENCES:
                self._discovery_end_fences.append(fence)
            else:
                self._discovery_end_fences_dropped += 1
            if validated_exit:
                if self._discovery_event_eligible(item, fence) and self._ledger.resolve_discovery_event(
                    probe_id, detail_index=detail_index, proof=fence.as_dict()
                ):
                    self._resolve_discovery_pid(pid)
                return
            if state == "same_alive":
                return
            time.sleep(0.01)
        if os.name == "posix":
            self._note_clock_boundary()
        return

    def _note_discovery_error(
        self,
        error: BaseException,
        *,
        operation: str,
        identity: ReadIdentity | None,
        effective_uid: int | None = None,
        current_effective_uid: int | None = None,
        discovery_probe_id: int | None = None,
        discovery_probe: dict | None = None,
    ) -> int | None:
        normalized_identity = (None, None) if identity is None else identity
        pid = normalized_identity[0]
        pid_fact = _exception_pid_fact(error, pid if isinstance(pid, int) and _valid_pid(pid) else -1)
        if _valid_pid(pid):
            assert isinstance(pid, int)
            self._marker_unverified.add(pid)
            self._discovery_pid_unresolved_counts[pid] = self._discovery_pid_unresolved_counts.get(pid, 0) + 1
        else:
            self._discovery_unverified = True
        before_count = len(self._ledger.read_error_details)
        self._ledger.note_read_error(
            error,
            identity=normalized_identity,
            operation=operation,
            phase="orphan_discovery",
            sample_index=self._ledger.samples,
            effective_uid=effective_uid,
            discovery_probe_id=discovery_probe_id,
            discovery_probe=discovery_probe,
            resolution="unknown",
            resolution_source="discovery_scan",
            error_pid=pid_fact.value,
            error_pid_present=pid_fact.present,
            error_pid_valid=pid_fact.valid,
            error_pid_match=pid_fact.match,
            current_effective_uid=current_effective_uid,
        )
        if len(self._ledger.read_error_details) > before_count:
            return before_count
        return None

    def _prune_known(self, identity: tuple[int, float], reason: str) -> None:
        if identity not in self._known:
            return
        self._known.discard(identity)
        if reason == "pid_reused":
            self._cleanup_uncertain.setdefault(identity, reason)
        if identity not in self._pruned_known and len(self._pruned_known) >= MAX_PRUNED_KNOWN_IDENTITIES:
            oldest = next(iter(self._pruned_known))
            self._pruned_known.pop(oldest, None)
            self._pruned_known_dropped += 1
        self._pruned_known[identity] = reason

    def _prune_reused_known(self, pid: int, current_ctime: int | float) -> bool:
        pruned = False
        for identity in tuple(self._known):
            if identity[0] != pid:
                continue
            if identity[1] != current_ctime:
                self._prune_known(identity, "pid_reused")
                pruned = True
        return pruned

    def _prune_reused_probe_identity(self, pid: int, probe: _IdentityProbe) -> bool:
        return (
            probe.error_type is None and _valid_create_time(probe.ctime) and self._prune_reused_known(pid, probe.ctime)
        )

    def _note_clock_boundary(self) -> bool:
        if os.name != "posix":
            return False
        if self._clock_fault_latched or self._clock_anchor is None:
            return False
        if _clock_boundary_stable(self._clock_anchor, _safe_clock_reading()):
            return True
        self._clock_fault_latched = True
        self._discovery_unverified = True
        self._discovery_clock_boundary_stable = False
        return False

    def _live_same_uid_parent(self, parent: Any, scan_uid: int | None) -> bool:
        try:
            if parent.is_running() is not True:
                return False
            status = parent.status()
            if not isinstance(status, str) or status not in _PROCESS_STATUSES or status in {"zombie", "dead"}:
                return False
            if os.name != "posix":
                return True
            parent_uid = getattr(parent.uids(), "effective", None)
            return _valid_uid(parent_uid) and scan_uid == parent_uid
        except (psutil.Error, OSError, AttributeError, TypeError, ValueError):
            return False

    def mark_cleanup_uncertain(self, identity: tuple[int, float], reason: str) -> None:
        self._cleanup_uncertain[identity] = reason

    def revalidate_identity(self, identity: tuple[int, float]) -> tuple[Any | None, str]:
        """Re-read exact identity immediately before a cleanup signal."""
        pid, expected = identity
        if not _valid_pid(pid) or not _valid_create_time(expected):
            return None, "invalid_identity"
        self._note_clock_boundary()
        try:
            process = self._process(pid)
            actual_pid = getattr(process, "pid", None)
            if type(actual_pid) is not int or actual_pid != pid:
                return None, "unverified:pid_mismatch"
            running = process.is_running()
            if type(running) is not bool:
                return None, "unverified:invalid_running"
            current = process.create_time()
            if not _valid_create_time(current):
                return None, "unverified:invalid_create_time"
            if current != expected:
                self._prune_known(identity, "pid_reused")
                return None, "reused"
            if not running:
                state, _fresh_ctime, error = self._confirm_not_running(pid, expected)
                if state == "reused":
                    self._prune_known(identity, "pid_reused")
                    return None, "reused"
                if state == "gone":
                    self._prune_known(identity, "gone")
                    return None, "gone"
                error_type = type(error).__name__ if error is not None else "ValueError"
                return None, f"unverified:{error_type}"
            status = process.status()
            if type(status) is not str or status not in _PROCESS_STATUSES:
                return None, "unverified:invalid_status"
            if status in {"zombie", "dead"}:
                self._prune_known(identity, "gone")
                return None, "gone"
            return process, "match"
        except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
            if _exit_error_for_pid(error, pid):
                self._prune_known(identity, "gone")
                return None, "gone"
            return None, f"unverified:{type(error).__name__}"
        except (psutil.Error, OSError, TypeError, ValueError) as error:
            return None, f"unverified:{type(error).__name__}"

    def discover_orphans(self) -> None:
        """Recover marked children without crossing the POSIX effective-UID boundary.

        The UID gate applies only to optional orphan discovery. Ancestry sampling and
        previously known process sampling remain UID-agnostic.
        """
        if self._ownership_marker is None:
            return
        self._last_discovery_at = time.monotonic()
        # Discovery uncertainty is latching: a readable later scan cannot clear an
        # unresolved fatal read. Per-PID marker uncertainty clears only when a
        # validated exit fence resolves that probe; identity-less and clock faults
        # stay unverified for the sampler lifetime.
        self._discovery_clock_boundary_stable = False
        clock_ok = self._note_clock_boundary() if os.name == "posix" else False
        root_boundary = _positive_time_value(self._ledger.root_identity[1])
        scan_process_count = 0
        try:
            processes = list(psutil.process_iter(["pid"]))
            scan_process_count = len(processes)
            by_pid: dict[int, Any] = {}
            for candidate in processes:
                try:
                    candidate_pid = candidate.pid
                except Exception:
                    continue
                if type(candidate_pid) is int and candidate_pid > 0:
                    by_pid[candidate_pid] = candidate
            for process in processes:
                try:
                    pid = process.pid
                except Exception as error:
                    self._discovery_uid_stats["invalid_pid"] += 1
                    self._note_discovery_error(error, operation="pid", identity=None)
                    continue
                if type(pid) is int and pid == 0:
                    self._discovery_uid_stats["pid_zero_skipped"] += 1
                    continue
                if not _valid_pid(pid):
                    self._discovery_uid_stats["invalid_pid"] += 1
                    self._note_discovery_error(ValueError("invalid process id"), operation="pid", identity=None)
                    continue
                effective_uid: int | None = None
                current_uid: int | None = None
                scan_uid: int | None = None
                if os.name == "posix":
                    try:
                        candidate_uid = getattr(process.uids(), "effective", None)
                        if not _valid_uid(candidate_uid):
                            raise ValueError("invalid effective uid")
                        assert type(candidate_uid) is int
                        scan_uid = os.geteuid()
                        if not _valid_uid(scan_uid):
                            raise ValueError("invalid current effective uid")
                        if candidate_uid != scan_uid:
                            self._discovery_uid_stats["foreign_uid"] += 1
                            continue
                        effective_uid = candidate_uid
                        current_uid = scan_uid
                        self._discovery_uid_stats["same_uid"] += 1
                    except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
                        if _exit_error_for_pid(error, pid):
                            continue
                        self._discovery_uid_stats["unknown_uid"] += 1
                        self._note_discovery_error(error, operation="uids", identity=(pid, None))
                        continue
                    except Exception as error:
                        self._discovery_uid_stats["unknown_uid"] += 1
                        self._note_discovery_error(error, operation="uids", identity=(pid, None))
                        continue
                else:
                    self._discovery_uid_stats["unfiltered"] += 1
                known_pids = {known_pid for known_pid, _ in self._known}
                before_identity: _IdentityProbe | None = None
                parent_pid: int | None = None
                if _valid_pid(pid) and pid in known_pids:
                    # A known PID is not a known process. Probe the exact identity before
                    # skipping so a reused PID cannot hide behind an old ownership entry.
                    if os.name == "posix":
                        clock_ok = clock_ok and self._note_clock_boundary()
                    before_identity = self._probe_identity(pid)
                    if os.name == "posix":
                        clock_ok = clock_ok and self._note_clock_boundary()
                    identity_complete = (
                        before_identity.error_type is None
                        and _valid_create_time(before_identity.ctime)
                        and before_identity.running is True
                        and isinstance(before_identity.status, str)
                        and before_identity.status in _PROCESS_STATUSES
                    )
                    if self._prune_reused_probe_identity(pid, before_identity):
                        known_pids = {known_pid for known_pid, _ in self._known}
                    if identity_complete and (pid, before_identity.ctime) in self._known:
                        continue
                if _valid_pid(pid):
                    operation = "ppid"
                    try:
                        parent_pid = process.ppid()
                    except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
                        if _exit_error_for_pid(error, pid):
                            continue
                        self._note_discovery_error(error, operation=operation, identity=(pid, None))
                        continue
                    except (psutil.Error, OSError, TypeError, ValueError) as error:
                        self._note_discovery_error(error, operation=operation, identity=(pid, None))
                        continue
                    if type(parent_pid) is not int or parent_pid < 0:
                        self._note_discovery_error(
                            ValueError("process parent id is invalid"), operation=operation, identity=(pid, None)
                        )
                        continue
                    if parent_pid not in (0, 1) and parent_pid not in known_pids:
                        parent = by_pid.get(parent_pid)
                        if parent is not None and self._live_same_uid_parent(parent, scan_uid):
                            # A live same-UID process under another live parent is not an orphan of this run.
                            # Run-owned descendants remain visible through the known ancestry walk; only PID 1
                            # or a dead parent can enter the marker-based orphan path. A live subreaper is
                            # therefore a stated limitation and is skipped here.
                            continue
                if before_identity is None:
                    if os.name == "posix":
                        clock_ok = clock_ok and self._note_clock_boundary()
                    before_identity = self._probe_identity(pid)
                    if os.name == "posix":
                        clock_ok = clock_ok and self._note_clock_boundary()
                if before_identity.error_type is None and before_identity.status in {"zombie", "dead"}:
                    continue
                if (
                    (pid, before_identity.ctime) in self._excluded_identities
                    and before_identity.error_type is None
                    and before_identity.running is True
                    and isinstance(before_identity.status, str)
                    and before_identity.status in _PROCESS_STATUSES
                ):
                    continue
                identity_complete = (
                    before_identity.error_type is None
                    and _valid_create_time(before_identity.ctime)
                    and before_identity.running is True
                    and isinstance(before_identity.status, str)
                    and before_identity.status in _PROCESS_STATUSES
                )
                if self._prune_reused_probe_identity(pid, before_identity):
                    known_pids = {known_pid for known_pid, _ in self._known}
                if identity_complete and (pid, before_identity.ctime) in self._known:
                    continue
                if os.name == "posix":
                    if root_boundary is None:
                        self._discovery_ownership_stats["boundary_unavailable"] += 1
                    elif not clock_ok:
                        self._discovery_ownership_stats["clock_boundary_unavailable"] += 1
                    else:
                        self._discovery_ownership_stats["root_boundary_available"] += 1
                        if not identity_complete:
                            self._discovery_ownership_stats["identity_unknown"] += 1
                        elif before_identity.ctime < root_boundary:
                            if parent_pid in known_pids:
                                self._discovery_ownership_stats["known_parent_precohort"] += 1
                            else:
                                self._discovery_ownership_stats["precohort_skipped"] += 1
                                continue
                        else:
                            self._discovery_ownership_stats["cohort_or_newer"] += 1
                operation = "cmdline"
                try:
                    command = process.cmdline()
                    if not isinstance(command, (list, tuple)) or not all(isinstance(value, str) for value in command):
                        raise TypeError("process command line is malformed")
                    if pid == os.getpid() or not _command_line_has_marker(command, self._ownership_marker):
                        continue
                    operation = "create_time"
                    created = process.create_time()
                    if not _valid_create_time(created):
                        raise ValueError("process create time is invalid")
                    if not (
                        before_identity.error_type is None
                        and _valid_create_time(before_identity.ctime)
                        and before_identity.running is True
                        and isinstance(before_identity.status, str)
                        and before_identity.status in _PROCESS_STATUSES
                        and created == before_identity.ctime
                    ):
                        raise ValueError("process identity changed during marker discovery")
                    operation = "identity_recheck"
                    closing_identity = self._probe_identity(pid)
                    if (
                        closing_identity.error_type in {"NoSuchProcess", "ZombieProcess"}
                        and closing_identity.running is False
                    ):
                        continue
                    if not (
                        closing_identity.error_type is None
                        and closing_identity.ctime == created
                        and closing_identity.running is True
                        and isinstance(closing_identity.status, str)
                        and closing_identity.status in _PROCESS_STATUSES
                        and closing_identity.status not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
                    ):
                        raise ValueError("process identity changed during marker discovery")
                    identity = pid, created
                    if identity not in self._excluded_identities:
                        self._known.add(identity)
                except Exception as error:
                    if isinstance(error, (psutil.NoSuchProcess, psutil.ZombieProcess)) and _exit_error_for_pid(
                        error, pid
                    ):
                        continue
                    if operation == "cmdline":
                        failed_at = time.monotonic()
                        immediate_identity = self._probe_identity(pid)
                        same_identity, state = _identity_state(before_identity, immediate_identity)
                        probe_id = self._next_discovery_probe_id
                        self._next_discovery_probe_id += 1
                        discovery_probe = {
                            "probe_id": probe_id,
                            "capture_phase": self._capture_phase,
                            "cause_tag": _discovery_cause_tag(error),
                            "current_effective_uid": current_uid,
                            "before": before_identity.as_dict(),
                            "immediate": {
                                **immediate_identity.as_dict(),
                                "same_identity": same_identity,
                                "state": state,
                            },
                        }
                    else:
                        failed_at = None
                        probe_id = None
                        discovery_probe = None
                    detail_index = self._note_discovery_error(
                        error,
                        operation=operation,
                        identity=(pid, None),
                        effective_uid=effective_uid,
                        current_effective_uid=current_uid,
                        discovery_probe_id=probe_id,
                        discovery_probe=discovery_probe,
                    )
                    if operation == "cmdline":
                        assert probe_id is not None and failed_at is not None
                        self._queue_discovery_end_fence(
                            probe_id=probe_id,
                            pid=pid,
                            before=before_identity,
                            immediate_state=state if operation == "cmdline" else None,
                            immediate_same_identity=same_identity if operation == "cmdline" else None,
                            failed_at=failed_at,
                            operation=operation,
                            error=error,
                            effective_uid=effective_uid,
                            current_effective_uid=current_uid,
                            detail_index=detail_index,
                        )
            if os.name == "posix":
                clock_stable = clock_ok and self._note_clock_boundary()
                self._discovery_clock_boundary_stable = clock_stable and not self._clock_fault_latched
                if not clock_stable:
                    if self._discovery_ownership_stats["clock_boundary_unavailable"] == 0:
                        self._discovery_ownership_stats["clock_boundary_unavailable"] = 1
                    self._discovery_unverified = True
        except Exception as error:
            self._note_discovery_error(error, operation="process_iter", identity=None)
        else:
            if (
                scan_process_count > 0
                and not self._discovery_unverified
                and not self._clock_fault_latched
                and not self._marker_unverified
            ):
                self._children_exit_reconciled = self._children_exit_races

    def _latch_children_unverified(
        self,
        identity: tuple[int, float],
        error: BaseException,
        *,
        phase: str,
        operation: str = "children",
    ) -> None:
        error_pid_fact = _exception_pid_fact(error, identity[0] if _valid_pid(identity[0]) else -1)
        self._ledger.note_read_error(
            error,
            identity=identity,
            operation=operation,
            phase=phase,
            sample_index=self._ledger.samples,
            resolution="unknown",
            resolution_source="identity_fence",
            error_pid=error_pid_fact.value,
            error_pid_present=error_pid_fact.present,
            error_pid_valid=error_pid_fact.valid,
            error_pid_match=error_pid_fact.match,
        )
        self._unverified.add(identity)
        self._child_identity_unverified.add(identity)

    def _record_children_exit_race(
        self,
        identity: tuple[int, float],
        *,
        phase: str,
        error: BaseException | None = None,
    ) -> str | None:
        """Record a fenced parent exit during child enumeration as an expected race.

        An unhealthy closing fence cannot prove which parent produced the enumerated
        child list, so those children are discarded and a clean marker-based orphan scan
        is owed before any observation can qualify. When the identity fence cannot
        confirm the parent ended or was replaced, the failure stays fatal and latches
        child-identity uncertainty.
        """
        if error is None:
            error = ValueError("parent ended during child enumeration")
        resolution = self._note_read_error(
            error,
            identity=identity,
            operation="children",
            phase=phase,
            sample_index=self._ledger.samples,
        )
        if resolution in {"gone", "zombie", "replaced"}:
            self._children_exit_races += 1
            return resolution
        self._unverified.add(identity)
        self._child_identity_unverified.add(identity)
        return None

    @staticmethod
    def _child_probe_proves_exit(probe: _IdentityProbe) -> bool:
        return probe.running is False or probe.status in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}

    @staticmethod
    def _child_identity_probe_payload(
        child_pid: int,
        probe: _IdentityProbe,
        error: BaseException,
        *,
        resolution: str,
        expected_ctime: int | float | None = None,
    ) -> dict:
        factory_present = probe.factory_pid is not None
        return _probe_payload(
            stage="identity",
            operation="create_time",
            expected_pid=child_pid,
            expected_ctime=expected_ctime,
            factory_fact=_ExceptionPidFact(
                factory_present,
                factory_present,
                probe.factory_pid,
                probe.factory_pid == child_pid if factory_present else None,
            ),
            ctime=probe.ctime,
            status=probe.status,
            running=probe.running,
            error=error,
            resolution=resolution,
        )

    def _child_identity_exit_fence(self, child_pid: int) -> tuple[_IdentityProbe | None, _IdentityProbe]:
        """Probe an enumerated child whose identity read failed mid-exit.

        A child enumerated under a live parent can exit before its own identity
        is read; psutil then raises ValueError from a partially read
        ``/proc/<pid>/stat`` instead of NoSuchProcess. Accept an exit only when a
        bounded re-probe proves the pid is gone or zombie. A live pid, or a
        probe that stays inconclusive, returns no accepted probe so the failure
        stays fatal. The final probe is always returned for diagnostics.
        """
        probe = self._probe_identity(child_pid)
        for _attempt in range(_CHILD_IDENTITY_EXIT_PROBE_ATTEMPTS - 1):
            if self._child_probe_proves_exit(probe) or probe.running is True:
                break
            if _raw_proc_exit_state(child_pid) == "alive":
                break
            time.sleep(_CHILD_IDENTITY_EXIT_PROBE_DELAY_SECONDS)
            probe = self._probe_identity(child_pid)
        accepted = probe if self._child_probe_proves_exit(probe) else None
        return accepted, probe

    def _record_child_identity_exit(
        self,
        error: BaseException,
        child_pid: int,
        probe: _IdentityProbe,
        *,
        phase: str,
        expected_ctime: int | float | None = None,
    ) -> None:
        """Record a child that vanished between enumeration and identity read as an exit race."""
        resolution = "zombie" if probe.status in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD} else "gone"
        error_pid_fact = _exception_pid_fact(error, child_pid)
        probe_payload = self._child_identity_probe_payload(
            child_pid,
            probe,
            error,
            resolution=resolution,
            expected_ctime=expected_ctime,
        )
        self._ledger.note_read_error(
            error,
            identity=(child_pid, -1.0),
            operation="child_identity",
            phase=phase,
            sample_index=self._ledger.samples,
            resolution=resolution,
            resolution_source="identity_fence",
            error_pid=error_pid_fact.value,
            error_pid_present=error_pid_fact.present,
            error_pid_valid=error_pid_fact.valid,
            error_pid_match=error_pid_fact.match,
            resolution_probe=probe_payload,
        )

    def _record_child_lineage_adoption(
        self,
        child_identity: tuple[int, float],
        proof: str,
        probe: _IdentityProbe,
        *,
        phase: str,
    ) -> None:
        """Record an out-of-tree child adopted through an independent run ownership marker."""
        if len(self._child_lineage_adoptions) >= MAX_CHILD_LINEAGE_ADOPTION_RECORDS:
            self._child_lineage_adoptions_dropped += 1
            return
        self._child_lineage_adoptions.append(
            {
                "pid": child_identity[0],
                "created_at": child_identity[1],
                "operation": "child_identity",
                "phase": phase,
                "sample_index": self._ledger.samples,
                "reason": "child_lineage_out_of_tree",
                "proof": proof,
                "marker_sha256": hashlib.sha256(os.fsencode(self._ownership_marker or "")).hexdigest(),
                "probe": probe.as_dict(),
            }
        )

    def _enumerated_child_marker_proof(
        self,
        child_identity: tuple[int, float],
        final_probe: _IdentityProbe,
    ) -> tuple[str | None, _IdentityProbe]:
        """Prove a live out-of-tree enumerated child belongs to this run by its marker.

        An intermediate parent can exit between ``children(recursive=True)`` and
        the parent-map read, reparenting a still-live descendant to PID 1. The
        child was returned by the verified root's enumeration and its PID and
        create time are unchanged, but its current lineage no longer reaches the
        root. Accept it only when a run-scoped ownership marker is present in its
        environment or command line and a closing identity probe confirms the
        same live identity. Otherwise return no proof so the caller still latches.
        """
        marker_text = self._ownership_marker
        if marker_text is None:
            return None, final_probe
        try:
            process = self._process(child_identity[0])
            process_pid = getattr(process, "pid", None)
            if type(process_pid) is not int or process_pid != child_identity[0]:
                return None, self._probe_identity(child_identity[0])
            process_created = process.create_time()
            if not _valid_create_time(process_created) or process_created != child_identity[1]:
                return None, self._probe_identity(child_identity[0])
        except (psutil.Error, OSError, TypeError, ValueError, AttributeError):
            return None, self._probe_identity(child_identity[0])
        proof: str | None = None
        if self._service_scope_owned_by_marker(process, Path(marker_text)):
            proof = "environment"
        else:
            try:
                command = process.cmdline()
            except (psutil.Error, OSError, TypeError, ValueError, AttributeError):
                command = None
            if (
                isinstance(command, (list, tuple))
                and all(isinstance(value, str) for value in command)
                and _command_line_has_marker(command, marker_text)
            ):
                proof = "command_line"
        closing = self._probe_identity(child_identity[0])
        if proof is None:
            return None, closing
        if not (
            closing.error_type is None
            and closing.ctime == child_identity[1]
            and closing.running is True
            and isinstance(closing.status, str)
            and closing.status in _PROCESS_STATUSES
            and closing.status not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
        ):
            return None, closing
        return proof, closing

    def _adopt_enumerated_children(
        self,
        children: list[Any] | tuple[Any, ...],
        identity: tuple[int, float],
        *,
        phase: str,
    ) -> list[tuple[int, float]]:
        """Adopt enumerated descendants only after a healthy closing parent fence."""
        added: list[tuple[int, float]] = []
        candidates: list[tuple[tuple[int, float], int]] = []
        for child in children:
            child_pid: int | None = None

            def child_error(stage: str, message: str) -> ValueError:
                error = ValueError(message)
                setattr(error, "ob_stage", stage)
                return error

            try:
                child_pid = child.pid
                if not _valid_pid(child_pid):
                    raise child_error("child_pid_invalid", "child pid is invalid")
                parent_pid = child.ppid()
                if type(parent_pid) is not int or parent_pid < 0:
                    raise child_error("child_ppid_invalid", "child parent id is invalid")
                child_created = child.create_time()
                if not _valid_create_time(child_created):
                    raise child_error("child_create_time_invalid", "child create time is invalid")
                recheck_child = self._process(child_pid)
                recheck_child_pid = getattr(recheck_child, "pid", None)
                if type(recheck_child_pid) is not int or recheck_child_pid != child_pid:
                    raise child_error("child_recheck_pid_mismatch", "child identity recheck pid mismatch")
                closing_parent_pid = recheck_child.ppid()
                if type(closing_parent_pid) is not int or closing_parent_pid < 0:
                    raise child_error("child_recheck_ppid_invalid", "child closing parent id is invalid")
                closing_child_created = recheck_child.create_time()
                if not _valid_create_time(closing_child_created):
                    raise child_error(
                        "child_recheck_create_time_invalid",
                        "child create time invalid during identity recheck",
                    )
                if closing_child_created != child_created:
                    raise child_error(
                        "child_recheck_create_time_changed",
                        "child create time changed during identity recheck",
                    )
                # A reparented child keeps the same PID and create time. Parent PID
                # is lineage evidence, not identity; the lineage walk below still
                # requires the first observed parent to reach the enumerating root.
                child_identity = child_pid, child_created
            except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
                if _valid_pid(child_pid) and _exit_error_for_pid(error, child_pid):
                    continue
                error_identity = (child_pid if _valid_pid(child_pid) else None, -1.0)
                self._note_read_error(
                    error,
                    identity=error_identity,
                    operation="child_identity",
                    phase=phase,
                    sample_index=self._ledger.samples,
                )
                self._unverified.add(error_identity)
                self._child_identity_unverified.add(error_identity)
                continue
            except (psutil.Error, OSError, TypeError, ValueError, AttributeError) as error:
                error_identity = (child_pid if _valid_pid(child_pid) else None, -1.0)
                if _valid_pid(child_pid):
                    exit_probe, final_probe = self._child_identity_exit_fence(child_pid)
                else:
                    exit_probe, final_probe = None, None
                if exit_probe is not None:
                    self._record_child_identity_exit(error, child_pid, exit_probe, phase=phase)
                    continue
                probe_payload = (
                    self._child_identity_probe_payload(
                        child_pid,
                        final_probe,
                        error,
                        resolution="unknown",
                    )
                    if final_probe is not None
                    else None
                )
                self._note_read_error(
                    error,
                    identity=error_identity,
                    operation="child_identity",
                    phase=phase,
                    sample_index=self._ledger.samples,
                    resolution_probe_override=probe_payload,
                )
                self._unverified.add(error_identity)
                self._child_identity_unverified.add(error_identity)
                continue
            candidates.append((child_identity, parent_pid))
        parent_map = {child_identity[0]: parent_pid for child_identity, parent_pid in candidates}
        max_lineage_steps = len(parent_map)
        for child_identity, parent_pid in candidates:
            # An identity already admitted by a prior verified lineage walk, or
            # deliberately excluded from measurement, needs no lineage proof.
            # A known child reparented to pid 1 before its ppid read is still
            # the identity we already track and must not latch the sample.
            if child_identity in self._excluded_identities or child_identity in self._known:
                continue
            lineage_pid = parent_pid
            seen: set[int] = set()
            reaches_root = False
            steps = 0
            while True:
                if lineage_pid == identity[0]:
                    reaches_root = True
                    break
                if lineage_pid in seen or lineage_pid not in parent_map:
                    break
                seen.add(lineage_pid)
                steps += 1
                if steps > max_lineage_steps:
                    raise ValueError("child lineage walk exceeded the parent-map bound")
                lineage_pid = parent_map[lineage_pid]
            if not reaches_root:
                error_identity = (child_identity[0], -1.0)
                lineage_error = ValueError("child lineage does not reach the enumerating parent")
                setattr(lineage_error, "ob_stage", "child_lineage_out_of_tree")
                exit_probe, final_probe = self._child_identity_exit_fence(child_identity[0])
                if exit_probe is not None:
                    self._record_child_identity_exit(
                        lineage_error,
                        child_identity[0],
                        exit_probe,
                        phase=phase,
                        expected_ctime=child_identity[1],
                    )
                    continue
                marker_proof, final_probe = self._enumerated_child_marker_proof(child_identity, final_probe)
                if marker_proof is not None:
                    self._record_child_lineage_adoption(child_identity, marker_proof, final_probe, phase=phase)
                    self._known.add(child_identity)
                    added.append(child_identity)
                    continue
                if self._child_probe_proves_exit(final_probe):
                    self._record_child_identity_exit(
                        lineage_error,
                        child_identity[0],
                        final_probe,
                        phase=phase,
                        expected_ctime=child_identity[1],
                    )
                    continue
                probe_payload = self._child_identity_probe_payload(
                    child_identity[0],
                    final_probe,
                    lineage_error,
                    resolution="unknown",
                    expected_ctime=child_identity[1],
                )
                self._note_read_error(
                    lineage_error,
                    identity=error_identity,
                    operation="child_identity",
                    phase=phase,
                    sample_index=self._ledger.samples,
                    resolution_probe_override=probe_payload,
                )
                self._unverified.add(error_identity)
                self._child_identity_unverified.add(error_identity)
                continue
            self._known.add(child_identity)
            added.append(child_identity)
        return added

    def live_processes(self, *, phase: str = "native_run") -> dict[tuple[int, float], Any]:
        self._unverified.clear()
        if os.name == "posix":
            self._note_clock_boundary()
        live: dict[tuple[int, float], Any] = {}
        queue = list(self._known)
        checked: set[tuple[int, float]] = set()
        while queue:
            identity = queue.pop()
            if identity in self._excluded_identities:
                continue
            if identity in checked:
                continue
            checked.add(identity)
            operation = "process_lookup"
            try:
                process = self._process(identity[0])
                operation = "is_running"
                running_value = process.is_running()
                if type(running_value) is not bool:
                    raise ValueError("invalid running state")
                operation = "create_time"
                current = process.create_time()
                if not _valid_create_time(current):
                    raise ValueError("invalid process create time")
                if current != identity[1]:
                    self._prune_known(identity, "pid_reused")
                    continue
                if not running_value:
                    operation = "is_running"
                    state, _fresh_ctime, error = self._confirm_not_running(identity[0], identity[1])
                    if state == "reused":
                        self._prune_known(identity, "pid_reused")
                    elif state == "gone":
                        self._prune_known(identity, "gone")
                    else:
                        if error is None:
                            error = ValueError("running recheck failed")
                        raise error
                    continue
                operation = "status"
                status = process.status()
                if status in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                    self._prune_known(identity, "gone")
                    continue
                operation = "children"
                children = process.children(recursive=True)
                if not isinstance(children, (list, tuple)):
                    raise TypeError("children result is malformed")
                operation = "identity_recheck"
                closing_probe = self._probe_identity(identity[0])
                closing_healthy = (
                    closing_probe.error_type is None
                    and closing_probe.ctime == identity[1]
                    and closing_probe.running is True
                    and isinstance(closing_probe.status, str)
                    and closing_probe.status in _PROCESS_STATUSES
                    and closing_probe.status not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
                )
                if not closing_healthy:
                    replaced = closing_probe.ctime is not None and closing_probe.ctime != identity[1]
                    ended = closing_probe.running is False or closing_probe.status in {
                        psutil.STATUS_ZOMBIE,
                        psutil.STATUS_DEAD,
                    }
                    if replaced or ended:
                        race_resolution = self._record_children_exit_race(identity, phase=phase)
                        prune_reason = "pid_reused" if replaced or race_resolution == "replaced" else "gone"
                        self._prune_known(identity, prune_reason)
                        continue
                    self._latch_children_unverified(
                        identity,
                        ValueError("parent identity changed during child enumeration"),
                        phase=phase,
                    )
                    continue
                live[identity] = process
                queue.extend(self._adopt_enumerated_children(children, identity, phase=phase))
            except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
                if operation == "children":
                    race_resolution = self._record_children_exit_race(identity, phase=phase, error=error)
                    if race_resolution is not None:
                        self._prune_known(
                            identity,
                            "pid_reused" if race_resolution == "replaced" else "gone",
                        )
                    continue
                if _exit_error_for_pid(error, identity[0]):
                    self._prune_known(identity, "gone")
                    continue
                self._note_read_error(
                    error,
                    identity=identity,
                    operation=operation,
                    phase=phase,
                    sample_index=self._ledger.samples,
                )
                self._unverified.add(identity)
                self._child_identity_unverified.add(identity)
                continue
            except (psutil.Error, OSError, TypeError, ValueError, AttributeError) as error:
                if operation == "children":
                    race_resolution = self._record_children_exit_race(identity, phase=phase, error=error)
                    if race_resolution is not None:
                        self._prune_known(
                            identity,
                            "pid_reused" if race_resolution == "replaced" else "gone",
                        )
                    continue
                self._note_read_error(
                    error,
                    identity=identity,
                    operation=operation,
                    phase=phase,
                    sample_index=self._ledger.samples,
                )
                self._unverified.add(identity)
                self._child_identity_unverified.add(identity)
        if os.name == "posix":
            self._note_clock_boundary()
        return live

    def _service_scope_owned_by_marker(self, process: Any, marker: Path) -> bool:
        """Require the first observed service to carry a run-scoped environment path."""
        try:
            environment = process.environ()
        except (psutil.Error, OSError, AttributeError, TypeError, ValueError):
            return False
        if not isinstance(environment, dict):
            return False
        scoped = 0
        for key in ("HOME", "OPENBROWSER_CONFIG_DIR"):
            if key not in environment:
                continue
            if not _path_within_directory(environment[key], str(marker)):
                return False
            scoped += 1
        return scoped > 0

    def _service_identity_conflict(self, identity: tuple[int, float]) -> bool:
        pid, _created = identity
        if not _valid_pid(pid):
            return True
        if pid == self._ledger.root_identity[0]:
            return True
        if self._native_controller is not None and pid == self._native_controller.pid:
            return True
        if self._pruned_known_dropped > 0:
            return True
        for collection in (
            self._known,
            self._service_identities,
            self._ledger._details.keys(),
            self._browser_roles.keys(),
        ):
            for existing in collection:
                if existing[0] == pid and existing != identity:
                    return True
        for existing in self._native_services:
            if existing[0] == pid and existing != identity:
                return True
        for collection in (
            self._cleanup_uncertain.keys(),
            self._pruned_known.keys(),
            self._excluded_identities,
            self._ledger.fatal_read_identities,
            self._ledger.raw_fatal_read_identities,
            self._child_identity_unverified,
            self._unverified,
        ):
            for existing in collection:
                if existing[0] == pid:
                    return True
        for fence in self._discovery_end_fences:
            if fence.pid == pid or fence.fence.pid == pid:
                return True
        if pid in self._discovery_pid_unresolved_counts:
            return True
        return pid in self._marker_unverified or pid in self._service_pid_unavailable

    def _record_service_pid_file_failure(
        self,
        error: BaseException,
        *,
        identity: tuple[int, float],
        reason: str,
    ) -> None:
        error_pid = identity[0] if _valid_pid(identity[0]) else -1
        self._note_read_error(
            error,
            identity=(error_pid, -1.0),
            operation="service_pid_file",
            phase=self._capture_phase,
            sample_index=self._ledger.samples,
        )
        self.mark_cleanup_uncertain(identity, reason)

    def _observe_service_pid_file(self) -> None:
        """Register the session service identity from the run-owned daemon pid file."""
        if self._ownership_marker is None:
            return
        marker = Path(self._ownership_marker)
        selected_text: str | None = None
        found = False
        for home in _owned_service_homes(marker):
            pid_path = openbrowser_pid_path(home)
            if not pid_path.parent.is_dir():
                continue
            if not _service_pid_path_trusted(pid_path, marker):
                self._record_service_pid_file_failure(
                    ValueError("service pid path is untrusted"),
                    identity=(-1, -1.0),
                    reason="service_pid_file_unverified",
                )
                return
            try:
                data = read_bounded_pid_file(pid_path, 64)
            except FileNotFoundError:
                continue
            except Exception as error:
                self._record_service_pid_file_failure(
                    error,
                    identity=(-1, -1.0),
                    reason="service_pid_file_unverified",
                )
                return
            if not isinstance(data, bytes):
                self._record_service_pid_file_failure(
                    ValueError("service pid file content is malformed"),
                    identity=(-1, -1.0),
                    reason="service_pid_file_malformed",
                )
                return
            try:
                selected_text = data.decode("ascii")
            except UnicodeDecodeError as error:
                self._record_service_pid_file_failure(
                    error,
                    identity=(-1, -1.0),
                    reason="service_pid_file_malformed",
                )
                return
            found = True
            break
        if not found or selected_text is None:
            return
        pid: int | None = None
        try:
            text = selected_text.strip()
            if not text or not text.isascii() or not text.isdigit():
                raise ValueError("service pid file is malformed")
            pid = int(text)
            if not _valid_pid(pid):
                raise ValueError("service pid is invalid")
        except (OverflowError, TypeError, ValueError) as error:
            identity = (pid if pid is not None and _valid_pid(pid) else -1, -1.0)
            self._record_service_pid_file_failure(
                error,
                identity=identity,
                reason="service_pid_file_malformed",
            )
            return
        try:
            process = self._process(pid)
            actual_pid = getattr(process, "pid", None)
            if type(actual_pid) is not int or actual_pid != pid:
                raise ValueError("service pid factory mismatch")
            created = process.create_time()
            if not _valid_create_time(created):
                raise ValueError("invalid service create time")
            running = process.is_running()
            if type(running) is not bool:
                raise ValueError("invalid service running state")
            if not running:
                state, _fresh_ctime, error = self._confirm_not_running(pid, created)
                if state == "reused":
                    self._record_service_pid_file_failure(
                        ValueError("service pid reuse during running probe"),
                        identity=(pid, created) if _valid_create_time(created) else (pid, -1.0),
                        reason="service_identity_conflict",
                    )
                    return
                if state == "unknown":
                    self._record_service_pid_file_failure(
                        error if error is not None else ValueError("service running recheck failed"),
                        identity=(pid, created) if _valid_create_time(created) else (pid, -1.0),
                        reason="service_identity_conflict",
                    )
                    return
                self._service_pid_unavailable.add(pid)
                return
            status = process.status()
            if type(status) is not str or status not in _PROCESS_STATUSES:
                raise ValueError("invalid service status")
            if status in {"zombie", "dead"}:
                self._service_pid_unavailable.add(pid)
                return
        except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
            if _exit_error_for_pid(error, pid):
                self._service_pid_unavailable.add(pid)
            else:
                self._record_service_pid_file_failure(
                    error,
                    identity=(pid, -1.0),
                    reason="service_identity_conflict",
                )
            return
        except Exception as error:
            self._record_service_pid_file_failure(
                error,
                identity=(pid, -1.0),
                reason="service_identity_conflict",
            )
            return
        identity = (pid, created)
        root_boundary = _positive_time_value(self._ledger.root_identity[1])
        already_owned = (
            identity in self._known or identity in self._service_identities or identity in self._native_services
        )
        conflict = (
            root_boundary is None
            or created < root_boundary
            or (self._clock_fault_latched and not already_owned)
            or self._service_identity_conflict(identity)
        )
        if not conflict and not already_owned and not self._service_scope_owned_by_marker(process, marker):
            conflict = True
        if conflict:
            self._record_service_pid_file_failure(
                ValueError("service pid reuse conflict"),
                identity=identity,
                reason="service_identity_conflict",
            )
            return
        self._known.add(identity)
        self._service_identities.add(identity)

    def _sample_discovery_due(self, *, phase: str) -> bool:
        if self._ownership_marker is None:
            return False
        if self._children_exit_races > self._children_exit_reconciled:
            return True
        if phase in {"final", "cleanup"}:
            return True
        last = self._last_discovery_at
        return last is None or time.monotonic() - last >= _DISCOVERY_CADENCE_SECONDS

    def sample(self, *, phase: str = "native_run") -> None:
        if os.name == "posix":
            self._note_clock_boundary()
        self._observe_service_pid_file()
        if self._sample_discovery_due(phase=phase):
            try:
                self.discover_orphans()
            except Exception as error:
                self._note_discovery_error(error, operation="reconcile", identity=None)
        readings = []
        for identity, process in self.live_processes(phase=phase).items():
            operation = "memory_info"
            try:
                rss = process.memory_info().rss
                operation = "cpu_times"
                cpu = process.cpu_times()
                operation = "name"
                name = process.name()
                role = self._browser_roles.get(identity)
                if role is None:
                    stages = {"operation": operation}
                    try:
                        browser_main, cacheable = _classify_browser_main(
                            name, process, self._engine_rule, stages=stages
                        )
                    finally:
                        operation = stages["operation"]
                    if cacheable:
                        self._browser_roles[identity] = browser_main
                else:
                    browser_main = role is True
                operation = "footprint"
                footprint = self._footprint(process.pid) if self._footprint is not None else None
                operation = "identity_recheck"
                recheck = self._probe_identity(identity[0])
                if recheck.error_type is not None:
                    if recheck.running is False and recheck.error_type in {"NoSuchProcess", "ZombieProcess"}:
                        self._prune_known(identity, "gone")
                        continue
                    raise ValueError(f"identity recheck failed: {recheck.error_type}")
                if recheck.ctime != identity[1]:
                    self._prune_known(identity, "pid_reused")
                    continue
                if recheck.running is False:
                    self._prune_known(identity, "gone")
                    continue
                if recheck.running is not True:
                    raise ValueError("invalid running state")
                readings.append(
                    ProcessReading(process.pid, identity[1], rss, cpu.user + cpu.system, footprint, name, browser_main)
                )
            except (psutil.Error, OSError, ValueError) as error:
                self._note_read_error(
                    error,
                    identity=identity,
                    operation=operation,
                    phase=phase,
                    sample_index=self._ledger.samples,
                )
        if os.name == "posix":
            self._note_clock_boundary()
        self._ledger.observe(readings, phase=phase)

    def observe_direct_children(self, readings: list[ProcessReading]) -> int:
        """Merge identity-fenced direct-child readings captured between full tree samples."""
        accepted: list[ProcessReading] = []
        seen: set[tuple[int, float]] = set()
        for reading in readings:
            if not isinstance(reading, ProcessReading):
                continue
            identity = reading.identity
            if identity in seen or identity == self._ledger.root_identity:
                continue
            if not _valid_pid(reading.pid) or not _valid_create_time(reading.created_at):
                continue
            if identity in self._excluded_identities:
                continue
            if identity in self._unverified or identity in self._child_identity_unverified:
                continue
            seen.add(identity)
            accepted.append(reading)
        if accepted:
            self._ledger.observe(accepted, phase="native_run")
        return len(accepted)

    def result(self) -> dict:
        live_unknown = (
            {pid for pid, _ in self._unverified}
            | self._marker_unverified
            | {pid for pid, _ in self._child_identity_unverified}
            | {pid for pid, _ in self._cleanup_uncertain}
        )
        fatal_pids = {pid for pid, _ in self._ledger.fatal_read_identities if _valid_pid(pid)}
        observation_unknown = live_unknown | fatal_pids
        unidentified_fatal = any(pid is None for pid, _ in self._ledger.fatal_read_identities)
        observation_count = len(observation_unknown)
        if unidentified_fatal or self._discovery_unverified or self._clock_fault_latched:
            observation_count += 1
        cleanup_count = len(live_unknown)
        if self._children_exit_races > self._children_exit_reconciled:
            cleanup_count += 1
        if self._discovery_unverified or self._clock_fault_latched:
            cleanup_count += 1
        return {
            **self._ledger.result(),
            "native_service_method_version": NATIVE_SERVICE_METHOD_VERSION,
            "native_service_roots": [
                {
                    "pid": proof.identity.pid,
                    "created_at": proof.identity.created_at,
                    "source": proof.source.value,
                    "executable_basename": Path(proof.executable).name,
                    "scope_digest": hashlib.sha256(os.fsencode(proof.scope)).hexdigest(),
                    "observed": identity in self._ledger._details,
                }
                for identity, proof in sorted(self._native_services.items())
            ],
            "native_service_roots_observed": bool(self._native_services)
            and all(identity in self._ledger._details for identity in self._native_services),
            "service_identities": [
                {"pid": pid, "created_at": created} for pid, created in sorted(self._service_identities)
            ],
            "service_identity_observed": bool(self._service_identities)
            and all(identity in self._ledger._details for identity in self._service_identities),
            "service_pid_unavailable": sorted(self._service_pid_unavailable),
            "native_controller_excluded": None
            if self._native_controller is None
            else (
                (self._native_controller.pid, self._native_controller.created_at) not in self._known
                and (self._native_controller.pid, self._native_controller.created_at) not in self._ledger._details
            ),
            "unverified_processes": observation_count,
            "cleanup_unverified_processes": cleanup_count,
            "children_exit_races": self._children_exit_races,
            "children_exit_reconciled": self._children_exit_reconciled,
            "children_exit_unreconciled": self._children_exit_races - self._children_exit_reconciled,
            "child_lineage_adoptions": copy.deepcopy(self._child_lineage_adoptions),
            "child_lineage_adoptions_dropped": self._child_lineage_adoptions_dropped,
            "discovery_uid_stats": dict(self._discovery_uid_stats),
            "discovery_ownership_stats": dict(self._discovery_ownership_stats),
            "discovery_clock_boundary_stable": self._discovery_clock_boundary_stable,
            "clock_boundary_fault_latched": self._clock_fault_latched,
            "cleanup_uncertain_identities": [
                {"pid": pid, "created_at": created, "reason": reason}
                for (pid, created), reason in sorted(self._cleanup_uncertain.items())
            ],
            "pruned_known_identities": [
                {"pid": pid, "created_at": created, "reason": reason}
                for (pid, created), reason in sorted(self._pruned_known.items())
            ],
            "pruned_known_identities_dropped": self._pruned_known_dropped,
            "discovery_root_created_at": _positive_time_value(self._ledger.root_identity[1]),
            "discovery_end_fences": [item.as_dict() for item in self._discovery_end_fences],
            "discovery_end_fences_dropped": self._discovery_end_fences_dropped,
            "discovery_pid_unresolved_counts": dict(sorted(self._discovery_pid_unresolved_counts.items())),
            "discovery_barrier_epoch": self._discovery_barrier_epoch,
            "discovery_finalized": self._discovery_finalized,
            "discovery_late_probes": self._discovery_late_probes,
        }


def sample_plan(arms: list[str], tasks: list[str], samples: int):
    if not arms or not tasks or samples < 1:
        raise ValueError("At least one arm, task, and sample is required")
    for sample in range(samples):
        shift = sample % len(arms)
        order = arms[shift:] + arms[:shift]
        for task in tasks:
            for position, arm in enumerate(order):
                yield sample, task, arm, position, order


def summarize_resources(records: list[dict], *, provenance_verified: bool = False) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        groups.setdefault((record["task"], record["arm"]), []).append(record)
    result = []
    for (task, arm), items in sorted(groups.items()):
        correct = [item for item in items if item["ok"]]
        eligible = [
            item
            for item in correct
            if item.get("resource_ok", True) and provenance_verified and item.get("native_verified") is not False
        ]
        metrics = {}
        for name in METRICS:
            values = [item.get("resources", {}).get(name) for item in eligible]
            available = [value for value in values if value is not None]
            metrics[name] = {
                "count": len(available),
                "median": statistics.median(available) if available else None,
                "max": max(available) if available else None,
            }
        result.append(
            {
                "task": task,
                "arm": arm,
                "runs": len(items),
                "successes": len(correct),
                "failures": len(items) - len(correct),
                "all_correct": len(correct) == len(items),
                "resource_eligible": len(eligible),
                "provenance_verified": provenance_verified,
                "metrics": metrics,
                "errors": [item.get("error", "") for item in items if not item["ok"]],
            }
        )
    return result


def source_manifest() -> dict:
    from .resource_provenance import application_digest

    engine_pin = configured_engine_pin()
    if engine_pin is not None:
        engine_pin.refresh()
    digest = hashlib.sha256()
    for path in sorted((ROOT / "benchmarks" / "interactive").rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or path.suffix not in {".py", ".json"} or "results" in relative.parts:
            continue
        digest.update(relative.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    harness_digest = digest.hexdigest()
    app_digest = application_digest(ROOT / "src" / "openbrowser")
    configuration = hashlib.sha256()
    for name in ("pyproject.toml", "uv.lock"):
        path = ROOT / name
        if path.is_file():
            configuration.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    source_digest = hashlib.sha256((harness_digest + app_digest + configuration.hexdigest()).encode()).hexdigest()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    return {
        "source_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "source_digest": source_digest,
        "harness_digest": harness_digest,
        "expected_app_digest": app_digest,
        "configuration_digest": configuration.hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "psutil": psutil.__version__,
        "mcp_transport": os.environ.get("OPENBROWSER_MCP_TRANSPORT", "package default"),
        "method": "fresh worker plus owned descendants, through native runner cleanup",
        "sampler_method_version": SAMPLER_METHOD_VERSION,
        "engine_pin": engine_pin.public_proof() if engine_pin is not None else None,
        "measurement_method": MEASUREMENT_METHOD,
        "limitations": [
            "Includes common Python worker and task-driver overhead.",
            "Summed RSS can double-count shared pages.",
            "Sampling can miss short-lived processes and final CPU increments.",
            "Orphan discovery excludes PID 0. On POSIX, it also excludes positively foreign effective UIDs. "
            "Known ancestry is sampled across UIDs. A same-UID candidate with a complete live identity strictly "
            "older than the cohort root and no known parent is skipped as pre-existing. Unknown or ambiguous "
            "ownership remains unverified.",
            "Authoritative NoSuchProcess and ZombieProcess read errors are expected exits. An AccessDenied "
            "memory_info read may be proved by one same-identity memory_info verification; only NoSuchProcess or "
            "ZombieProcess from that verification is an exit. Other read failures require the immediate identity "
            "fence; access failures on a live identity remain fatal.",
            "Child footprint is null when unsupported or unavailable.",
            "Resource-instrumented wall time is not a latency benchmark.",
        ],
    }


def binding_snapshot(arms: list[str]) -> dict:
    from .resource_provenance import bind_console_entry

    if not any(name.startswith("openbrowser") for name in arms):
        return {"verified": True, "reason": "openbrowser_not_selected"}
    binary = os.environ.get("OPENBROWSER_BIN")
    if not binary:
        return {"verified": False, "reason": "entry_not_configured"}
    from .adapters.openbrowser import _env
    from .run_benchmark import make_context

    with tempfile.TemporaryDirectory(prefix="ob-resource-binding-") as directory:
        context = make_context("provenance", "openbrowser-fast", 0, "http://127.0.0.1:0", Path(directory))
        return bind_console_entry(binary, ROOT / "src" / "openbrowser", env=_env(context), cwd=ROOT)


def arm_versions(arms: list[str]) -> dict:
    from .run_benchmark import make_arm

    versions = {}
    for name in arms:
        try:
            arm = make_arm(name)
            binary = arm.binary
            command = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15, check=False)
            versions[name] = {"version": command.stdout.strip() if command.returncode == 0 else None}
        except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired) as error:
            versions[name] = {"version": None, "error": type(error).__name__}
    return versions


def run_worker(task: str, arm: str, sample: int, workdir: Path, output: Path) -> None:
    from .run_benchmark import run_one

    native_cells = [
        entry.strip() for entry in os.environ.get("OPENBROWSER_BENCH_NATIVE_CELLS", "").split(",") if entry.strip()
    ]
    keep = f"{arm}:{task}" in native_cells
    record = run_one(task, arm, sample, workdir, keep, record_binary_version=False)
    if keep:
        preflight_path = os.environ.get("OPENBROWSER_NATIVE_PREFLIGHT")
        if preflight_path:
            preflight = json.loads(Path(preflight_path).read_text()).get(task)
            if preflight:
                record["native_preflight"] = preflight
    output.write_text(json.dumps(record) + "\n")


def finalize_resource_capture(sampler: ProcessTreeSampler | None) -> None:
    """Run the explicit final sample and end-fenced discovery barrier."""
    if sampler is None:
        return
    set_phase = getattr(sampler, "set_capture_phase", None)
    if callable(set_phase):
        set_phase("final")
    sampler.sample(phase="final")
    probe = getattr(sampler, "record_discovery_end_fences", None)
    if callable(probe):
        probe()


def observation_integrity_ok(resources: dict, cleanup: dict) -> bool:
    """Return whether the sampler accounting and cleanup are trustworthy.

    Independent of the task outcome and of whether a browser process was
    observed: a comparator that cannot complete a task still produces a valid
    observation record unless these integrity fields fail.
    """
    method_version = resources.get("sampler_method_version")
    races = resources.get("children_exit_races")
    reconciled = resources.get("children_exit_reconciled")
    unreconciled = resources.get("children_exit_unreconciled")
    peak = resources.get("peak_tree_rss_bytes")
    fatal = resources.get("fatal_read_errors")
    unverified = resources.get("unverified_processes")
    cleanup_unverified = resources.get("cleanup_unverified_processes")
    reconciliation_ok = (
        type(method_version) is int
        and method_version == SAMPLER_METHOD_VERSION
        and type(races) is int
        and type(reconciled) is int
        and type(unreconciled) is int
        and races >= 0
        and reconciled >= 0
        and unreconciled == races - reconciled
        and unreconciled == 0
    )
    resource_counts_ok = (
        type(peak) is int
        and peak >= 0
        and type(fatal) is int
        and fatal == 0
        and type(unverified) is int
        and unverified == 0
        and type(cleanup_unverified) is int
        and cleanup_unverified == 0
    )
    return bool(
        resource_counts_ok and reconciliation_ok and isinstance(cleanup, dict) and cleanup.get("verified") is True
    )


def observation_ok(resources: dict, cleanup: dict, *, require_browser: bool = True) -> bool:
    """Return whether the resource observation is comparable and cleanup is verified.

    Chrome-family rows require an observed browser main process. A validated v4 lightweight row instead proves the
    absence of a browser and requires only the measured child process tree (the CLI invocation or the MCP server).
    """
    child_count = resources.get("observed_child_processes")
    browser_count = resources.get("observed_browser_during_native_run")
    if require_browser:
        browser_ok = type(browser_count) is int and browser_count > 0
    else:
        browser_ok = type(browser_count) is int and browser_count == 0
    return bool(
        observation_integrity_ok(resources, cleanup) and type(child_count) is int and child_count > 0 and browser_ok
    )


def _record_lightweight_engine(record: dict, arm: str) -> bool:
    """Return whether one worker row carries a validated v4 lightweight receipt for its arm."""
    from .native_provenance import (
        ENGINE_LIGHTWEIGHT,
        SCHEMA_V4,
        NativeProvenanceError,
        validate_receipt,
    )

    expected_surface = {
        "openbrowser-fast": "cli",
        "openbrowser-mcp-fast": "mcp",
    }.get(arm)
    if expected_surface is None:
        return False

    def valid_lightweight(receipt: object) -> bool:
        if not isinstance(receipt, dict):
            return False
        try:
            validated = validate_receipt(receipt, declared_native=True)
        except NativeProvenanceError:
            return False
        return bool(
            validated.get("schema") == SCHEMA_V4
            and validated.get("engine") == ENGINE_LIGHTWEIGHT
            and validated.get("surface") == expected_surface
        )

    reported = record.get("reported")
    receipt = reported.get("_native_runtime") if isinstance(reported, dict) else None
    if not valid_lightweight(receipt):
        return False
    roles = record.get("native_invocation_roles")
    invocations = record.get("native_receipts")
    if roles is not None and (not isinstance(roles, list) or not all(isinstance(role, str) and role for role in roles)):
        return False
    if invocations is not None:
        if not isinstance(invocations, list) or not invocations:
            return False
        if not isinstance(roles, list) or len(roles) != len(invocations):
            return False
        last_receipt = None
        for role, entry in zip(roles, invocations, strict=True):
            if not isinstance(entry, dict) or entry.get("role") != role:
                return False
            invocation_receipt = entry.get("receipt")
            if not valid_lightweight(invocation_receipt):
                return False
            last_receipt = invocation_receipt
        if last_receipt != receipt:
            return False
    elif isinstance(roles, list) and len(roles) > 1:
        return False
    return True


def observation_valid(
    record: dict,
    *,
    worker_record_read: bool,
    supervision_failed: bool,
    resources: dict,
    cleanup: dict,
) -> bool:
    """Return whether one sample record is a trustworthy observation.

    A task failure (adapter capability error or oracle miss) keeps the
    observation valid: it is a benchmark result. A missing worker record, a
    supervision failure or timeout, an unavailable adapter, an adapter crash,
    or a sampler integrity failure invalidates the observation and the lane.
    """
    if not worker_record_read or supervision_failed:
        return False
    if record.get("unavailable") is True:
        return False
    if str(record.get("error") or "").startswith("adapter crashed:"):
        return False
    return observation_integrity_ok(resources, cleanup)


def cleanup_owned(sampler: ProcessTreeSampler, *, interval: float = 0.02, timeout: float = 4.0) -> dict:
    started = time.monotonic()
    deadline = started + timeout
    terminate_sent: set[tuple[int, float]] = set()
    kill_sent: set[tuple[int, float]] = set()
    errors = []

    def cleanup_uncertainty() -> int:
        result = sampler.result()
        value = result.get("cleanup_unverified_processes")
        if value is None:
            value = result.get("unverified_processes", 0)
        return int(value)

    # Measure any recovered orphan before cleanup may signal it. A final-sample
    # children-exit race can leave reconciliation debt, and a discovery scan here
    # would otherwise adopt and reconcile the orphan before any reading recorded it.
    sampler.sample(phase="cleanup")
    live = sampler.live_processes(phase="cleanup")
    initial = len(live)
    uncertain_identities: set[tuple[int, float]] = set()

    def mark_uncertain(identity: tuple[int, float], state: str) -> None:
        sampler.mark_cleanup_uncertain(identity, state)
        uncertain_identities.add(identity)
        if len(errors) < 64:
            errors.append(state)

    while live or cleanup_uncertainty():
        now = time.monotonic()
        for identity in live:
            if identity in uncertain_identities:
                continue
            if identity not in terminate_sent:
                process, state = sampler.revalidate_identity(identity)
                if state != "match":
                    if state != "gone":
                        mark_uncertain(identity, state)
                    continue
                terminate_sent.add(identity)
                try:
                    process.terminate()
                except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
                    if _exit_error_for_pid(error, identity[0]):
                        continue
                    mark_uncertain(identity, f"terminate_error:{type(error).__name__}")
                    continue
                except psutil.Error as error:
                    mark_uncertain(identity, f"terminate_error:{type(error).__name__}")
                    continue
            if now >= started + timeout / 2 and identity not in kill_sent:
                process, state = sampler.revalidate_identity(identity)
                if state != "match":
                    if state != "gone":
                        mark_uncertain(identity, state)
                    continue
                kill_sent.add(identity)
                try:
                    process.kill()
                except (psutil.NoSuchProcess, psutil.ZombieProcess) as error:
                    if _exit_error_for_pid(error, identity[0]):
                        continue
                    mark_uncertain(identity, f"kill_error:{type(error).__name__}")
                    continue
                except psutil.Error as error:
                    mark_uncertain(identity, f"kill_error:{type(error).__name__}")
        sampler.sample(phase="cleanup")
        live = sampler.live_processes(phase="cleanup")
        remaining = deadline - time.monotonic()
        if not live and not cleanup_uncertainty():
            break
        if remaining <= 0:
            break
        time.sleep(min(interval, remaining))
    sampler.sample(phase="cleanup")
    live = sampler.live_processes(phase="cleanup")
    uncertain = cleanup_uncertainty()
    return {
        "initial_leftovers": initial,
        "remaining": [{"pid": pid, "created_at": created} for pid, created in sorted(live)],
        "unverified_processes": uncertain,
        "errors": errors,
        "verified": not live and uncertain == 0 and not errors,
        "scope": "observed_identity_fenced_cohort",
    }


def worker_diagnostics(root: Path) -> dict:
    result = {}
    for name in ("stdout", "stderr"):
        path = root / f"{name}.log"
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                handle.seek(max(0, size - 4096))
                tail = handle.read(4096).decode(errors="replace")
            tail = tail.replace(str(ROOT), "working copy").replace(str(Path.home()), "$HOME")
            tail = re.sub(r"\.worktrees[/\\][^/\\\s]+", "working copy", tail)
            result[name] = {"bytes": size, "tail": tail}
        except OSError as error:
            result[name] = {"error": type(error).__name__}
    return result


def worker_command(root: Path, task: str, arm: str, sample: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        MODULE,
        "--worker",
        "--task",
        task,
        "--arm",
        arm,
        "--sample",
        str(sample),
        "--workdir",
        str(root),
        "--worker-output",
        str(root / "record.json"),
    ]


def run_sample(
    task: str,
    arm: str,
    sample: int,
    *,
    workdir: Path,
    interval: float,
    worker_timeout: float,
    native_cells: list[tuple[str, str]] | None = None,
) -> dict:
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    # Playwright's CLI daemon refuses socket directories over 84 bytes, so the transient sample root
    # stays short even when the operator's workdir is deep.
    sample_root = workdir if len(str(workdir)) <= 24 else Path("/tmp")
    with tempfile.TemporaryDirectory(prefix=SAMPLE_PREFIX, dir=sample_root) as directory:
        root = Path(directory)
        destination = root / "record.json"
        command = worker_command(root, task, arm, sample)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src")])
        env["OPENBROWSER_BENCH_NATIVE_CELLS"] = ",".join(f"{arm}:{task}" for arm, task in (native_cells or []))
        worker = None
        sampler = None
        watcher = None
        timed_out = False
        failure = None
        cleanup = {
            "verified": False,
            "initial_leftovers": 0,
            "remaining": [],
            "unverified_processes": 0,
            "errors": [],
        }
        started = time.monotonic()
        with (root / "stdout.log").open("w") as stdout, (root / "stderr.log").open("w") as stderr:
            try:
                worker = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, start_new_session=os.name != "nt"
                )
                engine_rule = engine_process_rule(arm)
                if engine_rule is None:
                    sampler = ProcessTreeSampler(worker.pid, ownership_marker=str(root))
                else:
                    sampler = ProcessTreeSampler(worker.pid, ownership_marker=str(root), engine_rule=engine_rule)
                if hasattr(sampler, "_process"):
                    watcher = DirectChildWatcher(
                        worker.pid,
                        process_factory=sampler._process,
                        footprint_reader=getattr(sampler, "_footprint", None),
                        engine_rule=engine_rule,
                    )
                    watcher.start()
                sampler.sample()
                while worker.poll() is None:
                    remaining = worker_timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        timed_out = True
                        worker.kill()
                        break
                    time.sleep(min(interval, remaining))
                    sampler.sample()
                worker.wait(timeout=5)
            except Exception as error:
                failure = type(error).__name__
            finally:
                try:
                    if worker is not None and worker.poll() is None:
                        worker.kill()
                        worker.wait(timeout=5)
                    if watcher is not None:
                        watcher.stop()
                        observe_children = (
                            getattr(sampler, "observe_direct_children", None) if sampler is not None else None
                        )
                        if callable(observe_children):
                            observe_children(watcher.drain())
                    if sampler is not None:
                        try:
                            finalize_resource_capture(sampler)
                        except Exception as error:
                            if failure is None:
                                failure = type(error).__name__
                        cleanup = cleanup_owned(sampler, interval=interval)
                    elif worker is not None:
                        cleanup = {
                            "verified": False,
                            "initial_leftovers": 0,
                            "remaining": [],
                            "unverified_processes": 0,
                            "errors": ["sampler_unavailable"],
                        }
                    else:
                        cleanup = {
                            "verified": False,
                            "initial_leftovers": 0,
                            "remaining": [],
                            "unverified_processes": 0,
                            "errors": ["worker_unavailable"],
                        }
                except Exception as error:
                    cleanup = {
                        "verified": False,
                        "initial_leftovers": 0,
                        "remaining": [],
                        "unverified_processes": 0,
                        "errors": [type(error).__name__],
                    }
            elapsed = time.monotonic() - started
        worker_record_read = False
        try:
            record = json.loads(destination.read_text())
            if not isinstance(record, dict) or record.get("task") != task or record.get("arm") != arm:
                raise ValueError("Worker returned a different task or arm")
            worker_record_read = True
        except (OSError, ValueError) as error:
            record = {
                "task": task,
                "arm": arm,
                "sample": sample,
                "ok": False,
                "oracle_ok": False,
                "adapter_ok": False,
                "error": f"Worker record unavailable: {type(error).__name__}",
            }
        if failure or timed_out or worker is None or worker.returncode != 0:
            record["ok"] = False
            record["error"] = (
                f"Parent supervision failed: {failure}"
                if failure
                else "Worker exceeded its deadline"
                if timed_out
                else f"Worker exited with code {worker.returncode if worker else 'unavailable'}"
            )
        spec_files = sorted(root.glob("c-*/native-spec.json"))
        if len(spec_files) == 1:
            from .adapters.native_spec import NativeSpecError, verify_spec_file

            try:
                record["native_spec_file"] = verify_spec_file(spec_files[0])
            except (OSError, ValueError, NativeSpecError) as error:
                record["native_spec_file"] = {"verified": False, "error": type(error).__name__}
        elif len(spec_files) > 1:
            record["native_spec_file"] = {"verified": False, "error": "multiple_spec_files"}
        resources = sampler.result() if sampler is not None else {}
        lightweight = _record_lightweight_engine(record, arm)
        record.update(
            {
                "resources": resources,
                "resource_window_seconds": elapsed,
                "resource_ok": observation_ok(resources, cleanup, require_browser=not lightweight),
                "observation_valid": observation_valid(
                    record,
                    worker_record_read=worker_record_read,
                    supervision_failed=bool(failure) or timed_out or worker is None or worker.returncode != 0,
                    resources=resources,
                    cleanup=cleanup,
                ),
                "cleanup": cleanup,
                "diagnostics": worker_diagnostics(root),
                "worker_timed_out": timed_out,
                "sampling_interval_seconds": interval,
            }
        )
        return record


def parse_native_cells(values: str | None) -> list[tuple[str, str]]:
    """Parse a comma-separated arm:task list into native-declared cells."""
    if not values:
        return []
    cells: list[tuple[str, str]] = []
    for item in values.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"native cell must be arm:task, got {item!r}")
        arm, task = (part.strip() for part in item.split(":", 1))
        if not arm or not task:
            raise ValueError(f"native cell must be arm:task, got {item!r}")
        cell = (arm, task)
        if cell not in cells:
            cells.append(cell)
    if not cells:
        raise ValueError(f"native cells contained no arm:task entries: {values!r}")
    return cells


def native_lane_argument_error(
    args,
    native_cells: list[tuple[str, str]],
    *,
    cell_templates: dict[str, str] | None,
    invocation_templates: dict[str, dict[str, str]] | None,
    require_binary: bool,
) -> str | None:
    """Return the first missing native-lane pin, or None when the lane is complete."""
    if not native_cells:
        return None
    if require_binary and not getattr(args, "native_binary_sha256", None):
        return "native cells require --native-binary-sha256 from the verified installed entry"
    if not (
        cell_templates
        or invocation_templates
        or getattr(args, "native_program_template_sha256", None)
        or getattr(args, "native_program_sha256", None)
    ):
        return "native cells require --native-program-template-sha256 or --native-cell-program-template"
    if not getattr(args, "native_recognizer_version", None):
        return "native cells require --native-recognizer-version from the frozen engine"
    return None


def parse_cell_templates(values: list[str] | None) -> dict[str, str]:
    """Parse repeatable ARM:TASK:SHA256 pins into a cell map."""
    pins: dict[str, str] = {}
    for raw in values or []:
        parts = raw.split(":", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"cell template pin must be ARM:TASK:SHA256, got {raw!r}")
        arm, task, digest = (part.strip() for part in parts)
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"cell template pin digest must be 64 lowercase hex characters: {raw!r}")
        pins[f"{arm}:{task}"] = digest
    return pins


def parse_invocation_argv_pins(values: list[str] | None) -> dict[str, dict[str, str]]:
    """Parse repeatable ARM:TASK:ROLE:SHA256 effective-argv pins into an ordered per-cell role map."""
    pins: dict[str, dict[str, str]] = {}
    for raw in values or []:
        parts = raw.split(":", 3)
        if len(parts) != 4 or not all(parts):
            raise ValueError(f"invocation argv pin must be ARM:TASK:ROLE:SHA256, got {raw!r}")
        arm, task, role, digest = (part.strip() for part in parts)
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"invocation argv pin digest must be 64 lowercase hex characters: {raw!r}")
        pins.setdefault(f"{arm}:{task}", {})[role] = digest
    return pins


def parse_invocation_templates(values: list[str] | None) -> dict[str, dict[str, str]]:
    """Parse repeatable ARM:TASK:ROLE:SHA256 pins into an ordered per-cell role map."""
    pins: dict[str, dict[str, str]] = {}
    for raw in values or []:
        parts = raw.split(":", 3)
        if len(parts) != 4 or not all(parts):
            raise ValueError(f"invocation pin must be ARM:TASK:ROLE:SHA256, got {raw!r}")
        arm, task, role, digest = (part.strip() for part in parts)
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"invocation pin digest must be 64 lowercase hex characters: {raw!r}")
        pins.setdefault(f"{arm}:{task}", {})[role] = digest
    return pins


def apply_native_gate(
    records: list[dict],
    native_cells: list[tuple[str, str]],
    *,
    expected_binary_sha256: str | None = None,
    expected_program_sha256: str | None = None,
    expected_program_template_sha256: str | None = None,
    expected_cell_program_templates: dict[str, str] | None = None,
    expected_invocation_templates: dict[str, dict[str, str]] | None = None,
    expected_invocation_argv: dict[str, dict[str, str]] | None = None,
    expected_recognizer_version: str | None = None,
    expected_spec_sha256: str | None = None,
    require_browser_identity: bool = False,
    required_transport: str | None = None,
    allow_missing_argv_pins: bool = False,
) -> dict:
    """Fail closed when a native-declared cell lacks a valid native receipt.

    Rows outside the declared cells stay Python and keep no native claim. Every row inside a
    declared cell must carry a valid receipt proving native execution, bound to one installed
    binary hash, before the cell can support a native claim.
    """
    from .native_provenance import (
        ENGINE_LIGHTWEIGHT,
        SCHEMA_V2,
        SCHEMA_V3,
        SCHEMA_V4,
        NativeProvenanceError,
        attach_receipt,
        canonical_program_template_sha256,
        is_hex64,
        validate_invocation_receipts,
    )

    declared = list(dict.fromkeys(native_cells))
    if not declared:
        return {"declared": False, "verified": True, "cells": [], "rows": 0, "failures": []}
    targets = set(declared)
    failures: list[dict] = []
    binary_hashes: set[str] = set()
    program_hashes: set[str] = set()
    rows = 0
    for record in records:
        required = (record.get("arm"), record.get("task")) in targets
        record["native_required"] = required
        if not required:
            record["native_verified"] = None
            continue
        rows += 1
        reported = record.get("reported")
        receipt = reported.get("_native_runtime") if isinstance(reported, dict) else None
        try:
            if not isinstance(receipt, dict):
                raise NativeProvenanceError("missing _native_runtime receipt")
            attach_receipt(record, receipt, declared_native=True)
            provenance = record["native_runtime"]
            arm_name = str(record.get("arm"))
            is_lightweight = provenance.get("schema") == SCHEMA_V4
            if is_lightweight:
                expected_surface = {
                    "openbrowser-fast": "cli",
                    "openbrowser-mcp-fast": "mcp",
                }.get(arm_name)
                if expected_surface is None:
                    raise NativeProvenanceError("v4 lightweight receipts are only valid for the fast OpenBrowser arms")
                if provenance.get("engine") != ENGINE_LIGHTWEIGHT:
                    raise NativeProvenanceError("v4 receipt does not declare the lightweight engine")
                if provenance.get("surface") != expected_surface:
                    raise NativeProvenanceError(
                        f"v4 receipt surface {provenance.get('surface')!r} does not match {expected_surface!r}"
                    )
            else:
                if require_browser_identity and provenance.get("browser_identity") is None:
                    raise NativeProvenanceError("native row lacks the browser identity block")
                if required_transport is not None:
                    identity = provenance.get("browser_identity")
                    if not isinstance(identity, dict) or identity.get("transport") != required_transport:
                        raise NativeProvenanceError(f"native row transport must be {required_transport}")
            if expected_recognizer_version is not None and (
                provenance["recognizer_version"] != expected_recognizer_version
            ):
                raise NativeProvenanceError("recognizer version does not match the pinned engine")
            if expected_binary_sha256 is not None and provenance["binary_sha256"] != expected_binary_sha256:
                raise NativeProvenanceError("receipt binary_sha256 does not match the bound installed entry")
            if expected_program_sha256 is not None and provenance["action_program_sha256"] != expected_program_sha256:
                raise NativeProvenanceError("action program hash does not match the pinned program")
            if arm_name == "openbrowser-mcp-fast":
                if provenance.get("schema") not in (SCHEMA_V3, SCHEMA_V4):
                    raise NativeProvenanceError("MCP arm row must carry a v3 or v4 surface-mcp receipt")
            elif arm_name == "openbrowser-fast":
                if provenance.get("schema") not in (SCHEMA_V2, SCHEMA_V4):
                    raise NativeProvenanceError("CLI arm row must carry a v2 or v4 receipt")
            template = provenance.get("action_program_template_sha256") or canonical_program_template_sha256(
                provenance["action_program"]
            )
            if expected_program_template_sha256 is not None and template != expected_program_template_sha256:
                raise NativeProvenanceError("action program template hash does not match the pre-registered program")
            cell = f"{record.get('arm')}:{record.get('task')}"
            invocation_pins = (expected_invocation_templates or {}).get(cell)
            if str(record.get("task")) == "auth" and (not invocation_pins or len(invocation_pins) < 2):
                raise NativeProvenanceError(f"cell {cell} auth requires at least two per-role pins")
            raw_roles = record.get("native_invocation_roles")
            if raw_roles is None:
                roles: list[str] = []
            elif isinstance(raw_roles, list) and all(isinstance(role, str) and role for role in raw_roles):
                roles = raw_roles
            else:
                raise NativeProvenanceError("native_invocation_roles must be a list of non-empty role names")
            raw_invocations = record.get("native_receipts")
            if raw_invocations is not None:
                if not isinstance(raw_invocations, list) or not raw_invocations:
                    raise NativeProvenanceError(f"cell {cell} has no native invocation receipts")
                if roles and len(roles) != len(raw_invocations):
                    raise NativeProvenanceError(f"cell {cell} invocation roles do not match its receipts")
                observed_roles: list[str] = []
                for index, entry in enumerate(raw_invocations):
                    if not isinstance(entry, dict):
                        raise NativeProvenanceError(f"cell {cell} native receipt {index} must be an object")
                    entry_role = entry.get("role")
                    if not isinstance(entry_role, str) or not entry_role:
                        raise NativeProvenanceError(f"cell {cell} native receipt {index} has no role")
                    if roles and entry_role != roles[index]:
                        raise NativeProvenanceError(
                            f"cell {cell} native receipt {index} role does not match its sequence"
                        )
                    observed_roles.append(entry_role)
                if not roles:
                    roles = observed_roles
            if len(roles) > 1 and not invocation_pins:
                raise NativeProvenanceError(f"cell {cell} has {len(roles)} invocations but no per-role pins")
            cell_argv_pins = (expected_invocation_argv or {}).get(cell)
            if is_lightweight and cell_argv_pins:
                raise NativeProvenanceError(f"v4 lightweight cell {cell} cannot use launch argv pins")
            if invocation_pins and not allow_missing_argv_pins and not is_lightweight and not cell_argv_pins:
                raise NativeProvenanceError(f"cell {cell} has per-role pins but no per-role launch argv pins")
            if expected_cell_program_templates is not None and not invocation_pins:
                pinned = expected_cell_program_templates.get(cell)
                if pinned is None:
                    raise NativeProvenanceError(f"cell {cell} has no pinned program template")
                if template != pinned:
                    raise NativeProvenanceError(f"action program template hash does not match the cell pin for {cell}")
            single_role_argv = cell_argv_pins
            if single_role_argv and not invocation_pins and not allow_missing_argv_pins and not is_lightweight:
                launch = provenance.get("effective_launch") or {}
                role_pin = single_role_argv.get("execute") or next(iter(single_role_argv.values()))
                if launch.get("argv_template_sha256") != role_pin:
                    raise NativeProvenanceError(f"cell {cell} effective argv template does not match its pin")
            emitted = record.get("native_spec")
            if not isinstance(emitted, dict):
                raise NativeProvenanceError("native row lacks the emitted launch spec hash")
            emitted_sha = emitted.get("sha256")
            if not is_hex64(emitted_sha):
                raise NativeProvenanceError("emitted launch spec hash must be 64 lowercase hex characters")
            if provenance["spec_sha256"] != emitted_sha:
                raise NativeProvenanceError("receipt spec hash does not match the emitted launch spec")
            if expected_spec_sha256 is not None and provenance["spec_sha256"] != expected_spec_sha256:
                raise NativeProvenanceError("launch spec hash does not match the pinned spec")
            if invocation_pins:
                if is_lightweight:
                    phases = validate_invocation_receipts(
                        record.get("native_receipts") or [],
                        expected_templates=invocation_pins,
                        expected_binary_sha256=expected_binary_sha256,
                        expected_recognizer_version=expected_recognizer_version,
                        allow_lightweight=True,
                        expected_surface=expected_surface,
                    )
                else:
                    phases = validate_invocation_receipts(
                        record.get("native_receipts") or [],
                        expected_templates=invocation_pins,
                        expected_binary_sha256=expected_binary_sha256,
                        expected_recognizer_version=expected_recognizer_version,
                        expected_argv_sha256=cell_argv_pins,
                        require_distinct_identities=True,
                    )
                record["native_invocation_phases"] = phases
            if is_lightweight and raw_invocations is not None:
                last_entry = raw_invocations[-1]
                if not isinstance(last_entry, dict) or last_entry.get("receipt") != receipt:
                    raise NativeProvenanceError(f"cell {cell} reported receipt does not match its last invocation")
            spec_file = record.get("native_spec_file")
            if not isinstance(spec_file, dict) or spec_file.get("verified") is not True:
                raise NativeProvenanceError("native row does not prove the emitted launch spec file")
            if spec_file.get("sha256") != emitted_sha:
                raise NativeProvenanceError("emitted launch spec file does not match the row spec hash")
            resources = record.get("resources")
            if (
                not is_lightweight
                and isinstance(resources, dict)
                and resources.get("service_identity_observed") is not True
            ):
                raise NativeProvenanceError("native row does not prove the session service identity was sampled")
            binary_hashes.add(provenance["binary_sha256"])
            program_hashes.add(provenance["action_program_sha256"])
            record["native_verified"] = True
        except NativeProvenanceError as error:
            record["native_verified"] = False
            record["native_error"] = str(error)
            failures.append(
                {
                    "task": record.get("task"),
                    "arm": record.get("arm"),
                    "sample": record.get("sample"),
                    "error": str(error),
                }
            )
    for arm, task in declared:
        if not any(record.get("arm") == arm and record.get("task") == task for record in records):
            failures.append({"task": task, "arm": arm, "error": "native cell produced no rows"})
    for cell in sorted((expected_invocation_argv or {}).keys()):
        has_invocation = cell in (expected_invocation_templates or {})
        has_cell = cell in (expected_cell_program_templates or {})
        if not (has_invocation or has_cell):
            failures.append({"error": f"launch argv pins for {cell} have no matching program template pins"})
    if len(binary_hashes) > 1:
        failures.append({"error": "native rows span multiple binary hashes"})
    return {
        "declared": True,
        "verified": bool(rows) and not failures,
        "cells": [f"{arm}:{task}" for arm, task in declared],
        "rows": rows,
        "failures": failures[:64],
        "binary_sha256": next(iter(binary_hashes)) if len(binary_hashes) == 1 else None,
        "program_sha256s": sorted(program_hashes),
        "expected_binary_sha256": expected_binary_sha256,
        "expected_program_sha256": expected_program_sha256,
        "expected_program_template_sha256": expected_program_template_sha256,
        "expected_cell_program_templates": dict(sorted((expected_cell_program_templates or {}).items())),
        "expected_invocation_templates": {
            cell: dict(roles) for cell, roles in sorted((expected_invocation_templates or {}).items())
        },
        "expected_invocation_argv": {
            cell: dict(roles) for cell, roles in sorted((expected_invocation_argv or {}).items())
        },
        "expected_recognizer_version": expected_recognizer_version,
        "expected_spec_sha256": expected_spec_sha256,
        "require_browser_identity": require_browser_identity,
        "required_transport": required_transport,
    }


def run_lane(
    arms: list[str],
    tasks: list[str],
    samples: int,
    output: Path,
    *,
    workdir: Path,
    interval: float,
    worker_timeout: float,
    native_cells: list[tuple[str, str]] | None = None,
    native_program_sha256: str | None = None,
    native_program_template_sha256: str | None = None,
    native_cell_program_templates: dict[str, str] | None = None,
    native_invocation_program_templates: dict[str, dict[str, str]] | None = None,
    native_invocation_argv: dict[str, dict[str, str]] | None = None,
    native_recognizer_version: str | None = None,
    require_browser_identity: bool = False,
    required_transport: str | None = None,
    native_spec_sha256: str | None = None,
    gate_out: dict | None = None,
    warmups: int = 0,
) -> list[dict]:
    if type(warmups) is not int or warmups < 0:
        raise ValueError("warmups must be a nonnegative integer")
    records = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        before_source = source_manifest()
        before_binding = binding_snapshot(arms)
        expected_observations = len(arms) * len(tasks) * samples
        metadata = {
            "record_type": "run",
            **before_source,
            "binding_before": before_binding,
            "conclusion_policy": "Samples are provisional until the end record verifies unchanged source and binding.",
            "arms": arms,
            "tasks": tasks,
            "samples": samples,
            "warmups": warmups,
            "expected_observations": expected_observations,
            "interval_seconds": interval,
            "worker_timeout_seconds": worker_timeout,
            "arm_versions": arm_versions(arms),
            "native_cells": [f"{arm}:{task}" for arm, task in (native_cells or [])],
            "native_program_sha256": native_program_sha256,
            "native_program_template_sha256": native_program_template_sha256,
            "native_cell_program_templates": dict(sorted((native_cell_program_templates or {}).items())),
            "native_invocation_program_templates": {
                cell: dict(roles) for cell, roles in sorted((native_invocation_program_templates or {}).items())
            },
            "native_invocation_argv": {
                cell: dict(roles) for cell, roles in sorted((native_invocation_argv or {}).items())
            },
            "native_recognizer_version": native_recognizer_version,
            "native_spec_sha256": native_spec_sha256,
            "require_browser_identity": require_browser_identity,
            "required_transport": required_transport,
        }
        handle.write(json.dumps(metadata) + "\n")
        handle.flush()
        aborted = False
        warmup_records: list[dict] = []
        expected_warmup_observations = len(arms) * len(tasks) * warmups

        def cleanup_record_verified(item: dict) -> bool:
            cleanup = item.get("cleanup")
            if not isinstance(cleanup, dict):
                return False
            remaining = cleanup.get("remaining")
            errors = cleanup.get("errors")
            unverified = cleanup.get("unverified_processes")
            return (
                cleanup.get("verified") is True
                and isinstance(remaining, list)
                and not remaining
                and type(unverified) is int
                and unverified == 0
                and isinstance(errors, list)
                and not errors
                and item.get("worker_timed_out") is False
            )

        def observation_record_valid(item: dict) -> bool:
            """Whether one record proves a trustworthy observation, task outcome aside.

            ``run_sample`` stamps ``observation_valid`` on every record it writes.
            Records without the flag (handcrafted fixtures or older streams) keep the
            pre-policy meaning: only a successful sample with comparable resources and
            verified cleanup counts as a valid observation.
            """
            flag = item.get("observation_valid")
            if flag is not None:
                return flag is True and cleanup_record_verified(item)
            return bool(
                item.get("ok") is True
                and item.get("resource_ok", True) is True
                and cleanup_record_verified(item)
            )

        if warmups:
            for warmup in range(warmups):
                for _sample, task, arm, position, order in sample_plan(arms, tasks, 1):
                    LOGGER.info("[warmup %s] %s %s", warmup + 1, task, arm)
                    try:
                        warmup_record = run_sample(
                            task,
                            arm,
                            1000 + warmup,
                            workdir=workdir,
                            interval=interval,
                            worker_timeout=worker_timeout,
                            native_cells=native_cells,
                        )
                    except Exception as error:
                        warmup_record = {
                            "task": task,
                            "arm": arm,
                            "sample": 1000 + warmup,
                            "ok": False,
                            "resource_ok": False,
                            "observation_valid": False,
                            "error": f"Warmup observation failed: {type(error).__name__}",
                            "resources": {},
                            "cleanup": {
                                "verified": False,
                                "remaining": [],
                                "unverified_processes": 0,
                                "errors": [type(error).__name__],
                            },
                        }
                    warmup_record.update(
                        {
                            "record_type": "warmup",
                            "warmup": warmup + 1,
                            "order": position,
                            "arm_order": order,
                            "provisional": True,
                            "binary_version": metadata["arm_versions"].get(arm, {}).get("version"),
                            "binary_version_source": "preflight",
                        }
                    )
                    warmup_records.append(warmup_record)
                    handle.write(json.dumps(warmup_record) + "\n")
                    handle.flush()
                    LOGGER.info(
                        "warmup %s %s %s correct=%s resource_ok=%s cleanup=%s",
                        warmup + 1,
                        task,
                        arm,
                        warmup_record.get("ok"),
                        warmup_record.get("resource_ok"),
                        cleanup_record_verified(warmup_record),
                    )
                    if not cleanup_record_verified(warmup_record):
                        aborted = True
                        break
                if aborted:
                    break
        if not aborted:
            for sample, task, arm, position, order in sample_plan(arms, tasks, samples):
                try:
                    record = run_sample(
                        task,
                        arm,
                        sample,
                        workdir=workdir,
                        interval=interval,
                        worker_timeout=worker_timeout,
                        native_cells=native_cells,
                    )
                except Exception as error:
                    record = {
                        "task": task,
                        "arm": arm,
                        "sample": sample,
                        "ok": False,
                        "resource_ok": False,
                        "observation_valid": False,
                        "error": f"Parent observation failed: {type(error).__name__}",
                        "resources": {},
                        "cleanup": {"verified": False, "errors": [type(error).__name__]},
                    }
                version = metadata["arm_versions"].get(arm, {}).get("version")
                record.update(
                    {
                        "record_type": "sample",
                        "order": position,
                        "arm_order": order,
                        "provisional": True,
                        "binary_version": version,
                        "binary_version_source": "preflight",
                    }
                )
                records.append(record)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                LOGGER.info(
                    "%s %s sample=%s correct=%s resource_ok=%s",
                    task,
                    arm,
                    sample,
                    record["ok"],
                    record.get("resource_ok"),
                )
                if not cleanup_record_verified(record):
                    aborted = True
                    break
        try:
            after_source = source_manifest()
            after_binding = binding_snapshot(arms)
        except Exception as error:
            after_source = {}
            after_binding = {"verified": False, "reason": f"postflight_{type(error).__name__}"}
        source_unchanged = before_source.get("source_digest") == after_source.get("source_digest")
        binding_unchanged = before_binding == after_binding
        verified = bool(
            before_binding.get("verified") and after_binding.get("verified") and source_unchanged and binding_unchanged
        )
        for record in warmup_records:
            record["provenance_verified"] = verified
        for record in records:
            record["provenance_verified"] = verified
        expected_binary = before_binding.get("entry_sha256") if before_binding.get("verified") else None
        native_gate = apply_native_gate(
            records,
            native_cells or [],
            expected_binary_sha256=expected_binary,
            expected_program_sha256=native_program_sha256,
            expected_program_template_sha256=native_program_template_sha256,
            expected_cell_program_templates=native_cell_program_templates,
            expected_invocation_templates=native_invocation_program_templates,
            expected_invocation_argv=native_invocation_argv,
            expected_recognizer_version=native_recognizer_version,
            expected_spec_sha256=native_spec_sha256,
            require_browser_identity=require_browser_identity,
            required_transport=required_transport,
        )
        if native_cells and not expected_binary:
            native_gate["verified"] = False
            native_gate["failures"].append({"error": "native lane has no verified installed-entry binding"})
        if gate_out is not None:
            gate_out.update(native_gate)
        warmup_cleanup_verified = all(cleanup_record_verified(item) for item in warmup_records)
        warmup_observations_valid = all(observation_record_valid(item) for item in warmup_records)
        all_observation_records = warmup_records + records
        cleanup_verified = bool(all_observation_records) and all(
            cleanup_record_verified(item) for item in all_observation_records
        )
        warmup_failures = [
            {
                "task": item.get("task"),
                "arm": item.get("arm"),
                "sample": item.get("sample"),
                "warmup": item.get("warmup"),
                "ok": item.get("ok"),
                "resource_ok": item.get("resource_ok"),
                "observation_valid": item.get("observation_valid"),
                "cleanup_verified": cleanup_record_verified(item),
                "cleanup_errors": list((item.get("cleanup") or {}).get("errors") or []),
                "worker_timed_out": item.get("worker_timed_out"),
                "error": item.get("error"),
            }
            for item in warmup_records
            if not observation_record_valid(item)
        ]
        warmup_task_failures = [
            {
                "task": item.get("task"),
                "arm": item.get("arm"),
                "sample": item.get("sample"),
                "warmup": item.get("warmup"),
                "error": item.get("error"),
            }
            for item in warmup_records
            if observation_record_valid(item) and item.get("ok") is not True
        ]
        observation_failures = [item for item in records if not observation_record_valid(item)]
        task_failures = [item for item in records if observation_record_valid(item) and item.get("ok") is not True]
        comparable_ok = all(
            not (item.get("ok") is True and item.get("resource_ok") is not True) for item in all_observation_records
        )
        valid = bool(
            not aborted
            and len(records) == expected_observations
            and len(warmup_records) == expected_warmup_observations
            and cleanup_verified
            and warmup_observations_valid
            and comparable_ok
            and verified
            and native_gate["verified"]
            and not observation_failures
            and all(item.get("provenance_verified", False) for item in records)
        )
        terminal = {
            "record_type": "end",
            "sampler_method_version": SAMPLER_METHOD_VERSION,
            "observations": len(records),
            "expected_observations": expected_observations,
            "warmup_observations": len(warmup_records),
            "expected_warmup_observations": expected_warmup_observations,
            "warmup_cleanup_verified": warmup_cleanup_verified,
            "warmup_observations_valid": warmup_observations_valid,
            "warmup_failures": warmup_failures,
            "warmup_task_failures": warmup_task_failures,
            "failures": len(observation_failures),
            "observation_failures": len(observation_failures),
            "task_failures": len(task_failures),
            "ok_implies_comparable": comparable_ok,
            "provenance_verified": verified,
            "source_unchanged": source_unchanged,
            "binding_unchanged": binding_unchanged,
            "binding_after": after_binding,
            "cleanup_verified": cleanup_verified,
            "native_gate": native_gate,
            "fixture_errors": [],
            "valid": valid,
            "terminal": True,
        }
        if aborted:
            terminal.update({"aborted": True, "abort_reason": "cleanup_unverified"})
        handle.write(json.dumps(terminal) + "\n")
    if native_cells or warmup_records:
        # The per-row gate fields are computed after the lane; rewrite the file atomically so the raw
        # evidence carries them. A crash before this point keeps the streamed, unannotated rows intact.
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("x") as rewrite:
            rewrite.write(json.dumps(metadata) + "\n")
            for record in warmup_records:
                rewrite.write(json.dumps(record) + "\n")
            for record in records:
                rewrite.write(json.dumps(record) + "\n")
            rewrite.write(json.dumps(terminal) + "\n")
        os.replace(temporary, output)
    return records


def main() -> int:
    from .tasks import TASKS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--warmups",
        type=int,
        default=0,
        help="Unscored warmup passes per arm and task; cleanup failures abort the lane",
    )
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument("--worker-timeout", type=float, default=180)
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--native-cells",
        help="Comma-separated arm:task cells that must carry a valid native receipt",
    )
    parser.add_argument(
        "--native-program-sha256",
        help="Pin the canonical action program hash for every native row",
    )
    parser.add_argument(
        "--native-program-template-sha256",
        help="Pin the fixture-normalized action program hash for every native row",
    )
    parser.add_argument(
        "--native-cell-program-template",
        action="append",
        default=[],
        metavar="ARM:TASK:SHA256",
        help="Pin one native cell's fixture-normalized action program hash; repeat per cell",
    )
    parser.add_argument(
        "--native-invocation-program-template",
        action="append",
        default=[],
        metavar="ARM:TASK:ROLE:SHA256",
        help="Pin one invocation's template in a multi-invocation native cell; repeat per role in order",
    )
    parser.add_argument(
        "--native-invocation-launch-template",
        action="append",
        default=[],
        metavar="ARM:TASK:ROLE:SHA256",
        help="Pin one invocation's effective launch argv hash; repeat per role in order",
    )
    parser.add_argument(
        "--native-recognizer-version",
        help="Pin the native engine recognizer version for every native row",
    )
    parser.add_argument(
        "--native-require-all",
        action="store_true",
        help="Fail the lane when any requested native cell fails preflight instead of relabeling it Python",
    )
    parser.add_argument(
        "--native-mixed",
        action="store_true",
        help="Seven-arm mode: native CLI spec for openbrowser-fast and MCP spec for openbrowser-mcp-fast in one lane",
    )
    parser.add_argument(
        "--native-m3-mcp",
        action="store_true",
        help="M3 native MCP mode: emit the MCP spec, require arm-keyed preflight, and accept only the fast MCP arm",
    )
    parser.add_argument(
        "--native-m2",
        action="store_true",
        help="M2 native mode: preflight programs before the lane, then require browser identity, pipe transport, recognizer, cell template, and per-role argv template pins",
    )
    parser.add_argument(
        "--native-pins",
        type=Path,
        help="native-pins.json captured by gate 2; supplies recognizer, binary, cell, and per-role argv pins",
    )
    parser.add_argument(
        "--native-require-browser-identity",
        action="store_true",
        help="Require a validated browser identity block on every native row",
    )
    parser.add_argument(
        "--native-required-transport",
        choices=("pipe",),
        help="Require one transport value on every native browser identity",
    )
    parser.add_argument(
        "--native-spec-sha256",
        help="Pin the launch spec hash emitted for every native row",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--task", help=argparse.SUPPRESS)
    parser.add_argument("--arm", help=argparse.SUPPRESS)
    parser.add_argument("--sample", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.task or not args.arm or args.worker_output is None:
            parser.error("Worker mode needs task, arm, and worker-output")
        run_worker(args.task, args.arm, args.sample, args.workdir, args.worker_output)
        return 0
    if (
        args.output is None
        or args.samples < 1
        or args.warmups < 0
        or not math.isfinite(args.interval)
        or not math.isfinite(args.worker_timeout)
        or args.interval <= 0
        or args.worker_timeout <= 0
    ):
        parser.error(
            "Provide --output, positive samples, nonnegative warmups, and finite positive interval and worker-timeout"
        )
    if any(arm.startswith("openbrowser") for arm in args.arms) and not os.environ.get("OPENBROWSER_BIN"):
        parser.error("Set OPENBROWSER_BIN to the exact build under test")
    from .adapters.native_spec import prime_chrome_version_env

    prime_chrome_version_env()
    try:
        native_cells = parse_native_cells(args.native_cells)
        cell_templates = parse_cell_templates(args.native_cell_program_template) or None
        invocation_templates = parse_invocation_templates(args.native_invocation_program_template) or None
        invocation_argv = parse_invocation_argv_pins(args.native_invocation_launch_template) or None
    except ValueError as error:
        parser.error(str(error))
    if getattr(args, "native_pins", None) is not None:
        from .native_pins import cell_templates as pins_cell_templates
        from .native_pins import (
            invocation_program_templates,
            is_lightweight_pins,
            load_pins,
            role_argv_templates,
        )

        loaded = load_pins(args.native_pins)
        supplied_binary = getattr(args, "native_binary_sha256", None)
        if supplied_binary and supplied_binary != loaded["binary_sha256"]:
            parser.error("the supplied binary pin disagrees with the pins file")
        if args.native_recognizer_version and args.native_recognizer_version != loaded["recognizer_version"]:
            parser.error("--native-recognizer-version disagrees with the pins file")
        if hasattr(args, "native_binary_sha256"):
            args.native_binary_sha256 = loaded["binary_sha256"]
        args.native_recognizer_version = loaded["recognizer_version"]
        args._pins_binary_sha256 = loaded["binary_sha256"]
        pins_cells = pins_cell_templates(loaded)
        pins_roles = role_argv_templates(loaded)
        lightweight_pins = is_lightweight_pins(loaded)
        if cell_templates is None:
            cell_templates = pins_cells or None
        if invocation_templates is None:
            invocation_templates = invocation_program_templates(loaded) or None
        if invocation_argv is None:
            invocation_argv = pins_roles or None
    else:
        lightweight_pins = False
    lane_error = native_lane_argument_error(
        args,
        native_cells,
        cell_templates=cell_templates,
        invocation_templates=invocation_templates,
        require_binary=False,
    )
    if lane_error:
        parser.error(lane_error)
    preflight_undeclared: list[dict[str, str]] = []
    surface = "mixed" if getattr(args, "native_mixed", False) else ("mcp" if args.native_m3_mcp else "cli")
    if args.native_m2 or args.native_m3_mcp or getattr(args, "native_mixed", False):
        if not args.native_recognizer_version:
            args.native_recognizer_version = "native-program-v2"
        args.native_require_browser_identity = True
        args.native_required_transport = "pipe"
        if args.native_m3_mcp:
            os.environ["OPENBROWSER_BENCH_NATIVE_M3"] = "1"
            for arm, _task in native_cells:
                if arm != "openbrowser-mcp-fast":
                    parser.error("--native-m3-mcp declares only the openbrowser-mcp-fast arm")
        elif getattr(args, "native_mixed", False):
            os.environ["OPENBROWSER_BENCH_NATIVE_M2"] = "1"
            for arm, _task in native_cells:
                if arm not in ("openbrowser-fast", "openbrowser-mcp-fast"):
                    parser.error("--native-mixed declares only the two OpenBrowser arms")
        else:
            os.environ["OPENBROWSER_BENCH_NATIVE_M2"] = "1"
        for arm, task in native_cells:
            cell = f"{arm}:{task}"
            has_cell_template = cell_templates is not None and cell in cell_templates
            has_invocation_template = invocation_templates is not None and cell in invocation_templates
            if not (has_cell_template or has_invocation_template):
                parser.error(f"--native-{surface} requires a cell or per-role template pin for {cell}")
            if (invocation_argv is None or cell not in invocation_argv) and not lightweight_pins:
                parser.error(f"--native-{surface} requires per-role argv template pins for {cell}")
        from .adapters.openbrowser import _default_binary
        from .native_preflight import declared_cells, run_preflight

        preflight_results = run_preflight(
            Path(_default_binary()),
            args.workdir / "native-preflight",
            expected_binary_sha256=getattr(args, "_pins_binary_sha256", None),
            recognizer_version=args.native_recognizer_version,
        )
        requested_cells = list(native_cells)
        native_cells, preflight_undeclared = declared_cells(native_cells, preflight_results)
        if getattr(args, "native_require_all", False) and preflight_undeclared:
            parser.error(
                "native preflight failed for requested cells: "
                + ", ".join(f"{entry['cell']} ({entry['reason']})" for entry in preflight_undeclared)
            )
        if getattr(args, "native_require_all", False) and not native_cells:
            parser.error("no requested native cell passed preflight")
        preflight_path = args.workdir / "native-preflight.json"
        preflight_path.write_text(json.dumps(preflight_results, sort_keys=True) + "\n")
        os.environ["OPENBROWSER_NATIVE_PREFLIGHT"] = str(preflight_path)
        for entry in preflight_undeclared:
            print(f"[native-{surface}] cell stays Python: {entry['cell']}: {entry['reason']}", flush=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    native_gate: dict = {}
    records = run_lane(
        args.arms,
        args.tasks,
        args.samples,
        args.output,
        workdir=args.workdir,
        interval=args.interval,
        worker_timeout=args.worker_timeout,
        native_cells=native_cells,
        warmups=args.warmups,
        native_program_sha256=args.native_program_sha256,
        native_program_template_sha256=args.native_program_template_sha256,
        native_cell_program_templates=cell_templates,
        native_invocation_program_templates=invocation_templates,
        native_invocation_argv=invocation_argv,
        native_recognizer_version=args.native_recognizer_version,
        native_spec_sha256=args.native_spec_sha256,
        require_browser_identity=args.native_require_browser_identity,
        required_transport=args.native_required_transport,
        gate_out=native_gate,
    )
    with args.output.with_suffix(".summary.json").open("x") as handle:
        verified = bool(records) and all(item.get("provenance_verified", False) for item in records)
        json.dump(summarize_resources(records, provenance_verified=verified), handle, indent=2)
        handle.write("\n")
    if native_gate.get("declared"):
        gate_path = args.output.with_suffix(".native.json")
        with gate_path.open("x") as handle:
            json.dump(native_gate, handle, indent=2, sort_keys=True)
            handle.write("\n")
    try:
        lines = [json.loads(line) for line in args.output.read_text().splitlines() if line.strip()]
        terminal = lines[-1] if lines and isinstance(lines[-1], dict) else {}
    except (OSError, ValueError):
        terminal = {}
    lane_valid = bool(
        terminal.get("record_type") == "end"
        and terminal.get("terminal") is True
        and terminal.get("valid") is True
        and terminal.get("observation_failures") == 0
        and terminal.get("task_failures") == sum(1 for item in records if item.get("ok") is not True)
    )
    return 0 if lane_valid and records and native_gate.get("verified", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
