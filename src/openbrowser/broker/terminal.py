"""Broker-owned PTY lifecycle, process groups, timeouts, and kill-tree proof."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import math
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import psutil

from openbrowser.broker.redaction import REDACTION_MARKERS

from .protocol import MAX_MESSAGE_BYTES, canonical, digest, new_id, now_ms

Emit = Callable[[str, dict[str, Any]], Awaitable[Any]]
Notify = Callable[[dict[str, Any]], None]

TERMINAL_STATE_SCHEMA_VERSION = 1
TERMINAL_RESULTS_FILENAME = "terminal-results.json"
MAX_TERMINAL_OUTPUT_CHARS = 262_144
MAX_TERMINAL_OBJECTS = 64
MAX_TERMINAL_RECORDS = 200
MAX_TERMINAL_REQUESTS = 200
MAX_STOP_RESULTS = 200
SAFE_RUN_ENV_KEYS = (
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "CODEX_HOME",
    "CLAUDE_CONFIG_DIR",
    "CURSOR_CONFIG_DIR",
    "OPENCODE_CONFIG_DIR",
    "HOMEBREW_PREFIX",
    "NVM_DIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GOPATH",
    "PYENV_ROOT",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
)
MAX_KNOWN_PROCESSES = 4096
REDACTION_OVERLAP = 65536
MAX_REDACTION_BUFFER = 1024 * 1024
MAX_PRIVATE_KEY_TAIL = 256
MAX_PRIVATE_KEY_END_TAIL = 65536
STOP_MESSAGE_BUDGET_BYTES = MAX_MESSAGE_BYTES - 4096


def _atomic_write_0600(path: Path, text: str) -> None:
    """Write a state file atomically without ever leaving it group/world readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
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
    temporary.replace(path)


def process_tree_rss(pid: int) -> int:
    try:
        process = psutil.Process(pid)
        processes = [process, *process.children(recursive=True)]
    except psutil.Error:
        return 0
    total = 0
    for item in processes:
        with contextlib.suppress(psutil.Error, OSError):
            total += int(item.memory_info().rss)
    return total


def process_alive(pid: int) -> bool:
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _ps_process_group_live(pgid: int) -> bool | None:
    """Use ps to inspect group members, including zombies, when killpg is denied."""
    try:
        result = subprocess.run(
            ["ps", "-eo", "pgid=,stat="],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            member_pgid = int(fields[0])
        except ValueError:
            continue
        if member_pgid == pgid and not fields[1].startswith("Z"):
            return True
    return False


def process_group_alive(pgid: int) -> bool:
    """Return True only when the process group has a non-zombie member."""
    if pgid <= 0:
        return False
    permitted = True
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        permitted = False
    except OSError:
        return False
    denied = False
    try:
        processes = list(psutil.process_iter(["pid", "status"]))
    except psutil.Error:
        processes = []
        denied = True
    for process in processes:
        try:
            if os.getpgid(process.pid) != pgid:
                continue
        except ProcessLookupError:
            continue
        except PermissionError:
            denied = True
            continue
        except OSError:
            continue
        status = process.info.get("status")
        if status is None:
            continue
        if status != psutil.STATUS_ZOMBIE:
            return True
    if not permitted:
        # macOS reports EPERM for a zombie-only group, and getpgid cannot
        # inspect zombies there. ps can, so let it make the final call.
        live = _ps_process_group_live(pgid)
        return True if live is None else live
    # killpg saw the group, but every visible member is a zombie. If any
    # member was hidden by permissions, let ps make the final call.
    if denied:
        live = _ps_process_group_live(pgid)
        return True if live is None else live
    return False


def read_pty(fd: int, timeout: float = 0.2) -> bytes | None:
    try:
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            return b""
        data = os.read(fd, 65536)
        return data if data else None
    except (OSError, ValueError):
        return None


def validate_executable(executable: str, *, search_path: str | None = None) -> None:
    """Validate argv[0] as an absolute executable path or a PATH command."""
    if "/" not in executable:
        if shutil.which(executable, path=search_path) is None:
            raise ValueError("executable was not found on PATH")
        return
    path = Path(executable)
    if not path.is_absolute():
        raise ValueError("executable must be an absolute path or a bare command")
    if any(segment in (".", "..") for segment in executable.split("/")):
        raise ValueError("executable path must not contain dot segments")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("executable path does not exist or is not executable")


@dataclass
class TerminalRequest:
    request_id: str
    thread_id: str | None
    argv: list[str]
    cwd: str
    env_keys: list[str]
    permission_mode: str
    provenance: dict[str, Any]
    timeout_seconds: float
    display_argv: list[str] = field(default_factory=list)
    extra_env: dict[str, str] = field(default_factory=dict)
    command_hash: str = ""
    decision: str | None = None
    decided_at_ms: int | None = None
    consumed: bool = False
    decision_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def requires_approval(self) -> bool:
        return self.permission_mode != "full-access" or self.provenance.get("kind") == "page"

    def payload(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "thread_id": self.thread_id,
            "argv": self.argv,
            "cwd": self.cwd,
            "env_keys": self.env_keys,
            "permission_mode": self.permission_mode,
            "provenance": self.provenance,
            "timeout_seconds": self.timeout_seconds,
            "command_hash": self.command_hash,
            "requires_approval": self.requires_approval,
        }


@dataclass
class Terminal:
    terminal_id: str
    request: TerminalRequest
    process: subprocess.Popen
    master_fd: int
    pgid: int
    started_at_ms: int
    process_start_time: float | None = None
    status: str = "running"
    output: str = ""
    output_bytes: int = 0
    output_truncated: bool = False
    exit_code: int | None = None
    peak_rss_bytes: int = 0
    reader_task: asyncio.Task | None = None
    timeout_task: asyncio.Task | None = None
    stop_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    known_processes: dict[int, float] = field(default_factory=dict)
    audit_error: str | None = None
    audit_failed: bool = False
    exit_notified: bool = False
    reader_error: str | None = None
    ownership: str | None = None
    escaped_processes_alive: bool = False
    process_history_truncated: bool = False
    redaction_buffer: str = ""
    redaction_sentinel: str = ""
    redaction_carry: str = ""
    redaction_private_key: bool = False
    secret_carry: str = ""
    slave_fd: int = -1


class TerminalManager:
    def __init__(
        self,
        emit: Emit,
        redactor,
        state_path: Path | None = None,
        *,
        notify: Notify | None = None,
        shell_env: Any | None = None,
    ) -> None:
        self.emit = emit
        self.redactor = redactor
        self.notify = notify
        self.shell_env = shell_env
        self.state_path = state_path
        self.requests: dict[str, TerminalRequest] = {}
        self.terminals: dict[str, Terminal] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.stop_results: dict[str, dict[str, Any]] = {}
        if state_path and state_path.exists():
            self.records = self._load_records(state_path)
        self.stop_results = self._load_stop_results()

    def set_shell_env(self, shell_env: Any | None) -> None:
        self.shell_env = shell_env

    def _resolved_path(self) -> str:
        if self.shell_env is not None and callable(getattr(self.shell_env, "resolved_path", None)):
            return str(self.shell_env.resolved_path(dict(os.environ)))
        return os.environ.get("PATH", "/usr/bin:/bin")

    @property
    def results_path(self) -> Path | None:
        if self.state_path is None:
            return None
        return self.state_path.with_name(TERMINAL_RESULTS_FILENAME)

    def _load_records(self, path: Path) -> dict[str, dict[str, Any]]:
        try:
            raw = json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        except ValueError as error:
            raise RuntimeError(f"malformed terminal state in {path}") from error
        if not isinstance(raw, dict):
            raise RuntimeError(f"malformed terminal state in {path}")
        if "schema_version" in raw:
            version = raw["schema_version"]
            if not isinstance(version, int) or isinstance(version, bool):
                raise RuntimeError(f"invalid state schema version in {path}")
            if version > TERMINAL_STATE_SCHEMA_VERSION:
                raise RuntimeError(f"unsupported state schema version {version} in {path}")
        if "data" not in raw or not isinstance(raw["data"], dict):
            raise RuntimeError(f"malformed terminal state in {path}: missing data object")
        data = raw["data"]
        for terminal_id, record in data.items():
            if not isinstance(terminal_id, str) or not isinstance(record, dict):
                raise RuntimeError(f"malformed terminal state in {path}: invalid record")
            required = {"terminal_id", "pid", "pgid", "status"}
            if not required.issubset(record):
                raise RuntimeError(f"malformed terminal state in {path}: incomplete record")
            if record.get("terminal_id") != terminal_id:
                raise RuntimeError(f"malformed terminal state in {path}: terminal id mismatch")
        return data

    def _load_stop_results(self) -> dict[str, dict[str, Any]]:
        path = self.results_path
        if path is None or not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        except ValueError as error:
            raise RuntimeError(f"malformed terminal stop results in {path}") from error
        if not isinstance(raw, dict):
            raise RuntimeError(f"malformed terminal stop results in {path}")
        version = raw.get("schema_version", TERMINAL_STATE_SCHEMA_VERSION)
        if not isinstance(version, int) or isinstance(version, bool):
            raise RuntimeError(f"invalid state schema version in {path}")
        if version > TERMINAL_STATE_SCHEMA_VERSION:
            raise RuntimeError(f"unsupported state schema version {version} in {path}")
        if "data" not in raw or not isinstance(raw["data"], dict):
            raise RuntimeError(f"malformed terminal stop results in {path}: missing data object")
        data = raw["data"]
        return {
            terminal_id: result
            for terminal_id, result in data.items()
            if isinstance(terminal_id, str) and isinstance(result, dict)
        }

    def _persist_records(self) -> None:
        if self.state_path is None:
            return
        _atomic_write_0600(
            self.state_path,
            json.dumps(
                {"schema_version": TERMINAL_STATE_SCHEMA_VERSION, "data": self.records}, indent=1, sort_keys=True
            ),
        )

    @staticmethod
    def _fit_stop_result(result: dict[str, Any]) -> dict[str, Any]:
        """Keep the stop response inside the WebSocket budget with an explicit tail."""
        fitted = copy.deepcopy(result)
        if len(canonical(fitted).encode("utf-8")) <= STOP_MESSAGE_BUDGET_BYTES:
            return fitted
        output = str(fitted.get("output", ""))
        fitted["output_truncated"] = True
        low, high = 0, len(output)
        best = ""
        while low <= high:
            middle = (low + high) // 2
            candidate = output[-middle:] if middle else ""
            fitted["output"] = candidate
            if len(canonical(fitted).encode("utf-8")) <= STOP_MESSAGE_BUDGET_BYTES:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        fitted["output"] = best
        return fitted

    def _store_stop_result(self, terminal_id: str, result: dict[str, Any]) -> None:
        self.stop_results[terminal_id] = copy.deepcopy(result)
        for key in list(self.stop_results)[:-MAX_STOP_RESULTS]:
            self.stop_results.pop(key, None)
        if len(self.requests) > MAX_TERMINAL_REQUESTS:
            consumed = [request_id for request_id, request in self.requests.items() if request.consumed]
            for request_id in consumed[: len(self.requests) - MAX_TERMINAL_REQUESTS]:
                self.requests.pop(request_id, None)
        path = self.results_path
        if path is None:
            return
        _atomic_write_0600(
            path,
            json.dumps(
                {"schema_version": TERMINAL_STATE_SCHEMA_VERSION, "data": self.stop_results},
                indent=1,
                sort_keys=True,
            ),
        )

    def _replay_stop_result(self, terminal_id: str) -> dict[str, Any] | None:
        result = self.stop_results.get(terminal_id)
        return copy.deepcopy(result) if result is not None else None

    @staticmethod
    def _process_start_time(pid: int) -> float | None:
        try:
            return float(psutil.Process(pid).create_time())
        except psutil.Error:
            return None

    def _leader_identity_matches(self, terminal: Terminal) -> bool:
        expected_start = terminal.process_start_time
        if expected_start is None:
            return True
        return self._process_start_time(terminal.process.pid) == float(expected_start)

    @staticmethod
    def _leader_group_matches(pid: int, pgid: int) -> bool:
        try:
            return os.getpgid(pid) == pgid
        except OSError:
            return False

    @staticmethod
    def _known_process_payload(known: dict[int, float]) -> list[dict[str, int | float]]:
        return [{"pid": pid, "start_time": known[pid]} for pid in sorted(known)]

    @staticmethod
    def _known_processes_from_record(record: dict[str, Any]) -> dict[int, float]:
        known: dict[int, float] = {}
        pid = record.get("pid")
        start = record.get("process_start_time")
        if isinstance(pid, int) and not isinstance(pid, bool) and isinstance(start, (int, float)):
            known[pid] = float(start)
        raw = record.get("known_processes")
        if not isinstance(raw, list):
            return known
        for entry in raw:
            if isinstance(entry, dict):
                entry_pid = entry.get("pid")
                entry_start = entry.get("start_time")
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                entry_pid, entry_start = entry
            else:
                continue
            if (
                isinstance(entry_pid, int)
                and not isinstance(entry_pid, bool)
                and isinstance(entry_start, (int, float))
                and not isinstance(entry_start, bool)
            ):
                known[entry_pid] = float(entry_start)
        return known

    def _observe_processes(self, terminal: Terminal) -> bool:
        """Record leader and descendant PID/start-time pairs while they are observable."""
        changed = False
        if terminal.process_start_time is not None and terminal.process.pid not in terminal.known_processes:
            terminal.known_processes[terminal.process.pid] = float(terminal.process_start_time)
            changed = True
        try:
            process = psutil.Process(terminal.process.pid)
            processes = [process, *process.children(recursive=True)]
        except psutil.Error:
            processes = []
        for item in processes:
            try:
                start = float(item.create_time())
            except (psutil.Error, OSError, ValueError):
                continue
            if terminal.known_processes.get(item.pid) != start:
                terminal.known_processes[item.pid] = start
                changed = True
        if len(terminal.known_processes) > MAX_KNOWN_PROCESSES:
            leader = terminal.known_processes.get(terminal.process.pid)
            recent = list(terminal.known_processes.items())[-(MAX_KNOWN_PROCESSES - 1) :]
            terminal.known_processes = dict(recent)
            if leader is not None:
                terminal.known_processes[terminal.process.pid] = leader
            terminal.process_history_truncated = True
            changed = True
        if changed:
            record = self.records.get(terminal.terminal_id)
            if record is not None:
                record["known_processes"] = self._known_process_payload(terminal.known_processes)
                record["updated_at_ms"] = now_ms()
                try:
                    self._persist_records()
                except Exception as error:
                    terminal.reader_error = f"terminal record persistence failed: {error}"
                    terminal.audit_failed = True
        return changed

    @staticmethod
    def _matching_process_alive(pid: int, start_time: float) -> bool:
        try:
            process = psutil.Process(pid)
            if float(process.create_time()) != float(start_time):
                return False
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except (psutil.Error, OSError, ValueError):
            return False

    @staticmethod
    def _signal_matching_process(pid: int, start_time: float, sig: int) -> bool:
        """Signal pid only when its start time still matches the observed identity."""
        if pid <= 0 or pid in (os.getpid(), os.getppid()):
            return False
        try:
            if os.getpgid(pid) == os.getpgrp():
                return False
        except OSError:
            return False
        try:
            process = psutil.Process(pid)
            if float(process.create_time()) != float(start_time):
                return False
            if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                return False
            os.kill(pid, sig)
            return True
        except (psutil.Error, OSError, ValueError):
            return False

    def _has_live_escaped(self, known: dict[int, float], leader_pid: int) -> bool:
        return any(
            int(pid) != leader_pid and self._matching_process_alive(int(pid), float(start))
            for pid, start in known.items()
        )

    def _reap_escaped_processes(self, known: dict[int, float], leader_pid: int) -> bool:
        """Terminate observed descendants that escaped the terminal process group.

        Only PID/start-time pairs observed while the terminal was alive are
        eligible. A PID whose start time differs is never signaled. An
        unobserved double-fork that reparents before it can be observed is a
        residual OS limit: the broker cannot prove ownership of it.
        """
        targets = {
            pid: float(start)
            for pid, start in known.items()
            if pid != leader_pid and self._matching_process_alive(pid, start)
        }
        for pid, start in targets.items():
            self._signal_matching_process(pid, start, signal.SIGTERM)
        for _ in range(5):
            targets = {pid: start for pid, start in targets.items() if self._matching_process_alive(pid, start)}
            if not targets:
                return False
            time.sleep(0.1)
        for pid, start in targets.items():
            self._signal_matching_process(pid, start, signal.SIGKILL)
        for _ in range(5):
            targets = {pid: start for pid, start in targets.items() if self._matching_process_alive(pid, start)}
            if not targets:
                return False
            time.sleep(0.1)
        return bool(targets)

    @staticmethod
    def _assess_ownership(
        *, leader_alive: bool, identity_matches: bool, group_alive: bool, was_active: bool
    ) -> tuple[str, bool]:
        """Return the ownership classification and whether the group may be signaled."""
        if leader_alive and not identity_matches:
            return "leader_identity_mismatch", False
        if leader_alive:
            return "leader", group_alive
        if not group_alive:
            return "group_dead", False
        if was_active:
            return "owned_group", True
        return "reused_or_unowned_group", False

    @staticmethod
    def _terminate_process_group(pgid: int) -> None:
        """SIGTERM then SIGKILL an owned process group, waiting on group liveness."""
        if pgid <= 0 or pgid == os.getpgrp():
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)
        for _ in range(5):
            if not process_group_alive(pgid):
                return
            time.sleep(0.1)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
        for _ in range(50):
            if not process_group_alive(pgid):
                return
            time.sleep(0.1)

    def _record(self, terminal: Terminal, status: str) -> None:
        self.records[terminal.terminal_id] = {
            "terminal_id": terminal.terminal_id,
            "request_id": terminal.request.request_id,
            "pid": terminal.process.pid,
            "pgid": terminal.pgid,
            "process_start_time": terminal.process_start_time,
            "argv": terminal.request.display_argv or terminal.request.argv,
            "cwd": terminal.request.cwd,
            "status": status,
            "started_at_ms": terminal.started_at_ms,
            "updated_at_ms": now_ms(),
            "known_processes": self._known_process_payload(terminal.known_processes),
            "audit_error": terminal.audit_error,
            "reader_error": terminal.reader_error,
            "ownership": terminal.ownership,
            "process_group_alive": process_group_alive(terminal.pgid),
            "leader_alive": process_alive(terminal.process.pid),
            "escaped_processes_alive": terminal.escaped_processes_alive,
            "process_history_truncated": terminal.process_history_truncated,
        }
        self._prune_terminal_state()
        self._persist_records()

    def _prune_terminal_state(self) -> None:
        active_ids = {
            terminal_id for terminal_id, item in self.terminals.items() if item.status in ("running", "stopping")
        }
        if len(self.terminals) > MAX_TERMINAL_OBJECTS:
            finished = sorted(
                (
                    (item.started_at_ms, terminal_id)
                    for terminal_id, item in self.terminals.items()
                    if terminal_id not in active_ids
                )
            )
            for _started, terminal_id in finished[: max(0, len(self.terminals) - MAX_TERMINAL_OBJECTS)]:
                self.terminals.pop(terminal_id, None)
        if len(self.records) > MAX_TERMINAL_RECORDS:
            removable = sorted(
                (
                    (int(record.get("updated_at_ms", 0)), terminal_id)
                    for terminal_id, record in self.records.items()
                    if terminal_id not in active_ids
                )
            )
            for _updated, terminal_id in removable[: max(0, len(self.records) - MAX_TERMINAL_RECORDS)]:
                self.records.pop(terminal_id, None)
        for key in list(self.stop_results)[:-MAX_STOP_RESULTS]:
            self.stop_results.pop(key, None)

    def reconcile(self) -> list[dict[str, Any]]:
        changed = []
        for _terminal_id, record in list(self.records.items()):
            pid = int(record.get("pid", 0))
            known = self._known_processes_from_record(record)
            escaped_present = self._has_live_escaped(known, pid)
            if record.get("status") != "running":
                if not escaped_present:
                    continue
                record["status"] = "orphaned"
                record["error"] = "reconciled live escaped process after terminal exit"
                record["known_processes"] = self._known_process_payload(known)
                record["escaped_processes_alive"] = self._reap_escaped_processes(known, pid)
                record["updated_at_ms"] = now_ms()
                changed.append(record)
                continue
            pgid = int(record.get("pgid", 0))
            expected_start = record.get("process_start_time")
            leader_alive = process_alive(pid)
            identity_matches = True
            if leader_alive and expected_start is not None:
                identity_matches = self._process_start_time(pid) == float(expected_start)
            group_alive = process_group_alive(pgid)
            ownership, should_signal = self._assess_ownership(
                leader_alive=leader_alive,
                identity_matches=identity_matches,
                group_alive=group_alive,
                was_active=True,
            )
            if leader_alive and identity_matches and not self._leader_group_matches(pid, pgid):
                should_signal = False
            if leader_alive and not identity_matches:
                # The recorded leader PID was reused by an unrelated process.
                # Never signal its process group.
                record["status"] = "orphaned"
                record["error"] = "leader process identity mismatch; refusing to signal"
            elif leader_alive or group_alive:
                if should_signal and group_alive:
                    self._terminate_process_group(pgid)
                with contextlib.suppress(psutil.Error, OSError):
                    psutil.Process(pid).wait(timeout=2)
                group_alive = process_group_alive(pgid)
                record["status"] = "orphaned"
                record["error"] = (
                    "terminal process group survived termination"
                    if group_alive
                    else "broker restarted with a live terminal process group"
                )
            else:
                with contextlib.suppress(psutil.Error, OSError):
                    psutil.Process(pid).wait(timeout=2)
                record["status"] = "orphaned" if escaped_present else "exited"
                record["error"] = (
                    "broker restarted with an observed escaped process"
                    if escaped_present
                    else "broker restarted after terminal exit"
                )
            escaped_alive = self._reap_escaped_processes(known, pid)
            record["known_processes"] = self._known_process_payload(known)
            record["ownership"] = ownership
            record["process_group_alive"] = process_group_alive(pgid)
            record["leader_alive"] = process_alive(pid)
            record["escaped_processes_alive"] = escaped_alive
            record["updated_at_ms"] = now_ms()
            changed.append(record)
        if changed:
            self._persist_records()
        return changed

    def request(self, payload: dict[str, Any]) -> TerminalRequest:
        argv = payload.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(item, str) and item for item in argv):
            raise ValueError("argv must be a non-empty string array")
        cwd_raw = payload.get("cwd")
        if not isinstance(cwd_raw, str) or not cwd_raw:
            raise ValueError("cwd is required")
        cwd = Path(cwd_raw).expanduser().resolve()
        if not cwd.is_dir():
            raise ValueError("cwd must be an existing directory")
        executable = argv[0]
        validate_executable(executable, search_path=self._resolved_path())
        env_keys = payload.get("env_keys") or []
        if not isinstance(env_keys, list) or not all(isinstance(item, str) for item in env_keys):
            raise ValueError("env_keys must be a string array")
        if any(key not in SAFE_RUN_ENV_KEYS for key in env_keys):
            raise ValueError("env_keys must use only allowlisted environment keys")
        raw_display = payload.get("display_argv")
        if raw_display is None:
            display_argv = list(argv)
        elif (
            not isinstance(raw_display, list)
            or not raw_display
            or not all(isinstance(item, str) and item for item in raw_display)
        ):
            raise ValueError("display_argv must be a non-empty string array")
        else:
            display_argv = list(raw_display)
        provenance = payload.get("provenance") or {"kind": "user"}
        if not isinstance(provenance, dict) or not isinstance(provenance.get("kind"), str):
            raise ValueError("provenance must be an object with a kind")
        raw_timeout = payload.get("timeout_seconds", 60)
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(float(raw_timeout))
        ):
            raise ValueError("timeout_seconds must be a finite number")
        timeout = min(max(float(raw_timeout), 0.1), 3600)
        request = TerminalRequest(
            request_id=new_id(),
            thread_id=str(payload.get("thread_id")) if payload.get("thread_id") else None,
            argv=argv,
            cwd=str(cwd),
            env_keys=sorted(set(env_keys)),
            permission_mode=str(payload.get("permission_mode", "supervised")),
            provenance=provenance,
            timeout_seconds=timeout,
            display_argv=display_argv,
        )
        request.command_hash = digest(
            {key: value for key, value in request.payload().items() if key not in ("command_hash", "requires_approval")}
        )
        self._prune_terminal_state()
        if len(self.requests) >= MAX_TERMINAL_REQUESTS:
            removable = [request_id for request_id, item in self.requests.items() if item.consumed]
            excess = len(self.requests) - MAX_TERMINAL_REQUESTS + 1
            for request_id in removable[:excess]:
                self.requests.pop(request_id, None)
        if len(self.requests) >= MAX_TERMINAL_REQUESTS:
            raise ValueError("terminal request capacity exceeded")
        self.requests[request.request_id] = request
        return request

    async def start_authorized(
        self, payload: dict[str, Any], *, reason: str, extra_env: dict[str, str] | None = None
    ) -> Terminal:
        """Start an internal typed intent after the caller has completed policy checks.

        This is not an RPC surface. It exists for broker-owned agent runs, which
        carry their own explicit user intent and harness permission mapping.
        """
        request = self.request(payload)
        request.decision = "approved"
        request.decided_at_ms = now_ms()
        request.provenance = {**request.provenance, "authorized_by": reason}
        if extra_env:
            request.extra_env = {str(k): str(v) for k, v in extra_env.items() if isinstance(k, str) and v is not None}
        return await self.start(request.request_id)

    def discard_request(self, request_id: str) -> bool:
        """Drop a pending request whose audit event could not be recorded."""
        return self.requests.pop(request_id, None) is not None

    async def decide(self, request_id: str, command_hash: str, decision: str) -> TerminalRequest:
        request = self.requests.get(request_id)
        if request is None:
            raise ValueError("unknown approval request")
        async with request.decision_lock:
            if request.decision is not None:
                raise ValueError("approval already decided")
            if command_hash != request.command_hash:
                raise ValueError("approval hash mismatch")
            if decision not in ("approved", "declined"):
                raise ValueError("invalid decision")
            await self.emit(
                "approval.decided", {"request_id": request_id, "decision": decision, "command_hash": command_hash}
            )
            request.decision = decision
            request.decided_at_ms = now_ms()
            return request

    async def start(self, request_id: str) -> Terminal:
        request = self.requests.get(request_id)
        if request is None:
            raise ValueError("unknown terminal request")
        if request.requires_approval and request.decision != "approved":
            raise PermissionError("terminal start requires approval")
        if request.decision == "declined":
            raise PermissionError("terminal request was declined")
        if request.consumed:
            raise ValueError("approval already consumed")
        request.consumed = True
        master_fd, slave_fd = pty.openpty()
        process = None
        terminal = None
        try:
            env: dict[str, str] = {}
            shell_user_vars = (
                self.shell_env.user_vars
                if self.shell_env is not None and isinstance(getattr(self.shell_env, "user_vars", None), dict)
                else {}
            )
            for key in request.env_keys:
                if key not in SAFE_RUN_ENV_KEYS:
                    continue
                val = shell_user_vars.get(key)
                if val is None:
                    val = os.environ.get(key)
                if val is None and self.shell_env is not None:
                    val = self.shell_env.get(key)
                if val is not None:
                    env[key] = val
            if request.extra_env:
                env.update(request.extra_env)
            env.update({"PATH": self._resolved_path(), "TERM": "xterm-256color", "NO_COLOR": "1"})
            process = await asyncio.to_thread(
                subprocess.Popen,
                request.argv,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=request.cwd,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
            terminal_id = new_id()
            terminal = Terminal(
                terminal_id=terminal_id,
                request=request,
                process=process,
                master_fd=master_fd,
                slave_fd=slave_fd,
                pgid=process.pid,
                started_at_ms=now_ms(),
                process_start_time=self._process_start_time(process.pid),
                redaction_sentinel=f"\u0000OB-REDACT-{terminal_id}\u0000",
            )
            slave_fd = -1
            terminal.peak_rss_bytes = process_tree_rss(process.pid)
            if terminal.process_start_time is not None:
                terminal.known_processes[process.pid] = float(terminal.process_start_time)
            self.terminals[terminal.terminal_id] = terminal
            self._record(terminal, "running")
            self._observe_processes(terminal)
            terminal.timeout_task = asyncio.create_task(self._timeout(terminal))
            await self.emit(
                "terminal.started",
                {
                    "terminal_id": terminal.terminal_id,
                    "pid": process.pid,
                    "pgid": terminal.pgid,
                    "argv": request.display_argv or request.argv,
                    "cwd": request.cwd,
                    "env_keys": request.env_keys,
                    "permission_mode": request.permission_mode,
                    "provenance": request.provenance,
                },
            )
            # The reader starts after terminal.started is broadcast. Callers that
            # own the terminal (agent runs) register their listener once start()
            # returns, and output read during the broadcast would be dropped.
            terminal.reader_task = asyncio.create_task(self._reader(terminal))
            terminal.reader_task.add_done_callback(lambda task, item=terminal: self._reader_done(item, task))
            return terminal
        except Exception:
            if slave_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(slave_fd)
            if terminal is not None:
                for task in (terminal.reader_task, terminal.timeout_task):
                    if task is not None:
                        task.cancel()
                with contextlib.suppress(OSError):
                    os.close(terminal.master_fd)
                if terminal.slave_fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(terminal.slave_fd)
                    terminal.slave_fd = -1
                await asyncio.to_thread(self._terminate_process_group, terminal.pgid)
                self.terminals.pop(terminal.terminal_id, None)
                terminal.status = "failed"
                with contextlib.suppress(Exception):
                    self._record(terminal, "failed")
            else:
                with contextlib.suppress(OSError):
                    os.close(master_fd)
                if process is not None:
                    with contextlib.suppress(OSError):
                        os.killpg(process.pid, signal.SIGKILL)
            raise

    def _notify_exit_once(self, terminal: Terminal) -> None:
        if self.notify is None or terminal.exit_notified:
            return
        terminal.exit_notified = True
        status = "failed" if terminal.status not in ("exited", "orphaned") else terminal.status
        payload: dict[str, Any] = {
            "terminal_id": terminal.terminal_id,
            "exit_code": terminal.process.poll(),
            "status": status,
        }
        if status == "failed":
            payload["error"] = (terminal.audit_error or terminal.reader_error or "terminal failed before completion")[
                :1000
            ]
        with contextlib.suppress(Exception):
            self.notify({"event": "terminal.exited", "payload": payload})

    def _reader_done(self, terminal: Terminal, task: asyncio.Task) -> None:
        """Last-resort supervision so a reader task never fails silently."""
        if task.cancelled():
            return
        try:
            error = task.exception()
        except (asyncio.CancelledError, Exception):
            return
        if error is None:
            return
        terminal.reader_error = str(error)
        if terminal.status not in ("exited", "failed"):
            terminal.status = "failed"
        with contextlib.suppress(Exception):
            self._record(terminal, terminal.status)
        self._notify_exit_once(terminal)

    async def _supervise_reader_failure(self, terminal: Terminal, error: BaseException, *, audit: bool) -> None:
        """Mark a terminal failed, stop its owned processes, and keep the reader alive."""
        try:
            message = str(error)
            if audit:
                terminal.audit_failed = True
                if terminal.audit_error is None:
                    terminal.audit_error = message
            elif terminal.reader_error is None:
                terminal.reader_error = message
            terminal.status = "failed"
            with contextlib.suppress(Exception):
                self._record(terminal, "failed")
            self._observe_processes(terminal)
            leader_running = process_alive(terminal.process.pid)
            identity_matches = leader_running and self._leader_identity_matches(terminal)
            group_alive = process_group_alive(terminal.pgid)
            _ownership, should_signal = self._assess_ownership(
                leader_alive=leader_running,
                identity_matches=identity_matches,
                group_alive=group_alive,
                was_active=True,
            )
            if (
                leader_running
                and identity_matches
                and not self._leader_group_matches(terminal.process.pid, terminal.pgid)
            ):
                should_signal = False
            if should_signal:
                await asyncio.to_thread(self._terminate_process_group, terminal.pgid)
            terminal.escaped_processes_alive = await asyncio.to_thread(
                self._reap_escaped_processes, terminal.known_processes, terminal.process.pid
            )
            with contextlib.suppress(Exception):
                self._record(terminal, "failed")
            self._notify_exit_once(terminal)
        except asyncio.CancelledError:
            raise
        except Exception as inner:
            if terminal.reader_error is None:
                terminal.reader_error = f"{error}; supervision failed: {inner}"
            with contextlib.suppress(Exception):
                self._record(terminal, "failed")
            self._notify_exit_once(terminal)

    def _safe_prefix_length(self, text: str) -> int:
        safe_prefix = getattr(self.redactor, "safe_prefix_length", None)
        if not callable(safe_prefix):
            return len(text)
        try:
            return max(0, min(len(text), int(cast(Any, safe_prefix(text)))))
        except Exception:
            return 0

    def _redactor_has_private_marker(self, text: str) -> bool:
        check = getattr(self.redactor, "has_private_key_marker", None)
        if not callable(check):
            return False
        try:
            return bool(check(text))
        except Exception:
            return True

    def _redactor_private_carry_pending(self, text: str) -> bool:
        check = getattr(self.redactor, "private_key_carry_pending", None)
        if not callable(check):
            return False
        try:
            return bool(check(text))
        except Exception:
            return True

    def _emit_redacted(self, terminal: Terminal, text: str) -> str:
        if text.endswith(REDACTION_MARKERS):
            return text
        return self._emit_safe(terminal, text)

    def _emit_benign_with_private(self, terminal: Terminal, text: str) -> str | None:
        benign = re.match(r"-----BEGIN [A-Z0-9 ]*-----", text)
        if benign is None:
            return None
        header = benign.group(0)
        private_header = re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", text)
        if private_header is None or private_header.start() == 0:
            return None
        if private_header.start() < len(header) - 5:
            return None
        between = text[len(header) : private_header.start()]
        tail = text[private_header.end() :]
        complete = re.search(r"-----END [A-Z ]*PRIVATE KEY-----", tail)
        terminal.redaction_buffer = ""
        terminal.redaction_carry = ""
        terminal.secret_carry = ""
        if complete is not None:
            terminal.redaction_private_key = False
            remainder = tail[complete.end() :]
            return header + between + "[REDACTED_PRIVATE_KEY]" + self._redact_stream(terminal, remainder)
        terminal.redaction_private_key = True
        terminal.redaction_buffer = tail
        return header + between + "[REDACTED_PRIVATE_KEY]"

    def _emit_safe(self, terminal: Terminal, text: str) -> str:
        terminal.redaction_buffer += text
        if callable(getattr(self.redactor, "safe_prefix_length", None)):
            if self._redactor_has_private_marker(terminal.redaction_buffer):
                handled = self._emit_benign_with_private(terminal, terminal.redaction_buffer)
                if handled is not None:
                    return handled
            if len(terminal.redaction_buffer) >= MAX_REDACTION_BUFFER and self._redactor_has_private_marker(
                terminal.redaction_buffer
            ):
                complete = re.search(
                    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
                    terminal.redaction_buffer,
                    re.S,
                )
                if complete is not None:
                    emitted = self.redactor.text(terminal.redaction_buffer)
                    terminal.redaction_buffer = ""
                    return emitted
                terminal.redaction_buffer = ""
                terminal.redaction_carry = ""
                terminal.secret_carry = ""
                terminal.redaction_private_key = True
                return "[REDACTED_PRIVATE_KEY]"
            if callable(getattr(self.redactor, "has_private_key_marker", None)):
                benign_header = re.match(
                    r"(-----BEGIN [A-Z0-9 ]*-----)(.*)\Z",
                    terminal.redaction_buffer,
                    re.S,
                )
                if (
                    benign_header is not None
                    and "-----BEGIN".startswith("-----" + benign_header.group(2))
                    and not self._redactor_has_private_marker(terminal.redaction_buffer)
                ):
                    emitted = terminal.redaction_buffer
                    terminal.redaction_buffer = ""
                    terminal.redaction_carry = "-----" + benign_header.group(2)
                    terminal.secret_carry = ""
                    return self.redactor.text(emitted)
            cut = self._safe_prefix_length(terminal.redaction_buffer)
            safe = terminal.redaction_buffer[:cut]
            suffix = terminal.redaction_buffer[cut:]
            if (
                suffix
                and len(suffix) <= 2
                and not terminal.redaction_carry
                and not terminal.secret_carry
                and not "-----BEGIN".startswith(suffix)
                and callable(getattr(self.redactor, "secret_prefix_state", None))
            ):
                terminal.redaction_buffer = ""
                terminal.secret_carry = suffix
                return self.redactor.text(safe + suffix)
            if cut <= 0:
                return ""
            terminal.redaction_buffer = terminal.redaction_buffer[cut:]
            return self.redactor.text(safe)
        if len(terminal.redaction_buffer) <= REDACTION_OVERLAP:
            return ""
        cut = len(terminal.redaction_buffer) - REDACTION_OVERLAP
        marked = terminal.redaction_buffer[:cut] + terminal.redaction_sentinel + terminal.redaction_buffer[cut:]
        redacted = self.redactor.text(marked)
        if isinstance(redacted, str) and redacted.count(terminal.redaction_sentinel) == 1:
            emitted, remaining = redacted.split(terminal.redaction_sentinel, 1)
            terminal.redaction_buffer = remaining
            return emitted
        safe = terminal.redaction_buffer[:cut]
        terminal.redaction_buffer = terminal.redaction_buffer[cut:]
        return self.redactor.text(safe)

    def _redact_with_carry_value(self, carry: str, combined: str) -> str:
        redacted = self.redactor.text(combined)
        if carry and redacted.startswith(carry):
            return redacted[len(carry) :]
        return redacted

    def _emit_with_carry_value(self, terminal: Terminal, carry: str, combined: str) -> str:
        redacted = self._redact_with_carry_value(carry, combined)
        return self._emit_redacted(terminal, redacted)

    def _redact_with_secret_carry(self, terminal: Terminal, combined: str) -> str:
        carry = terminal.secret_carry
        terminal.secret_carry = ""
        terminal.redaction_buffer = ""
        redacted = self._redact_with_carry_value(carry, combined)
        return self._emit_redacted(terminal, redacted)

    def _redact_stream(self, terminal: Terminal, text: str) -> str:
        if not text:
            return ""
        if terminal.secret_carry:
            combined = terminal.secret_carry + terminal.redaction_buffer + text
            private_header = re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", combined)
            if private_header is not None:
                carry = terminal.secret_carry
                before = combined[len(carry) : private_header.start()]
                tail = combined[private_header.end() :]
                terminal.secret_carry = ""
                terminal.redaction_buffer = ""
                prefix = self._emit_safe(terminal, before) if before else ""
                terminal.secret_carry = ""
                terminal.redaction_private_key = True
                end = re.search(r"-----END [A-Z ]*PRIVATE KEY-----", tail)
                if end is not None:
                    terminal.redaction_private_key = False
                    remainder = tail[end.end() :]
                    return prefix + "[REDACTED_PRIVATE_KEY]" + self._redact_stream(terminal, remainder)
                terminal.redaction_buffer = tail
                return prefix + "[REDACTED_PRIVATE_KEY]"
            state, end, replacement = self.redactor.secret_prefix_state(combined)
            if state == "complete":
                remainder = combined[end:]
                terminal.secret_carry = ""
                terminal.redaction_buffer = ""
                return replacement + self._redact_stream(terminal, remainder)
            if state in {"partial", "extendable"}:
                if state == "partial" and len(combined) <= 2:
                    terminal.secret_carry = combined
                    terminal.redaction_buffer = ""
                    return self.redactor.text(text)
                terminal.redaction_buffer += text
                return ""
            return self._redact_with_secret_carry(terminal, combined)
        if terminal.redaction_private_key:
            terminal.redaction_buffer += text
            end = re.search(r"-----END [A-Z ]*PRIVATE KEY-----", terminal.redaction_buffer)
            if end is not None:
                remainder = terminal.redaction_buffer[end.end() :]
                terminal.redaction_buffer = ""
                terminal.redaction_private_key = False
                return self._redact_stream(terminal, remainder)
            marker_start = terminal.redaction_buffer.rfind("-----END")
            if marker_start >= 0:
                terminal.redaction_buffer = terminal.redaction_buffer[marker_start:]
                if len(terminal.redaction_buffer) > MAX_PRIVATE_KEY_END_TAIL:
                    terminal.redaction_buffer = terminal.redaction_buffer[-MAX_PRIVATE_KEY_END_TAIL:]
            elif len(terminal.redaction_buffer) > MAX_PRIVATE_KEY_TAIL:
                terminal.redaction_buffer = terminal.redaction_buffer[-MAX_PRIVATE_KEY_TAIL:]
            return ""
        if terminal.redaction_carry:
            pending = terminal.redaction_carry + terminal.redaction_buffer + text
            header = re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", pending)
            if header is not None:
                if header.start() < len(terminal.redaction_carry):
                    prefix = terminal.redaction_buffer
                    terminal.redaction_buffer = ""
                else:
                    before = pending[len(terminal.redaction_carry) : header.start()]
                    terminal.redaction_buffer = ""
                    prefix = self._emit_safe(terminal, before) if before else ""
                tail = pending[header.end() :]
                terminal.redaction_carry = ""
                terminal.secret_carry = ""
                terminal.redaction_private_key = True
                end = re.search(r"-----END [A-Z ]*PRIVATE KEY-----", tail)
                if end is not None:
                    terminal.redaction_private_key = False
                    remainder = tail[end.end() :]
                    return prefix + "[REDACTED_PRIVATE_KEY]" + self._redact_stream(terminal, remainder)
                terminal.redaction_buffer = tail
                return prefix + "[REDACTED_PRIVATE_KEY]"
            if self._redactor_private_carry_pending(pending) or self._redactor_has_private_marker(pending):
                terminal.redaction_buffer += text
                if len(terminal.redaction_buffer) >= MAX_REDACTION_BUFFER:
                    carry = terminal.redaction_carry
                    complete = re.search(
                        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
                        pending,
                        re.S,
                    )
                    terminal.redaction_carry = ""
                    terminal.redaction_buffer = ""
                    if complete is not None:
                        return self._emit_with_carry_value(terminal, carry, pending)
                    terminal.redaction_private_key = True
                    return "[REDACTED_PRIVATE_KEY]"
                return ""
            buffered = terminal.redaction_buffer + text
            terminal.redaction_buffer = ""
            terminal.redaction_carry = ""
            return self._emit_safe(terminal, buffered)
        return self._emit_safe(terminal, text)

    def _flush_redaction(self, terminal: Terminal, *, final: bool = False) -> str:
        if terminal.secret_carry:
            combined = terminal.secret_carry + terminal.redaction_buffer
            if not final:
                return ""
            return self._redact_with_secret_carry(terminal, combined)
        if terminal.redaction_private_key:
            terminal.redaction_buffer = ""
            if final:
                terminal.redaction_private_key = False
            return ""
        if terminal.redaction_carry:
            pending = terminal.redaction_carry + terminal.redaction_buffer
            if not final and (
                self._redactor_private_carry_pending(pending) or self._redactor_has_private_marker(pending)
            ):
                return ""
            buffered = terminal.redaction_buffer
            terminal.redaction_carry = ""
            terminal.redaction_buffer = ""
            return self.redactor.text(buffered) if buffered else ""
        remaining = terminal.redaction_buffer
        if not remaining:
            return ""
        if not final and callable(getattr(self.redactor, "safe_prefix_length", None)):
            cut = self._safe_prefix_length(remaining)
            if cut <= 0:
                return ""
            terminal.redaction_buffer = remaining[cut:]
            return self.redactor.text(remaining[:cut])
        terminal.redaction_buffer = ""
        return self.redactor.text(remaining)

    def _append_output(self, terminal: Terminal, text: str) -> None:
        if not text:
            return
        terminal.output += text
        if len(terminal.output) > MAX_TERMINAL_OUTPUT_CHARS:
            terminal.output = terminal.output[-MAX_TERMINAL_OUTPUT_CHARS:]
            terminal.output_truncated = True

    async def _reader(self, terminal: Terminal) -> None:
        try:
            empty_after_exit = 0
            pty_eof = False
            while True:
                self._observe_processes(terminal)
                if pty_eof:
                    if terminal.process.poll() is not None and not process_group_alive(terminal.pgid):
                        break
                    await asyncio.sleep(0.1)
                    continue
                leader_done = terminal.process.poll() is not None and not process_group_alive(terminal.pgid)
                data = await asyncio.to_thread(read_pty, terminal.master_fd, 0.02 if leader_done else 0.2)
                if data is None:
                    pty_eof = True
                    continue
                if data:
                    empty_after_exit = 0
                    text = self._redact_stream(terminal, data.decode(errors="replace"))
                    terminal.output_bytes += len(data)
                    self._append_output(terminal, text)
                    terminal.peak_rss_bytes = max(terminal.peak_rss_bytes, process_tree_rss(terminal.process.pid))
                    if text and not terminal.audit_failed:
                        try:
                            await self.emit("terminal.output", {"terminal_id": terminal.terminal_id, "data": text})
                        except Exception as error:
                            await self._supervise_reader_failure(terminal, error, audit=True)
                    continue
                if terminal.redaction_buffer:
                    idle_text = self._flush_redaction(terminal)
                    self._append_output(terminal, idle_text)
                    if idle_text and not terminal.audit_failed:
                        try:
                            await self.emit("terminal.output", {"terminal_id": terminal.terminal_id, "data": idle_text})
                        except Exception as error:
                            await self._supervise_reader_failure(terminal, error, audit=True)
                if terminal.process.poll() is not None and not process_group_alive(terminal.pgid):
                    if terminal.slave_fd >= 0:
                        with contextlib.suppress(OSError):
                            os.close(terminal.slave_fd)
                        terminal.slave_fd = -1
                        continue
                    empty_after_exit += 1
                    if empty_after_exit >= 10:
                        break
                await asyncio.sleep(0.01)
            try:
                terminal.exit_code = terminal.process.wait(timeout=1)
            except Exception:
                terminal.exit_code = terminal.process.poll()
            tail = self._flush_redaction(terminal, final=True)
            self._append_output(terminal, tail)
            if tail and not terminal.audit_failed:
                try:
                    await self.emit("terminal.output", {"terminal_id": terminal.terminal_id, "data": tail})
                except Exception as error:
                    await self._supervise_reader_failure(terminal, error, audit=True)
            escaped_present = self._has_live_escaped(terminal.known_processes, terminal.process.pid)
            terminal.escaped_processes_alive = await asyncio.to_thread(
                self._reap_escaped_processes, terminal.known_processes, terminal.process.pid
            )
            if terminal.audit_failed or terminal.reader_error:
                terminal.status = "failed"
            elif escaped_present and terminal.status != "stopping":
                terminal.status = "orphaned"
            elif terminal.status != "stopping":
                terminal.status = "exited"
            with contextlib.suppress(Exception):
                self._record(terminal, terminal.status)
            if not terminal.audit_failed:
                try:
                    await self.emit(
                        "terminal.exited",
                        {
                            "terminal_id": terminal.terminal_id,
                            "exit_code": terminal.exit_code,
                            "status": terminal.status,
                        },
                    )
                except Exception as error:
                    await self._supervise_reader_failure(terminal, error, audit=True)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            await self._supervise_reader_failure(terminal, error, audit=False)
        finally:
            if terminal.slave_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(terminal.slave_fd)
                terminal.slave_fd = -1
            with contextlib.suppress(OSError):
                os.close(terminal.master_fd)

    async def _timeout(self, terminal: Terminal) -> None:
        try:
            await asyncio.sleep(terminal.request.timeout_seconds)
        except asyncio.CancelledError:
            return
        if terminal.status == "running":
            if not terminal.audit_failed:
                try:
                    await self.emit(
                        "terminal.timeout",
                        {"terminal_id": terminal.terminal_id, "timeout_seconds": terminal.request.timeout_seconds},
                    )
                except Exception as error:
                    await self._supervise_reader_failure(terminal, error, audit=True)
            with contextlib.suppress(Exception):
                await self.stop(terminal.terminal_id)

    async def _await_reader(self, terminal: Terminal) -> None:
        task = terminal.reader_task
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                task.cancel()
                raise
        except Exception:
            return

    async def stop(self, terminal_id: str) -> dict[str, Any]:
        terminal = self.terminals.get(terminal_id)
        if terminal is None:
            replay = self._replay_stop_result(terminal_id)
            if replay is not None:
                return replay
            raise ValueError("unknown terminal")
        async with terminal.stop_lock:
            replay = self._replay_stop_result(terminal_id)
            if replay is not None:
                return replay
            stop_started = time.monotonic()
            self._observe_processes(terminal)
            was_active = terminal.status in ("running", "stopping")
            leader_running = process_alive(terminal.process.pid)
            leader_owned = leader_running and self._leader_identity_matches(terminal)
            group_alive = process_group_alive(terminal.pgid)
            # A live leader must match the recorded start identity. Once the
            # leader is gone, the group is ours only while the terminal is
            # still active; never signal a PGID reused after normal exit.
            ownership, should_signal = self._assess_ownership(
                leader_alive=leader_running,
                identity_matches=leader_owned,
                group_alive=group_alive,
                was_active=was_active,
            )
            if leader_running and leader_owned and not self._leader_group_matches(terminal.process.pid, terminal.pgid):
                should_signal = False
            terminal.ownership = ownership
            if was_active:
                terminal.status = "stopping"
            if should_signal:
                await asyncio.to_thread(self._terminate_process_group, terminal.pgid)
            kill_completed = time.monotonic()
            if not leader_running or leader_owned:
                with contextlib.suppress(Exception):
                    code = await asyncio.wait_for(asyncio.to_thread(terminal.process.wait, 0.5), timeout=1)
                    if terminal.exit_code is None and code is not None:
                        terminal.exit_code = code
            await self._await_reader(terminal)
            if terminal.exit_code is None and (not leader_running or leader_owned):
                polled = terminal.process.poll()
                if polled is not None:
                    terminal.exit_code = polled
            if terminal.timeout_task is not None and terminal.timeout_task is not asyncio.current_task():
                terminal.timeout_task.cancel()
                with contextlib.suppress(BaseException):
                    await terminal.timeout_task
            self._observe_processes(terminal)
            terminal.escaped_processes_alive = await asyncio.to_thread(
                self._reap_escaped_processes, terminal.known_processes, terminal.process.pid
            )
            reap_completed = time.monotonic()
            group_alive = process_group_alive(terminal.pgid)
            if terminal.audit_failed or terminal.reader_error or (should_signal and group_alive):
                terminal.status = "failed"
            elif terminal.status not in ("exited", "failed"):
                terminal.status = "exited" if terminal.exit_code is not None else "failed"
            if terminal.escaped_processes_alive and terminal.status != "failed":
                terminal.status = "orphaned"
            self._record(terminal, terminal.status)
            result = self._fit_stop_result(
                {
                    "terminal_id": terminal.terminal_id,
                    "pid": terminal.process.pid,
                    "pgid": terminal.pgid,
                    "exit_code": terminal.exit_code,
                    "status": terminal.status,
                    "process_group_alive": process_group_alive(terminal.pgid),
                    "leader_alive": process_alive(terminal.process.pid),
                    "output": terminal.output,
                    "output_bytes": terminal.output_bytes,
                    "output_truncated": terminal.output_truncated,
                    "peak_rss_bytes": terminal.peak_rss_bytes,
                    "ownership": ownership,
                    "escaped_processes_alive": terminal.escaped_processes_alive,
                    "audit_error": terminal.audit_error,
                    "process_start_time": terminal.process_start_time,
                    "stop_duration_ms": (reap_completed - stop_started) * 1000,
                    "reap_duration_ms": (reap_completed - kill_completed) * 1000,
                }
            )
            # The stop result is durable before audit. A journal/audit outage
            # must never turn a completed control-lane stop into an RPC error.
            self._store_stop_result(terminal_id, result)
            try:
                await self.emit(
                    "terminal.stopped",
                    {key: value for key, value in result.items() if key != "output"},
                )
            except Exception as error:
                message = str(error)
                if terminal.audit_error and message not in terminal.audit_error:
                    terminal.audit_error = f"{terminal.audit_error}; terminal.stopped: {message}"
                elif terminal.audit_error is None:
                    terminal.audit_error = message
                result["audit_error"] = terminal.audit_error
                result = self._fit_stop_result(result)
                self._store_stop_result(terminal_id, result)
                with contextlib.suppress(Exception):
                    self._record(terminal, terminal.status)
            return result

    async def shutdown(self) -> None:
        for terminal_id in list(self.terminals):
            with contextlib.suppress(Exception):
                await self.stop(terminal_id)
