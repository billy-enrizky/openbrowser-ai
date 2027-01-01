"""Diagnostics for OpenBrowser daemon sockets and orphaned processes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from openbrowser import daemon_scan
from openbrowser.daemon import DAEMON_DIR, IS_WINDOWS, SOCKET_PATH, WINDOWS_PORT, get_socket_path
from openbrowser.daemon_scan import is_daemon_cmdline
from openbrowser.daemon_scan import linux_daemon_candidates as _linux_daemon_candidates
from openbrowser.daemon_scan import macos_daemon_candidates as _macos_daemon_candidates

DAEMON_MODULE = daemon_scan.DAEMON_MODULE
_proc_cmdline = daemon_scan._proc_cmdline


def __getattr__(name: str) -> Any:
    """Import ``psutil`` on first use so the Linux /proc prefilter can skip it."""
    if name == 'psutil':
        import psutil

        globals()['psutil'] = psutil
        return psutil
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def socket_candidates() -> list[Path]:
    """Return the current socket plus OpenBrowser sockets with a sibling PID file.

    A bare ``*.sock`` under the daemon directory is not proof that OpenBrowser
    owns it. Reaping requires either the fixed default socket or a matching
    ``<stem>.pid`` file created by a daemon for that socket.
    """
    sockets = {get_socket_path()}
    directories = {DAEMON_DIR, get_socket_path().parent}
    for directory in directories:
        for path in directory.glob('*.sock'):
            if path == SOCKET_PATH or (path.parent / f'{path.stem}.pid').exists():
                sockets.add(path)
    return sorted(sockets)


def _unix_socket_is_live(path: Path) -> bool:
    """Return False only when a Unix socket is provably absent or refused."""
    import socket

    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(0.2)
    try:
        client.connect(str(path))
        return True
    except (FileNotFoundError, ConnectionRefusedError):
        return False
    except OSError:
        # A timeout or permission error does not prove the daemon is dead.
        return True
    finally:
        client.close()


def _windows_daemon_is_listening(pid: int) -> bool:
    """Return True when the process owns the daemon's loopback listener."""
    import psutil

    try:
        for connection in psutil.net_connections(kind='tcp'):
            if (
                connection.pid == pid
                and connection.status == psutil.CONN_LISTEN
                and connection.laddr
                and connection.laddr.port == WINDOWS_PORT
            ):
                return True
    except (psutil.AccessDenied, OSError):
        return True
    return False


def daemon_processes(candidates: list[int] | None = None) -> list[dict[str, Any]]:
    """Return this user's OpenBrowser daemon processes and their socket context.

    When ``candidates`` is given, only those PIDs are inspected instead of
    running a full ``psutil.process_iter`` scan.
    """
    if candidates is None:
        candidates = _linux_daemon_candidates()
        if candidates is None:
            candidates = _macos_daemon_candidates()
    if candidates is not None and not candidates:
        return []
    import psutil

    try:
        current_user = psutil.Process().username()
    except (psutil.Error, OSError):
        return []

    rows: list[dict[str, Any]] = []

    def _candidate_processes(pids: list[int]):
        for pid in pids:
            try:
                yield psutil.Process(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                continue

    processes = psutil.process_iter(['pid']) if candidates is None else _candidate_processes(candidates)
    for process in processes:
        try:
            # Optional process reads belong inside this candidate's error boundary.
            cmdline = process.cmdline() or []
            if not is_daemon_cmdline(cmdline):
                continue
            if process.username() != current_user:
                continue
            environment: dict[str, str] = {}
            socket_known = True
            try:
                environment = {
                    str(key): str(value)
                    for key, value in (process.environ() or {}).items()
                }
            except (psutil.AccessDenied, OSError):
                socket_known = False

            if IS_WINDOWS:
                socket_path = None
                socket_exists = socket_known and _windows_daemon_is_listening(process.pid)
                socket_live = socket_exists
            elif socket_known and environment:
                raw_socket = environment.get('OPENBROWSER_SOCKET')
                if raw_socket:
                    resolved_socket = Path(raw_socket).expanduser()
                else:
                    daemon_home = environment.get('HOME')
                    resolved_socket = (
                        Path(daemon_home).expanduser() / '.openbrowser' / 'daemon.sock'
                        if daemon_home
                        else None
                    )
                if resolved_socket is not None and resolved_socket.is_absolute():
                    socket_path = str(resolved_socket)
                    socket_exists = resolved_socket.exists()
                    socket_live = socket_exists and _unix_socket_is_live(resolved_socket)
                else:
                    socket_known = False
                    socket_path = None
                    socket_exists = False
                    socket_live = True
            else:
                socket_known = False
                socket_path = None
                socket_exists = False
                socket_live = True
            created = float(process.create_time() or time.time())
            rows.append(
                {
                    'pid': process.pid,
                    'create_time': created,
                    'age_seconds': max(0.0, time.time() - created),
                    'socket': socket_path,
                    'socket_known': socket_known,
                    'socket_exists': socket_exists,
                    'socket_live': socket_live,
                    'cmdline': ' '.join(str(part) for part in cmdline),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
            continue
    return sorted(rows, key=lambda row: row['pid'])


def reap_orphan_processes(*, min_age_seconds: float = 30.0, timeout: float = 5.0) -> list[dict[str, Any]]:
    """Terminate this user's daemon processes that have no live socket."""
    import psutil

    results: list[dict[str, Any]] = []
    for row in daemon_processes():
        orphaned = row['socket_known'] and not row['socket_live']
        if not orphaned:
            results.append({**row, 'reaped': False, 'reason': 'socket is live or unknown'})
            continue
        if row['age_seconds'] < min_age_seconds:
            results.append({**row, 'reaped': False, 'reason': 'process is too young'})
            continue
        try:
            process = psutil.Process(row['pid'])
            if abs(float(process.create_time()) - float(row['create_time'])) > 1e-6:
                results.append({**row, 'reaped': False, 'reason': 'process identity changed'})
                continue
            cmdline_parts = process.cmdline()
            if not is_daemon_cmdline(cmdline_parts):
                results.append({**row, 'reaped': False, 'reason': 'process identity changed'})
                continue
            if row['socket'] and _unix_socket_is_live(Path(row['socket'])):
                results.append({**row, 'reaped': False, 'reason': 'socket is live or unknown'})
                continue
            process.terminate()
            try:
                process.wait(timeout=timeout)
            except psutil.TimeoutExpired:
                process.kill()
                process.wait(timeout=timeout)
            results.append({**row, 'reaped': True, 'reason': 'orphaned'})
        except psutil.NoSuchProcess:
            results.append({**row, 'reaped': True, 'reason': 'already gone'})
        except Exception as error:
            results.append({**row, 'reaped': False, 'reason': f'{type(error).__name__}: {error}'})
    return results
