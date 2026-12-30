"""Diagnostics for OpenBrowser daemon sockets and orphaned processes."""

from __future__ import annotations

import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

from openbrowser.daemon import DAEMON_DIR, IS_WINDOWS, SOCKET_PATH, WINDOWS_PORT, get_socket_path

DAEMON_MODULE = 'openbrowser.daemon.server'


def __getattr__(name: str) -> Any:
    """Import ``psutil`` on first use so the Linux /proc prefilter can skip it."""
    if name == 'psutil':
        import psutil

        globals()['psutil'] = psutil
        return psutil
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def _proc_cmdline(pid: int, root: str = '/proc') -> list[str]:
    """Return one Linux command line using the same rules as psutil."""
    try:
        with open(f'{root}/{pid}/cmdline', 'rb') as handle:
            raw = handle.read()
    except OSError:
        return []
    if not raw:
        return []
    data = raw.decode('utf-8', 'surrogateescape')
    separator = '\x00' if data.endswith('\x00') else ' '
    if data.endswith(separator):
        data = data[:-1]
    parts = data.split(separator)
    # Some processes replace their cmdline with space-separated text while the
    # block still ends with a null byte, so mirror psutil's fallback.
    if separator == '\x00' and len(parts) == 1 and ' ' in data:
        parts = data.split(' ')
    return parts


def _linux_daemon_candidates(root: str = '/proc') -> list[int] | None:
    """Return Linux PIDs whose /proc command line runs the daemon module.

    Returns None when the /proc prefilter cannot answer, so the psutil scan
    still runs on every other platform and mount.
    """
    if not sys.platform.startswith('linux') or not os.path.isdir(root):
        return None
    try:
        names = os.listdir(root)
    except OSError:
        return None
    candidates: list[int] = []
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if is_daemon_cmdline(_proc_cmdline(pid, root)):
            candidates.append(pid)
    return candidates


def is_daemon_cmdline(cmdline: Any) -> bool:
    """Return True only when the interpreter itself runs the daemon module.

    Reject script paths, ``-c`` programs, and later ``-m`` arguments that are
    merely forwarded to another program.
    """
    if not isinstance(cmdline, (list, tuple)) or len(cmdline) < 3:
        return False
    arguments = [str(part) for part in cmdline]
    executable = Path(arguments[0]).name.lower()
    if not (executable.startswith('python') or executable.startswith('pypy')):
        return False
    for index in range(1, len(arguments) - 1):
        argument = arguments[index]
        if argument == '-c':
            return False
        if argument == '-m':
            return arguments[index + 1] == DAEMON_MODULE
        if not argument.startswith('-'):
            # A script path selects the program before any later -m option.
            return False
    return False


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


def daemon_processes() -> list[dict[str, Any]]:
    """Return this user's OpenBrowser daemon processes and their socket context."""
    candidates = _linux_daemon_candidates()
    if candidates is not None and not candidates:
        return []
    import psutil

    try:
        current_user = psutil.Process().username()
    except (psutil.Error, OSError):
        return []

    rows: list[dict[str, Any]] = []
    for process in psutil.process_iter(['pid']):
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
