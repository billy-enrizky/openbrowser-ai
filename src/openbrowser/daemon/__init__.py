# src/openbrowser/daemon/__init__.py
"""Shared constants for daemon server and client."""

import os
from pathlib import Path

DAEMON_DIR = Path.home() / '.openbrowser'
SOCKET_PATH = DAEMON_DIR / 'daemon.sock'
PID_PATH = DAEMON_DIR / 'daemon.pid'

IS_WINDOWS = os.name == 'nt'
WINDOWS_PORT = 19222

# AF_UNIX sun_path is 104 bytes on macOS. Leave a margin for the null byte and
# platform differences. Windows uses a TCP port and never takes this path.
UNIX_SOCKET_PATH_LIMIT = 100

# EX_TEMPFAIL: another process owns daemon startup for this socket, so the
# caller should wait for that owner instead of treating this as a hard failure.
EXIT_OWNER_BUSY = 75


def _uid() -> str:
    getuid = getattr(os, 'getuid', None)
    return str(getuid()) if callable(getuid) else 'user'


def _socket_path_fits(path: Path) -> bool:
    return len(str(path).encode('utf-8')) <= UNIX_SOCKET_PATH_LIMIT


def _fallback_roots() -> list[Path]:
    import tempfile

    roots: list[Path] = []
    for base in (Path(tempfile.gettempdir()), Path('/tmp')):
        candidate = base / f'openbrowser-{_uid()}'
        if candidate not in roots:
            roots.append(candidate)
    return roots


def get_socket_path() -> Path:
    """Return a daemon socket path that fits the AF_UNIX limit.

    ``OPENBROWSER_SOCKET`` is respected exactly. The default path under the
    home directory is used when it fits. Long home directories, common with
    temporary profiles, fall back to a short hashed path under a private
    per-user directory so distinct homes never share a socket.
    """
    override = os.environ.get('OPENBROWSER_SOCKET')
    if override:
        return Path(override).expanduser()
    if _socket_path_fits(SOCKET_PATH):
        return SOCKET_PATH
    import hashlib

    digest = hashlib.sha256(str(SOCKET_PATH).encode('utf-8')).hexdigest()[:12]
    candidates = [root / f'{digest}.sock' for root in _fallback_roots()]
    for candidate in candidates:
        if _socket_path_fits(candidate):
            return candidate
    return candidates[-1]


def ensure_socket_parent(path: Path | None = None) -> Path:
    """Create the socket parent and keep a fallback directory private.

    The fallback lives in a world-writable temporary directory, so it is
    opened without following symlinks, checked for ownership, and restricted
    to the current user. A normal home directory keeps the existing behavior.
    """
    socket_path = path or get_socket_path()
    parent = socket_path.parent
    if IS_WINDOWS:
        parent.mkdir(parents=True, exist_ok=True)
        return parent
    if socket_path.suffix not in {'.lock', '.pid', '.log'} and not _socket_path_fits(socket_path):
        raise OSError(
            f'daemon_socket_path_too_long: {socket_path} exceeds {UNIX_SOCKET_PATH_LIMIT} bytes. '
            'Set OPENBROWSER_SOCKET to a shorter path or use a shorter home directory.'
        )
    if parent not in _fallback_roots():
        parent.mkdir(parents=True, exist_ok=True)
        return parent
    parent.mkdir(mode=0o700, exist_ok=True)
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(parent, flags)
    try:
        info = os.fstat(descriptor)
        if callable(getattr(os, 'getuid', None)) and info.st_uid != os.getuid():
            raise OSError(f'daemon_socket_fallback_dir_not_owned: {parent}')
        if info.st_mode & 0o077:
            os.fchmod(descriptor, 0o700)
    finally:
        os.close(descriptor)
    return parent


def get_pid_path() -> Path:
    """Return the PID file path, derived from the socket path to avoid collisions."""
    sock = get_socket_path()
    return sock.parent / (sock.stem + '.pid')


def get_log_path() -> Path:
    """Return a log path owned by the daemon socket."""
    sock = get_socket_path()
    if sock == SOCKET_PATH:
        return DAEMON_DIR / 'daemon.log'
    return sock.parent / (sock.stem + '.log')
