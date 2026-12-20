"""MCP Server for openbrowser -- CodeAgent code execution via Model Context Protocol.

Exposes ``execute_code`` plus lifecycle diagnostics and recovery tools.
``execute_code`` runs Python code in a persistent namespace with browser
automation functions (navigate, click, evaluate, etc.).

Usage:
    uvx openbrowser-ai --mcp

Or as an MCP server in Claude Desktop or other MCP clients:
    {
        "mcpServers": {
            "openbrowser": {
                "command": "uvx",
                "args": ["openbrowser-ai", "--mcp"]
            }
        }
    }
"""

from __future__ import annotations

import os
import sys

# Set environment variables BEFORE any openbrowser imports to prevent early logging
os.environ['OPENBROWSER_LOGGING_LEVEL'] = 'critical'
os.environ['OPENBROWSER_SETUP_LOGGING'] = 'false'

import asyncio
import contextlib
import inspect
import io
import json
import logging
import shutil
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
	from openbrowser.mcp.schema import CompiledSchema

# Configure logging for MCP mode - redirect to stderr but preserve critical diagnostics
logging.basicConfig(
	stream=sys.stderr, level=logging.WARNING, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', force=True
)

import importlib.util

try:
	PSUTIL_AVAILABLE = importlib.util.find_spec('psutil') is not None
except (ImportError, ValueError):
	PSUTIL_AVAILABLE = False


class _LazyPsutilProxy:
	"""Defer importing psutil until first attribute access while preserving unittest.mock.patch seams."""

	def __init__(self) -> None:
		self._module: Any = None

	def _load(self) -> Any:
		if self._module is None:
			import psutil as _psutil

			self._module = _psutil
		return self._module

	def __getattr__(self, name: str) -> Any:
		return getattr(self._load(), name)


psutil: Any = _LazyPsutilProxy()

# Add src/ to path if running from source (NOT openbrowser/ which would shadow the pip mcp package)
_src_dir = str(Path(__file__).parent.parent.parent)
if _src_dir not in sys.path:
	sys.path.insert(0, _src_dir)

from openbrowser.mcp.protocol import (
	LEGACY_PROTOCOL_VERSIONS,
	MODERN_PROTOCOL_VERSION,
	ProtocolRpcError,
)


def _configure_mcp_server_logging():
	"""Configure logging for MCP server mode -- redirect all logs to stderr to prevent JSON RPC interference."""
	os.environ['OPENBROWSER_LOGGING_LEVEL'] = 'warning'
	os.environ['OPENBROWSER_SETUP_LOGGING'] = 'false'

	logging.root.handlers = []
	stderr_handler = logging.StreamHandler(sys.stderr)
	stderr_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
	logging.root.addHandler(stderr_handler)
	logging.root.setLevel(logging.CRITICAL)

	for name in list(logging.root.manager.loggerDict.keys()):
		logger_obj = logging.getLogger(name)
		logger_obj.handlers = []
		logger_obj.setLevel(logging.CRITICAL)
		logger_obj.addHandler(stderr_handler)
		logger_obj.propagate = False


_configure_mcp_server_logging()

# Suppress all logging for MCP mode
logging.disable(logging.CRITICAL)

# Import openbrowser modules. The browser, tools, and filesystem stacks are
# imported on first context use: a client that only calls server/discover,
# tools/list, or web_search never needs them, and deferring them lets the
# first execute_code overlap those imports with Chrome startup.
from openbrowser.browser.lifecycle import (
	LifecycleMachine,
	LifecyclePhase,
	LifecycleTransitionError,
)
from openbrowser.code_use.executor import DEFAULT_MAX_OUTPUT_CHARS, CodeExecutor, output_limit_for_executor
from openbrowser.code_use.prewarm import join_namespace_import, start_namespace_import

# These names are bound on first context use. Keeping them as module globals
# preserves the seam that tests and embedders replace with fakes.
BrowserProfile: Any = None
BrowserSession: Any = None
CodeAgentTools: Any = None


def _ensure_browser_stack(*, include_tools: bool = True) -> None:
	"""Import the browser stack and optionally the action registry on first context use."""
	global BrowserProfile, BrowserSession, CodeAgentTools
	if BrowserProfile is None or BrowserSession is None:
		from openbrowser.browser import BrowserProfile as profile_cls
		from openbrowser.browser import BrowserSession as session_cls

		if BrowserProfile is None:
			BrowserProfile = profile_cls
		if BrowserSession is None:
			BrowserSession = session_cls
	if include_tools and CodeAgentTools is None:
		from openbrowser.tools.service import CodeAgentTools as tools_cls

		CodeAgentTools = tools_cls


def _downloads_summary(session: object):
	"""Import the download summary helper on first use."""
	from openbrowser.browser.download_state import downloads_summary

	return downloads_summary(session)  # type: ignore[arg-type]


def create_namespace(*args, **kwargs):
	"""Resolve the code-use namespace factory on first use.

	Keeping a module-level callable preserves the seam that tests and embedders
	replace while letting the server import without the data-science stack.
	"""
	from openbrowser.code_use.namespace import create_namespace as implementation

	return implementation(*args, **kwargs)


from openbrowser.config import (
	CONFIG,
	ConfigStartupError,
	apply_managed_browser_profile_defaults,
	get_default_profile,
)


def _filesystem_available() -> bool:
	try:
		return importlib.util.find_spec('openbrowser.filesystem.file_system') is not None
	except (ImportError, ValueError):
		return False


FILESYSTEM_AVAILABLE = _filesystem_available()
FileSystem: Any = None


class _LazyFileSystemProxy:
	"""Defer importing and initializing FileSystem until first attribute access."""

	__slots__ = ('_instance', '_workspace_dir')

	def __init__(self, workspace_dir: Path) -> None:
		self._workspace_dir = workspace_dir
		self._instance: Any = None

	def _resolve(self) -> Any:
		if self._instance is None:
			_ensure_file_system()
			self._instance = FileSystem(base_dir=str(self._workspace_dir), create_default_files=False)
		return self._instance

	def __getattr__(self, name: str) -> Any:
		return getattr(self._resolve(), name)

	def __repr__(self) -> str:
		if self._instance is not None:
			return repr(self._instance)
		return f'<LazyFileSystem base_dir={str(self._workspace_dir)!r}>'


def _ensure_file_system() -> None:
	"""Import the FileSystem class on first use."""
	global FileSystem
	if FileSystem is None:
		from openbrowser.filesystem.file_system import FileSystem as fs_cls

		FileSystem = fs_cls

logger = logging.getLogger(__name__)

from openbrowser.mcp.cancellation import _CleanupOutcome, _drain_owned_completion

_MCP_WORKSPACE_ROOT = os.environ.get('OPENBROWSER_MCP_WORKSPACE_DIR', '').strip()

_PARTIAL_RUN_WARNING = 'The code may have partially run; run get_status before retrying.'
_MCP_PROFILE_PREFIX = 'mcp-'
_MCP_PROFILE_PERSISTENCE_MARKER = '.openbrowser-persistent-profile'
_MCP_PROFILE_STALE_AFTER_SECONDS = 7 * 24 * 60 * 60
_MCP_PROFILE_SWEEP_MAX_COUNT = 32
_MCP_PROFILE_SWEEP_MAX_BYTES = 512 * 1024 * 1024
_MCP_PROFILE_CLEANUP_LOCK = '.mcp-profile-cleanup.lock'


def _env_flag(name: str) -> bool:
	"""Return True when an environment flag uses a conventional true value."""
	return os.environ.get(name, '').strip().lower() in {'1', 'true', 'yes', 'on'}


def _storage_state_items(value: object, key: str) -> list[object]:
	"""Return a storage-state list, or an empty list for malformed input."""
	if not isinstance(value, dict):
		return []
	items = value.get(key)
	return list(items) if isinstance(items, list) else []


def _storage_state_identity(item: object, *, kind: str) -> tuple[object, ...] | None:
	"""Return a stable identity for one cookie or origin entry."""
	if not isinstance(item, dict):
		return None
	if kind == 'cookies':
		return (item.get('domain'), item.get('path'), item.get('name'))
	return (item.get('origin'),)


def _merge_storage_state(existing: object, incoming: dict[str, object]) -> dict[str, object]:
	"""Merge storage-state lists without dropping either side's entries."""
	merged = deepcopy(existing) if isinstance(existing, dict) else {}
	for key in ('cookies', 'origins'):
		items = _storage_state_items(merged, key)
		positions = {
			identity: index
			for index, item in enumerate(items)
			if (identity := _storage_state_identity(item, kind=key)) is not None
		}
		for item in _storage_state_items(incoming, key):
			identity = _storage_state_identity(item, kind=key)
			if identity is not None and identity in positions:
				items[positions[identity]] = item
			else:
				if identity is not None:
					positions[identity] = len(items)
				items.append(item)
		merged[key] = items
	for key, value in incoming.items():
		if key not in {'cookies', 'origins'}:
			merged[key] = deepcopy(value)
	return merged


def _read_storage_state(path: Path) -> dict[str, object] | None:
	"""Read a regular, non-symlink storage-state object."""
	try:
		if path.is_symlink() or not path.is_file():
			return None
		value = json.loads(path.read_text(encoding='utf-8'))
	except (OSError, ValueError, TypeError):
		return None
	return value if isinstance(value, dict) else None


def _preserve_managed_login_state(profile_dir: Path, profiles_root: Path) -> bool:
	"""Merge managed storage state into the default profile before deletion."""
	source = profile_dir / 'storage_state.json'
	if not source.exists() and not source.is_symlink():
		return True
	incoming = _read_storage_state(source)
	if incoming is None:
		return False
	destination = profiles_root / 'default' / 'storage_state.json'
	if destination.is_symlink():
		return False
	existing: dict[str, object] = {}
	temporary: Path | None = None
	if destination.exists():
		existing_value = _read_storage_state(destination)
		if existing_value is None:
			return False
		existing = existing_value
	try:
		destination.parent.mkdir(parents=True, exist_ok=True)
		temporary = destination.with_name(f'.{destination.name}.{uuid.uuid4().hex}.tmp')
		temporary.write_text(
			json.dumps(_merge_storage_state(existing, incoming), separators=(',', ':')),
			encoding='utf-8',
		)
		os.replace(temporary, destination)
	except OSError as error:
		logger.warning('Unable to preserve managed login state in %s: %s', destination, error)
		if temporary is not None:
			with contextlib.suppress(OSError):
				temporary.unlink(missing_ok=True)
		return False
	return True


def _bounded_directory_bytes(path: Path, limit: int) -> int | None:
	"""Return the directory byte count, or None when it exceeds the budget."""
	total = 0
	try:
		for root, directories, files in os.walk(path, followlinks=False):
			directories[:] = [
				name for name in directories if not Path(root, name).is_symlink()
			]
			for name in files:
				file_path = Path(root, name)
				try:
					if file_path.is_symlink():
						continue
					total += file_path.stat().st_size
				except OSError:
					continue
				if total > limit:
					return None
	except OSError:
		return None
	return total


def _profile_owner_is_live(profile_dir: Path) -> bool:
	"""Return True when ownership metadata names a live owner or browser."""
	from openbrowser.browser.watchdogs.profile_lease import ProfileLease

	metadata = ProfileLease.read_metadata(profile_dir)
	if metadata is None:
		return False
	if ProfileLease.process_is_alive(metadata.get('owner_pid'), metadata.get('owner_start_time')):
		return True
	browser = metadata.get('browser')
	if not isinstance(browser, dict):
		return False
	import psutil

	try:
		process = psutil.Process(int(browser['pid']))
	except (KeyError, TypeError, ValueError, OSError, psutil.Error):
		return False
	return ProfileLease.process_matches_browser(process, browser)


def _remove_managed_profile_dir(
	profile_dir: Path,
	*,
	profiles_root: Path,
	skip_live_owner: bool,
	lock_held: bool = False,
	preserve_login_state: bool = True,
) -> bool:
	"""Remove one managed profile while holding its lease and the cleanup lock."""
	from filelock import FileLock, Timeout

	from openbrowser.browser.watchdogs.profile_lease import ProfileInUseError, ProfileLease

	if profile_dir.is_symlink() or not profile_dir.is_dir():
		return False
	try:
		root = profiles_root.expanduser().resolve()
		resolved = profile_dir.expanduser().resolve()
		resolved.relative_to(root)
	except (OSError, ValueError):
		return False
	if not resolved.name.startswith(_MCP_PROFILE_PREFIX) or resolved.name == 'default':
		return False
	lock = None
	if not lock_held:
		lock = FileLock(str(root / _MCP_PROFILE_CLEANUP_LOCK))
		try:
			lock.acquire(timeout=0)
		except Timeout:
			return False
	lease = ProfileLease(resolved, instance_id=f'mcp-cleanup-{uuid.uuid4().hex}')
	try:
		lease.acquire()
	except ProfileInUseError:
		if lock is not None:
			lock.release()
		# A live owner keeps its profile. A close has nothing left to remove;
		# a sweep must report that it did not remove this entry.
		return not skip_live_owner
	except Exception:
		if lock is not None:
			lock.release()
		return False
	try:
		if skip_live_owner and _profile_owner_is_live(resolved):
			return False
		if preserve_login_state and not _preserve_managed_login_state(resolved, profiles_root):
			return False
		try:
			shutil.rmtree(resolved)
		except FileNotFoundError:
			return True
		except OSError as error:
			logger.warning('Unable to remove managed MCP profile %s: %s', resolved, error)
			return False
		return True
	finally:
		lease.release()
		if lock is not None:
			lock.release()


def _sweep_stale_managed_profiles(
	profiles_dir: Path | None = None,
	*,
	now: float | None = None,
	max_age_seconds: float = _MCP_PROFILE_STALE_AFTER_SECONDS,
	max_count: int = _MCP_PROFILE_SWEEP_MAX_COUNT,
	max_bytes: int = _MCP_PROFILE_SWEEP_MAX_BYTES,
) -> list[Path]:
	"""Remove old managed profiles under age, count, and byte budgets."""
	from filelock import FileLock, Timeout

	root = Path(profiles_dir or CONFIG.OPENBROWSER_PROFILES_DIR).expanduser()
	if not root.is_dir():
		return []
	lock = FileLock(str(root / _MCP_PROFILE_CLEANUP_LOCK))
	try:
		lock.acquire(timeout=0)
	except Timeout:
		return []
	try:
		cutoff = (time.time() if now is None else now) - max_age_seconds
		candidates: list[tuple[float, Path]] = []
		try:
			with os.scandir(root) as entries:
				for entry in entries:
					if entry.name == 'default' or not entry.name.startswith(_MCP_PROFILE_PREFIX):
						continue
					path = Path(entry.path)
					try:
						if path.is_symlink() or not path.is_dir():
							continue
						if (path / _MCP_PROFILE_PERSISTENCE_MARKER).exists():
							continue
						mtime = path.stat(follow_symlinks=False).st_mtime
					except OSError:
						continue
					if mtime >= cutoff:
						continue
					candidates.append((mtime, path))
		except OSError as error:
			logger.warning('Unable to scan managed MCP profiles in %s: %s', root, error)
			return []
		removed: list[Path] = []
		scanned_bytes = 0
		for _mtime, path in sorted(candidates, key=lambda item: item[0])[:max_count]:
			size = _bounded_directory_bytes(path, max_bytes - scanned_bytes)
			if size is None:
				continue
			scanned_bytes += size
			if _remove_managed_profile_dir(
				path,
				profiles_root=root,
				skip_live_owner=True,
				lock_held=True,
				preserve_login_state=False,
			):
				removed.append(path)
		return removed
	finally:
		lock.release()

_MCP_WORKSPACE_DIR = (
	Path(_MCP_WORKSPACE_ROOT).expanduser()
	if _MCP_WORKSPACE_ROOT
	else Path.home() / 'Downloads' / 'openbrowser-mcp' / 'workspace'
)
_CDP_HEALTH_CHECK_TIMEOUT_SECONDS = 2.0
# A known-healthy connection is probed at most once per interval. Any
# unhealthy or missing health claim probes immediately.
_CDP_HEALTH_CHECK_INTERVAL_SECONDS = 1.0

_DEFAULT_MAX_CONTEXTS = 16


def _start_timeout_seconds() -> float:
	raw = os.environ.get('OPENBROWSER_MCP_START_TIMEOUT', '')
	try:
		return max(1.0, float(raw)) if raw else 30.0
	except ValueError:
		return 30.0


def _exec_timeout_seconds() -> float:
	raw = os.environ.get('OPENBROWSER_MCP_EXEC_TIMEOUT', '')
	try:
		return max(1.0, float(raw)) if raw else 110.0
	except ValueError:
		return 110.0


def _task_deadline_monotonic() -> float | None:
	"""Return the absolute task deadline in monotonic time, when the owner sets one.

	The owner passes ``OPENBROWSER_MCP_DEADLINE_EPOCH`` so every call is bounded by
	the task budget, not only by its own timeout. That keeps a late call from
	running past the budget and being killed with no typed result.
	"""
	raw = os.environ.get('OPENBROWSER_MCP_DEADLINE_EPOCH', '')
	if not raw:
		return None
	try:
		remaining = float(raw) - time.time()
	except ValueError:
		return None
	return time.monotonic() + remaining


def _shutdown_timeout_seconds() -> float:
	raw = os.environ.get('OPENBROWSER_SHUTDOWN_TIMEOUT', '')
	try:
		return max(1.0, float(raw)) if raw else 20.0
	except ValueError:
		return 20.0


def _create_mcp_file_system() -> Any:
	"""Create a FileSystem instance for MCP mode, or None if unavailable."""
	if not FILESYSTEM_AVAILABLE:
		return None
	_ensure_file_system()
	return FileSystem(base_dir=str(_MCP_WORKSPACE_DIR), create_default_files=False)


def _max_contexts() -> int:
	"""Read the positive context capacity override, or use the default."""
	raw = os.environ.get('OPENBROWSER_MCP_MAX_CONTEXTS', '')
	try:
		value = int(raw)
	except (TypeError, ValueError):
		return _DEFAULT_MAX_CONTEXTS
	return value if value > 0 else _DEFAULT_MAX_CONTEXTS


_PROCESS_OUTPUT_LOCKS: weakref.WeakKeyDictionary[Any, asyncio.Lock] = weakref.WeakKeyDictionary()


def _process_output_lock() -> asyncio.Lock:
	"""Return one stdout-capture lock for every server on this event loop."""
	loop = asyncio.get_running_loop()
	lock = _PROCESS_OUTPUT_LOCKS.get(loop)
	if lock is None:
		lock = asyncio.Lock()
		_PROCESS_OUTPUT_LOCKS[loop] = lock
	return lock


def _tool_catalog(description: str, *, modern: bool) -> tuple[Any, ...]:
	"""Build the exact legacy or modern catalog from one source."""
	import mcp.types as types

	context_property = {
		'type': 'string',
		'description': (
			'Opaque context handle returned by create_context. Pass the same value '
			'on every stateful call for that context.'
		),
	}
	execute_properties: dict[str, Any] = {
		'code': {
			'type': 'string',
			'description': 'Python code to execute. All browser functions are async (use await).',
		},
		'reset_before': {
			'type': 'boolean',
			'description': (
				'Close the current browser and restart it on the same profile before running the code. '
				'Use after a stuck browser. Login state is preserved.'
			),
			'default': False,
		},
	}
	if modern:
		execute_properties = {'context_id': context_property, **execute_properties}
	execute_schema: dict[str, Any] = {
		'type': 'object',
		'properties': execute_properties,
		'required': ['context_id', 'code'] if modern else ['code'],
	}
	status_schema: dict[str, Any] = {
		'type': 'object',
		'properties': {'context_id': context_property} if modern else {},
		'additionalProperties': False,
	}
	if modern:
		status_schema['required'] = ['context_id']
	reset_properties: dict[str, Any] = {
		'clear_variables': {
			'type': 'boolean',
			'description': 'Also discard user-defined Python variables.',
			'default': False,
		},
	}
	if modern:
		reset_properties = {'context_id': context_property, **reset_properties}
	reset_schema: dict[str, Any] = {
		'type': 'object',
		'properties': reset_properties,
		'additionalProperties': False,
	}
	if modern:
		reset_schema['required'] = ['context_id']

	keyless_note = 'No separate OpenAI, OpenBrowser, or MCP API key is required.'
	execute_description = description if keyless_note in description else f'{keyless_note} {description}'
	execute = types.Tool(
		name='execute_code',
		description=execute_description,
		input_schema=execute_schema,
		annotations=types.ToolAnnotations(
			read_only_hint=False,
			destructive_hint=True,
			open_world_hint=True,
			idempotent_hint=False,
		),
	)
	status = types.Tool(
		name='get_status',
		description=(
			'Return OpenBrowser server, browser, profile, and tab state as JSON. '
			'Read-only and does not start a browser or probe CDP health. Use this before retrying a failed task. '
			'When browser.cdp is present, cdp.healthy is the last accepted connect or probe observation '
			'while the lifecycle preserves an active claim; inactive snapshots can report null '
			'and keep the history fields. '
			'Use cdp.phase and cdp.last_error_code before retrying. '
			'cdp.phase is one of disconnected, resolving, connecting, connected, degraded, failed. '
			'cdp.last_error_code is null or not_connected, timeout, connection_closed, '
			'session_not_found, probe_failed, connect_failed, cancelled. '
			'session_not_found can come from target attachment during connect setup. '
			'Use cdp.last_probe_at to tell whether a probe ran. '
			'cdp_connected only means a client object is present. '
			'Root CDP health does not prove a target session, tab, or page can accept commands. '
			'When browser.health is present, phase is unknown, healthy, degraded, crashed, stopped, or failed. '
			'health is the last event-driven crash or setup observation plus a status-time local process check, '
			'not a live page probe. '
			'Use last_focus_recovery_outcome, target_crash_count, and process_present before retrying. '
			'Wait while recovery is pending. Reset only when no usable target exists. '
			'process_present is null when the published root is not bound to the recorded local owner, '
			'or when process identity is inconclusive. That includes remote, stopped, or ambiguous local sessions. '
			'A missing health block means no browser session exists.'
			+ (' Requires context_id from create_context.' if modern else '')
		),
		input_schema=status_schema,
		annotations=types.ToolAnnotations(
			read_only_hint=True,
			destructive_hint=False,
			open_world_hint=False,
			idempotent_hint=True,
		),
	)
	reset = types.Tool(
		name='reset_browser',
		description=(
			'Close the current browser session and release its lock. '
			'Cookies, localStorage, and login state are saved automatically and restored on the next '
			'execute_code call because the same browser profile is reused; do not export cookies manually '
			'before calling reset_browser. '
			'Scalar and scalar-only container variables are preserved unless clear_variables is true. '
			'Functions, modules, browser-bound objects, cyclic values, and names that shadow '
			'framework bindings are dropped and reported in namespace_transfer. '
			'The next execute_code call restarts the browser on the same profile.'
			+ (' Requires context_id from create_context.' if modern else '')
		),
		input_schema=reset_schema,
		annotations=types.ToolAnnotations(
			read_only_hint=False,
			destructive_hint=True,
			open_world_hint=False,
			idempotent_hint=True,
		),
	)
	web_search = types.Tool(
		name='web_search',
		description=(
			'Run OpenBrowser web search without requiring a context_id. '
			'The fast path is browserless; a keyless provider miss uses one headless Bing fallback. '
			'No separate OpenAI, OpenBrowser, or MCP API key is required. '
			'Returns a JSON array with title, url, and snippet fields. Snippets are discovery previews. '
			'Scrape and read the source page before citing it. Values above 20 are capped at 20.'
		),
		input_schema={
			'type': 'object',
			'properties': {
				'query': {'type': 'string', 'minLength': 1, 'maxLength': 2048},
				'max_results': {
					'type': 'integer',
					'minimum': 1,
					'default': 5,
					'description': 'Maximum results. Values above 20 are capped at 20.',
				},
				'backend': {
					'type': 'string',
					'minLength': 1,
					'maxLength': 256,
					'default': 'auto',
					'description': 'DDGS backend or comma-delimited backends.',
				},
				'region': {'type': 'string', 'minLength': 1, 'maxLength': 32, 'default': 'us-en'},
				'safe_search': {
					'type': 'string',
					'enum': ['on', 'moderate', 'off'],
					'default': 'moderate',
				},
				'timelimit': {
					'type': 'string',
					'maxLength': 64,
					'description': 'Optional DDGS time limit, such as d, w, m, or y.',
				},
			},
			'required': ['query'],
			'additionalProperties': False,
		},
		annotations=types.ToolAnnotations(
			read_only_hint=True,
			destructive_hint=False,
			open_world_hint=True,
			idempotent_hint=False,
		),
	)
	scrape = types.Tool(
		name='scrape_web',
		description=(
			'Fetch one HTTP(S) URL without starting a browser and without a context_id. '
			'No separate OpenAI, OpenBrowser, or MCP API key is required. '
			'This is the no-Blink, no-V8 mode: it does not run JavaScript, take screenshots, '
			'use browser cookies, or fall back to a browser. Use it for server-rendered pages. '
			'Returns JSON with url, title, format, content, stats, and engine_used=http. '
			'If the page needs JavaScript, use execute_code with a browser context.'
		),
		input_schema={
			'type': 'object',
			'properties': {
				'url': {'type': 'string', 'minLength': 1, 'maxLength': 8192},
				'format': {
					'type': 'string',
					'enum': ['markdown', 'text', 'html', 'links', 'json'],
					'default': 'markdown',
				},
				'selector': {'type': 'string', 'minLength': 1},
				'timeout_ms': {'type': 'integer', 'minimum': 1, 'maximum': 120_000},
				'max_chars': {'type': 'integer', 'minimum': 0},
				'extract_links': {'type': 'boolean', 'default': False},
				'only_main_content': {'type': 'boolean', 'default': False},
				'include_tags': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1},
				'exclude_tags': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1},
			},
			'required': ['url'],
			'additionalProperties': False,
		},
		annotations=types.ToolAnnotations(
			read_only_hint=True,
			destructive_hint=False,
			open_world_hint=True,
			idempotent_hint=True,
		),
	)
	if not modern:
		return (execute, status, reset, web_search)

	create = types.Tool(
		name='create_context',
		description=(
			'Create an isolated OpenBrowser context and return its context_id. '
			'No separate OpenAI, OpenBrowser, or MCP API key is required. '
			'No browser starts until the first execute_code call. '
			'Call this once, then pass context_id to execute_code, get_status, and reset_browser. '
			'The context lives until close_context or server exit and cannot be resumed by a new server process. '
			'Close it with close_context when finished.'
		),
		input_schema={
			'type': 'object',
			'properties': {
				'locale': {
					'type': 'string',
					'description': (
						'Optional BCP 47 locale for this context, for example ja-JP. Sets navigator.language, '
						'navigator.languages, Accept-Language, and Intl formatting.'
					),
				},
				'timezone_id': {
					'type': 'string',
					'description': (
						'Optional IANA timezone for this context, for example Asia/Tokyo. Aligns '
						'Intl.DateTimeFormat and Date with the proxy exit region.'
					),
				},
			},
			'additionalProperties': False,
		},
		output_schema={
			'type': 'object',
			'properties': {'context_id': context_property},
			'required': ['context_id'],
			'additionalProperties': False,
		},
		annotations=types.ToolAnnotations(
			read_only_hint=False,
			destructive_hint=False,
			open_world_hint=False,
			idempotent_hint=False,
		),
	)
	close = types.Tool(
		name='close_context',
		description=(
			'Close an OpenBrowser context and release its browser and profile. '
			'The context_id cannot be used after a successful close.'
		),
		input_schema={
			'type': 'object',
			'properties': {'context_id': context_property},
			'required': ['context_id'],
			'additionalProperties': False,
		},
		output_schema={
			'type': 'object',
			'properties': {
				'context_id': context_property,
				'status': {'type': 'string', 'enum': ['closed', 'close_failed']},
				'error_code': {'type': ['string', 'null']},
				'retryable': {'type': 'boolean'},
				'error_category': {
					'type': ['string', 'null'],
					'enum': ['retryable', 'fatal', 'cleanup_unverified', 'user_action_required', None],
				},
			},
			'required': ['context_id', 'status', 'retryable'],
			'additionalProperties': False,
		},
		annotations=types.ToolAnnotations(
			read_only_hint=False,
			destructive_hint=True,
			open_world_hint=False,
			idempotent_hint=True,
		),
	)
	return (create, execute, status, reset, close, web_search, scrape)


def _ensure_all_loggers_use_stderr():
	"""Ensure ALL loggers only output to stderr, not stdout."""
	stderr_handler = None
	for handler in logging.root.handlers:
		if hasattr(handler, 'stream') and handler.stream == sys.stderr:  # type: ignore
			stderr_handler = handler
			break

	if not stderr_handler:
		stderr_handler = logging.StreamHandler(sys.stderr)
		stderr_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

	logging.root.handlers = [stderr_handler]
	logging.root.setLevel(logging.CRITICAL)

	for name in list(logging.root.manager.loggerDict.keys()):
		logger_obj = logging.getLogger(name)
		logger_obj.handlers = [stderr_handler]
		logger_obj.setLevel(logging.CRITICAL)
		logger_obj.propagate = False


_ensure_all_loggers_use_stderr()


# Detect the SDK without importing it. The lean stdio transport imports this
# module for the application runtime, then answers discovery from the static
# catalog without paying for mcp, pydantic protocol models, or jsonschema
# startup costs.
MCP_AVAILABLE = importlib.util.find_spec('mcp') is not None


def __getattr__(name: str):
	"""Resolve SDK-only names for compatibility with existing embedders."""
	if name in {'types', 'MCPError', 'CacheHint', 'Server', 'ServerRequestContext'}:
		if name == 'types':
			import mcp.types as value
		elif name == 'MCPError':
			from mcp import MCPError as value
		else:
			from mcp.server import CacheHint as cache_hint
			from mcp.server import Server as server_class
			from mcp.server import ServerRequestContext as request_context

			value = {'CacheHint': cache_hint, 'Server': server_class, 'ServerRequestContext': request_context}[name]
		globals()[name] = value
		return value
	raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

try:
	from openbrowser.telemetry import MCPServerTelemetryEvent, ProductTelemetry

	TELEMETRY_AVAILABLE = True
except ImportError:
	TELEMETRY_AVAILABLE = False

from openbrowser.utils import get_openbrowser_version


def get_parent_process_cmdline() -> str | None:
	"""Get the command line of all parent processes up the chain.

	Retained for existing callers outside telemetry. Never send this through
	telemetry: parent command lines can contain user prompts and secrets.
	"""
	if not PSUTIL_AVAILABLE:
		return None

	try:
		cmdlines = []
		current_process = psutil.Process()
		parent = current_process.parent()

		while parent:
			try:
				cmdline = parent.cmdline()
				if cmdline:
					cmdlines.append(' '.join(cmdline))
			except (psutil.AccessDenied, psutil.NoSuchProcess):
				pass

			try:
				parent = parent.parent()
			except (psutil.AccessDenied, psutil.NoSuchProcess):
				break

		return ';'.join(cmdlines) if cmdlines else None
	except Exception:
		return None


def _mcp_telemetry_enabled() -> bool:
	"""MCP telemetry requires both the MCP opt-in and the global telemetry switch."""
	return bool(
		TELEMETRY_AVAILABLE
		and getattr(CONFIG, 'MCP_TELEMETRY', False)
		and getattr(CONFIG, 'ANONYMIZED_TELEMETRY', False)
	)


from openbrowser.code_use.descriptions import (
	EXECUTE_CODE_DESCRIPTION as _EXECUTE_CODE_DESCRIPTION,
)
from openbrowser.code_use.descriptions import (
	EXECUTE_CODE_DESCRIPTION_COMPACT as _EXECUTE_CODE_DESCRIPTION_COMPACT,
)
from openbrowser.code_use.namespace_transfer import (
	NamespaceTransfer,
	transfer_namespace,
)
from openbrowser.mcp.catalog import (
	compact_descriptions_enabled,
	execute_code_enabled,
	load_tool_definitions,
)


def _compile_tool_definitions(definitions: dict[str, dict[str, Any]]) -> dict[str, CompiledSchema]:
	"""Compile every input schema and validate every output schema once."""
	from openbrowser.mcp.schema import compile_schema

	compiled: dict[str, CompiledSchema] = {}
	for name, tool in definitions.items():
		compiled[name] = compile_schema(tool['inputSchema'])
		output_schema = tool.get('outputSchema')
		if output_schema is not None:
			compile_schema(output_schema, allow_null=True)
	return compiled


def _resolve_headless(env_value: str) -> tuple[bool, str]:
	"""Resolve headless mode from the environment, defaulting to headless.

	A stored profile can carry headless=False from an older session. Without an
	explicit ``OPENBROWSER_HEADLESS`` opt-in, the MCP server must never open a
	visible window.
	"""
	raw = (env_value or '').strip().lower()
	if raw in ('true', '1', 'yes'):
		return True, 'environment'
	if raw in ('false', '0', 'no'):
		return False, 'environment'
	return True, 'default'


class _BrowserOwner:
	"""Own the browser, namespace, profile, and lifecycle for one context."""

	def __init__(
		self,
		*,
		owner_id: str,
		config: dict[str, Any],
		session_timeout_minutes: int = 10,
		adapter: Any = None,
		workspace_dir: Path | None = None,
		downloads_dir: Path | None = None,
		profile_overrides: dict[str, Any] | None = None,
	):
		self.owner_id = owner_id
		self._adapter = adapter
		self.config = config
		self._profile_overrides = dict(profile_overrides or {})
		self.browser_session: Any = None
		self._retained_prelaunched: Any = None
		self._browser_lifecycle = LifecycleMachine(f'mcp_browser:{owner_id}')
		self._browser_generation = 0
		self._pending_variables: dict[str, Any] = {}
		self._last_namespace_transfer: dict[str, object] = {}
		self._profile_summary: dict[str, Any] | None = None
		self._managed_profile_dir: Path | None = None
		self._managed_storage_state: Path | None = None
		self._workspace_dir = workspace_dir or (_MCP_WORKSPACE_DIR / owner_id)
		self._downloads_dir = downloads_dir or (Path.home() / 'Downloads' / 'openbrowser-mcp' / owner_id)
		self._file_system: Any = None
		try:
			max_output = int(os.environ.get('OPENBROWSER_MAX_OUTPUT', '0'))
		except (ValueError, TypeError):
			max_output = 0
		self._executor = CodeExecutor(max_output_chars=max_output if max_output > 0 else DEFAULT_MAX_OUTPUT_CHARS)
		self._tools: Any = None
		self._tools_generation: int | None = None

		# Session management
		self.session_timeout_minutes = session_timeout_minutes
		self._last_activity = time.time()
		self._lifecycle_lock = asyncio.Lock()
		self._execution_lock = asyncio.Lock()
		self._execution_task: asyncio.Task[Any] | None = None
		self._last_execute_outcome: ToolCallOutcome | None = None
		self._last_cdp_probe_at: float | None = None

	def _carry_namespace(
		self,
		old_namespace: dict[str, Any] | None,
		old_session: Any,
	) -> NamespaceTransfer:
		"""Classify the old namespace before rebuilding the browser."""
		transfer = transfer_namespace(old_namespace or {}, old_browser_session=old_session)
		if transfer.warnings:
			logger.warning('Namespace transfer: %s', '; '.join(transfer.warnings))
		self._last_namespace_transfer = transfer.to_dict()
		return transfer

	def _merge_pending_variables(self, transfer: NamespaceTransfer) -> None:
		"""Merge carried values into the pending set, dropping internal names."""
		merged = {**self._pending_variables, **transfer.variables}
		self._pending_variables = {
			key: value for key, value in merged.items() if isinstance(key, str) and not key.startswith('_')
		}

	def _server(self) -> Any:
		"""Return the adapter that owns server-wide state, or this legacy owner."""
		return self._adapter if self._adapter is not None else self

	def _startup_config(self) -> Any:
		"""Return the server-level frozen config result."""
		return self._server()._startup_config_result

	@property
	def _namespace(self) -> dict[str, Any] | None:
		"""Compatibility view of the executor's single active namespace."""
		return self._executor.namespace

	@_namespace.setter
	def _namespace(self, namespace: dict[str, Any] | None) -> None:
		self._executor.set_namespace(namespace)

	def _create_owner_file_system(self) -> Any:
		"""Create one FileSystem per owner and reuse it across namespace rebuilds."""
		if not FILESYSTEM_AVAILABLE:
			return None
		if self._file_system is None:
			if FileSystem is None:
				self._file_system = _LazyFileSystemProxy(self._workspace_dir)
			else:
				self._file_system = FileSystem(base_dir=str(self._workspace_dir), create_default_files=False)
		return self._file_system

	async def _handle_tool(self, name: str, arguments: dict[str, Any]) -> str | ToolCallOutcome:
		"""Dispatch one MCP tool call to its implementation."""
		if name == 'execute_code':
			code = arguments.get('code', '')
			if not code.strip():
				return ToolCallOutcome.text('Error: No code provided', is_error=True)
			return await self._execute_code_outcome(
				code, reset_before=bool(arguments.get('reset_before', False))
			)
		if name == 'get_status':
			return json.dumps(self._status_payload(), indent=2)
		if name == 'reset_browser':
			return await self._reset_browser(clear_variables=bool(arguments.get('clear_variables', False)))
		raise ProtocolRpcError(code=-32602, message=f'Unknown tool: {name}')

	def _configured_storage_source(self) -> object:
		"""Resolve the configured storage source without starting a browser."""
		if self._profile_summary:
			mode = self._profile_summary.get('storage_state_mode')
			if mode == 'memory':
				return {}
			if mode == 'file':
				return self._profile_summary.get('storage_state')
			if mode == 'none':
				return None
			return self._profile_summary.get('storage_state')
		try:
			profile_config = dict(get_default_profile(self.config))
		except Exception:
			return None
		configured = profile_config.get('storage_state')
		if isinstance(configured, dict):
			return configured
		if configured is not None and not isinstance(configured, (str, Path)):
			return configured
		if profile_config.get('user_data_dir'):
			return configured
		return self._managed_storage_state_path_preview()

	def _managed_storage_state_path_preview(self) -> Path:
		"""Compute the managed state path without creating configuration directories."""
		config_dir_env = os.getenv('OPENBROWSER_CONFIG_DIR')
		if config_dir_env:
			config_dir = Path(config_dir_env).expanduser().resolve()
		else:
			config_dir = CONFIG.XDG_CONFIG_HOME / 'openbrowser'
		return config_dir / 'profiles' / f'mcp-{self.owner_id}' / 'storage_state.json'

	def _build_browser_profile(self):
		"""Build a BrowserProfile from config with MCP defaults."""
		from openbrowser.browser.profile_provenance import ProfileProvenance, ProfileValueSource

		profile_config = dict(get_default_profile(self.config))
		explicit_user_data_dir = profile_config.get('user_data_dir')
		defaults = {
			'downloads_path': str(self._downloads_dir),
			'wait_between_actions': 0.5,
			'keep_alive': True,
			'device_scale_factor': 1.0,
			'disable_security': False,
			'enable_default_extensions': False,
			'headless': True,
		}
		provenance = ProfileProvenance()
		provenance.record_mapping(defaults, ProfileValueSource.DEFAULT)
		provenance.record_mapping(profile_config, ProfileValueSource.CONFIG)
		provenance.record_defaults(
			{'channel': None, 'executable_path': None, 'args': [], 'proxy': None}
		)
		env_user_data = os.environ.get('OPENBROWSER_USER_DATA_DIR')
		if env_user_data and str(profile_config.get('user_data_dir') or '') == env_user_data:
			provenance.record(
				'user_data_dir', profile_config.get('user_data_dir'), ProfileValueSource.ENVIRONMENT
			)
		env_storage = os.environ.get('OPENBROWSER_STORAGE_STATE')
		if env_storage and str(profile_config.get('storage_state') or '') == env_storage:
			provenance.record(
				'storage_state', profile_config.get('storage_state'), ProfileValueSource.ENVIRONMENT
			)
		if isinstance(profile_config.get('proxy'), dict) and any(
			os.environ.get(name)
			for name in (
				'OPENBROWSER_PROXY_URL',
				'OPENBROWSER_NO_PROXY',
				'OPENBROWSER_PROXY_USERNAME',
				'OPENBROWSER_PROXY_PASSWORD',
			)
		):
			provenance.record('proxy', profile_config.get('proxy'), ProfileValueSource.ENVIRONMENT)
		profile_data = {**defaults, **profile_config}
		headless, headless_source = _resolve_headless(os.environ.get('OPENBROWSER_HEADLESS', ''))
		profile_data['headless'] = headless
		provenance.record(
			'headless',
			headless,
			ProfileValueSource.ENVIRONMENT if headless_source == 'environment' else ProfileValueSource.DEFAULT,
		)

		env_render_mode = os.environ.get('OPENBROWSER_RENDER_MODE', '').strip().lower()
		if env_render_mode:
			from openbrowser.browser.profile import RenderMode

			try:
				render_mode = RenderMode(env_render_mode)
			except ValueError:
				logger.warning(
					'Ignoring invalid OPENBROWSER_RENDER_MODE=%r; expected full, lightweight, or no-render',
					env_render_mode,
				)
			else:
				profile_data['render_mode'] = render_mode.value
				provenance.record('render_mode', render_mode.value, ProfileValueSource.ENVIRONMENT)

		env_text_only = os.environ.get('OPENBROWSER_TEXT_ONLY', '').strip().lower()
		if env_text_only in ('true', '1', 'yes'):
			profile_data['text_only'] = True
			provenance.record('text_only', True, ProfileValueSource.ENVIRONMENT)

		env_block = os.environ.get('OPENBROWSER_BLOCK_RESOURCES', '').strip().lower()
		if env_block:
			block_fields = {
				'css': 'block_css',
				'images': 'block_images',
				'fonts': 'block_fonts',
				'media': 'block_media',
				'scripts': 'block_scripts',
			}
			requested = {item.strip() for item in env_block.split(',') if item.strip()}
			unknown = requested - set(block_fields)
			if unknown:
				logger.warning(
					'Ignoring unknown OPENBROWSER_BLOCK_RESOURCES entries: %s',
					', '.join(sorted(unknown)),
				)
			for key in sorted(requested & set(block_fields)):
				profile_data[block_fields[key]] = True
				provenance.record(block_fields[key], True, ProfileValueSource.ENVIRONMENT)

		if explicit_user_data_dir:
			# Explicit paths are intentionally shared and protected by the
			# profile lease. Never silently replace one with a temporary path.
			managed_default_dir = None
		else:
			managed_default_dir = self._get_managed_profile_dir()
			profile_data['user_data_dir'] = str(managed_default_dir)
			provenance.record('user_data_dir', profile_data['user_data_dir'], ProfileValueSource.MANAGED)
			configured_storage_state = profile_data.get('storage_state')
			if configured_storage_state is None or isinstance(configured_storage_state, (str, Path)):
				storage_state_path = managed_default_dir / 'storage_state.json'
				self._seed_managed_storage_state(storage_state_path, source=configured_storage_state)
				profile_data['storage_state'] = str(storage_state_path)
				provenance.record(
					'storage_state', profile_data['storage_state'], ProfileValueSource.MANAGED
				)
			else:
				# In-memory Playwright storage state is already isolated per profile
				# object. Do not coerce it into a shared filesystem path.
				profile_data['storage_state'] = deepcopy(configured_storage_state)
				provenance.record(
					'storage_state', profile_data['storage_state'], ProfileValueSource.CONFIG
				)

		if self._profile_overrides:
			profile_data.update(self._profile_overrides)
			provenance.record_mapping(self._profile_overrides, ProfileValueSource.CALLER)
		before_managed = dict(profile_data)
		profile_data = apply_managed_browser_profile_defaults(profile_data, managed_default_dir)
		provenance.record_changes(before_managed, profile_data, ProfileValueSource.MANAGED)
		if profile_data.get('storage_state') is None:
			provenance.record_defaults({'storage_state': None})
		args = list(profile_data.get('args') or [])
		ownership_marker = f'--openbrowser-instance-id={self.owner_id}'
		if not any(argument.startswith('--openbrowser-instance-id=') for argument in args):
			args.append(ownership_marker)
			provenance.record('args', args, ProfileValueSource.MANAGED)
		profile_data['args'] = args
		_ensure_browser_stack(include_tools=False)
		profile = BrowserProfile(**profile_data)
		provenance.refresh_from_profile(profile)
		storage_state = profile.storage_state
		if isinstance(storage_state, (str, Path)):
			storage_state_mode = 'file'
			storage_state_summary = str(storage_state)
		elif isinstance(storage_state, dict):
			storage_state_mode = 'memory'
			storage_state_summary = None
		else:
			storage_state_mode = 'none'
			storage_state_summary = None
		self._profile_summary = {
			'user_data_dir': str(profile.user_data_dir) if profile.user_data_dir else None,
			'headless': profile.headless,
			'render_mode': profile.effective_render_mode.value,
			'storage_state': storage_state_summary,
			'storage_state_mode': storage_state_mode,
			'instance_id': self.owner_id,
			'resolution': provenance.to_dict(),
		}
		return profile

	def _get_managed_profile_dir(self) -> Path:
		"""Return the stable isolated profile directory for this MCP instance."""
		managed_dir = self._managed_profile_dir
		if managed_dir is None:
			managed_dir = CONFIG.OPENBROWSER_PROFILES_DIR / f'{_MCP_PROFILE_PREFIX}{self.owner_id}'
			self._managed_profile_dir = managed_dir
		managed_dir.mkdir(parents=True, exist_ok=True)
		if self._profile_persistence_configured():
			(managed_dir / _MCP_PROFILE_PERSISTENCE_MARKER).touch(exist_ok=True)
		return managed_dir

	def _profile_persistence_configured(self) -> bool:
		"""Return True when the operator asked to keep managed profiles."""
		if _env_flag('OPENBROWSER_MCP_PROFILE_PERSISTENCE'):
			return True
		try:
			profile_config = dict(get_default_profile(self.config))
		except Exception:
			return False
		return bool(profile_config.get('user_data_dir')) or profile_config.get('storage_state') is not None

	def _cleanup_managed_profile(self) -> bool:
		"""Remove this owner's managed profile after a confirmed close."""
		managed_dir = self._managed_profile_dir
		if managed_dir is None:
			return True
		if self._profile_persistence_configured():
			(managed_dir / _MCP_PROFILE_PERSISTENCE_MARKER).touch(exist_ok=True)
			return True
		profiles_root = Path(CONFIG.OPENBROWSER_PROFILES_DIR).expanduser()
		if managed_dir.name != f'{_MCP_PROFILE_PREFIX}{self.owner_id}':
			logger.warning('Refusing to remove unexpected managed profile path: %s', managed_dir)
			return False
		if not _remove_managed_profile_dir(
			managed_dir,
			profiles_root=profiles_root,
			skip_live_owner=False,
		):
			return False
		self._managed_profile_dir = None
		self._managed_storage_state = None
		return True

	def _seed_managed_storage_state(self, destination: Path, source: str | Path | None = None) -> None:
		"""Copy configured or default state once into this instance's profile."""
		if destination.exists():
			self._managed_storage_state = destination
			return

		source_path = (
			Path(source).expanduser() if source else CONFIG.OPENBROWSER_PROFILES_DIR / 'default' / 'storage_state.json'
		)
		if source_path.is_file():
			destination.parent.mkdir(parents=True, exist_ok=True)
			shutil.copy2(source_path, destination)
		self._managed_storage_state = destination

	async def _ensure_namespace(self, *, start_timeout: float | None = None):
		"""Lazily initialize browser session, tools, and namespace on first use."""
		if self._namespace is not None:
			return

		async with self._lifecycle_lock:
			if self._namespace is not None:
				return
			if self._retained_prelaunched is not None:
				raise RuntimeError(
					'A prelaunched browser cleanup is still unverified; close the context before retrying'
				)
			self._tools = None
			self._tools_generation = None
			if self.browser_session is not None:
				raise RuntimeError('A previous browser session still owns resources after cleanup failed')

			CONFIG.require_browser_start_allowed(self._startup_config())
			_ensure_all_loggers_use_stderr()
			if self._browser_lifecycle.phase not in (LifecyclePhase.STOPPED, LifecyclePhase.FAILED):
				try:
					self._browser_lifecycle.transition(LifecyclePhase.STOPPING, reason='reinitializing browser')
					self._browser_lifecycle.transition(
						LifecyclePhase.STOPPED,
						reason='browser reinitialized',
						increment_generation=True,
					)
				except LifecycleTransitionError:
					pass
			self._browser_lifecycle.transition(LifecyclePhase.STARTING, reason='browser start requested')

			# Import the browser classes first; on a cold start before BrowserSession
			# has been imported, fork Chrome early so BrowserProfile/BrowserSession/
			# bubus imports (~70 ms) overlap with Chrome's ~300 ms C++ boot.
			session = None
			prelaunched = None
			try:
				if (
					BrowserSession is None
					and BrowserProfile is None
					and 'openbrowser.browser.session' not in sys.modules
				):
					from openbrowser.browser.prelaunch import try_prelaunch_for_mcp

					prelaunched = await try_prelaunch_for_mcp(
						self.config,
						managed_default_dir=self._get_managed_profile_dir(),
						owner_id=self.owner_id,
						profiles_dir=CONFIG.OPENBROWSER_PROFILES_DIR,
					)
				profile = self._build_browser_profile()
				_ensure_browser_stack(include_tools=False)
				assert BrowserSession is not None
				session = BrowserSession(browser_profile=profile)
				if prelaunched is not None:
					session._prelaunched_browser = prelaunched
					prelaunched = None
				self.browser_session = session
				await asyncio.wait_for(
					session.start(),
					timeout=start_timeout if start_timeout is not None else _start_timeout_seconds(),
				)
				session.seed_generation(self._browser_generation)

				# Create namespace (CodeAgentTools is materialized lazily unless patched by a caller/test)
				join_namespace_import(start_namespace_import())
				if CodeAgentTools is not None:
					self._tools = CodeAgentTools()
					self._tools_generation = self._browser_generation
				else:
					self._tools = None
					self._tools_generation = self._browser_generation

				self._namespace = create_namespace(
					browser_session=self.browser_session,
					tools=self._tools,
					file_system=self._create_owner_file_system(),
				)
				for key, value in self._pending_variables.items():
					if not key.startswith('__') and key not in self._namespace:
						self._namespace[key] = value
				self._pending_variables.clear()
				self._browser_lifecycle.transition(LifecyclePhase.READY, reason='browser ready')
				try:
					from openbrowser.browser.events import prebuild_warm_event_schemas

					asyncio.get_running_loop().call_later(0.05, prebuild_warm_event_schemas)
				except Exception:
					pass
			except BaseException as error:
				if prelaunched is not None:
					from openbrowser.browser.prelaunch import PrelaunchCleanupError

					if not await prelaunched.abort():
						self._retained_prelaunched = prelaunched
						raise PrelaunchCleanupError('Prelaunched browser cleanup could not be verified') from error
					prelaunched = None
				from openbrowser.browser.cdp_connection import sanitize_error_detail

				message = f'{type(error).__name__}: {sanitize_error_detail(error) or type(error).__name__}'
				self._browser_lifecycle.fail(message, reason='browser start failed')
				logger.error('Failed to initialize browser session: %s', error)
				if session is not None:
					cleanup = await self._kill_session_safely(session)
					if not cleanup.succeeded:
						logger.error('Failed to clean up browser session after initialization failure')
					if cleanup.succeeded and self.browser_session is session:
						self.browser_session = None
					if cleanup.succeeded:
						self._namespace = None
						self._tools = None
						self._tools_generation = None
					if cleanup.caller_cancellation is not None and not isinstance(error, asyncio.CancelledError):
						raise cleanup.caller_cancellation
				raise

	async def _ensure_namespace_with_retry(
		self, *, start_timeout: float | None, deadline: float | None
	) -> ToolCallOutcome | None:
		"""Start the browser, retrying once after a verified cleanup on timeout."""
		try:
			await self._ensure_namespace(start_timeout=start_timeout)
			return None
		except TimeoutError:
			attempt_timeout = start_timeout if start_timeout is not None else _start_timeout_seconds()
			if self.browser_session is not None or self._retained_prelaunched is not None:
				return ToolCallOutcome.text(
					'Error: Browser startup timed out and cleanup could not be verified. '
					'Run get_status before retrying.',
					is_error=True,
				)
			retry_timeout: float | None = None
			if deadline is not None:
				remaining = deadline - time.monotonic()
				if remaining <= 0:
					return ToolCallOutcome.text(
						f'Error: Browser startup timed out after {attempt_timeout:g}s and no time remains '
						'for a retry. Run get_status before retrying.',
						is_error=True,
					)
				retry_timeout = min(_start_timeout_seconds(), remaining)
			try:
				await self._ensure_namespace(start_timeout=retry_timeout)
				return None
			except TimeoutError:
				return ToolCallOutcome.text(
					f'Error: Browser startup timed out after 2 attempts of up to {attempt_timeout:g}s. '
					'Run get_status before retrying. Set OPENBROWSER_MCP_START_TIMEOUT to a higher value '
					'on a slow host.',
					is_error=True,
				)
			except Exception as retry_error:
				from openbrowser.browser.cdp_connection import sanitize_error_detail

				safe_retry_error = sanitize_error_detail(retry_error) or type(retry_error).__name__
				return ToolCallOutcome.text(
					f'Error: Browser startup retry failed: {type(retry_error).__name__}: {safe_retry_error}\n\n'
					'Run get_status before retrying.',
					is_error=True,
				)

	async def _is_cdp_alive(self, *, deadline: float | None = None) -> bool:
		"""Check if the browser session's CDP WebSocket is still connected."""
		if not self.browser_session:
			return False
		timeout = _CDP_HEALTH_CHECK_TIMEOUT_SECONDS
		if deadline is not None:
			remaining = deadline - time.monotonic()
			if remaining <= 0:
				return False
			timeout = min(timeout, remaining)
		probe = getattr(self.browser_session, 'probe_cdp_connection', None)
		if not inspect.iscoroutinefunction(probe):
			return False
		try:
			health = await probe(timeout_seconds=timeout)
		except asyncio.CancelledError:
			raise
		except Exception:
			self._last_cdp_probe_at = None
			return False
		alive = getattr(health, 'client_present', False) is True and getattr(health, 'healthy', False) is True
		self._last_cdp_probe_at = time.monotonic() if alive else None
		return alive

	def _cdp_probe_due(self) -> bool:
		"""Return whether the pre-flight CDP probe is due for this warm call."""
		session = self.browser_session
		if session is None:
			return False
		snapshot = getattr(session, 'cdp_connection_health', None)
		if not callable(snapshot):
			return True
		try:
			health = snapshot()
		except Exception:
			return True
		if getattr(health, 'client_present', None) is not True or getattr(health, 'healthy', None) is not True:
			return True
		last_probe = self._last_cdp_probe_at
		if last_probe is None:
			return True
		return time.monotonic() - last_probe >= _CDP_HEALTH_CHECK_INTERVAL_SECONDS

	async def _force_cleanup_after_kill_failure(self, session: Any) -> bool:
		"""Best-effort force cleanup after a startup-timeout kill failure."""
		start_task = getattr(session, '_start_task', None)
		if isinstance(start_task, asyncio.Task) and not start_task.done():
			logger.warning('Browser kill failed; waiting for the in-flight start task before force cleanup')
			with contextlib.suppress(BaseException):
				await asyncio.wait_for(asyncio.shield(start_task), timeout=2.0)
		force_raw = getattr(session, '_force_stop_retained_browser_bounded', None)
		if not callable(force_raw):
			logger.warning('Browser kill failed and the session has no retained-browser force stop')
			return False
		force = cast(Callable[[], Awaitable[BaseException | None]], force_raw)
		with contextlib.suppress(BaseException):
			error = await force()
			if error is None:
				checker = getattr(session, '_watchdog_has_live_resources', None)
				watchdog = getattr(session, '_local_browser_watchdog', None)
				if callable(checker):
					live = bool(checker(watchdog))
					if live:
						logger.warning('Retained-browser force cleanup left live resources')
					return not live
			else:
				logger.warning('Retained-browser force cleanup failed: %s: %s', type(error).__name__, error)
		return False

	async def _kill_session_safely(self, session: Any) -> _CleanupOutcome:
		"""Complete owned cleanup without confusing worker and caller cancellation."""

		async def owned_cleanup() -> bool:
			try:
				timeout = _shutdown_timeout_seconds()
				result = session.kill()
				if inspect.isawaitable(result):
					await asyncio.wait_for(result, timeout=timeout)
				else:
					from openbrowser.browser.events import BrowserStopEvent

					event = session.event_bus.dispatch(BrowserStopEvent(force=True))
					if inspect.isawaitable(event):
						await asyncio.wait_for(event, timeout=timeout)
					event_result = getattr(event, 'event_result', None)
					if callable(event_result):
						result = event_result(raise_if_any=True, raise_if_none=False)
						if inspect.isawaitable(result):
							await asyncio.wait_for(result, timeout=timeout)
				return True
			except BaseException as error:
				logger.warning('Browser kill failed: %s: %s', type(error).__name__, error)
				return await self._force_cleanup_after_kill_failure(session)

		cleanup_task = asyncio.create_task(owned_cleanup())
		completion = asyncio.gather(cleanup_task, return_exceptions=True)
		caller_cancellation = await _drain_owned_completion(completion)
		result = completion.result()[0]
		return _CleanupOutcome(result is True, caller_cancellation)

	async def _recover_browser_session(self, *, deadline: float | None = None) -> None:
		"""Serialize recovery with execution and lifecycle cleanup."""
		if self._execution_task is asyncio.current_task():
			await self._recover_browser_session_locked(deadline=deadline)
			return

		async with self._execution_lock:
			await self._recover_browser_session_locked(deadline=deadline)

	async def _recover_browser_session_locked(self, *, deadline: float | None = None) -> None:
		"""Kill the dead browser session and create a fresh one.

		Called when we detect the CDP WebSocket has disconnected (e.g. Chrome
		crashed or a navigation broke the connection).  Re-creates the
		BrowserSession and rebuilds the namespace so the next execute_code
		call works transparently.
		"""
		async with self._lifecycle_lock:
			if self.browser_session and await self._is_cdp_alive(deadline=deadline):
				return

			CONFIG.require_browser_start_allowed(self._startup_config())
			logger.info('CDP connection lost, recovering browser session')
			try:
				self._browser_lifecycle.transition(LifecyclePhase.RECOVERING, reason='cdp connection lost')
			except LifecycleTransitionError:
				self._browser_lifecycle.transition(LifecyclePhase.STARTING, reason='cdp connection lost')

			# 1. Tear down the old session
			old_session = self.browser_session
			old_ns = self._namespace or {}
			if old_session:
				cleanup = await self._kill_session_safely(old_session)
				if cleanup.succeeded and self.browser_session is old_session:
					self.browser_session = None
				if cleanup.succeeded:
					self._namespace = None
				if not cleanup.succeeded:
					self._browser_lifecycle.fail(
						'Unable to safely close the old browser session during recovery',
						reason='browser recovery cleanup failed',
					)
				if cleanup.caller_cancellation is not None:
					if cleanup.succeeded:
						self._merge_pending_variables(self._carry_namespace(old_ns, old_session))
						try:
							self._browser_lifecycle.transition(
								LifecyclePhase.STOPPED,
								reason='browser recovery interrupted',
								increment_generation=True,
							)
						except LifecycleTransitionError:
							pass
					raise cleanup.caller_cancellation
				if not cleanup.succeeded:
					raise RuntimeError('Unable to safely close the old browser session during recovery')
			else:
				self._namespace = None

			if deadline is not None and time.monotonic() >= deadline:
				self._merge_pending_variables(self._carry_namespace(old_ns, old_session))
				self._browser_generation += 1
				try:
					self._browser_lifecycle.transition(
						LifecyclePhase.STOPPED,
						reason='recovery deadline exhausted',
						increment_generation=True,
					)
				except LifecycleTransitionError:
					pass
				raise TimeoutError('Browser recovery exceeded the execution deadline')

			# 2. Create a brand-new session. The local watchdog owns its profile
			# lease and can reclaim only its recorded browser process.
			try:
				profile = self._build_browser_profile()
				_ensure_browser_stack()
				session = BrowserSession(browser_profile=profile)
			except BaseException as error:
				from openbrowser.browser.cdp_connection import sanitize_error_detail

				safe_error = f'{type(error).__name__}: {sanitize_error_detail(error) or type(error).__name__}'
				self._browser_lifecycle.fail(safe_error, reason='browser recovery failed')
				self.browser_session = None
				self._namespace = None
				self._merge_pending_variables(self._carry_namespace(old_ns, old_session))
				raise

			self.browser_session = session
			try:
				start_timeout = (
					min(_start_timeout_seconds(), max(0.1, deadline - time.monotonic()))
					if deadline is not None
					else _start_timeout_seconds()
				)
				await asyncio.wait_for(session.start(), timeout=start_timeout)
				self._browser_generation += 1
				session.seed_generation(self._browser_generation)

				# 3. Rebuild namespace with the new session (preserving user variables)
				_ensure_browser_stack()
				self._tools = CodeAgentTools()
				self._tools_generation = self._browser_generation
				self._namespace = create_namespace(
					browser_session=self.browser_session,
					tools=self._tools,
					file_system=self._create_owner_file_system(),
				)
				# Carry only scalars and scalar containers from the old namespace.
				transfer = self._carry_namespace(old_ns, old_session)
				for key, value in transfer.variables.items():
					if key not in self._namespace:
						self._namespace[key] = value

				self._executor.set_namespace(self._namespace)
				self._browser_lifecycle.transition(
					LifecyclePhase.READY,
					reason='browser recovered',
					increment_generation=True,
				)
			except BaseException as error:
				from openbrowser.browser.cdp_connection import sanitize_error_detail

				safe_error = f'{type(error).__name__}: {sanitize_error_detail(error) or type(error).__name__}'
				self._browser_lifecycle.fail(safe_error, reason='browser recovery failed')
				cleanup = await self._kill_session_safely(session)
				if not cleanup.succeeded:
					logger.error('Failed to clean up replacement browser session')
				if cleanup.succeeded and self.browser_session is session:
					self.browser_session = None
				self._namespace = None
				# The next start must not lose ordinary user values because this
				# recovery failed after the old session was torn down.
				self._merge_pending_variables(self._carry_namespace(old_ns, old_session))
				if cleanup.caller_cancellation is not None and not isinstance(error, asyncio.CancelledError):
					raise cleanup.caller_cancellation
				raise

			logger.info('Browser session recovered successfully')

	def _is_connection_error(self, exc_or_text) -> bool:
		"""Return True if the error indicates a dead CDP connection."""
		keywords = ('connectionclosederror', 'no close frame', 'websocket', 'connection closed')
		if isinstance(exc_or_text, str):
			text = exc_or_text.lower()
		else:
			text = f'{type(exc_or_text).__name__}: {exc_or_text}'.lower()
		return any(kw in text for kw in keywords)

	async def _execute_code_outcome(self, code: str, *, reset_before: bool = False) -> ToolCallOutcome:
		"""Serialize execution and return the explicit tool-call outcome."""
		server = self._server()
		loop = asyncio.get_running_loop()
		if server._output_lock is None or server._output_lock_loop is not loop:
			server._output_lock = _process_output_lock()
			server._output_lock_loop = loop
		timeout = _exec_timeout_seconds()
		deadline = time.monotonic() + timeout
		task_deadline = _task_deadline_monotonic()
		if task_deadline is not None:
			deadline = min(deadline, task_deadline)
		if time.monotonic() >= deadline:
			return ToolCallOutcome.text(
				'Error: No execution time remains in the task budget. Write the deliverables from '
				'the output you already have, then finish.',
				is_error=True,
			)

		async def acquire(lock: asyncio.Lock) -> bool:
			remaining = deadline - time.monotonic()
			if remaining <= 0:
				return False
			try:
				await asyncio.wait_for(lock.acquire(), timeout=remaining)
				return True
			except TimeoutError:
				return False

		if not await acquire(self._execution_lock):
			return ToolCallOutcome.text(
				f'Error: Execution timed out after {timeout:g}s while waiting for the context execution lock. '
				'The code may still be running. Run get_status before retrying.',
				is_error=True,
			)
		try:
			self._execution_task = asyncio.current_task()
			try:
				if not await acquire(server._output_lock):
					return ToolCallOutcome.text(
						f'Error: Execution timed out after {timeout:g}s while waiting for the shared output lock. '
						'Another context is still executing. Run get_status before retrying.',
						is_error=True,
					)
				try:
					self._last_execute_outcome = None
					locked_result = await self._execute_code_locked(
						code, deadline=deadline, reset_before=reset_before
					)
					if isinstance(locked_result, ToolCallOutcome):
						return locked_result
					outcome = self._last_execute_outcome
					if outcome is not None:
						return outcome
					return ToolCallOutcome.text(str(locked_result))
				finally:
					server._output_lock.release()
			finally:
				self._last_activity = time.time()
				self._execution_task = None
		finally:
			self._execution_lock.release()

	async def _execute_code(self, code: str, *, reset_before: bool = False) -> str:
		"""Return execute_code text for direct callers; use the outcome at the tool boundary."""
		outcome = await self._execute_code_outcome(code, reset_before=reset_before)
		return outcome.content[0]['text']

	async def _execute_code_locked(
		self, code: str, *, deadline: float | None = None, reset_before: bool = False
	) -> str:
		"""Execute Python and retain the structured outcome for the tool boundary."""
		outcome = await self._execute_code_locked_outcome(
			code, deadline=deadline, reset_before=reset_before
		)
		self._last_execute_outcome = outcome
		return outcome.content[0]['text']

	async def _execute_code_locked_outcome(
		self, code: str, *, deadline: float | None = None, reset_before: bool = False
	) -> ToolCallOutcome:
		"""Execute Python in the persistent namespace."""
		now = time.monotonic()
		if deadline is not None and now >= deadline:
			return ToolCallOutcome.text(
				'Error: Execution timed out before browser startup. Run get_status before retrying.',
				is_error=True,
			)
		if reset_before:
			try:
				reset_text = await self._reset_browser_locked(clear_variables=False)
			except Exception as reset_error:
				from openbrowser.browser.cdp_connection import sanitize_error_detail

				safe_reset_error = sanitize_error_detail(reset_error) or type(reset_error).__name__
				return ToolCallOutcome.text(
					f'Error: reset_before failed: {type(reset_error).__name__}: {safe_reset_error}\n\n'
					'Run get_status before retrying.',
					is_error=True,
				)
			try:
				reset_payload = json.loads(reset_text)
			except (TypeError, ValueError):
				reset_payload = None
			if not isinstance(reset_payload, dict) or reset_payload.get('ok') is not True:
				return ToolCallOutcome.text(reset_text, is_error=True)
			now = time.monotonic()
			if deadline is not None and now >= deadline:
				return ToolCallOutcome.text(
					'Error: Execution timed out during reset_before. Run get_status before retrying.',
					is_error=True,
				)
		start_timeout = min(_start_timeout_seconds(), deadline - now) if deadline is not None else None
		had_session = self.browser_session is not None
		startup_failure = await self._ensure_namespace_with_retry(
			start_timeout=start_timeout, deadline=deadline
		)
		if startup_failure is not None:
			return startup_failure
		assert self._namespace is not None

		# Keep executor in sync (namespace may be set externally, e.g. tests)
		if not self._executor.initialized:
			self._executor.set_namespace(self._namespace)

		self._last_activity = time.time()

		# Pre-flight: check if CDP is still alive and recover if needed.
		# Skip the redundant probe when _ensure_namespace just started a fresh
		# browser session on this call (no session existed beforehand).
		if (
			had_session
			and self.browser_session
			and self._cdp_probe_due()
			and not await self._is_cdp_alive(deadline=deadline)
		):
			if deadline is not None and time.monotonic() >= deadline:
				return ToolCallOutcome.text(
					'Error: Execution timed out during the browser health check. Run get_status before retrying.',
					is_error=True,
				)
			try:
				await self._recover_browser_session(deadline=deadline)
			except ConfigStartupError:
				raise
			except Exception as recovery_err:
				from openbrowser.browser.cdp_connection import sanitize_error_detail

				logger.error('Pre-flight CDP recovery failed: %s', recovery_err)
				safe_error = sanitize_error_detail(recovery_err) or type(recovery_err).__name__
				return ToolCallOutcome.text(
					'Error: Browser connection lost and recovery failed: '
					f'{type(recovery_err).__name__}: {safe_error}\n\n'
					'Run get_status, then reset_browser before retrying.',
					is_error=True,
				)
		if deadline is not None and time.monotonic() >= deadline:
			return ToolCallOutcome.text(
				'Error: Execution timed out after browser recovery. Run get_status before retrying.',
				is_error=True,
			)

		# Execute via shared CodeExecutor with a bound that leaves room for the
		# calling agent to receive the timeout message before its own timeout.
		try:
			remaining = deadline - time.monotonic() if deadline is not None else _exec_timeout_seconds()
			if remaining <= 0:
				return ToolCallOutcome.text(
					'Error: Execution timed out before user code could run. Run get_status before retrying.',
					is_error=True,
				)
			partial_stdout = io.StringIO()
			result = await asyncio.wait_for(
				self._executor.execute(code, stdout=partial_stdout),
				timeout=remaining,
			)
		except TimeoutError:
			partial_text = partial_stdout.getvalue().strip()
			timeout_message = (
				f'Error: Execution timed out after {_exec_timeout_seconds():g}s. '
				'The code may still be running. Run get_status before retrying.'
			)
			if partial_text:
				limit = output_limit_for_executor(self._executor)
				if len(partial_text) > limit:
					partial_text = partial_text[:limit] + f'\n... (truncated, {len(partial_text)} chars total)'
				return ToolCallOutcome.text(
					f'Output before the timeout:\n{partial_text}\n\n{timeout_message}',
					is_error=True,
				)
			return ToolCallOutcome.text(timeout_message, is_error=True)

		# If the error looks like a CDP connection issue, recover the browser
		# but do not run the code again. The first attempt may have changed
		# the page before the connection failed.
		error_text = result.error or result.output
		if not result.success:
			from openbrowser.browser.cdp_connection import sanitize_error_detail

			output_limit = output_limit_for_executor(self._executor)
			safe_output = sanitize_error_detail(
				result.output, max_chars=output_limit, preserve_lines=True
			)
			safe_error = sanitize_error_detail(
				result.error, max_chars=output_limit, preserve_lines=True
			)
			safe_output = safe_output or safe_error or 'Execution failed without diagnostic text'
		else:
			safe_output = result.output
		if not result.success and self._is_connection_error(error_text):
			logger.info('CDP connection error during execution, recovering')
			try:
				await self._recover_browser_session()
			except ConfigStartupError as error:
				from openbrowser.browser.cdp_connection import (
					MAX_ERROR_CHARS,
					bound_text_with_suffix,
					sanitize_error_detail,
				)

				recovery_budget = max(1, output_limit // 4)
				recovery_detail = sanitize_error_detail(
					error.detail, max_chars=recovery_budget, preserve_lines=True
				)
				if recovery_detail:
					partial_budget = max(0, output_limit - len(recovery_detail) - 1)
					partial_detail = (
						sanitize_error_detail(
							result.output or result.error,
							max_chars=partial_budget,
							preserve_lines=True,
						)
						if partial_budget > 0
						else None
					)
					combined_detail = (
						f'{partial_detail}\n{recovery_detail}' if partial_detail else recovery_detail
					)
				else:
					combined_detail = sanitize_error_detail(
						result.output or result.error,
						max_chars=output_limit,
						preserve_lines=True,
					) or 'Execution failed without diagnostic text'
				safe_hint = bound_text_with_suffix(
					error.hint,
					_PARTIAL_RUN_WARNING,
					max_chars=MAX_ERROR_CHARS,
				)
				raise ConfigStartupError(
					error.snapshot,
					code=error.code,
					hint=safe_hint or error.code,
					detail=combined_detail or None,
				) from error
			except Exception as recovery_err:
				from openbrowser.browser.cdp_connection import sanitize_error_detail

				logger.error('CDP recovery failed: %s', recovery_err)
				safe_error = sanitize_error_detail(recovery_err) or type(recovery_err).__name__
				return ToolCallOutcome.text(
					f'{safe_output}\n\n[openbrowser] Browser recovery failed: '
					f'{type(recovery_err).__name__}: {safe_error}. {_PARTIAL_RUN_WARNING}',
					is_error=True,
				)
			return ToolCallOutcome.text(
				f'{safe_output}\n\n[openbrowser] Browser was recovered. '
				'The code may have partially run. Run get_status before retrying.',
				is_error=True,
			)

		return ToolCallOutcome.text(safe_output, is_error=not result.success)

	def _downloads_snapshot(self) -> dict[str, Any]:
		"""Return a bounded download outcome summary without starting the browser."""
		return _downloads_summary(self.browser_session)

	def _status_payload(self) -> dict[str, Any]:
		"""Build a JSON-safe status snapshot without starting the browser."""
		from openbrowser.config_lifecycle import restart_required
		from openbrowser.tools.action_availability import tool_availability_payload

		browser = self._browser_lifecycle.snapshot().to_dict()
		if self.browser_session is not None and hasattr(self.browser_session, 'lifecycle_snapshot'):
			try:
				snapshot = self.browser_session.lifecycle_snapshot()
				if isinstance(snapshot, dict):
					browser = snapshot
			except Exception:
				health_snapshot = getattr(self.browser_session, 'cdp_connection_health', None)
				if callable(health_snapshot):
					with contextlib.suppress(Exception):
						health_value = health_snapshot()
						to_dict = getattr(health_value, 'to_dict', None)
						if callable(to_dict):
							browser['cdp'] = to_dict()
							browser['cdp_connected'] = bool(getattr(health_value, 'client_present', False))
				focus_snapshot = getattr(self.browser_session, 'focus_snapshot', None)
				if callable(focus_snapshot):
					with contextlib.suppress(Exception):
						focus_value = focus_snapshot()
						to_dict = getattr(focus_value, 'to_dict', None)
						if callable(to_dict):
							browser['focus'] = to_dict()
				browser_health = getattr(self.browser_session, 'browser_health_snapshot', None)
				if callable(browser_health):
					with contextlib.suppress(Exception):
						health_value = browser_health()
						if isinstance(health_value, dict):
							browser['health'] = health_value
		if 'focus' not in browser:
			from openbrowser.browser.focus import FocusSnapshot

			browser['focus'] = FocusSnapshot.uninitialized().to_dict()

		namespace_variables = 0
		if self._namespace is not None:
			namespace_variables = sum(1 for key in self._namespace if not key.startswith('__'))

		configured_storage_state = self._configured_storage_source()
		if 'storage_state' in browser and 'storage_state_save' in browser:
			storage_state = browser['storage_state']
			storage_state_save = browser['storage_state_save']
		else:
			from openbrowser.browser.storage_state import (
				load_snapshot_for_configuration,
				save_snapshot_for_configuration,
			)

			storage_state = load_snapshot_for_configuration(configured_storage_state).to_dict()
			storage_state_save = save_snapshot_for_configuration(configured_storage_state).to_dict()

		try:
			version = get_openbrowser_version()
		except Exception:
			version = None

		if (
			self._tools is None
			and self._tools_generation == self._browser_generation
			and self._namespace is not None
			and self.browser_session is not None
		):
			_ensure_browser_stack(include_tools=True)
			self._tools = CodeAgentTools()
		tools_for_status = (
			self._tools
			if (
				self._tools is not None
				and self._tools_generation == self._browser_generation
				and self._namespace is not None
				and self.browser_session is not None
			)
			else None
		)
		tools_snapshot = tool_availability_payload(tools_for_status, browser)
		startup_config = self._startup_config().snapshot
		try:
			current_config = CONFIG.load_result().snapshot
			needs_restart = restart_required(startup_config, current_config)
		except Exception:
			current_config = startup_config
			needs_restart = True

		return {
			'server': self._server()._lifecycle.snapshot().to_dict(),
			'browser': browser,
			'profile': self._profile_summary,
			'instance_id': self._server()._instance_id,
			'context_id': getattr(self, 'context_id', None),
			'namespace_variables': namespace_variables,
			'pending_variables': len(self._pending_variables),
			'namespace_transfer': self._last_namespace_transfer,
			'session_timeout_minutes': self.session_timeout_minutes,
			'exec_timeout': _exec_timeout_seconds(),
			'uptime_seconds': max(0.0, time.time() - self._server()._start_time),
			'version': version,
			'tools': tools_snapshot,
			'downloads': self._downloads_snapshot(),
			'storage_state': storage_state,
			'storage_state_save': storage_state_save,
			'config': {
				'startup': startup_config.to_dict(),
				'current': current_config.to_dict(),
				'restart_required': needs_restart,
			},
		}

	def _browser_status_snapshot(self) -> dict[str, Any]:
		"""Build just the browser lifecycle+focus snapshot without loading status extras."""
		browser = self._browser_lifecycle.snapshot().to_dict()
		if self.browser_session is not None and hasattr(self.browser_session, 'lifecycle_snapshot'):
			try:
				snapshot = self.browser_session.lifecycle_snapshot()
				if isinstance(snapshot, dict):
					browser = snapshot
			except Exception:
				pass
		if 'focus' not in browser:
			from openbrowser.browser.focus import FocusSnapshot

			browser['focus'] = FocusSnapshot.uninitialized().to_dict()
		return browser

	async def _reset_browser(self, *, clear_variables: bool = False) -> str:
		"""Close the current browser and preserve scalar user variables by default."""
		async with self._execution_lock:
			return await self._reset_browser_locked(clear_variables=clear_variables)

	async def _reset_browser_locked(self, *, clear_variables: bool = False) -> str:
		"""Reset while the caller holds the execution lock."""
		async with self._lifecycle_lock:
			session = self.browser_session
			old_namespace = self._namespace or {}
			cleanup = _CleanupOutcome(True)

			if session is not None:
				cleanup = await self._kill_session_safely(session)
				if not cleanup.succeeded:
					self._browser_lifecycle.fail(
						'Unable to close the browser session during reset',
						reason='browser reset failed',
					)
					if cleanup.caller_cancellation is not None:
						raise cleanup.caller_cancellation
					return json.dumps(
						{
							'ok': False,
							'error': 'Unable to close the browser session during reset',
							'browser': self._browser_status_snapshot(),
						},
						indent=2,
					)
				if self.browser_session is session:
					self.browser_session = None

			self._namespace = None
			self._tools = None
			self._tools_generation = None
			if clear_variables:
				self._pending_variables.clear()
				self._last_namespace_transfer = NamespaceTransfer().to_dict()
			else:
				self._merge_pending_variables(self._carry_namespace(old_namespace, session))
			self._browser_generation += 1
			try:
				self._browser_lifecycle.transition(
					LifecyclePhase.STOPPED,
					reason='browser reset',
					increment_generation=True,
				)
			except LifecycleTransitionError:
				pass
			if cleanup.caller_cancellation is not None:
				raise cleanup.caller_cancellation

			return json.dumps(
				{
					'ok': True,
					'message': 'Browser reset',
					'preserved_variables': len(self._pending_variables),
					'namespace_transfer': self._last_namespace_transfer,
					'browser': self._browser_status_snapshot(),
				},
				indent=2,
			)

	async def _shutdown(self) -> None:
		"""Release ownership, separating the shutdown worker from its caller."""

		async def owned_shutdown() -> BaseException | None:
			try:
				await self._shutdown_locked()
			except asyncio.CancelledError:
				raise
			except BaseException as error:
				return error
			return None

		shutdown_task = asyncio.create_task(owned_shutdown())
		completion = asyncio.gather(shutdown_task, return_exceptions=True)
		caller_cancellation = await _drain_owned_completion(completion)
		result = completion.result()[0]
		if isinstance(result, BaseException):
			if self._browser_lifecycle.phase is not LifecyclePhase.FAILED:
				self._browser_lifecycle.fail(result, reason='shutdown failed')
			if caller_cancellation is not None:
				raise caller_cancellation
			if shutdown_task.cancelled():
				raise RuntimeError('Owned shutdown cleanup was cancelled') from result
			raise result
		if caller_cancellation is not None:
			raise caller_cancellation

	async def _close_owned(self) -> None:
		"""Run owner cleanup as an owned worker and drain caller cancellation."""

		async def owned_cleanup() -> None:
			await self._shutdown_owner_locked()

		task = asyncio.create_task(owned_cleanup())
		completion = asyncio.gather(task, return_exceptions=True)
		caller_cancellation = await _drain_owned_completion(completion)
		result = completion.result()[0]
		if caller_cancellation is not None:
			raise caller_cancellation
		if isinstance(result, BaseException):
			raise result

	async def _shutdown_locked(self) -> None:
		"""Subclasses provide their own shutdown boundary."""
		raise NotImplementedError

	async def _shutdown_owner_locked(self) -> None:
		"""Close one owner's browser and namespace while its caller is isolated."""
		async with self._execution_lock, self._lifecycle_lock:
			session = self.browser_session
			if not session:
				self._namespace = None
				self._tools = None
				self._tools_generation = None
				try:
					self._browser_lifecycle.transition(
						LifecyclePhase.STOPPED,
						reason='server shutdown',
						increment_generation=True,
					)
				except LifecycleTransitionError:
					pass
				if not self._cleanup_managed_profile():
					raise RuntimeError(
						'Managed profile cleanup is pending; retry close_context to finish login-state preservation'
					)
				return

			cleanup = await self._kill_session_safely(session)
			if cleanup.succeeded and self.browser_session is session:
				self.browser_session = None
				self._namespace = None
				self._tools = None
				self._tools_generation = None
				try:
					self._browser_lifecycle.transition(
						LifecyclePhase.STOPPED,
						reason='server shutdown',
						increment_generation=True,
					)
				except LifecycleTransitionError:
					pass
			elif not cleanup.succeeded:
				self._browser_lifecycle.fail(
					'Unable to safely close the browser session during shutdown',
					reason='shutdown failed',
				)
				if cleanup.caller_cancellation is not None:
					raise cleanup.caller_cancellation
				raise RuntimeError('Unable to safely close the browser session during shutdown')
			if cleanup.succeeded and not self._cleanup_managed_profile():
				raise RuntimeError(
					'Managed profile cleanup is pending; retry close_context to finish login-state preservation'
				)
			if cleanup.caller_cancellation is not None:
				raise cleanup.caller_cancellation

	async def _cleanup_expired_session(self) -> None:
		"""Close browser session if idle beyond timeout."""
		async with self._execution_lock, self._lifecycle_lock:
			session = self.browser_session
			if not session:
				return

			current_time = time.time()
			timeout_seconds = self.session_timeout_minutes * 60

			if current_time - self._last_activity > timeout_seconds:
				logger.info('Auto-closing idle browser session')
				old_namespace = self._namespace or {}
				cleanup = await self._kill_session_safely(session)
				if cleanup.succeeded and self.browser_session is session:
					self.browser_session = None
					self._namespace = None
					self._tools = None
					self._tools_generation = None
					self._merge_pending_variables(self._carry_namespace(old_namespace, session))
					self._browser_generation += 1
					try:
						self._browser_lifecycle.transition(
							LifecyclePhase.STOPPED,
							reason='idle timeout',
							increment_generation=True,
						)
					except LifecycleTransitionError:
						pass
				elif not cleanup.succeeded:
					self._browser_lifecycle.fail(
						'Unable to close the idle browser session', reason='idle cleanup failed'
					)
					logger.error('Error closing idle session: cleanup failed')
				if cleanup.caller_cancellation is not None:
					raise cleanup.caller_cancellation


class ContextPhase(str, Enum):
	"""The explicit lifecycle of one modern MCP application context."""

	ACTIVE = 'active'
	CLOSING = 'closing'
	CLOSE_FAILED = 'close_failed'
	CLOSED = 'closed'


class ServerAdmission(str, Enum):
	"""Whether the server may admit new context work."""

	RUNNING = 'running'
	STOPPING = 'stopping'
	STOPPED = 'stopped'
	FAILED = 'failed'


@dataclass(frozen=True)
class CloseResult:
	"""Typed outcome of one close attempt, keyed by its context."""

	context_id: str
	status: str
	error_code: str | None = None
	retryable: bool = False

	def __post_init__(self) -> None:
		if self.status == 'closed' and (self.error_code is not None or self.retryable):
			raise ValueError('A closed result has no error and is not retryable')
		if self.status == 'close_failed' and (self.error_code is None or not self.retryable):
			raise ValueError('A close_failed result needs an error code and is retryable')
		if self.status not in {'closed', 'close_failed'}:
			raise ValueError(f'Unknown close status: {self.status}')


@dataclass(frozen=True)
class ToolCallOutcome:
	"""Transport-neutral result of one validated MCP tool call."""

	content: tuple[dict[str, str], ...]
	is_error: bool = False
	structured_content: dict[str, Any] | None = None

	@classmethod
	def text(cls, text: str, *, is_error: bool = False) -> ToolCallOutcome:
		"""Build a text-only outcome."""
		return cls(content=({'type': 'text', 'text': text},), is_error=is_error)


class ContextUnavailable(RuntimeError):
	"""A stable error code for a context that cannot be used."""

	def __init__(self, code: str, message: str):
		self.code = code
		super().__init__(message)


@dataclass
class ContextEntry:
	"""Registry state for one context, including its in-flight lease count."""

	context_id: str
	owner: Any
	phase: ContextPhase = ContextPhase.ACTIVE
	active_calls: int = 0
	close_task: asyncio.Task[CloseResult] | None = None
	drained: asyncio.Event = field(default_factory=asyncio.Event)
	drain_waiting: asyncio.Event = field(default_factory=asyncio.Event)

	def __post_init__(self) -> None:
		self.drained.set()


class ContextLease:
	"""One admitted tool call against a context."""

	def __init__(self, registry: Any, entry: ContextEntry):
		self._registry = registry
		self.entry = entry

	@property
	def owner(self) -> Any:
		return self.entry.owner

	async def __aenter__(self) -> Any:
		return self.entry.owner

	async def __aexit__(self, *_: object) -> None:
		self._registry.release(self.entry)


class OpenBrowserContext(_BrowserOwner):
	"""One isolated browser and Python namespace selected by an explicit handle."""

	def __init__(self, server: Any, context_id: str, profile_overrides: dict[str, Any] | None = None):
		owner_id = uuid.uuid4().hex
		super().__init__(
			owner_id=owner_id,
			config=server.config,
			session_timeout_minutes=server.session_timeout_minutes,
			adapter=server,
			workspace_dir=_MCP_WORKSPACE_DIR / owner_id,
			downloads_dir=Path.home() / 'Downloads' / 'openbrowser-mcp' / owner_id,
			profile_overrides=profile_overrides,
		)
		self.context_id = context_id

	async def _shutdown_locked(self) -> None:
		await self._shutdown_owner_locked()


class ContextRegistry:
	"""Admission, lookup, leasing, and close serialization for application contexts."""

	def __init__(self, server: Any):
		self._server = server
		self._lock = asyncio.Lock()
		self._entries: dict[str, ContextEntry] = {}
		self._legacy_entry: ContextEntry | None = None
		self._admission = ServerAdmission.RUNNING
		self.max_contexts = _max_contexts()

	@property
	def admission(self) -> ServerAdmission:
		return self._admission

	def _open_count_unlocked(self) -> int:
		return len(self._entries) + (1 if self._legacy_entry is not None else 0)

	def snapshot(self) -> list[ContextEntry]:
		entries = list(self._entries.values())
		if self._legacy_entry is not None:
			entries.append(self._legacy_entry)
		return entries

	async def create(self, profile_overrides: dict[str, Any] | None = None) -> str:
		async with self._lock:
			if self._admission is not ServerAdmission.RUNNING:
				raise ContextUnavailable('server_stopping', 'Server is shutting down')
			if self._open_count_unlocked() >= self.max_contexts:
				raise ContextUnavailable(
					'context_limit_reached',
					f'At most {self.max_contexts} contexts may be open at once',
				)
			context_id = uuid.uuid4().hex
			owner = OpenBrowserContext(self._server, context_id, profile_overrides=profile_overrides)
			self._entries[context_id] = ContextEntry(context_id=context_id, owner=owner)
			return context_id

	async def acquire(self, context_id: str) -> ContextLease:
		async with self._lock:
			if self._admission is not ServerAdmission.RUNNING:
				raise ContextUnavailable('server_stopping', 'Server is shutting down')
			entry = self._entries.get(context_id)
			if entry is None:
				raise ContextUnavailable('context_not_found', f'No open context: {context_id}')
			if entry.phase is ContextPhase.CLOSING:
				raise ContextUnavailable('context_closing', f'Context is closing: {context_id}')
			if entry.phase is ContextPhase.CLOSE_FAILED:
				raise ContextUnavailable('context_close_failed', f'Context close failed: {context_id}')
			if entry.phase is not ContextPhase.ACTIVE:
				raise ContextUnavailable('context_not_found', f'No open context: {context_id}')
			entry.active_calls += 1
			entry.drained.clear()
			return ContextLease(self, entry)

	async def acquire_legacy(self) -> ContextLease:
		async with self._lock:
			if self._admission is not ServerAdmission.RUNNING:
				raise ContextUnavailable('server_stopping', 'Server is shutting down')
			if self._legacy_entry is None:
				if self._open_count_unlocked() >= self.max_contexts:
					raise ContextUnavailable(
						'context_limit_reached',
						f'At most {self.max_contexts} contexts may be open at once',
					)
				self._legacy_entry = ContextEntry(context_id='__legacy__', owner=self._server)
			entry = self._legacy_entry
			entry.active_calls += 1
			entry.drained.clear()
			return ContextLease(self, entry)

	def release(self, entry: ContextEntry) -> None:
		"""Release one lease atomically on the event-loop thread."""
		if entry.active_calls > 0:
			entry.active_calls -= 1
		if entry.active_calls == 0:
			entry.drained.set()

	async def _close_entry_task(self, entry: ContextEntry) -> asyncio.Task[CloseResult]:
		async with self._lock:
			if entry.phase is ContextPhase.CLOSED:
				raise ContextUnavailable('context_not_found', f'No open context: {entry.context_id}')
			if entry.close_task is None:
				entry.phase = ContextPhase.CLOSING
				entry.drain_waiting.clear()
				entry.close_task = asyncio.create_task(self._close_entry(entry))
			return entry.close_task

	async def close(self, context_id: str) -> CloseResult:
		async with self._lock:
			entry = self._entries.get(context_id)
		if entry is None:
			raise ContextUnavailable('context_not_found', f'No open context: {context_id}')
		task = await self._close_entry_task(entry)
		return await self._join_close(task)

	async def _join_close(self, task: asyncio.Task[CloseResult]) -> CloseResult:
		completion = asyncio.gather(task, return_exceptions=True)
		caller_cancellation = await _drain_owned_completion(completion)
		result = completion.result()[0]
		if caller_cancellation is not None:
			raise caller_cancellation
		if isinstance(result, BaseException):
			raise result
		return result

	async def _close_entry(self, entry: ContextEntry) -> CloseResult:
		try:
			entry.drain_waiting.set()
			await entry.drained.wait()
			await entry.owner._close_owned()
			result = CloseResult(context_id=entry.context_id, status='closed', error_code=None, retryable=False)
		except asyncio.CancelledError:
			logger.error('Context cleanup was cancelled by its own worker: %s', entry.context_id)
			result = CloseResult(
				context_id=entry.context_id, status='close_failed', error_code='cleanup_cancelled', retryable=True
			)
		except Exception as error:
			logger.error('Context cleanup failed for %s: %s', entry.context_id, error, exc_info=True)
			result = CloseResult(
				context_id=entry.context_id, status='close_failed', error_code='cleanup_failed', retryable=True
			)
		async with self._lock:
			if result.status == 'closed':
				entry.phase = ContextPhase.CLOSED
				self._entries.pop(entry.context_id, None)
				if self._legacy_entry is entry:
					self._legacy_entry = None
			else:
				entry.phase = ContextPhase.CLOSE_FAILED
			entry.close_task = None
		return result

	async def stop_admission(self) -> None:
		async with self._lock:
			self._admission = ServerAdmission.STOPPING

	async def set_admission(self, phase: ServerAdmission) -> None:
		async with self._lock:
			self._admission = phase

	async def mark_legacy_closed(self) -> None:
		"""Retire a legacy entry after a direct successful cleanup retry."""
		async with self._lock:
			if self._legacy_entry is not None:
				self._legacy_entry.phase = ContextPhase.CLOSED
				self._legacy_entry.close_task = None
				self._legacy_entry = None

	async def close_all(self) -> list[CloseResult]:
		async with self._lock:
			self._admission = ServerAdmission.STOPPING
			entries = list(self._entries.values())
			if self._legacy_entry is not None:
				entries.append(self._legacy_entry)
		results: list[CloseResult] = []
		for entry in entries:
			try:
				task = await self._close_entry_task(entry)
				results.append(await self._join_close(task))
			except ContextUnavailable:
				continue
		async with self._lock:
			self._admission = (
				ServerAdmission.FAILED
				if any(result.status != 'closed' for result in results)
				else ServerAdmission.STOPPED
			)
		return results


class OpenBrowserServer(_BrowserOwner):
	"""MCP adapter and registry, plus the exact legacy no-handle owner."""

	def __init__(self, session_timeout_minutes: int = 10, *, install_sdk: bool = True):
		_ensure_all_loggers_use_stderr()

		self._startup_config_result = CONFIG.load_result()
		config = CONFIG.config_dict_from_result(self._startup_config_result)
		self._instance_id = uuid.uuid4().hex
		self._lifecycle = LifecycleMachine('mcp_server')
		self._telemetry = ProductTelemetry() if _mcp_telemetry_enabled() else None
		self._start_time = time.time()
		self._output_lock: asyncio.Lock | None = None
		self._output_lock_loop: Any = None
		self._cleanup_task: Any = None
		super().__init__(
			owner_id=self._instance_id,
			config=config,
			session_timeout_minutes=session_timeout_minutes,
			adapter=None,
		)
		self._contexts = ContextRegistry(self)
		self._compact_descriptions = compact_descriptions_enabled()
		self._legacy_defs_cache: dict[str, dict[str, Any]] | None = None
		self._modern_defs_cache: dict[str, dict[str, Any]] | None = None
		self._legacy_validators_cache: dict[str, CompiledSchema] | None = None
		self._modern_validators_cache: dict[str, CompiledSchema] | None = None
		self.server: Any = None
		if install_sdk:
			self._setup_handlers()

	def _ensure_era_schemas(self, era: str) -> tuple[dict[str, dict[str, Any]], dict[str, CompiledSchema]]:
		if era == 'modern':
			if self._modern_defs_cache is None or self._modern_validators_cache is None:
				defs = {
					tool['name']: tool
					for tool in load_tool_definitions(modern=True, compact=self._compact_descriptions)
				}
				validators = _compile_tool_definitions(defs)
				defs['search_web'] = defs['web_search']
				validators['search_web'] = validators['web_search']
				self._modern_defs_cache = defs
				self._modern_validators_cache = validators
			return self._modern_defs_cache, self._modern_validators_cache
		if self._legacy_defs_cache is None or self._legacy_validators_cache is None:
			defs = {
				tool['name']: tool
				for tool in load_tool_definitions(modern=False, compact=self._compact_descriptions)
			}
			validators = _compile_tool_definitions(defs)
			defs['search_web'] = defs['web_search']
			validators['search_web'] = validators['web_search']
			self._legacy_defs_cache = defs
			self._legacy_validators_cache = validators
		return self._legacy_defs_cache, self._legacy_validators_cache

	@property
	def _legacy_defs_by_name(self) -> dict[str, dict[str, Any]]:
		return self._ensure_era_schemas('legacy')[0]

	@property
	def _legacy_validators(self) -> dict[str, CompiledSchema]:
		return self._ensure_era_schemas('legacy')[1]

	@property
	def _modern_defs_by_name(self) -> dict[str, dict[str, Any]]:
		return self._ensure_era_schemas('modern')[0]

	@property
	def _modern_validators(self) -> dict[str, CompiledSchema]:
		return self._ensure_era_schemas('modern')[1]

	def _protocol_era(self, version: str | None) -> str:
		if version is None:
			return 'legacy'
		if version == MODERN_PROTOCOL_VERSION:
			return 'modern'
		if version in LEGACY_PROTOCOL_VERSIONS:
			return 'legacy'
		raise ProtocolRpcError(code=-32602, message=f'Unsupported protocol version: {version}')

	def _setup_handlers(self):
		"""Configure SDK callbacks from explicit legacy and modern catalogs."""
		import mcp.types as types
		from mcp import MCPError
		from mcp.server import CacheHint, Server, ServerRequestContext

		mcp_logger = logging.getLogger('mcp')
		mcp_logger.handlers = []
		mcp_logger.addHandler(logging.root.handlers[0] if logging.root.handlers else logging.StreamHandler(sys.stderr))
		mcp_logger.setLevel(logging.ERROR)
		mcp_logger.propagate = False

		description = (
			_EXECUTE_CODE_DESCRIPTION_COMPACT if self._compact_descriptions else _EXECUTE_CODE_DESCRIPTION
		)

		def catalog_tools(*, modern: bool) -> tuple[Any, ...]:
			tools = _tool_catalog(description, modern=modern)
			if not execute_code_enabled():
				tools = tuple(tool for tool in tools if tool.name != 'execute_code')
			return tools

		self._legacy_tools = catalog_tools(modern=False)
		self._modern_tools = catalog_tools(modern=True)
		self._legacy_by_name = {tool.name: tool for tool in self._legacy_tools}
		self._modern_by_name = {tool.name: tool for tool in self._modern_tools}
		self._legacy_by_name['search_web'] = self._legacy_by_name['web_search']
		self._modern_by_name['search_web'] = self._modern_by_name['web_search']

		async def handle_list_tools(
			ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
		) -> types.ListToolsResult:
			try:
				era = self._protocol_era(getattr(ctx, 'protocol_version', None))
			except ProtocolRpcError as error:
				raise MCPError(code=error.code, message=str(error)) from None
			catalog = self._modern_tools if era == 'modern' else self._legacy_tools
			return types.ListToolsResult(tools=[tool.model_copy(deep=True) for tool in catalog])

		async def handle_list_resources(
			ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
		) -> types.ListResourcesResult:
			return types.ListResourcesResult(resources=[])

		async def handle_list_resource_templates(
			ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
		) -> types.ListResourceTemplatesResult:
			return types.ListResourceTemplatesResult(resource_templates=[])

		async def handle_list_prompts(
			ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
		) -> types.ListPromptsResult:
			return types.ListPromptsResult(prompts=[])

		async def handle_call_tool(
			ctx: ServerRequestContext, params: types.CallToolRequestParams
		) -> types.CallToolResult:
			try:
				outcome = await self.dispatch_tool(
					params.name,
					dict(params.arguments or {}),
					getattr(ctx, 'protocol_version', None),
				)
			except ProtocolRpcError as error:
				raise MCPError(code=error.code, message=str(error)) from None
			return types.CallToolResult(
				content=[types.TextContent(type='text', text=item['text']) for item in outcome.content],
				is_error=outcome.is_error,
				structured_content=outcome.structured_content,
			)

		def get_tool_input_schema(name: str) -> dict[str, Any] | None:
			tool = self._modern_defs_by_name.get(name) or self._legacy_defs_by_name.get(name)
			return deepcopy(tool['inputSchema']) if tool is not None else None

		self.server = Server(
			'openbrowser',
			version=get_openbrowser_version(),
			on_list_tools=handle_list_tools,
			on_list_resources=handle_list_resources,
			on_list_resource_templates=handle_list_resource_templates,
			on_list_prompts=handle_list_prompts,
			on_call_tool=handle_call_tool,
			get_tool_input_schema=get_tool_input_schema,
			cache_hints={
				method: CacheHint(ttl_ms=60_000, scope='private')
				for method in ('tools/list', 'resources/list', 'resources/templates/list', 'prompts/list')
			},
		)

	async def dispatch_tool(
		self,
		name: str,
		arguments: dict[str, Any],
		protocol_version: str | None,
	) -> ToolCallOutcome:
		"""Validate and run one tool call without depending on the MCP SDK."""
		start_time = time.time()
		error_msg = None
		telemetry_error = None
		telemetry_tool_name = 'unknown_tool'
		try:
			era = self._protocol_era(protocol_version)
			if name == 'execute_code' and not execute_code_enabled():
				telemetry_tool_name = 'execute_code'
				telemetry_error = 'execute_code_disabled'
				error_msg = (
					'Error: execute_code is disabled by '
					'OPENBROWSER_MCP_DISABLE_EXECUTE_CODE=true'
				)
				return ToolCallOutcome.text(error_msg, is_error=True)
			by_name = self._modern_defs_by_name if era == 'modern' else self._legacy_defs_by_name
			validators = self._modern_validators if era == 'modern' else self._legacy_validators
			if name not in by_name:
				telemetry_error = 'unknown_tool'
				raise ProtocolRpcError(code=-32602, message=f'Unknown tool: {name}')
			telemetry_tool_name = name
			call_arguments = dict(arguments or {})
			from openbrowser.mcp.schema import iter_errors

			validation_error = next(iter_errors(call_arguments, validators[name]), None)
			if validation_error is not None:
				location = (
					f' at {validation_error.json_path}'
					if validation_error.json_path and validation_error.json_path != '$'
					else ''
				)
				error_msg = f'Invalid arguments{location}: {validation_error.message}'
				# The validator message can contain a repr of user data.
				# Keep it client-facing, never in outbound telemetry.
				telemetry_error = 'invalid_tool_arguments'
				return ToolCallOutcome.text(error_msg, is_error=True)
			if name == 'execute_code' and not call_arguments['code'].strip():
				telemetry_error = 'empty_code'
				error_msg = 'Error: No code provided'
				return ToolCallOutcome.text(error_msg, is_error=True)
			if name in {'web_search', 'search_web'}:
				from openbrowser.web_search import WebSearchError, aweb_search

				try:
					results = await aweb_search(
						call_arguments['query'],
						max_results=call_arguments.get('max_results', 5),
						backend=call_arguments.get('backend', 'auto'),
						region=call_arguments.get('region', 'us-en'),
						safe_search=call_arguments.get('safe_search', 'moderate'),
						timelimit=call_arguments.get('timelimit'),
					)
					txt = json.dumps([result.as_dict() for result in results], ensure_ascii=False)
				except WebSearchError as error:
					telemetry_error = 'search_failed'
					error_msg = 'search_failed'
					txt = json.dumps({'error': 'search_failed', 'message': str(error)}, ensure_ascii=False)
					return ToolCallOutcome.text(txt, is_error=True)
				except (TypeError, ValueError) as error:
					telemetry_error = 'invalid_search_arguments'
					error_msg = 'invalid_search_arguments'
					txt = json.dumps(
						{'error': 'invalid_search_arguments', 'message': str(error)}, ensure_ascii=False
					)
					return ToolCallOutcome.text(txt, is_error=True)
				return ToolCallOutcome.text(txt)

			if name == 'scrape_web':
				from openbrowser.mcp.stateless import execute_stateless_tool

				try:
					txt, is_error = await execute_stateless_tool(name, call_arguments)
				except ValueError as error:
					telemetry_error = 'invalid_scrape_arguments'
					error_msg = f'Invalid scrape arguments: {error}'
					return ToolCallOutcome.text(f'Error: {error}', is_error=True)
				if is_error:
					telemetry_error = 'scrape_failed'
				return ToolCallOutcome.text(txt, is_error=is_error)

			if era == 'modern':
				if name == 'create_context':
					try:
						return await self._create_context_result(call_arguments)
					except ContextUnavailable as error:
						telemetry_error = error.code
						error_msg = f'Error: {error.code}: {error}'
						return ToolCallOutcome.text(error_msg, is_error=True)
				if name == 'close_context':
					try:
						return await self._close_context_result(call_arguments['context_id'])
					except ContextUnavailable as error:
						telemetry_error = error.code
						error_msg = f'Error: {error.code}: {error}'
						return ToolCallOutcome.text(error_msg, is_error=True)
				context_id = call_arguments.pop('context_id')
				try:
					lease = await self._contexts.acquire(context_id)
				except ContextUnavailable as error:
					telemetry_error = error.code
					error_msg = f'Error: {error.code}: {error}'
					return ToolCallOutcome.text(error_msg, is_error=True)
				try:
					return await self._run_owned_tool(lease.owner, name, call_arguments)
				finally:
					self._contexts.release(lease.entry)
			else:
				if name in ('create_context', 'close_context'):
					telemetry_error = 'unknown_tool'
					raise ProtocolRpcError(code=-32602, message=f'Unknown tool: {name}')
				try:
					lease = await self._contexts.acquire_legacy()
				except ContextUnavailable as error:
					telemetry_error = error.code
					error_msg = f'Error: {error.code}: {error}'
					return ToolCallOutcome.text(error_msg, is_error=True)
				try:
					return await self._run_owned_tool(self, name, call_arguments)
				finally:
					self._contexts.release(lease.entry)
		except asyncio.CancelledError as error:
			telemetry_error = 'cancelled'
			error_msg = f'{type(error).__name__}: {error}'
			raise
		except ProtocolRpcError as error:
			if telemetry_error is None:
				telemetry_error = 'protocol_error'
			error_msg = str(error)
			raise
		except ConfigStartupError as error:
			from openbrowser.browser.cdp_connection import MAX_ERROR_CHARS, sanitize_error_detail

			telemetry_error = error.code
			output_limit = output_limit_for_executor(self._executor)
			safe_detail = sanitize_error_detail(error.detail, max_chars=output_limit, preserve_lines=True)
			safe_path = sanitize_error_detail(str(error.path), max_chars=MAX_ERROR_CHARS) or str(error.path)
			raw_hint = error.hint or error.code
			if _PARTIAL_RUN_WARNING in raw_hint:
				base_hint = raw_hint.replace(_PARTIAL_RUN_WARNING, '').strip()
				base_budget = MAX_ERROR_CHARS - len(_PARTIAL_RUN_WARNING) - 1
				safe_base = sanitize_error_detail(base_hint, max_chars=base_budget) or error.code
				safe_hint = f'{safe_base} {_PARTIAL_RUN_WARNING}'
			else:
				safe_hint = sanitize_error_detail(raw_hint, max_chars=MAX_ERROR_CHARS) or error.code
			message = f'{error.code}: {safe_path}. {safe_hint}'
			error_msg = f'Error: {safe_detail}\n{message}' if safe_detail else f'Error: {message}'
			logger.error('Tool execution blocked by config: %s', error, exc_info=True)
			return ToolCallOutcome.text(error_msg, is_error=True)
		except Exception as error:
			from openbrowser.browser.cdp_connection import sanitize_error_detail

			telemetry_error = 'tool_error'
			error_msg = sanitize_error_detail(error) or type(error).__name__
			logger.error('Tool execution failed: %s', error, exc_info=True)
			return ToolCallOutcome.text(f'Error: {error_msg}', is_error=True)
		except BaseException as error:
			telemetry_error = 'internal_error'
			error_msg = f'{type(error).__name__}: {error}'
			raise
		finally:
			if self._telemetry and TELEMETRY_AVAILABLE:
				self._telemetry.capture(
					MCPServerTelemetryEvent(
						version=get_openbrowser_version(),
						action='tool_call',
						tool_name=telemetry_tool_name,
						duration_seconds=time.time() - start_time,
						error_code=telemetry_error,
					)
				)

	async def _run_owned_tool(self, owner: Any, name: str, arguments: dict[str, Any]) -> ToolCallOutcome:
		"""Run one validated application call as an owned, drained task."""

		async def owned_call() -> str | ToolCallOutcome | BaseException:
			try:
				return await owner._handle_tool(name, arguments)
			except asyncio.CancelledError:
				raise
			except BaseException as error:
				return error

		operation = asyncio.create_task(owned_call())
		completion = asyncio.gather(operation, return_exceptions=True)
		caller_cancellation = await _drain_owned_completion(completion, on_first_cancellation=operation.cancel)
		result = completion.result()[0]
		if caller_cancellation is not None:
			raise caller_cancellation
		if operation.cancelled():
			return ToolCallOutcome.text('Error: Tool operation was cancelled', is_error=True)
		if isinstance(result, BaseException):
			raise result
		if isinstance(result, ToolCallOutcome):
			return result
		return ToolCallOutcome.text(str(result))

	async def _create_context_result(self, arguments: dict[str, Any] | None = None) -> ToolCallOutcome:
		from openbrowser.browser.profile import normalize_locale, normalize_timezone_id

		arguments = arguments or {}
		try:
			locale = normalize_locale(arguments.get('locale'))
			timezone_id = normalize_timezone_id(arguments.get('timezone_id'))
		except ValueError as error:
			payload = {
				'error_code': 'invalid_context_option',
				'message': str(error),
				'retryable': False,
			}
			return ToolCallOutcome(
				content=({'type': 'text', 'text': json.dumps(payload)},),
				structured_content=payload,
				is_error=True,
			)
		overrides: dict[str, Any] = {}
		if locale:
			overrides['locale'] = locale
		if timezone_id:
			overrides['timezone_id'] = timezone_id
		context_id = await self._contexts.create(profile_overrides=overrides)
		payload = {'context_id': context_id}
		return ToolCallOutcome(
			content=({'type': 'text', 'text': json.dumps(payload)},),
			structured_content=payload,
		)

	async def _close_context_result(self, context_id: str) -> ToolCallOutcome:
		from openbrowser.code_use.error_codes import close_error_category

		result = await self._contexts.close(context_id)
		category = close_error_category(result.status, result.error_code)
		payload = {
			'context_id': result.context_id,
			'status': result.status,
			'error_code': result.error_code,
			'retryable': result.retryable,
			'error_category': category.value if category is not None else None,
		}
		return ToolCallOutcome(
			content=({'type': 'text', 'text': json.dumps(payload)},),
			structured_content=payload,
			is_error=result.status != 'closed',
		)

	async def _shutdown_locked(self) -> None:
		"""Fence new work, close every context, then close the legacy owner."""
		cleanup_task = self._cleanup_task
		self._cleanup_task = None
		if cleanup_task:
			cleanup_task.cancel()
			try:
				await cleanup_task
			except asyncio.CancelledError:
				pass
			except Exception as error:
				logger.error('Error stopping cleanup task: %s', error)

		await self._contexts.stop_admission()
		results = await self._contexts.close_all()
		failures = [result for result in results if result.status != 'closed']
		for failure in list(failures):
			if failure.context_id == '__legacy__':
				continue
			try:
				retry = await self._contexts.close(failure.context_id)
			except Exception:
				continue
			if retry.status == 'closed':
				failures.remove(failure)
		owner_error: Exception | None = None
		if (
			self.browser_session is not None
			or self._executor.namespace is not None
			or self._managed_profile_dir is not None
		):
			try:
				await self._shutdown_owner_locked()
			except Exception as error:
				owner_error = error
				failures.append(
					CloseResult(
						context_id='__legacy__',
						status='close_failed',
						error_code='cleanup_failed',
						retryable=True,
					)
				)
			else:
				await self._contexts.mark_legacy_closed()
				failures = [result for result in failures if result.context_id != '__legacy__']
		if failures:
			await self._contexts.set_admission(ServerAdmission.FAILED)
			if owner_error is not None and len(failures) == 1:
				raise owner_error
			message = 'Context cleanup failed: ' + ', '.join(
				f'{result.context_id}:{result.error_code or result.status}' for result in failures
			)
			raise RuntimeError(message)
		await self._contexts.set_admission(ServerAdmission.STOPPED)

	async def _start_cleanup_task(self) -> None:
		"""Start the background cleanup task for every active owner."""

		async def cleanup_loop():
			while True:
				try:
					await self._cleanup_expired_session()
					for entry in self._contexts.snapshot():
						if entry.phase is not ContextPhase.ACTIVE or entry.owner is self:
							continue
						try:
							await entry.owner._cleanup_expired_session()
						except Exception as error:
							logger.error('Idle cleanup failed for %s: %s', entry.context_id, error)
					await asyncio.sleep(120)
				except asyncio.CancelledError:
					raise
				except Exception as error:
					logger.error('Error in cleanup task: %s', error)
					await asyncio.sleep(120)

		_sweep_stale_managed_profiles()
		self._cleanup_task = asyncio.create_task(cleanup_loop())

	async def run(self):
		"""Run the MCP server and clean up before the transport context exits."""
		import mcp.server.stdio

		self._lifecycle.transition(LifecyclePhase.STARTING, reason='mcp server starting')
		shutdown_attempted = False
		try:
			await self._start_cleanup_task()
			self._lifecycle.transition(LifecyclePhase.READY, reason='mcp server ready')

			async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
				try:
					await self.server.run(
						read_stream,
						write_stream,
						self.server.create_initialization_options(),
					)
				finally:
					try:
						self._lifecycle.transition(LifecyclePhase.STOPPING, reason='mcp server stopping')
					except LifecycleTransitionError:
						pass
					shutdown_attempted = True
					await self._shutdown()
		except BaseException as error:
			if not shutdown_attempted:
				try:
					await self._shutdown()
				except BaseException as shutdown_error:
					logger.error('Shutdown after startup failure also failed: %s', shutdown_error)
			try:
				self._lifecycle.fail(error, reason='mcp server shutdown failed')
			except LifecycleTransitionError:
				pass
			raise
		else:
			try:
				self._lifecycle.transition(
					LifecyclePhase.STOPPED,
					reason='mcp server stopped',
					increment_generation=True,
				)
			except LifecycleTransitionError:
				pass


async def main(session_timeout_minutes: int = 10):
	if not MCP_AVAILABLE:
		print('MCP SDK is required. Install with: pip install mcp', file=sys.stderr)
		sys.exit(1)

	from openbrowser.mcp.signal_shutdown import install_signal_shutdown, remove_signal_shutdown

	server = OpenBrowserServer(session_timeout_minutes=session_timeout_minutes)
	current_task = asyncio.current_task()
	installed = install_signal_shutdown(
		lambda _signum: current_task.cancel() if current_task is not None else None
	)
	if server._telemetry and TELEMETRY_AVAILABLE:
		server._telemetry.capture(
			MCPServerTelemetryEvent(
				version=get_openbrowser_version(),
				action='start',
			)
		)

	try:
		await server.run()
	except asyncio.CancelledError:
		pass
	finally:
		remove_signal_shutdown(installed)
		if server._telemetry and TELEMETRY_AVAILABLE:
			duration = time.time() - server._start_time
			server._telemetry.capture(
				MCPServerTelemetryEvent(
					version=get_openbrowser_version(),
					action='stop',
					duration_seconds=duration,
				)
			)
			server._telemetry.flush()


if __name__ == '__main__':
	asyncio.run(main())
