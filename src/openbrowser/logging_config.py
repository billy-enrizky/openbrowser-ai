"""Logging configuration for openbrowser.

Performance optimizations:
- Cached OpenBrowserFormatter class (created once, reused)
- Cached third-party logger list as frozenset
- Early return for already-configured logging
- Optimized logger name cleanup with cached patterns
"""

import copy
import logging
import os
import sys


def _dotenv_file_reachable() -> bool:
	"""Return True when load_dotenv() could find a .env file.

	load_dotenv() searches upward from this module's directory, or from the
	working directory when interactive, under a debugger, or frozen. Checking
	both walks before importing dotenv keeps dotenv, pathlib, shutil, tempfile,
	and random off the startup path when no .env could load anyway.
	"""
	import stat

	starts = [os.path.dirname(os.path.abspath(__file__))]
	try:
		cwd = os.getcwd()
	except OSError:
		cwd = ''
	if cwd:
		starts.append(cwd)
	if sys.argv and sys.argv[0] and os.path.isfile(sys.argv[0]):
		starts.append(os.path.dirname(os.path.abspath(sys.argv[0])))
	for start in starts:
		path = start
		while True:
			try:
				mode = os.stat(os.path.join(path, '.env')).st_mode
			except OSError:
				mode = 0
			if stat.S_ISREG(mode) or stat.S_ISFIFO(mode):
				return True
			parent = os.path.dirname(path)
			if parent == path:
				break
			path = parent
	return False


if _dotenv_file_reachable():
	from dotenv import load_dotenv

	load_dotenv()

# Cache the RESULT level number
_RESULT_LEVEL = 35

# Pre-compute third-party loggers to silence (as frozenset for O(1) lookup)
_THIRD_PARTY_LOGGERS: frozenset[str] = frozenset([
	'WDM',
	'httpx',
	'selenium',
	'playwright',
	'urllib3',
	'asyncio',
	'langsmith',
	'langsmith.client',
	'openai',
	'httpcore',
	'charset_normalizer',
	'anthropic._base_client',
	'PIL.PngImagePlugin',
	'trafilatura.htmlprocessing',
	'trafilatura',
	'groq',
	'portalocker',
	'google_genai',
	'portalocker.utils',
	'websockets',
])

# Cache CDP logger names
_CDP_LOGGERS: tuple[str, ...] = (
	'websockets.client',
	'cdp_use',
	'cdp_use.client',
	'cdp_use.cdp',
	'cdp_use.cdp.registry',
)

# Flag to track if RESULT level has been added
_result_level_added = False


def _cdp_logging_module_available() -> bool:
	"""Return True when the installed cdp_use package ships its logging module.

	cdp-use 1.4.0 shipped cdp_use.logging; 1.4.1 through 1.4.5 do not.
	Importing the submodule just to learn it is missing loads the whole
	cdp_use package (client, websockets, importlib.metadata) on every
	`import openbrowser`. Probe the package spec instead, which does not
	execute it.
	"""
	if 'cdp_use.logging' in sys.modules:
		return sys.modules['cdp_use.logging'] is not None
	if 'cdp_use' in sys.modules:
		return True
	from importlib.machinery import PathFinder
	from importlib.util import find_spec

	spec = find_spec('cdp_use')
	locations = getattr(spec, 'submodule_search_locations', None)
	if not locations:
		return False
	return PathFinder.find_spec('cdp_use.logging', locations) is not None


def addLoggingLevel(levelName, levelNum, methodName=None):
	"""
	Comprehensively adds a new logging level to the `logging` module and the
	currently configured logging class.

	`levelName` becomes an attribute of the `logging` module with the value
	`levelNum`. `methodName` becomes a convenience method for both `logging`
	itself and the class returned by `logging.getLoggerClass()` (usually just
	`logging.Logger`). If `methodName` is not specified, `levelName.lower()` is
	used.

	To avoid accidental clobberings of existing attributes, this method will
	raise an `AttributeError` if the level name is already an attribute of the
	`logging` module or if the method name is already present

	Example
	-------
	>>> addLoggingLevel('TRACE', logging.DEBUG - 5)
	>>> logging.getLogger(__name__).setLevel('TRACE')
	>>> logging.getLogger(__name__).trace('that worked')
	>>> logging.trace('so did this')
	>>> logging.TRACE
	5

	"""
	if not methodName:
		methodName = levelName.lower()

	if hasattr(logging, levelName):
		raise AttributeError(f'{levelName} already defined in logging module')
	if hasattr(logging, methodName):
		raise AttributeError(f'{methodName} already defined in logging module')
	if hasattr(logging.getLoggerClass(), methodName):
		raise AttributeError(f'{methodName} already defined in logger class')

	# This method was inspired by the answers to Stack Overflow post
	# http://stackoverflow.com/q/2183233/2988730, especially
	# http://stackoverflow.com/a/13638084/2988730
	def logForLevel(self, message, *args, **kwargs):
		if self.isEnabledFor(levelNum):
			self._log(levelNum, message, args, **kwargs)

	def logToRoot(message, *args, **kwargs):
		logging.log(levelNum, message, *args, **kwargs)

	logging.addLevelName(levelNum, levelName)
	setattr(logging, levelName, levelNum)
	setattr(logging.getLoggerClass(), methodName, logForLevel)
	setattr(logging, methodName, logToRoot)


class OpenBrowserFormatter(logging.Formatter):
	"""Optimized formatter with cached log level check."""

	__slots__ = ('log_level', '_is_debug_mode')

	def __init__(self, fmt, log_level):
		super().__init__(fmt)
		self.log_level = log_level
		self._is_debug_mode = log_level <= logging.DEBUG

	@staticmethod
	def _clean_name(name):
		# Extract clean component names from logger names
		if not isinstance(name, str) or not name.startswith('openbrowser.'):
			return name
		if 'Agent' in name:
			return 'Agent'
		if 'BrowserSession' in name:
			return 'BrowserSession'
		if 'tools' in name:
			return 'tools'
		if 'dom' in name:
			return 'dom'
		# For other openbrowser modules, use the last part
		parts = name.split('.')
		if len(parts) >= 2:
			return parts[-1]
		return name

	def format(self, record):
		# Fast path: in DEBUG mode, keep everything
		if self._is_debug_mode:
			return super().format(record)

		# Only clean up names in INFO mode. Format a shallow copy so other
		# handlers and callers keep the original record name.
		clean = self._clean_name(record.name)
		if clean != record.name:
			record = copy.copy(record)
			record.name = clean
		return super().format(record)


def setup_logging(stream=None, log_level=None, force_setup=False, debug_log_file=None, info_log_file=None):
	"""Setup logging configuration for openbrowser.

	Args:
		stream: Output stream for logs (default: sys.stdout). Can be sys.stderr for MCP mode.
		log_level: Override log level (default: uses CONFIG.OPENBROWSER_LOGGING_LEVEL)
		force_setup: Force reconfiguration even if handlers already exist
		debug_log_file: Path to log file for debug level logs only
		info_log_file: Path to log file for info level logs only
	"""
	global _result_level_added
	
	# Try to add RESULT level, but ignore if it already exists
	if not _result_level_added:
		try:
			addLoggingLevel('RESULT', _RESULT_LEVEL)
			_result_level_added = True
		except AttributeError:
			_result_level_added = True  # Level already exists, which is fine

	# Check if handlers are already set up before resolving configuration.
	if logging.getLogger().hasHandlers() and not force_setup:
		return logging.getLogger('openbrowser')

	if log_level:
		log_type = log_level
	else:
		from openbrowser.config import CONFIG

		log_type = CONFIG.OPENBROWSER_LOGGING_LEVEL

	# Clear existing handlers
	root = logging.getLogger()
	root.handlers = []

	# Setup single handler for all loggers
	console = logging.StreamHandler(stream or sys.stdout)

	# Determine the log level to use first
	if log_type == 'result':
		effective_level = _RESULT_LEVEL
	elif log_type == 'debug':
		effective_level = logging.DEBUG
	else:
		effective_level = logging.INFO

	# Configure console handler
	if log_type == 'result':
		console.setLevel('RESULT')
		console.setFormatter(OpenBrowserFormatter('%(message)s', effective_level))
	else:
		console.setLevel(effective_level)
		console.setFormatter(OpenBrowserFormatter('%(levelname)-8s [%(name)s] %(message)s', effective_level))

	# Configure root logger only
	root.addHandler(console)

	# Add file handlers if specified
	file_handlers = []

	# Create debug log file handler
	if debug_log_file:
		debug_handler = logging.FileHandler(debug_log_file, encoding='utf-8')
		debug_handler.setLevel(logging.DEBUG)
		debug_handler.setFormatter(OpenBrowserFormatter('%(asctime)s - %(levelname)-8s [%(name)s] %(message)s', logging.DEBUG))
		file_handlers.append(debug_handler)
		root.addHandler(debug_handler)

	# Create info log file handler
	if info_log_file:
		info_handler = logging.FileHandler(info_log_file, encoding='utf-8')
		info_handler.setLevel(logging.INFO)
		info_handler.setFormatter(OpenBrowserFormatter('%(asctime)s - %(levelname)-8s [%(name)s] %(message)s', logging.INFO))
		file_handlers.append(info_handler)
		root.addHandler(info_handler)

	# Configure root logger - use DEBUG if debug file logging is enabled
	root_effective_level = logging.DEBUG if debug_log_file else effective_level
	root.setLevel(root_effective_level)

	# Configure openbrowser logger
	openbrowser_logger = logging.getLogger('openbrowser')
	openbrowser_logger.propagate = False  # Don't propagate to root logger
	openbrowser_logger.addHandler(console)
	for handler in file_handlers:
		openbrowser_logger.addHandler(handler)
	openbrowser_logger.setLevel(root_effective_level)

	# Configure bubus logger to allow INFO level logs
	bubus_logger = logging.getLogger('bubus')
	bubus_logger.propagate = False  # Don't propagate to root logger
	bubus_logger.addHandler(console)
	for handler in file_handlers:
		bubus_logger.addHandler(handler)
	bubus_logger.setLevel(logging.INFO if log_type == 'result' else root_effective_level)

	# Configure CDP logging using cdp_use's setup function
	# This enables the formatted CDP output using CDP_LOGGING_LEVEL environment variable.
	# Read the raw environment value so the daemon fast path does not import
	# pydantic_settings and build FlatEnvConfig just to resolve one log level.
	# load_dotenv() above keeps .env values in os.environ, and the default matches
	# FlatEnvConfig.CDP_LOGGING_LEVEL.
	cdp_level_str = os.getenv('CDP_LOGGING_LEVEL', 'WARNING').upper()
	cdp_level = getattr(logging, cdp_level_str, logging.WARNING)

	try:
		if not _cdp_logging_module_available():
			raise ImportError('cdp_use does not ship a logging module')

		from cdp_use.logging import setup_cdp_logging  # type: ignore

		# Use the CDP-specific logging level
		setup_cdp_logging(
			level=cdp_level,
			stream=stream or sys.stdout,
			format_string='%(levelname)-8s [%(name)s] %(message)s' if log_type != 'result' else '%(message)s',
		)
	except ImportError:
		# If cdp_use doesn't have the new logging module, fall back to manual config
		for logger_name in _CDP_LOGGERS:
			cdp_logger = logging.getLogger(logger_name)
			cdp_logger.setLevel(cdp_level)
			cdp_logger.addHandler(console)
			cdp_logger.propagate = False

	logger = logging.getLogger('openbrowser')

	# Silence third-party loggers (but not CDP ones which we configured above)
	for logger_name in _THIRD_PARTY_LOGGERS:
		third_party = logging.getLogger(logger_name)
		third_party.setLevel(logging.ERROR)
		third_party.propagate = False

	return logger


class FIFOHandler(logging.Handler):
	"""Non-blocking handler that writes to a named pipe.
	
	Optimized with __slots__ for faster attribute access.
	"""
	
	__slots__ = ('fifo_path', 'fd')

	def __init__(self, fifo_path: str):
		from pathlib import Path

		super().__init__()
		self.fifo_path = fifo_path
		Path(fifo_path).parent.mkdir(parents=True, exist_ok=True)

		# Create FIFO if it doesn't exist
		if not os.path.exists(fifo_path):
			os.mkfifo(fifo_path)

		# Don't open the FIFO yet - will open on first write
		self.fd = None

	def emit(self, record):
		try:
			# Open FIFO on first write if not already open
			if self.fd is None:
				try:
					self.fd = os.open(self.fifo_path, os.O_WRONLY | os.O_NONBLOCK)
				except OSError:
					# No reader connected yet, skip this message
					return

			msg = f'{self.format(record)}\n'.encode()
			os.write(self.fd, msg)
		except (OSError, BrokenPipeError):
			# Reader disconnected, close and reset
			if self.fd is not None:
				try:
					os.close(self.fd)
				except Exception:
					pass
				self.fd = None

	def close(self):
		if hasattr(self, 'fd') and self.fd is not None:
			try:
				os.close(self.fd)
			except Exception:
				pass
		super().close()


def setup_log_pipes(session_id: str, base_dir: str | None = None):
	"""Setup named pipes for log streaming.

	Usage:
		# In openbrowser:
		setup_log_pipes(session_id="abc123")

		# In consumer process:
		tail -f {temp_dir}/buagent.c123/agent.pipe
	"""
	import tempfile
	from pathlib import Path

	if base_dir is None:
		base_dir = tempfile.gettempdir()

	suffix = session_id[-4:]
	pipe_dir = Path(base_dir) / f'buagent.{suffix}'

	# Agent logs
	agent_handler = FIFOHandler(str(pipe_dir / 'agent.pipe'))
	agent_handler.setLevel(logging.DEBUG)
	agent_handler.setFormatter(logging.Formatter('%(levelname)-8s [%(name)s] %(message)s'))
	for name in ['openbrowser.agent', 'openbrowser.tools']:
		logger = logging.getLogger(name)
		logger.addHandler(agent_handler)
		logger.setLevel(logging.DEBUG)
		logger.propagate = True

	# CDP logs
	cdp_handler = FIFOHandler(str(pipe_dir / 'cdp.pipe'))
	cdp_handler.setLevel(logging.DEBUG)
	cdp_handler.setFormatter(logging.Formatter('%(levelname)-8s [%(name)s] %(message)s'))
	for name in ['websockets.client', 'cdp_use.client']:
		logger = logging.getLogger(name)
		logger.addHandler(cdp_handler)
		logger.setLevel(logging.DEBUG)
		logger.propagate = True

	# Event logs
	event_handler = FIFOHandler(str(pipe_dir / 'events.pipe'))
	event_handler.setLevel(logging.INFO)
	event_handler.setFormatter(logging.Formatter('%(levelname)-8s [%(name)s] %(message)s'))
	for name in ['bubus', 'openbrowser.browser.session']:
		logger = logging.getLogger(name)
		logger.addHandler(event_handler)
		logger.setLevel(logging.INFO)  # Enable INFO for event bus
		logger.propagate = True
