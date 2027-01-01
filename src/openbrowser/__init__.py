"""OpenBrowser - Browser automation with AI agents.

Performance optimizations:
- Lazy imports with caching (imports only when accessed)
- Optimized __getattr__ with dict lookup instead of repeated conditionals
- Minimal module-level imports
- Event loop error handling installed when a browser session loads
- CLI fast paths skip logging setup, asyncio, and configuration imports
"""

from __future__ import annotations

import os
import sys

TYPE_CHECKING = False

_LAZY_CDP_MODULES = frozenset({'cdp_use.cdp', 'cdp_use.cdp.library', 'cdp_use.cdp.registration_library'})


class _LazyCdpFinder:
	"""Delegate replaced cdp_use modules to openbrowser._cdp_lazy on first use.

	Importing the adapter at package import pulls in importlib.machinery and
	types, which is about 0.9 ms on every CLI fast path. Every other import is
	a dict lookup that returns None, and the adapter loads only when one of the
	three replaced CDP modules is imported.
	"""

	_openbrowser_cdp_lazy_hook = True

	@classmethod
	def find_spec(cls, fullname: str, path=None, target=None):
		if fullname not in _LAZY_CDP_MODULES:
			return None
		from openbrowser._cdp_lazy import find_spec

		return find_spec(fullname, path, target)

	@classmethod
	def find_distributions(cls, *args, **kwargs):
		return iter(())

	@classmethod
	def invalidate_caches(cls) -> None:
		adapter = sys.modules.get('openbrowser._cdp_lazy')
		if adapter is not None:
			adapter.invalidate_caches()


def _install_lazy_cdp() -> None:
	"""Insert the CDP lazy-import hook before PathFinder in lazy mode."""
	if os.environ.get('OPENBROWSER_CDP_IMPORT_MODE', 'lazy').strip().lower() != 'lazy':
		return
	if 'cdp_use.cdp' in sys.modules:
		return
	if any(finder is _LazyCdpFinder for finder in sys.meta_path):
		return
	for index, finder in enumerate(sys.meta_path):
		if getattr(finder, '__name__', '') == 'PathFinder':
			sys.meta_path.insert(index, _LazyCdpFinder)
			return


_install_lazy_cdp()

_CLI_PROGRAM_NAMES = frozenset({'openbrowser-ai', 'openbrowser', 'cli.py', 'cli_entry.py'})


class _LazyLogger:
	"""Logger-shaped object that imports logging on first use."""

	name = 'openbrowser'

	def __getattr__(self, item: str):
		import logging

		return getattr(logging.getLogger(self.name), item)


def _is_openbrowser_cli(argv: list[str]) -> bool:
	program = os.path.basename(argv[0] or '') if argv else ''
	return program in _CLI_PROGRAM_NAMES or program.startswith('openbrowser-ai')


_PYTHON_SHORT_FLAGS = frozenset('bBdEiIOPqsSuvx')


def _python_module_argument(orig_argv: list[str]) -> str | None:
	"""Return the `-m` module from a Python command line, if any."""
	args = list(orig_argv)
	index = 1
	while index < len(args):
		token = args[index]
		if token == '--' or token == '-' or not token.startswith('-'):
			return None
		if token.startswith('--'):
			if token in ('--help', '--version'):
				return None
			if token == '--check-hash-based-pycs':
				index += 2
				continue
			index += 1
			continue
		for offset, short in enumerate(token[1:], start=1):
			if short == 'm':
				rest = token[offset + 1 :]
				if rest:
					return rest
				return args[index + 1] if index + 1 < len(args) else None
			if short == 'c' or short in ('h', 'V', '?'):
				return None
			if short in ('X', 'W'):
				if offset + 1 == len(token):
					index += 1
				break
			if short not in _PYTHON_SHORT_FLAGS:
				return None
		else:
			index += 1
			continue
		index += 1
	return None


def _is_openbrowser_daemon(argv: list[str]) -> bool:
	"""Return True when this process is the background daemon entry point.

	Daemon clients discard stdout and redirect stderr to the socket log file, so
	the daemon has to configure logging on stderr to reach `daemon.log`.
	"""
	if _python_module_argument(getattr(sys, 'orig_argv', [])) == 'openbrowser.daemon.server':
		return True
	program = argv[0] if argv else ''
	if os.path.basename(program or '') != 'server.py':
		return False
	server_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'daemon', 'server.py')
	try:
		return os.path.samefile(program, server_path)
	except OSError:
		return False


_MCP_MODULE_NAMES = frozenset({'openbrowser.mcp', 'openbrowser.mcp.lean'})


def _is_openbrowser_mcp_module() -> bool:
	"""Return True when this process runs `python -m openbrowser.mcp(.lean)`.

	The module entry is the same MCP server as `openbrowser-ai --mcp`, which
	skips `logging_config` (and dotenv) because the transport owns its output.
	"""
	return _python_module_argument(getattr(sys, 'orig_argv', [])) in _MCP_MODULE_NAMES


def _should_setup_logging(argv: list[str], env: Mapping[str, str]) -> bool:
	"""Return False for an explicit CLI fast path that owns its output.

	Library imports and Click commands keep the existing logging setup. Only a
	recognized OpenBrowser CLI invocation in an explicit fast mode skips it.
	"""
	if env.get('OPENBROWSER_SETUP_LOGGING', 'true').lower() == 'false':
		return False
	if _is_openbrowser_mcp_module():
		return False
	if not _is_openbrowser_cli(argv):
		return True
	from openbrowser.cli_modes import select_cli_mode

	return select_cli_mode(argv[1:]) is None


logger = _LazyLogger()

# Only set up logging if this is not an explicit CLI fast path.
if _should_setup_logging(sys.argv, os.environ):
	try:
		from openbrowser.logging_config import setup_logging

		# Process environment wins, then the working-directory .env. This
		# matches the old CONFIG path without importing it.
		cwd_env = {}
		if os.path.isfile('.env'):
			from dotenv import dotenv_values

			cwd_env = dotenv_values('.env')

		def _setting(name: str) -> str | None:
			return os.environ.get(name) or cwd_env.get(name) or None

		logger = setup_logging(
			stream=sys.stderr if _is_openbrowser_daemon(sys.argv) else None,
			log_level=(_setting('OPENBROWSER_LOGGING_LEVEL') or 'info').lower(),
			debug_log_file=_setting('OPENBROWSER_DEBUG_LOG_FILE'),
			info_log_file=_setting('OPENBROWSER_INFO_LOG_FILE'),
		)
	except Exception as e:
		import warnings
		warnings.warn(f'Failed to set up openbrowser logging: {e}', stacklevel=2)

# Event loop error handling is installed when a browser session loads. Keeping
# asyncio out of this module keeps the CLI warm path to the standard library.
_original_del = None
_asyncio_guard_installed = False


def _patched_del(self):
	"""Patched __del__ that handles closed event loops without noisy errors."""
	global _original_del
	original = _original_del
	if original is None:
		from asyncio import base_subprocess

		original = base_subprocess.BaseSubprocessTransport.__del__
		_original_del = original
	try:
		# Check if the event loop is closed before calling the original
		if hasattr(self, '_loop') and self._loop and self._loop.is_closed():
			# Event loop is closed, skip cleanup that requires the loop
			return
		original(self)
	except RuntimeError as e:
		if 'Event loop is closed' in str(e):
			# Silently ignore this specific error
			pass
		else:
			raise


def _install_asyncio_del_guard() -> None:
	"""Install the subprocess transport guard once, after asyncio is loaded."""
	global _original_del, _asyncio_guard_installed
	if _asyncio_guard_installed:
		return
	from asyncio import base_subprocess

	_original_del = base_subprocess.BaseSubprocessTransport.__del__
	base_subprocess.BaseSubprocessTransport.__del__ = _patched_del
	_asyncio_guard_installed = True


# Type stubs for lazy imports - fixes linter warnings
if TYPE_CHECKING:
	from collections.abc import Mapping

	from openbrowser.agent.prompts import SystemPrompt
	from openbrowser.agent.service import Agent
	from openbrowser.agent.service import Agent as BrowserAgent  # Alias

	# from openbrowser.agent.service import Agent
	from openbrowser.agent.views import (
		AgentHistoryList,
		AgentRunInterrupted,
		AgentRunPhase,
		AgentRunStateError,
		AgentRunStatus,
	)
	from openbrowser.browser import BrowserProfile, BrowserSession
	from openbrowser.browser import BrowserSession as Browser
	from openbrowser.code_use.service import CodeAgent, CodeAgentStateError
	from openbrowser.code_use.views import CodeAgentPhase, CodeAgentRunStatus
	from openbrowser.dom.service import DomService
	from openbrowser.llm import models
	from openbrowser.llm.anthropic.chat import ChatAnthropic
	from openbrowser.llm.azure.chat import ChatAzureOpenAI
	from openbrowser.llm.browser_use.chat import ChatBrowserUse
	from openbrowser.llm.google.chat import ChatGoogle
	from openbrowser.llm.groq.chat import ChatGroq
	from openbrowser.llm.oci_raw.chat import ChatOCIRaw
	from openbrowser.llm.ollama.chat import ChatOllama
	from openbrowser.llm.openai.chat import ChatOpenAI
	from openbrowser.models import ActionResult
	from openbrowser.tools.registry.views import ActionModel
	from openbrowser.tools.service import Controller, Tools


# Lazy imports mapping - only import when actually accessed
# Format: name -> (module_path, attr_name) where attr_name=None means return module itself
_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
	# Agent service (heavy due to dependencies)
	'Agent': ('openbrowser.agent.service', 'Agent'),
	'BrowserAgent': ('openbrowser.agent.service', 'Agent'),  # Alias for backward compatibility
	'AgentRunPhase': ('openbrowser.agent.views', 'AgentRunPhase'),
	'AgentRunStatus': ('openbrowser.agent.views', 'AgentRunStatus'),
	'AgentRunStateError': ('openbrowser.agent.views', 'AgentRunStateError'),
	'AgentRunInterrupted': ('openbrowser.agent.views', 'AgentRunInterrupted'),
	# Code-use agent (Jupyter notebook-like execution)
	'CodeAgent': ('openbrowser.code_use.service', 'CodeAgent'),
	'CodeAgentStateError': ('openbrowser.code_use.service', 'CodeAgentStateError'),
	'CodeAgentPhase': ('openbrowser.code_use.views', 'CodeAgentPhase'),
	'CodeAgentRunStatus': ('openbrowser.code_use.views', 'CodeAgentRunStatus'),
	# System prompt (moderate weight due to agent.views imports)
	'SystemPrompt': ('openbrowser.agent.prompts', 'SystemPrompt'),
	# Agent views (very heavy - over 1 second!)
	'ActionModel': ('openbrowser.tools.registry.views', 'ActionModel'),
	'ActionResult': ('openbrowser.models', 'ActionResult'),
	'AgentHistoryList': ('openbrowser.agent.views', 'AgentHistoryList'),
	# Browser session
	'BrowserSession': ('openbrowser.browser', 'BrowserSession'),
	'Browser': ('openbrowser.browser', 'BrowserSession'),  # Alias for BrowserSession
	'BrowserProfile': ('openbrowser.browser', 'BrowserProfile'),
	# Tools (moderate weight)
	'Tools': ('openbrowser.tools.service', 'Tools'),
	'Controller': ('openbrowser.tools.service', 'Controller'),  # alias
	# DOM service (moderate weight)
	'DomService': ('openbrowser.dom.service', 'DomService'),
	# Chat models (very heavy imports)
	'ChatOpenAI': ('openbrowser.llm.openai.chat', 'ChatOpenAI'),
	'ChatGoogle': ('openbrowser.llm.google.chat', 'ChatGoogle'),
	'ChatAnthropic': ('openbrowser.llm.anthropic.chat', 'ChatAnthropic'),
	'ChatBrowserUse': ('openbrowser.llm.browser_use.chat', 'ChatBrowserUse'),
	'ChatGroq': ('openbrowser.llm.groq.chat', 'ChatGroq'),
	'ChatAzureOpenAI': ('openbrowser.llm.azure.chat', 'ChatAzureOpenAI'),
	'ChatOCIRaw': ('openbrowser.llm.oci_raw.chat', 'ChatOCIRaw'),
	'ChatOllama': ('openbrowser.llm.ollama.chat', 'ChatOllama'),
	# LLM models module
	'models': ('openbrowser.llm.models', None),
}

# Cache for imported modules/attributes
_import_cache: dict[str, object] = {}

# Agent and LLM names require the optional agent extra. Keep the browser and
# MCP runtime importable without importing any LLM SDK or provider package.
_AGENT_LAZY_NAMES = frozenset(
	{
		'Agent',
		'AgentHistoryList',
		'AgentRunInterrupted',
		'AgentRunPhase',
		'AgentRunStateError',
		'AgentRunStatus',
		'BrowserAgent',
		'ChatAnthropic',
		'ChatAzureOpenAI',
		'ChatBrowserUse',
		'ChatGoogle',
		'ChatGroq',
		'ChatOCIRaw',
		'ChatOllama',
		'ChatOpenAI',
		'CodeAgent',
		'CodeAgentStateError',
		'SystemPrompt',
		'models',
	}
)
_REQUIRE_AGENT_EXTRA = frozenset({'Agent', 'BrowserAgent', 'CodeAgent'})


def _package_version() -> str:
	"""Return the installed distribution version, or unknown outside an install."""
	try:
		from openbrowser._dist_version import installed_version

		return installed_version()
	except Exception:
		return 'unknown'


def __getattr__(name: str):
	"""Lazy import mechanism - only import modules when they're actually accessed.
	
	Optimized with caching to avoid repeated imports.
	"""
	# Check cache first (fast path). Restore the module attribute when a
	# caller removed it (for example unittest.mock.patch cleanup), because
	# attribute lookup never reaches __getattr__ while it is present.
	if name in _import_cache:
		cached = _import_cache[name]
		globals()[name] = cached
		return cached

	if name == '__version__':
		resolved = _package_version()
		_import_cache[name] = resolved
		globals()[name] = resolved
		return resolved

	# Check if it's a lazy import
	if name in _LAZY_IMPORTS:
		module_path, attr_name = _LAZY_IMPORTS[name]
		if name in _REQUIRE_AGENT_EXTRA:
			from openbrowser.agent._optional import ensure_agent_support

			ensure_agent_support(name)
		try:
			from importlib import import_module

			module = import_module(module_path)
			if attr_name is None:
				# For modules like 'models', return the module itself
				attr = module
			else:
				attr = getattr(module, attr_name)
			# Cache the imported attribute
			_import_cache[name] = attr
			globals()[name] = attr
			return attr
		except ImportError as e:
			if name in _AGENT_LAZY_NAMES:
				from openbrowser.agent._optional import raise_agent_import_error

				raise_agent_import_error(name, e)
			raise ImportError(f'Failed to import {name} from {module_path}: {e}') from e

	raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
	'Agent',
	'BrowserAgent',  # Alias for Agent
	'AgentRunPhase',
	'AgentRunStatus',
	'AgentRunStateError',
	'AgentRunInterrupted',
	'CodeAgent',
	'CodeAgentPhase',
	'CodeAgentRunStatus',
	'CodeAgentStateError',
	'BrowserSession',
	'Browser',  # Alias for BrowserSession
	'BrowserProfile',
	'Controller',
	'DomService',
	'SystemPrompt',
	'ActionResult',
	'ActionModel',
	'AgentHistoryList',
	# Chat models
	'ChatOpenAI',
	'ChatGoogle',
	'ChatAnthropic',
	'ChatBrowserUse',
	'ChatGroq',
	'ChatAzureOpenAI',
	'ChatOCIRaw',
	'ChatOllama',
	'Tools',
	'Controller',
	# LLM models module
	'models',
]
