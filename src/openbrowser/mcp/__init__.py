"""MCP (Model Context Protocol) support for openbrowser.

Provides a browser MCP server that does not require an LLM. Modern
2026-07-28 clients use
``create_context``, ``execute_code``, ``get_status``, ``reset_browser``,
``close_context``, and stateless ``web_search``. Stateful calls use an explicit
context handle. Older clients receive a four-tool catalog with a legacy
no-handle context.

The default stdio transport is the lean JSON-RPC loop, which answers discovery
and the tool catalog before importing the MCP SDK. Set
``OPENBROWSER_MCP_TRANSPORT=sdk`` to use the SDK transport instead.
The base package contains the lean browser MCP runtime. The ``mcp`` extra adds
the official SDK needed by the alternate transport.

All imports are lazy to avoid pulling in heavy dependencies when only the
MCP server is needed (e.g., ``python -m openbrowser.mcp`` or
``uvx openbrowser-ai --mcp``).
"""

__all__ = ['LeanStdioServer', 'OpenBrowserServer']


def __getattr__(name: str):
	"""Lazy import to avoid pulling in heavy openbrowser dependencies for MCP server mode."""
	try:
		if name == 'OpenBrowserServer':
			from openbrowser.mcp.server import OpenBrowserServer

			return OpenBrowserServer
		if name == 'LeanStdioServer':
			from openbrowser.mcp.lean import LeanStdioServer

			return LeanStdioServer
	except ImportError as error:
		from openbrowser.mcp._optional import mcp_import_error

		raise mcp_import_error(name, error) from error
	raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
	return sorted(set(globals()) | set(__all__))
