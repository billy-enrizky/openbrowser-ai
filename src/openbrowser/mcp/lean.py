"""Lean stateless MCP stdio transport.

This transport implements the ``2026-07-28`` JSON-RPC surface directly. It
answers discovery and the tool catalog before importing the MCP SDK, then loads
the application runtime on the first tool call. The SDK transport remains the
default until the lean surface passes the paired compatibility lane.

The protocol state lives in ``lean_core`` (no asyncio), the synchronous
handshake in ``lean_prelude``, and the asyncio server in ``lean_server``. This
module keeps the public names importable without importing asyncio until one of
them is requested.
"""

from __future__ import annotations

from .lean_core import _distribution_version  # noqa: F401 - kept importable for callers


def __getattr__(name: str):
    if name in {"LeanStdioServer", "main", "serve_stdio"}:
        from . import lean_server

        return getattr(lean_server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    from .lean_prelude import run_lean_stdio

    run_lean_stdio()
