"""Actionable errors for optional MCP SDK support."""

from __future__ import annotations

MCP_EXTRA = "openbrowser-ai[mcp]"


def mcp_import_error(subject: str, error: BaseException) -> ImportError:
    """Build an ImportError for a missing MCP runtime dependency."""
    return ImportError(
        f"{subject} could not be imported from the MCP runtime. "
        'Reinstall the base package with: pip install "openbrowser-ai". '
        f'For the official SDK transport, install the MCP extra with: pip install "{MCP_EXTRA}". '
        f"Original error: {error}"
    )
