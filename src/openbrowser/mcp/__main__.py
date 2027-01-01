"""Entry point for running MCP server as a module.

Usage:
    python -m openbrowser.mcp
"""

import os
import sys

transport = os.environ.get('OPENBROWSER_MCP_TRANSPORT', 'lean').strip().lower()
if transport not in {'lean', 'sdk'}:
	print("ERROR: OPENBROWSER_MCP_TRANSPORT must be 'lean' or 'sdk'", file=sys.stderr)
	sys.exit(2)

if __name__ == '__main__':
	if transport == 'lean':
		from openbrowser.mcp.lean_prelude import run_lean_stdio

		run_lean_stdio()
	else:
		import asyncio

		from openbrowser.mcp.server import main

		asyncio.run(main())
