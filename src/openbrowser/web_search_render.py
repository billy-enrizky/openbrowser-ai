"""Plain-text rendering for web search results.

Kept outside ``openbrowser.cli`` so the CLI fast path can render the table
without importing the Click command tree and the configuration stack.
"""

from __future__ import annotations

from typing import Any


def render_web_search_table(results: list[Any]) -> str:
    """Render search results as a plain-text table."""
    from io import StringIO

    from rich import box
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    buffer = StringIO()
    console = Console(
        file=buffer,
        width=120,
        force_terminal=False,
        color_system=None,
        no_color=True,
        highlight=False,
    )
    table = Table(box=box.SIMPLE, pad_edge=False, show_header=True)
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("Title", overflow="fold")
    table.add_column("URL", overflow="fold")
    table.add_column("Snippet", overflow="fold")
    for index, result in enumerate(results, start=1):
        table.add_row(
            Text(str(index)),
            Text(result.title or "(untitled)"),
            Text(result.url),
            Text(result.snippet),
        )
    console.print(table)
    return buffer.getvalue()
