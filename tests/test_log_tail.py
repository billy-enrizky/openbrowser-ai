"""read_log_tail: exact last-lines semantics with a bounded suffix read."""

from __future__ import annotations

import pytest

from openbrowser.cli_entry import read_log_tail


def _reference(text: str, lines: int) -> str:
    return "\n".join(text.splitlines()[-lines:])


CONTENT_CASES = [
    "",
    "\n",
    "a",
    "a\n",
    "a\nb\n",
    "a\nb\nc\n",
    "a\nb\nc",
    "a\n\nb\nc\n",
    "line 1\nline 2\nline 3\nline 4\n\n",
    "x" * 300 + "\n" + "y" * 7 + "\n",
    "\ufeffbom\nnext\n",
    "caf\u00e9\nna\u00efve\n",
    "a\r\nb\r\nc\r\n",
    "a\rb\rc",
    "tab\tsep\nline\u2028sep\nlast\n",
]


@pytest.mark.parametrize("text", CONTENT_CASES)
@pytest.mark.parametrize("lines", (1, 2, 3, 15))
@pytest.mark.parametrize("chunk_size", (1, 2, 3, 7, 64, 8192))
def test_read_log_tail_matches_full_read(tmp_path, text, lines, chunk_size):
    path = tmp_path / "daemon.log"
    path.write_bytes(text.encode("utf-8"))
    assert read_log_tail(str(path), lines, chunk_size) == _reference(text, lines)


def test_read_log_tail_missing_and_directory_return_empty(tmp_path):
    assert read_log_tail(str(tmp_path / "missing.log")) == ""
    assert read_log_tail(str(tmp_path)) == ""


def test_read_log_tail_reads_bounded_suffix(tmp_path, monkeypatch):
    from openbrowser import cli_entry

    path = tmp_path / "daemon.log"
    text = ("a" * 100 + "\n") + ("b" * 100 + "\n") + ("c" * 100 + "\n")
    path.write_text(text)
    reads: list[int] = []
    real_open = open

    class CountingHandle:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()
            return False

        def seek(self, *args):
            return self._handle.seek(*args)

        def tell(self):
            return self._handle.tell()

        def read(self, size=-1):
            reads.append(size)
            return self._handle.read(size)

    monkeypatch.setattr(cli_entry, "open", lambda *a, **k: CountingHandle(real_open(*a, **k)), raising=False)
    assert read_log_tail(str(path), 2, chunk_size=128) == _reference(text, 2)
    assert reads and all(0 < size <= 128 for size in reads)
    assert sum(reads) < len(text.encode("utf-8"))


def test_daemon_client_tail_log_matches_reference(tmp_path):
    from openbrowser.daemon.client import DaemonClient

    path = tmp_path / "daemon.log"
    text = "".join(f"line {i}\n" for i in range(50))
    path.write_text(text)
    assert DaemonClient._tail_log(path) == _reference(text, 20)
    assert DaemonClient._tail_log(path, 5) == _reference(text, 5)
    assert DaemonClient._tail_log(tmp_path / "missing.log") == ""
