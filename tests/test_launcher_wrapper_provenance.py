"""Safe standard shell wrappers keep the same closed Python-entry binding contract."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path

import pytest

from benchmarks.interactive import resource_provenance as provenance


@pytest.fixture(autouse=True)
def no_native_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("launcher recognition must never execute a process or open a socket")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)


def quote_path(path: Path) -> str:
    return "'" + str(path).replace("'", "'\"'\"'") + "'"


def interpreter_at(tmp_path, directory="ordinary"):
    path = tmp_path / directory / "python3.12"
    path.parent.mkdir()
    path.write_text("fixture interpreter, never executed\n")
    path.chmod(0o755)
    return path


def wrapper(path: Path, body: str) -> bytes:
    return (f"#!/bin/sh\n'''exec' {quote_path(path)} \"$0\" \"$@\"\n' '''\n" + body).encode()


@pytest.mark.parametrize("directory", ["ordinary", "path with spaces", "quote'path", "literal$(not-executed)"])
@pytest.mark.parametrize("body", [provenance._SIMPLE_ENTRY, provenance._UV_ENTRY, provenance._PIP_ENTRY])
def test_standard_quoted_wrapper_preserves_exact_interpreter_path(tmp_path, directory, body):
    path = interpreter_at(tmp_path, directory)

    assert provenance._launcher_interpreter(wrapper(path, body)) == str(path)


def test_direct_python_launcher_stays_supported(tmp_path):
    path = interpreter_at(tmp_path)

    assert provenance._launcher_interpreter((f"#!{path}\n" + provenance._UV_ENTRY).encode()) == str(path)


@pytest.mark.parametrize(
    "edit",
    [
        lambda text: text.replace('"$0" "$@"', '"$0" "$@"; echo unexpected'),
        lambda text: text.replace('"$0" "$@"', '--extra "$0" "$@"'),
        lambda text: text.replace("'''exec' ", "'''exec' env "),
        lambda text: text.replace("' '''\n", "' other'\n"),
        lambda text: text + "\nimport os; os.system('unexpected')\n",
        lambda text: text.replace("from openbrowser.cli_entry import cli", "from unexpected import cli"),
    ],
)
def test_wrapper_rejects_extra_shell_or_python_operations(tmp_path, edit):
    path = interpreter_at(tmp_path)
    text = edit(wrapper(path, provenance._UV_ENTRY).decode())

    assert provenance._launcher_interpreter(text.encode()) is None


def test_double_quoted_shell_expansion_is_not_trusted(tmp_path):
    path = interpreter_at(tmp_path, "literal$(not-executed)")
    content = wrapper(path, provenance._UV_ENTRY).decode().replace(quote_path(path), f'"{path}"')

    assert provenance._launcher_interpreter(content.encode()) is None


def test_wrapper_requires_existing_executable_python(tmp_path):
    path = interpreter_at(tmp_path)
    content = wrapper(path, provenance._UV_ENTRY)
    path.chmod(0o644)
    assert provenance._launcher_interpreter(content) is None
    path.unlink()
    assert provenance._launcher_interpreter(content) is None


def test_wrapper_rejects_non_python_or_relative_interpreters(tmp_path):
    path = tmp_path / "shell"
    path.write_text("fixture, never executed\n")
    path.chmod(0o755)

    assert provenance._launcher_interpreter(wrapper(path, provenance._UV_ENTRY)) is None
    assert provenance._launcher_interpreter(wrapper(Path("python3"), provenance._UV_ENTRY)) is None
