"""Unit tests for the lazy-ctypes parent-death preexec helper."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from openbrowser.browser import parent_death


class _FakeLibc:
    def __init__(self, result: int = 0) -> None:
        self.result = result
        self.calls: list[tuple[object, ...]] = []

    def prctl(self, *args: object) -> int:
        self.calls.append(args)
        return self.result


def _raise_exit(code: int) -> None:
    raise SystemExit(code)


def test_parent_death_preexec_returns_none_when_not_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parent_death.os, "name", "nt")
    assert parent_death.parent_death_preexec() is None


def test_preexec_calls_prctl_with_pdeathsig_and_sigkill(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLibc(result=0)
    monkeypatch.setattr(parent_death, "_libc", fake)
    monkeypatch.setattr(parent_death, "_libc_loaded", True)
    monkeypatch.setattr(parent_death.os, "getppid", lambda: os.getpid())
    preexec = parent_death.parent_death_preexec()
    assert preexec is not None
    preexec()
    assert fake.calls == [(parent_death._PR_SET_PDEATHSIG, int(parent_death.signal.SIGKILL), 0, 0, 0)]


def test_preexec_exits_127_when_prctl_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeLibc(result=-1)
    monkeypatch.setattr(parent_death, "_libc", fake)
    monkeypatch.setattr(parent_death, "_libc_loaded", True)
    written: list[tuple[int, bytes]] = []
    monkeypatch.setattr(parent_death.os, "write", lambda fd, data: written.append((fd, data)))
    monkeypatch.setattr(parent_death.os, "_exit", _raise_exit)
    preexec = parent_death.parent_death_preexec(expected_parent_pid=os.getpid())
    assert preexec is not None
    with pytest.raises(SystemExit) as excinfo:
        preexec()
    assert excinfo.value.code == 127
    assert written == [(2, b"openbrowser: prctl(PR_SET_PDEATHSIG) failed\n")]


def test_preexec_exits_1_when_parent_pid_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parent_death, "_libc", None)
    monkeypatch.setattr(parent_death, "_libc_loaded", True)
    monkeypatch.setattr(parent_death.os, "getppid", lambda: 1)
    monkeypatch.setattr(parent_death.os, "_exit", _raise_exit)
    preexec = parent_death.parent_death_preexec(expected_parent_pid=123456789)
    assert preexec is not None
    with pytest.raises(SystemExit) as excinfo:
        preexec()
    assert excinfo.value.code == 1


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="Linux loads ctypes when building the preexec function")
def test_import_and_build_preexec_do_not_import_ctypes_off_linux() -> None:
    script = (
        "import sys; import openbrowser.browser.parent_death as pd; "
        "before = 'ctypes' in sys.modules; "
        "pd.parent_death_preexec(); "
        "print(before, 'ctypes' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False False"


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="Linux loads ctypes on demand")
def test_linux_libc_is_none_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parent_death, "_libc", None)
    monkeypatch.setattr(parent_death, "_libc_loaded", False)
    assert parent_death._linux_libc() is None
    assert parent_death._libc_loaded is True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only")
def test_linux_libc_loads_on_demand(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parent_death, "_libc", None)
    monkeypatch.setattr(parent_death, "_libc_loaded", False)
    assert parent_death._linux_libc() is not None
    assert parent_death._libc_loaded is True
