"""Ctrl+C on the CLI fast path exits cleanly and never reports success."""

import asyncio

import pytest

from openbrowser import cli_entry
from openbrowser.daemon import thin_client


def test_execute_code_keyboard_interrupt_exits_130(monkeypatch, capsys):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(thin_client, "execute_code_sync", interrupt)
    with pytest.raises(SystemExit) as exc:
        cli_entry._execute_code_fast_path(["openbrowser-ai", "-c", "print(1)"])
    assert exc.value.code == 130
    err = capsys.readouterr().err
    assert "Cancelled." in err
    assert "Traceback" not in err


def test_execute_code_cancelled_error_exits_130(monkeypatch, capsys):
    monkeypatch.setattr(thin_client, "execute_code_sync", lambda *args, **kwargs: None)

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    import openbrowser.daemon.client as client

    monkeypatch.setattr(client, "execute_code_via_daemon", cancelled)
    with pytest.raises(SystemExit) as exc:
        cli_entry._execute_code_fast_path(["openbrowser-ai", "-c", "print(1)"])
    assert exc.value.code == 130
    err = capsys.readouterr().err
    assert "Cancelled." in err
    assert "Traceback" not in err
