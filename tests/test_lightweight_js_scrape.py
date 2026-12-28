"""Tests for the native QuickJS DOM lane behind ``scrape_page``."""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path

import pytest

from openbrowser.scrape import lightweight_js
from openbrowser.scrape.lightweight_js import (
    _is_native_executable,
    _LightweightWorker,
    lightweight_js_scrape,
    reset_native_lightweight_worker,
)

FAKE_WORKER = """#!/usr/bin/env python3
import json
import sys

for line in sys.stdin:
    message = json.loads(line)
    operation = message.get("op")
    if operation == "init":
        print(json.dumps({"ok": True, "backend": "test", "protocol": "ob-scrape-worker-v1"}), flush=True)
    elif operation == "scrape":
        params = message.get("params", {})
        if params.get("url", "").endswith("/decline"):
            print(json.dumps({"ok": False, "error": "no chrome"}), flush=True)
        else:
            print(json.dumps({"ok": True, "result": {
                "url": params.get("url"),
                "engine_used": "quickjs",
                "content": params.get("wait_for"),
            }}), flush=True)
    elif operation == "stop":
        print(json.dumps({"ok": True}), flush=True)
        break
"""


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.fixture(autouse=True)
def _reset_worker():
    reset_native_lightweight_worker()
    yield
    reset_native_lightweight_worker()


def test_is_native_executable_rejects_console_scripts(tmp_path):
    script = _write_script(tmp_path / "openbrowser-ai", "#!/usr/bin/env python3\nprint('x')\n")
    assert _is_native_executable(script) is False


@pytest.mark.parametrize("header", [b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"])
def test_is_native_executable_accepts_compiled_headers(tmp_path, header):
    binary = tmp_path / "openbrowser-ai"
    binary.write_bytes(header + b"\x00" * 32)
    binary.chmod(0o755)
    assert _is_native_executable(binary) is True


def test_native_binary_prefers_env_override(tmp_path, monkeypatch):
    override = tmp_path / "openbrowser-ai"
    override.write_bytes(b"\x7fELF" + b"\x00" * 32)
    override.chmod(0o755)
    monkeypatch.setenv("OPENBROWSER_NATIVE_BIN", str(override))
    monkeypatch.setattr(lightweight_js, "_DISCOVERY_DONE", False)
    monkeypatch.setattr(lightweight_js, "_DISCOVERED", None)
    assert lightweight_js._native_binary() == override


def test_lightweight_js_scrape_returns_none_without_native_binary(tmp_path, monkeypatch):
    script = _write_script(tmp_path / "openbrowser-ai", "#!/usr/bin/env python3\n")
    monkeypatch.setenv("OPENBROWSER_NATIVE_BIN", str(script))
    monkeypatch.setattr(lightweight_js, "_DISCOVERY_DONE", False)
    monkeypatch.setattr(lightweight_js, "_DISCOVERED", None)
    assert (
        asyncio.run(
            lightweight_js_scrape(
                url="https://example.com", format="text", selector=None, wait_for="#x", timeout_ms=1000
            )
        )
        is None
    )


def test_worker_initializes_and_answers_scrapes(tmp_path):
    worker = _LightweightWorker(_write_script(tmp_path / "worker", FAKE_WORKER))

    async def scenario():
        assert await worker.ensure_started() is True
        response = await worker.exchange(
            {"op": "scrape", "params": {"url": "https://example.com", "wait_for": "#ready"}},
            timeout_seconds=5.0,
        )
        await worker.shutdown()
        return response

    response = asyncio.run(scenario())
    assert response["ok"] is True
    assert response["result"]["engine_used"] == "quickjs"


def test_worker_initialization_failure_disables_worker(tmp_path):
    worker = _LightweightWorker(_write_script(tmp_path / "worker", "#!/usr/bin/env python3\nimport sys\nsys.exit(2)\n"))

    async def scenario():
        return await worker.ensure_started()

    assert asyncio.run(scenario()) is False
    assert worker.disabled is True


def test_lightweight_js_scrape_shares_worker_and_survives_declined_pages(tmp_path, monkeypatch):
    fake = _write_script(tmp_path / "worker", FAKE_WORKER)
    monkeypatch.setenv("OPENBROWSER_NATIVE_BIN", str(fake))
    monkeypatch.setattr(lightweight_js, "_DISCOVERY_DONE", False)
    monkeypatch.setattr(lightweight_js, "_DISCOVERED", None)
    monkeypatch.setattr(lightweight_js, "_is_native_executable", lambda path: Path(path) == fake)

    async def scenario():
        declined = await lightweight_js_scrape(
            url="https://example.com/decline", format="text", selector=None, wait_for="#x", timeout_ms=1000
        )
        first, second = await asyncio.gather(
            lightweight_js_scrape(
                url="https://example.com/a", format="json", selector="#i", wait_for="#a", timeout_ms=1000
            ),
            lightweight_js_scrape(
                url="https://example.com/b", format="text", selector=None, wait_for="#b", timeout_ms=1000
            ),
        )
        return declined, first, second

    declined, first, second = asyncio.run(scenario())
    assert declined is None
    assert first["url"] == "https://example.com/a"
    assert first["content"] == "#a"
    assert second["url"] == "https://example.com/b"
    assert second["content"] == "#b"
    assert lightweight_js._WORKER is not None
    assert lightweight_js._WORKER.disabled is False


def test_worker_restarts_after_a_crash(tmp_path, monkeypatch):
    crashing = _write_script(
        tmp_path / "worker",
        "#!/usr/bin/env python3\nimport json, sys\nfor line in sys.stdin:\n"
        "    message = json.loads(line)\n"
        "    if message.get('op') == 'init':\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "    else:\n"
        "        sys.exit(3)\n",
    )
    monkeypatch.setenv("OPENBROWSER_NATIVE_BIN", str(crashing))
    monkeypatch.setattr(lightweight_js, "_DISCOVERY_DONE", False)
    monkeypatch.setattr(lightweight_js, "_DISCOVERED", None)
    monkeypatch.setattr(lightweight_js, "_is_native_executable", lambda path: Path(path) == crashing)

    async def scenario():
        return await lightweight_js_scrape(
            url="https://example.com", format="text", selector=None, wait_for="#x", timeout_ms=1000
        )

    assert asyncio.run(scenario()) is None
    assert lightweight_js._WORKER is not None
    assert lightweight_js._WORKER.disabled is True
    # A disabled worker is never respawned for the rest of the process.
    assert asyncio.run(scenario()) is None
