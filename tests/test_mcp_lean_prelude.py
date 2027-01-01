"""The lean MCP stdio prelude answers the handshake before asyncio loads."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from openbrowser.mcp.lean_core import LeanProtocolState
from openbrowser.mcp.lean_prelude import _answer_pure_request
from openbrowser.mcp.protocol import MODERN_PROTOCOL_VERSION

ROOT = Path(__file__).parents[1]
META = {
    "io.modelcontextprotocol/protocolVersion": MODERN_PROTOCOL_VERSION,
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "prelude-test", "version": "1"},
}
LEGACY_INIT = {
    "protocolVersion": "2025-11-25",
    "capabilities": {},
    "clientInfo": {"name": "prelude-test", "version": "1"},
}


def _env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": str(ROOT / "src"),
        "OPENBROWSER_ANONYMIZED_TELEMETRY": "false",
        "ANONYMIZED_TELEMETRY": "false",
        "OPENBROWSER_MCP_TRANSPORT": "lean",
        "OPENBROWSER_SETUP_LOGGING": "false",
    }


def _request(ident: int, method: str, params: dict | None = None, *, meta: bool = True) -> bytes:
    payload = dict(params or {})
    if meta:
        payload["_meta"] = dict(META)
    message = {"jsonrpc": "2.0", "id": ident, "method": method, "params": payload}
    return (json.dumps(message) + "\n").encode()


def _spawn(*extra: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, *extra, "-m", "openbrowser.mcp"],
        cwd=ROOT,
        env=_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _read(process: subprocess.Popen) -> dict:
    raw = process.stdout.readline()
    assert raw, "lean MCP server closed stdout before replying"
    return json.loads(raw)


def test_prelude_and_facade_import_do_not_load_asyncio():
    source = (
        "import sys\n"
        "import openbrowser.mcp.lean_prelude\n"
        "import openbrowser.mcp.lean\n"
        "print('asyncio', 'asyncio' in sys.modules)\n"
        "print('logging', 'logging' in sys.modules)\n"
        "print('server', 'openbrowser.mcp.lean_server' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "asyncio False" in result.stdout, result.stdout
    assert "logging False" in result.stdout, result.stdout
    assert "server False" in result.stdout, result.stdout


def test_handshake_answers_do_not_import_asyncio():
    process = _spawn("-X", "importtime")
    process.stdin.write(_request(1, "server/discover") + _request(2, "tools/list"))
    process.stdin.flush()
    discover = _read(process)
    catalog = _read(process)
    assert discover["result"]["supportedVersions"] == [MODERN_PROTOCOL_VERSION]
    assert len(catalog["result"]["tools"]) == 7
    process.stdin.close()
    stderr = process.stderr.read().decode(errors="replace")
    assert process.wait(timeout=30) == 0
    assert "| asyncio" not in stderr, stderr[-2000:]


def test_tool_call_after_discover_hands_off_with_modern_era():
    process = _spawn()
    process.stdin.write(_request(1, "server/discover") + _request(2, "tools/list"))
    process.stdin.flush()
    assert _read(process)["id"] == 1
    assert _read(process)["id"] == 2
    process.stdin.write(_request(3, "tools/call", {"name": "create_context", "arguments": {}}))
    process.stdin.flush()
    created = _read(process)
    assert created["result"]["isError"] is False
    assert created["result"]["structuredContent"]["context_id"]
    process.stdin.close()
    assert process.wait(timeout=60) == 0


def test_legacy_initialize_then_tool_call_preserves_legacy_era():
    process = _spawn()
    process.stdin.write(_request(1, "initialize", LEGACY_INIT, meta=False))
    process.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
    process.stdin.write(_request(2, "tools/list", meta=False))
    process.stdin.flush()
    initialized = _read(process)
    assert initialized["result"]["protocolVersion"] == "2025-11-25"
    catalog = _read(process)
    assert [tool["name"] for tool in catalog["result"]["tools"]] == [
        "execute_code",
        "get_status",
        "reset_browser",
        "web_search",
    ]
    process.stdin.write(_request(3, "tools/call", {"name": "get_status", "arguments": {}}, meta=False))
    process.stdin.flush()
    status = _read(process)
    assert status["result"]["isError"] is False
    assert json.loads(status["result"]["content"][0]["text"])["server"]["phase"] == "ready"
    process.stdin.close()
    assert process.wait(timeout=60) == 0


def test_pipelined_discover_and_tool_call_in_one_write():
    process = _spawn()
    payload = _request(1, "server/discover") + _request(
        2, "tools/call", {"name": "create_context", "arguments": {}}
    )
    process.stdin.write(payload)
    process.stdin.flush()
    first = _read(process)
    second = _read(process)
    assert {first["id"], second["id"]} == {1, 2}
    assert second["result"]["structuredContent"]["context_id"]
    process.stdin.close()
    assert process.wait(timeout=60) == 0


def test_prelude_eof_after_discover_exits_zero_without_extra_output():
    process = _spawn()
    process.stdin.write(_request(1, "server/discover"))
    process.stdin.flush()
    assert _read(process)["id"] == 1
    process.stdin.close()
    rest = process.stdout.read()
    assert rest == b""
    assert process.wait(timeout=30) == 0


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal delivery")
def test_prelude_sigterm_exits_zero_quietly():
    process = _spawn()
    process.stdin.write(_request(1, "server/discover"))
    process.stdin.flush()
    assert _read(process)["id"] == 1
    time.sleep(0.2)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 0
    assert process.stdout.read() == b""
    assert process.stderr.read() == b""


def _pure_result(method: str, params: dict, *, era: str | None = None) -> dict:
    state = LeanProtocolState("test")
    if era == "legacy":
        state._era = "legacy"
        state._protocol_version = "2025-11-25"
    elif era == "modern":
        state._era = "modern"
        state._protocol_version = MODERN_PROTOCOL_VERSION
    return _answer_pure_request(state, 1, method, params)


@pytest.mark.parametrize(
    ("method", "params", "era", "key", "expected"),
    [
        ("server/discover", {"_meta": META}, None, "supportedVersions", [MODERN_PROTOCOL_VERSION]),
        ("tools/list", {"_meta": META}, None, "tools_len", 7),
        ("tools/list", {}, None, "error", -32600),
        ("tools/list", {}, "legacy", "tools_len", 4),
        ("tools/list", {"_meta": META}, "legacy", "error", -32600),
        ("ping", {}, None, "result", {}),
        ("ping", {}, "modern", "resultType", "complete"),
        ("logging/setLevel", {"level": "debug"}, None, "error", -32601),
        ("bogus/method", {}, "modern", "error", -32601),
        ("initialize", {"protocolVersion": "9999-01-01", "capabilities": {}, "clientInfo": {}}, None, "error", -32602),
        ("initialize", LEGACY_INIT, "modern", "error", -32022),
        ("resources/list", {}, "modern", "resources", []),
        ("prompts/list", {}, "modern", "prompts", []),
    ],
)
def test_pure_responses_follow_the_transport_era_rules(method, params, era, key, expected):
    response = _pure_result(method, params, era=era)
    if key == "error":
        assert response["error"]["code"] == expected
    elif key == "tools_len":
        assert len(response["result"]["tools"]) == expected
    elif key == "result":
        assert response["result"] == expected
    else:
        assert response["result"][key] == expected


def test_invalid_utf8_line_is_a_parse_error_in_the_prelude():
    process = _spawn()
    process.stdin.write(b"\xff\xfe\n")
    process.stdin.flush()
    response = _read(process)
    assert response["error"]["code"] == -32700
    assert response["id"] is None
    process.stdin.close()
    assert process.wait(timeout=30) == 0


def test_invalid_utf8_line_is_a_parse_error_after_handoff():
    process = _spawn()
    process.stdin.write(_request(1, "tools/call", {"name": "create_context", "arguments": {}}))
    process.stdin.flush()
    assert _read(process)["id"] == 1
    process.stdin.write(b"\xff\xfe\n")
    process.stdin.flush()
    response = _read(process)
    assert response["error"]["code"] == -32700
    process.stdin.close()
    assert process.wait(timeout=60) == 0


def test_cli_entry_mcp_fast_path_answers_handshake_without_asyncio():
    source = (
        "import sys\n"
        "sys.argv = ['openbrowser-ai', '--mcp']\n"
        "from openbrowser.cli_entry import cli\n"
        "cli()\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-X", "importtime", "-c", source],
        cwd=ROOT,
        env=_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    process.stdin.write(_request(1, "server/discover") + _request(2, "tools/list"))
    process.stdin.flush()
    assert _read(process)["id"] == 1
    assert _read(process)["id"] == 2
    process.stdin.close()
    stderr = process.stderr.read().decode(errors="replace")
    assert process.wait(timeout=30) == 0
    assert "| asyncio" not in stderr, stderr[-2000:]
