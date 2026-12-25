import asyncio
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

import pytest
from broker_test_utils import connect, pair, rpc, start_broker, stop_broker

import openbrowser.broker.imports as imports_module
from openbrowser.broker.imports import (
    DEFAULT_RUN_BYTES,
    IMPORT_LIFECYCLE_RESERVE_BYTES,
    MAX_IMPORT_FILE_RETRIES,
    MAX_JSONL_LINE_BYTES,
    MAX_MCP_SERVERS,
    HarnessImportManager,
)
from openbrowser.broker.redaction import Redactor
from openbrowser.broker.store import EventStore, read_versioned, write_versioned
from openbrowser.broker.threads import ThreadStore

SECRET = "sk-abcdefghijklmnop1234"


def _file_key(harness: str, path: Path) -> str:
    return f"{harness}:{imports_module._bounded_id(str(path))}"


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def append_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("a") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def codex_record(record_id: str, role: str, text: str, ts: str) -> dict:
    return {
        "timestamp": ts,
        "type": "response_item",
        "payload": {
            "type": "message",
            "id": record_id,
            "role": role,
            "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}],
        },
    }


def claude_record(record_id: str, role: str, text: str, ts: str, session_id: str = "claude-session") -> dict:
    return {
        "type": role,
        "sessionId": session_id,
        "cwd": "/tmp/project",
        "gitBranch": "main",
        "uuid": record_id,
        "timestamp": ts,
        "message": {"role": role, "content": [{"type": "text", "text": text}]},
    }


def make_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    codex = home / ".codex" / "sessions" / "2026" / "01" / "01"
    write_jsonl(
        codex / "rollout-one.jsonl",
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {
                    "session_id": "codex-session",
                    "cwd": "/tmp/project",
                    "timestamp": "2026-01-01T00:00:00Z",
                    "git": {"branch": "agent/import"},
                },
            },
            codex_record("m1", "user", "Codex question", "2026-01-01T00:00:01Z"),
            codex_record("m2", "assistant", "Codex answer", "2026-01-01T00:00:02Z"),
        ],
    )
    (home / ".codex" / "config.toml").write_text(
        'model = "gpt-5"\n'
        "[mcp_servers.local]\n"
        'command = "npx"\n'
        f'args = ["-y", "package", "--api-key", "{SECRET}", "--password", "correct-horse-battery-staple"]\n'
        "[mcp_servers.local.env]\n"
        f'API_KEY = "{SECRET}"\n'
    )
    (home / ".codex" / "skills" / "codex-skill").mkdir(parents=True)
    (home / ".codex" / "skills" / "codex-skill" / "SKILL.md").write_text(
        "---\nname: codex-skill\ndescription: Codex skill\n---\nBody\n"
    )
    claude = home / ".claude" / "projects" / "-tmp-project"
    write_jsonl(
        claude / "claude-session.jsonl",
        [
            claude_record("u1", "user", "Claude question", "2026-01-02T00:00:00Z"),
            claude_record("a1", "assistant", "Claude answer", "2026-01-02T00:00:01Z"),
        ],
    )
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "mcpServers": {"claude-mcp": {"command": "run", "env": {"TOKEN": SECRET}}},
                "projects": {"/tmp/project": {"mcpServers": {"project-mcp": {"url": "https://example.com/mcp"}}}},
                "userID": "private-user-id",
            }
        )
    )
    (home / ".claude" / "settings.json").write_text(
        json.dumps({"model": "claude-sonnet", "env": {"ANTHROPIC_API_KEY": SECRET}, "apiKeyHelper": "print-secret"})
    )
    (home / ".claude" / "skills" / "claude-skill").mkdir(parents=True)
    (home / ".claude" / "skills" / "claude-skill" / "SKILL.md").write_text(
        "---\nname: claude-skill\ndescription: Claude skill\n---\nBody\n"
    )
    (home / ".gemini" / "config").mkdir(parents=True)
    (home / ".gemini" / "config" / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"remote": {"serverUrl": "https://example.com/mcp?api_key=secret"}}})
    )
    (home / ".gemini" / "antigravity-cli" / "cache").mkdir(parents=True)
    (home / ".gemini" / "antigravity-cli" / "cache" / "last_conversations.json").write_text(
        json.dumps({"/tmp/project": "conversation-1"})
    )
    (home / ".gemini" / "antigravity-cli" / "settings.json").write_text(json.dumps({"pickerGrouping": "grouped"}))
    (home / ".gemini" / "antigravity").mkdir(parents=True)
    (home / ".gemini" / "antigravity" / "mcp_oauth_tokens.json").write_text(json.dumps({"token": SECRET}))
    return home


def make_manager(tmp_path: Path, home: Path, **overrides) -> HarnessImportManager:
    data = tmp_path / "broker"
    data.mkdir(exist_ok=True)
    events = EventStore(data / "events.jsonl", max_bytes=overrides.pop("journal_max_bytes", 64 * 1024 * 1024))
    redactor = Redactor()

    async def emit(event_type, payload):
        return events.append(event_type, redactor.value(payload))

    threads = ThreadStore(events, emit)
    return HarnessImportManager(
        data_dir=data / "imports",
        home=home,
        thread_store=threads,
        events=events,
        redactor=redactor,
        emit=emit,
        auto_import=overrides.pop("auto_import", True),
        **overrides,
    )


def test_auto_import_is_on_by_default_and_can_be_disabled(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    assert manager.state["auto_import"] is True
    assert manager.set_auto_import(False)["auto_import"] is False
    assert manager.state["auto_import"] is False
    assert manager.set_harness_enabled("codex", False) == {"harness_id": "codex", "enabled": False}
    with pytest.raises(ValueError):
        manager.set_harness_enabled("unknown", True)


def test_discovery_reads_local_harnesses_and_redacts_secrets(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    by_id = {item["id"]: item for item in inventory["harnesses"]}

    assert by_id["codex"]["installed"] is True
    assert by_id["codex"]["session_files"] == 1
    assert by_id["claude-code"]["installed"] is True
    assert by_id["claude-code"]["session_files"] == 1
    assert by_id["antigravity"]["installed"] is True
    assert by_id["antigravity"]["sessions_supported"] is True
    assert by_id["antigravity"]["session_files"] == 0
    assert by_id["antigravity"]["known_sessions"] == [
        {
            "workspace": "/tmp/project",
            "conversation_id": "conversation-1",
            "source": str(home / ".gemini" / "antigravity-cli" / "cache" / "last_conversations.json"),
        }
    ]
    assert by_id["cursor"]["installed"] is False
    encoded = json.dumps(inventory)
    assert SECRET not in encoded
    assert "correct-horse-battery-staple" not in encoded
    assert "private-user-id" not in encoded
    assert "api_key=secret" not in encoded
    assert "mcp_oauth_tokens" not in encoded
    assert by_id["codex"]["mcp_servers"][0]["env_keys"] == ["API_KEY"]
    assert by_id["claude-code"]["mcp_servers"][0]["env_keys"] == ["TOKEN"]
    assert {skill["name"] for skill in by_id["claude-code"]["skills"]} == {"claude-skill"}


@pytest.mark.asyncio
async def test_import_skips_harness_context_messages(tmp_path):
    home = make_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl"
    append_jsonl(
        path,
        [
            codex_record("ctx", "user", "# AGENTS.md instructions\ncontext", "2026-01-01T00:00:03Z"),
            codex_record("real", "user", "Real follow up", "2026-01-01T00:00:04Z"),
        ],
    )
    manager = make_manager(tmp_path, home)
    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]]
    assert contents == ["Codex question", "Codex answer", "Real follow up"]


@pytest.mark.asyncio
async def test_claude_mixed_text_and_tool_keeps_text_and_metadata(tmp_path):
    home = make_home(tmp_path)
    path = home / ".claude" / "projects" / "-tmp-project" / "claude-session.jsonl"
    append_jsonl(
        path,
        [
            {
                "type": "assistant",
                "sessionId": "claude-session",
                "cwd": "/tmp/project",
                "gitBranch": "main",
                "uuid": "mixed-tool",
                "timestamp": "2026-01-02T00:00:02Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Working on it"},
                        {"type": "tool_use", "name": "Bash"},
                    ],
                },
            }
        ],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "claude-code")
    message = manager.thread_store.messages[thread["thread_id"]][-1]
    assert message["content"] == "Working on it"
    assert message["metadata"]["tools"] == ["Bash"]


@pytest.mark.asyncio
async def test_import_creates_threads_and_is_incremental(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)

    first = await manager.run()
    assert first["sessions"]["sessions"] == 2
    assert first["sessions"]["messages"] == 4

    threads = manager.thread_store.list()
    by_source = {thread["harness_id"]: thread for thread in threads}
    assert set(by_source) == {"codex", "claude-code"}
    codex_thread = manager.thread_store.get(by_source["codex"]["thread_id"])
    assert [message["content"] for message in codex_thread["messages"]] == ["Codex question", "Codex answer"]
    assert codex_thread["project"] == "/tmp/project"
    assert codex_thread["branch"] == "agent/import"
    assert codex_thread["imported"]["session_id"] == "codex-session:sessions/2026/01/01/rollout-one"

    second = await manager.run()
    assert second["sessions"]["messages"] == 0
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 4

    append_jsonl(
        home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl",
        [codex_record("m3", "user", "Follow up", "2026-01-01T00:00:03Z")],
    )
    third = await manager.run()
    assert third["sessions"]["messages"] == 1
    codex_thread = manager.thread_store.get(by_source["codex"]["thread_id"])
    assert [message["content"] for message in codex_thread["messages"]] == [
        "Codex question",
        "Codex answer",
        "Follow up",
    ]


@pytest.mark.asyncio
async def test_import_resumes_after_partial_json_line(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl"
    partial = json.dumps(codex_record("m3", "user", "Partial", "2026-01-01T00:00:03Z"))
    with path.open("a") as handle:
        handle.write(partial[:20])

    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "Codex question",
        "Codex answer",
    ]

    with path.open("a") as handle:
        handle.write(partial[20:] + "\n")
    await manager.run()
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "Codex question",
        "Codex answer",
        "Partial",
    ]


@pytest.mark.asyncio
async def test_import_chunks_large_messages_and_skips_api_blobs(tmp_path):
    home = make_home(tmp_path)
    path = home / ".claude" / "projects" / "-tmp-project" / "claude-session.jsonl"
    long_text = "x" * 450_000
    append_jsonl(
        path,
        [
            claude_record("u2", "user", long_text, "2026-01-02T00:00:02Z"),
            {
                "type": "api-request-blob",
                "sessionId": "claude-session",
                "message": {"role": "user", "content": "secret raw request"},
            },
        ],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "claude-code")
    messages = manager.thread_store.get(thread["thread_id"], message_limit=500)["messages"]
    long_parts = [message for message in messages if message["content"].startswith("xxx")]
    assert len(long_parts) == 3
    assert "".join(part["content"] for part in long_parts) == long_text
    assert [part["metadata"]["import"]["part"] for part in long_parts] == [1, 2, 3]
    assert all(part["metadata"]["import"]["parts"] == 3 for part in long_parts)
    assert all("secret raw request" not in message["content"] for message in messages)


@pytest.mark.asyncio
async def test_import_stops_at_journal_budget_without_duplicates(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_bytes=1, run_budget_messages=100)

    first = await manager.run()
    assert first["sessions"]["messages"] == 0
    assert first["has_more"] is True

    manager.run_budget_bytes = 16 * 1024 * 1024
    second = await manager.run()
    assert second["sessions"]["messages"] == 4
    third = await manager.run()
    assert third["sessions"]["messages"] == 0
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 4


@pytest.mark.asyncio
async def test_import_ignores_symlinks_outside_home(tmp_path):
    home = make_home(tmp_path)
    outside = tmp_path / "outside.jsonl"
    write_jsonl(outside, [codex_record("x", "user", "outside", "2026-01-01T00:00:00Z")])
    link_dir = home / ".codex" / "sessions" / "2026" / "01" / "02"
    link_dir.mkdir(parents=True)
    (link_dir / "rollout-link.jsonl").symlink_to(outside)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    assert {item["id"]: item for item in inventory["harnesses"]}["codex"]["session_files"] == 1
    await manager.run()
    assert all(
        "outside" not in message["content"]
        for messages in manager.thread_store.messages.values()
        for message in messages
    )


@pytest.mark.asyncio
async def test_import_survives_restart_without_duplicates(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()

    data = tmp_path / "broker"
    events = EventStore(data / "events.jsonl", max_bytes=64 * 1024 * 1024)
    redactor = Redactor()

    async def emit(event_type, payload):
        return events.append(event_type, redactor.value(payload))

    threads = ThreadStore(events, emit)
    second = HarnessImportManager(
        data_dir=data / "imports",
        home=home,
        thread_store=threads,
        events=events,
        redactor=redactor,
        emit=emit,
        auto_import=True,
    )
    await second.run()
    assert sum(len(messages) for messages in threads.messages.values()) == 4


@pytest.mark.asyncio
async def test_import_rpc_surface_and_auto_toggle(tmp_path):
    home = make_home(tmp_path)
    server, task, port, _ = await start_broker(tmp_path, import_home=home)
    try:
        ws = await connect(port)
        await pair(ws)
        discovered = await rpc(ws, "imports.discover")
        assert discovered["type"] == "imports.discover.ok"
        assert {item["id"]: item for item in discovered["payload"]["harnesses"]}["codex"]["installed"] is True

        status = await rpc(ws, "imports.status")
        assert status["payload"]["auto_import"] is False

        toggled = await rpc(ws, "imports.auto.set", {"enabled": True})
        assert toggled["payload"]["auto_import"] is True

        ran = await rpc(ws, "imports.run", {"harnesses": ["codex"], "sessions": True, "configs": True})
        assert ran["type"] == "imports.run.ok"
        assert ran["payload"]["sessions"]["sessions"] == 1

        sessions = await rpc(ws, "imports.sessions", {"limit": 10})
        assert sessions["payload"]["sessions"][0]["source"] == "codex"
        assert sessions["payload"]["sessions"][0]["thread_id"]

        settings = await rpc(ws, "settings.get")
        assert settings["payload"]["imports"]["home"] == str(home)
        await ws.close()
    finally:
        await stop_broker(server, task)


def make_large_codex(home: Path, count: int, prefix: str = "bulk") -> Path:
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-{prefix}.jsonl"
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"session_id": prefix, "cwd": "/tmp/project", "timestamp": "2026-01-01T00:00:00Z"},
        }
    ]
    for index in range(count):
        records.append(codex_record(f"{prefix}-{index}", "user", f"message {index}", "2026-01-01T00:00:01Z"))
    write_jsonl(path, records)
    return path


@pytest.mark.asyncio
async def test_message_budget_resumes_without_skipping(tmp_path):
    home = make_home(tmp_path)
    make_large_codex(home, 2500)
    manager = make_manager(tmp_path, home, run_budget_messages=2000, run_budget_bytes=64 * 1024 * 1024)

    first = await manager.run()
    assert first["sessions"]["messages"] == 2000
    assert first["has_more"] is True

    second = await manager.run()
    assert second["sessions"]["messages"] == 504
    thread = next(item for item in manager.thread_store.list() if item["imported"]["group_id"] == "bulk")
    assert len(manager.thread_store.get(thread["thread_id"], message_limit=500)["messages"]) == 500
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 2504


@pytest.mark.asyncio
async def test_restart_reread_uses_rebuilt_import_keys(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    key = next(key for key in first.state["files"] if key.startswith("codex:"))
    first.state["files"][key]["offset"] = 0
    first._save_state()

    data = tmp_path / "broker"
    events = EventStore(data / "events.jsonl", max_bytes=64 * 1024 * 1024)
    redactor = Redactor()

    async def emit(event_type, payload):
        return events.append(event_type, redactor.value(payload))

    threads = ThreadStore(events, emit)
    second = HarnessImportManager(
        data_dir=data / "imports",
        home=home,
        thread_store=threads,
        events=events,
        redactor=redactor,
        emit=emit,
        auto_import=True,
    )
    await second.run()
    assert sum(len(messages) for messages in threads.messages.values()) == 4


@pytest.mark.asyncio
async def test_session_cap_is_explicit_and_stable(tmp_path):
    home = make_home(tmp_path)
    make_large_codex(home, 6, prefix="capped")
    manager = make_manager(tmp_path, home, max_session_messages=2)

    await manager.run()
    record = next(value for value in manager.state["files"].values() if value.get("group_id") == "capped")
    assert record["messages"] == 2
    assert record["skipped"] == 4
    assert record["truncated"] is True
    assert record["complete"] is True

    await manager.run()
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 6


@pytest.mark.asyncio
async def test_malformed_and_oversized_lines_are_counted_and_skipped(tmp_path):
    home = make_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl"
    with path.open("ab") as handle:
        handle.write(b"not json\n")
        handle.write(b"[1,2,3]\n")
        handle.write(b'{"x":"' + b"a" * (8 * 1024 * 1024 + 10) + b'"}\n')
        handle.write(
            (json.dumps(codex_record("after", "user", "After bad lines", "2026-01-01T00:00:05Z")) + "\n").encode()
        )
    manager = make_manager(tmp_path, home)

    await manager.run()
    await manager.run()

    record = next(value for value in manager.state["files"].values() if value.get("group_id") == "codex-session")
    assert record["skipped"] == 3
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]]
    assert contents[-1] == "After bad lines"


@pytest.mark.asyncio
async def test_fallback_identity_uses_byte_offset_across_batches(tmp_path):
    home = make_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "codex-session", "cwd": "/tmp/project"},
            },
            {
                "timestamp": "2026-01-01T00:00:01Z",
                "type": "response_item",
                "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "one"}]},
            },
            {
                "timestamp": "2026-01-01T00:00:02Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "two"}],
                },
            },
        ],
    )
    manager = make_manager(tmp_path, home, run_budget_messages=2, run_budget_bytes=64 * 1024 * 1024)
    await manager.run()
    append_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:03Z",
                "type": "response_item",
                "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "three"}]},
            },
            {
                "timestamp": "2026-01-01T00:00:04Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "four"}],
                },
            },
        ],
    )
    manager.run_budget_messages = 100
    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]]
    assert contents == ["one", "two", "three", "four"]


@pytest.mark.asyncio
async def test_per_harness_disable_scopes_sessions_and_config(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    manager.set_harness_enabled("codex", False)

    await manager.run()

    assert {thread["harness_id"] for thread in manager.thread_store.list()} == {"claude-code"}
    inventory = json.loads((tmp_path / "broker" / "imports" / "inventory.json").read_text())
    inventory_ids = {item["id"] for item in inventory["data"]["harnesses"]}
    assert "codex" not in inventory_ids
    assert "claude-code" in inventory_ids
    discovered = manager.discover()
    codex = next(item for item in discovered["harnesses"] if item["id"] == "codex")
    assert codex["enabled"] is False


@pytest.mark.asyncio
async def test_purge_removes_projection_and_allows_reimport(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    await manager.run()
    assert len(manager.thread_store.list()) == 2

    result = await manager.purge(["codex"])
    assert result["deleted"] == 1
    assert {thread["harness_id"] for thread in manager.thread_store.list()} == {"claude-code"}

    assert manager.state["suppressed"]["codex"] > 0
    await manager.run()
    assert {thread["harness_id"] for thread in manager.thread_store.list()} == {"claude-code"}
    await manager.run(reimport=True)
    assert {thread["harness_id"] for thread in manager.thread_store.list()} == {"claude-code", "codex"}
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 4


@pytest.mark.asyncio
async def test_session_pagination(tmp_path):
    home = make_home(tmp_path)
    make_large_codex(home, 1, prefix="third")
    manager = make_manager(tmp_path, home)
    await manager.run()

    first = manager.sessions(limit=2, offset=0)
    second = manager.sessions(limit=2, offset=2)
    assert len(first["sessions"]) == 2
    assert first["has_more"] is True
    assert len(second["sessions"]) == 1
    assert second["has_more"] is False


@pytest.mark.asyncio
async def test_journal_ceiling_blocks_before_write(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, journal_budget_bytes=1)

    result = await manager.run()
    assert result["budget_blocked"] is True
    assert result["sessions"]["messages"] == 0
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 0
    assert manager.thread_store.list() == []
    assert manager.events.sequence == 0


@pytest.mark.asyncio
async def test_config_and_session_symlinks_are_not_read(tmp_path):
    home = make_home(tmp_path)
    secret_file = home / "private.json"
    secret_file.write_text(json.dumps({"password": "correct-horse-battery-staple"}))
    settings = home / ".claude" / "settings.json"
    settings.unlink()
    settings.symlink_to(secret_file)
    auth = home / ".codex" / "auth.json"
    auth.write_text(json.dumps({"token": "correct-horse-battery-staple"}))
    link = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-auth.jsonl"
    link.symlink_to(auth)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    encoded = json.dumps(inventory)
    assert "correct-horse-battery-staple" not in encoded
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")
    settings_entry = next(item for item in claude["config_files"] if item["path"].endswith("settings.json"))
    assert settings_entry["skipped"] == "not a regular file"
    assert next(item for item in inventory["harnesses"] if item["id"] == "codex")["session_files"] == 1


def reopen_manager(tmp_path: Path, home: Path, **overrides) -> HarnessImportManager:
    data = tmp_path / "broker"
    events = EventStore(data / "events.jsonl", max_bytes=overrides.pop("journal_max_bytes", 64 * 1024 * 1024))
    redactor = Redactor()

    async def emit(event_type, payload):
        return events.append(event_type, redactor.value(payload))

    threads = ThreadStore(events, emit)
    return HarnessImportManager(
        data_dir=data / "imports",
        home=home,
        thread_store=threads,
        events=events,
        redactor=redactor,
        emit=emit,
        auto_import=overrides.pop("auto_import", True),
        **overrides,
    )


def bare_codex_home(tmp_path: Path, name: str = "bare") -> Path:
    home = tmp_path / "bare-home"
    (home / ".codex" / "sessions" / "2026" / "01" / "01").mkdir(parents=True)
    return home


@pytest.mark.asyncio
async def test_unreadable_failure_state_is_restartable(tmp_path):
    home = make_home(tmp_path)
    blocked = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-blocked.jsonl"
    write_jsonl(
        blocked,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "blocked", "session_id": "blocked", "cwd": "/tmp/project"},
            },
            codex_record("blocked-message", "user", "blocked", "2026-01-01T00:00:01Z"),
        ],
    )
    blocked.chmod(0)
    try:
        manager = make_manager(tmp_path, home)
        await manager.run()
        reopened = reopen_manager(tmp_path, home)
        assert reopened.state_error is None
        assert reopened.state["auto_import"] is True
        assert reopened.status()["pending_files"]
    finally:
        blocked.chmod(0o600)
    key = f"codex:{blocked}"
    reopened.state["files"][key]["retry_after_ms"] = 0
    await reopened.run()
    assert any(
        thread["imported"]["session_id"].startswith("blocked:")
        for thread in reopened.thread_store.list()
        if thread["harness_id"] == "codex"
    )


@pytest.mark.asyncio
async def test_archive_first_then_active_dedupes(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-archive-first.jsonl")
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "archive-first", "session_id": "archive-first", "cwd": "/tmp/project"},
        },
        codex_record("archive-first-message", "user", "same", "2026-01-01T00:00:01Z"),
    ]
    archive = home / ".codex" / "archived_sessions" / relative
    active = home / ".codex" / "sessions" / relative
    write_jsonl(archive, records)
    first = make_manager(tmp_path, home)
    await first.run()
    assert len(first.thread_store.list()) == 1

    archive_key = f"codex:{archive}"
    archive_record = first.state["files"][archive_key]
    original_session_id = archive_record["session_id"]
    original_thread_id = archive_record["thread_id"]
    assert original_session_id == "archive-first:archived_sessions/2026/01/01/rollout-archive-first"

    write_jsonl(active, records)
    os.utime(active, (1_000_000_000, 1_000_000_000))
    os.utime(archive, (2_000_000_000, 2_000_000_000))
    second = reopen_manager(tmp_path, home)
    result = await second.run()

    assert result["sessions"]["sessions"] == 0
    assert result["sessions"]["messages"] == 0
    threads = [thread for thread in second.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 1
    assert threads[0]["thread_id"] == original_thread_id
    assert len(second.thread_store.messages[threads[0]["thread_id"]]) == 1
    active_record = second.state["files"][_file_key("codex", active)]
    archive_record = second.state["files"][_file_key("codex", archive)]
    assert active_record["session_id"] == original_session_id
    assert archive_record["session_id"] == original_session_id
    assert active_record["thread_id"] == original_thread_id
    assert archive_record["thread_id"] == original_thread_id


@pytest.mark.asyncio
async def test_active_first_then_archive_reuses_active_identity(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-active-first.jsonl")
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "active-first", "session_id": "active-first", "cwd": "/tmp/project"},
        },
        codex_record("active-first-message", "user", "same", "2026-01-01T00:00:01Z"),
    ]
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    write_jsonl(active, records)
    os.utime(active, (2_000_000_000, 2_000_000_000))
    first = make_manager(tmp_path, home)
    await first.run()
    active_key = _file_key("codex", active)
    original_session_id = first.state["files"][active_key]["session_id"]
    original_thread_id = first.state["files"][active_key]["thread_id"]
    assert original_session_id == "active-first:sessions/2026/01/01/rollout-active-first"

    write_jsonl(archive, records)
    os.utime(archive, (1_000_000_000, 1_000_000_000))
    second = reopen_manager(tmp_path, home)
    result = await second.run()

    assert result["sessions"]["sessions"] == 0
    assert result["sessions"]["messages"] == 0
    threads = [thread for thread in second.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 1
    assert threads[0]["thread_id"] == original_thread_id
    assert len(second.thread_store.messages[threads[0]["thread_id"]]) == 1
    archive_record = second.state["files"][_file_key("codex", archive)]
    assert archive_record["session_id"] == original_session_id
    assert archive_record["thread_id"] == original_thread_id
    assert second.state["files"][active_key]["session_id"] == original_session_id
    assert second.state["files"][active_key]["thread_id"] == original_thread_id


@pytest.mark.asyncio
async def test_purge_suppression_survives_state_loss(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    await first.purge(["codex"])
    (tmp_path / "broker" / "imports" / "state.json").unlink()

    second = reopen_manager(tmp_path, home)
    assert second.state["auto_import"] is False
    assert second.state["suppressed"].get("codex")
    await second.run()

    assert not any(thread["harness_id"] == "codex" for thread in second.thread_store.list())


@pytest.mark.asyncio
async def test_purge_works_with_corrupt_state(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    (tmp_path / "broker" / "imports" / "state.json").write_text("{broken")
    second = reopen_manager(tmp_path, home)
    assert second.state_error is not None

    result = await second.purge(["codex"])

    assert result["deleted"] >= 1
    assert second.thread_store.imported_threads("codex") == []
    assert (tmp_path / "broker" / "imports" / "suppression.json").exists()


def test_malformed_suppression_fails_closed(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    manager.state["suppressed"]["codex"] = 1
    manager._save_state()
    manager._save_suppression()
    suppression_path = tmp_path / "broker" / "imports" / "suppression.json"
    payload = json.loads(suppression_path.read_text())
    payload["data"]["suppressed"]["codex"] = "invalid"
    suppression_path.write_text(json.dumps(payload))
    (tmp_path / "broker" / "imports" / "state.json").unlink()

    reopened = reopen_manager(tmp_path, home)

    assert reopened.state_error is not None
    assert reopened.state["auto_import"] is False
    assert set(reopened.state["suppressed"]) == {spec.id for spec in reopened.specs()}


@pytest.mark.asyncio
async def test_recovery_purge_preserves_pending_tombstones(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    first.state["pending_tombstones"] = ["claude-code"]
    first._save_suppression()
    (tmp_path / "broker" / "imports" / "state.json").write_text("{broken")
    second = reopen_manager(tmp_path, home)

    await second.purge(["codex"])

    _, data = read_versioned(tmp_path / "broker" / "imports" / "suppression.json")
    assert "claude-code" in data["pending_tombstones"]


@pytest.mark.asyncio
async def test_reconcile_and_reimport_are_serialized(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    await manager.run()
    manager.state["suppressed"]["codex"] = 1
    manager._save_state()
    manager._save_suppression()

    await asyncio.gather(manager._reconcile_suppressed(), manager.run(reimport=True))

    assert manager.state_error is None
    assert any(thread["harness_id"] == "codex" for thread in manager.thread_store.list())


@pytest.mark.asyncio
async def test_purge_is_durable_and_suppresses_auto_reimport(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    await first.purge(["codex"])

    second = reopen_manager(tmp_path, home)
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code"}
    await second.run()
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code"}

    await second.run(reimport=True)
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code", "codex"}
    assert sum(len(messages) for messages in second.thread_store.messages.values()) == 4


@pytest.mark.asyncio
async def test_completion_event_stays_within_import_budget(tmp_path):
    home = bare_codex_home(tmp_path)
    make_large_codex(home, 200, prefix="completion-budget")
    manager = make_manager(tmp_path, home, journal_budget_bytes=30_000)

    result = await manager.run()

    assert manager.events.byte_size <= 30_000
    assert result["journal_bytes"] == manager.events.byte_size
    assert result["journal_bytes_added"] == manager.events.byte_size
    assert any(event["event"] == "imports.run.completed" for event in manager.events.events)


@pytest.mark.asyncio
async def test_exact_message_budget_is_complete(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-bare.jsonl"
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"session_id": "bare", "cwd": "/tmp/project"},
        }
    ]
    records.extend(
        codex_record(f"bare-{index}", "user", f"message {index}", "2026-01-01T00:00:01Z") for index in range(2000)
    )
    write_jsonl(path, records)
    manager = make_manager(tmp_path, home, run_budget_messages=2000)

    result = await manager.run()

    assert result["sessions"]["messages"] == 2000
    assert result["has_more"] is False
    assert result["budget_blocked"] is False
    assert manager.status()["state"] == "completed"


@pytest.mark.asyncio
async def test_concurrent_run_returns_already_running(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_import(selected):
        started.set()
        await release.wait()
        return {"sessions": 0, "messages": 0, "parts": 0, "skipped": 0, "has_more": False}

    manager._import_sessions = slow_import
    first = asyncio.create_task(manager.run())
    await started.wait()
    second = await manager.run()
    assert second["status"] == "already_running"
    release.set()
    await first


@pytest.mark.asyncio
async def test_multi_part_cap_counts_source_messages(tmp_path):
    home = tmp_path / "home"
    claude = home / ".claude" / "projects" / "-tmp-project"
    long_text = "x" * 450_000
    write_jsonl(
        claude / "session.jsonl",
        [
            claude_record("u1", "user", long_text, "2026-01-02T00:00:00Z", session_id="multi"),
            claude_record("u2", "user", "short", "2026-01-02T00:00:01Z", session_id="multi"),
        ],
    )
    manager = make_manager(tmp_path, home, max_session_messages=1)

    await manager.run()

    record = next(value for value in manager.state["files"].values() if value.get("group_id") == "multi")
    assert record["messages"] == 1
    assert record["parts"] == 3
    assert record["skipped"] == 1
    assert record["truncated"] is True


@pytest.mark.asyncio
async def test_title_is_redacted_in_state_and_sessions(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-bare.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "bare", "cwd": "/tmp/project"},
            },
            codex_record("secret-title", "user", f"Title {SECRET}", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    assert SECRET not in json.dumps(manager.state)
    assert SECRET not in json.dumps(manager.sessions())
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert "[REDACTED_API_KEY]" in thread["title"]


@pytest.mark.asyncio
async def test_codex_turn_context_model_is_imported(tmp_path):
    home = make_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl"
    append_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:07Z",
                "type": "turn_context",
                "payload": {"model": "gpt-5-test", "cwd": "/tmp/project"},
            }
        ],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert thread["model_id"] == "gpt-5-test"


@pytest.mark.asyncio
async def test_parent_directory_symlinks_are_not_followed(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside"
    (outside / ".codex" / "sessions" / "2026" / "01" / "01").mkdir(parents=True)
    write_jsonl(
        outside / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-outside.jsonl",
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "outside", "cwd": "/tmp"},
            },
            codex_record("outside-message", "user", "outside", "2026-01-01T00:00:01Z"),
        ],
    )
    (home / ".codex").symlink_to(outside / ".codex", target_is_directory=True)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    codex = next(item for item in inventory["harnesses"] if item["id"] == "codex")
    assert codex["session_files"] == 0
    await manager.run()
    assert manager.thread_store.list() == []


def test_environment_auto_import_overrides_persisted_state(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home, auto_import=True)
    first._save_state()
    monkeypatch.setenv("OPENBROWSER_BROKER_AUTO_IMPORT", "0")

    second = make_manager(tmp_path, home, auto_import=True)

    assert second.state["auto_import"] is False


@pytest.mark.asyncio
async def test_import_rpc_rejects_invalid_and_empty_payloads(tmp_path):
    home = make_home(tmp_path)
    server, task, port, _ = await start_broker(tmp_path, import_home=home)
    try:
        ws = await connect(port)
        await pair(ws)
        missing_bool = await rpc(ws, "imports.auto.set", {})
        assert missing_bool["type"] == "imports.auto.set.error"
        empty_run = await rpc(ws, "imports.run", {"harnesses": []})
        assert empty_run["type"] == "imports.run.error"
        empty_purge = await rpc(ws, "imports.purge", {"harnesses": []})
        assert empty_purge["type"] == "imports.purge.error"
        bad_flag = await rpc(ws, "imports.run", {"sessions": "yes"})
        assert bad_flag["type"] == "imports.run.error"
        bad_harness = await rpc(ws, "imports.harness.set", {"harness_id": "codex"})
        assert bad_harness["type"] == "imports.harness.set.error"
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_read_budget_stops_no_message_files(tmp_path):
    home = bare_codex_home(tmp_path)
    for index in range(3):
        write_jsonl(
            home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-empty-{index}.jsonl",
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"session_id": f"empty-{index}", "cwd": "/tmp/project"},
                }
            ],
        )
    manager = make_manager(tmp_path, home, run_budget_bytes=1)

    first = await manager.run()
    assert first["has_more"] is True
    assert manager.status()["files_tracked"] == 1

    manager.run_budget_bytes = 16 * 1024 * 1024
    second = await manager.run()
    assert second["has_more"] is False
    assert manager.status()["files_tracked"] == 3
    assert manager.thread_store.list() == []


@pytest.mark.asyncio
async def test_purge_reconciles_tombstones_after_crash_window(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    await first.thread_store.delete_imported("codex")

    second = reopen_manager(tmp_path, home)
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code"}
    assert any(value.get("source") == "codex" for value in second.state["files"].values())
    await second._reconcile_suppressed()
    assert all(value.get("source") != "codex" for value in second.state["files"].values())

    await second.run()
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code", "codex"}


@pytest.mark.asyncio
async def test_purge_state_first_recovers_when_tombstone_is_missing(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    first.state["suppressed"]["codex"] = 1
    first.state["files"] = {key: value for key, value in first.state["files"].items() if value.get("source") != "codex"}
    first._save_state()

    second = reopen_manager(tmp_path, home)
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code", "codex"}
    await second._reconcile_suppressed()
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code"}


@pytest.mark.asyncio
async def test_purge_at_quota_removes_projection_and_records_pending(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    await manager.run()
    manager.events.max_bytes = manager.events.byte_size

    result = await manager.purge(["codex"])

    assert result["deleted"] == 1
    assert result["pending_tombstones"] == ["codex"]
    assert {thread["harness_id"] for thread in manager.thread_store.list()} == {"claude-code"}
    assert manager.state["suppressed"]["codex"] > 0


@pytest.mark.asyncio
async def test_state_mapping_survives_restart(tmp_path):
    home = make_home(tmp_path)
    paused = make_manager(tmp_path, home, journal_budget_bytes=1)
    await paused.run()
    paused_reopened = reopen_manager(tmp_path, home, journal_budget_bytes=1)
    assert paused_reopened.status()["state"] == "paused_budget"
    assert paused_reopened.status()["budget_blocked"] is True

    checkpoint_home = tmp_path / "checkpoint-home"
    write_jsonl(
        checkpoint_home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-checkpoint.jsonl",
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "checkpoint", "cwd": "/tmp/project"},
            },
            codex_record("c1", "user", "one", "2026-01-01T00:00:01Z"),
            codex_record("c2", "user", "two", "2026-01-01T00:00:02Z"),
        ],
    )
    checkpoint = make_manager(tmp_path, checkpoint_home, run_budget_messages=1)
    await checkpoint.run()
    checkpoint_reopened = reopen_manager(tmp_path, checkpoint_home, run_budget_messages=1)
    assert checkpoint_reopened.status()["state"] == "checkpointed"
    assert checkpoint_reopened.status()["has_more"] is True

    failed = make_manager(tmp_path, home)

    async def fail_import(selected):
        raise RuntimeError("import failed")

    failed._import_sessions = fail_import
    with pytest.raises(RuntimeError, match="import failed"):
        await failed.run()
    failed_reopened = reopen_manager(tmp_path, home)
    assert failed_reopened.status()["state"] == "failed"
    assert "import failed" in failed_reopened.status()["last_error"]


@pytest.mark.asyncio
async def test_import_rpc_validates_session_pagination(tmp_path):
    home = make_home(tmp_path)
    server, task, port, _ = await start_broker(tmp_path, import_home=home)
    try:
        ws = await connect(port)
        await pair(ws)
        for payload in ({"limit": 0}, {"limit": 501}, {"limit": "abc"}, {"limit": None}, {"offset": -1}):
            response = await rpc(ws, "imports.sessions", payload)
            assert response["type"] == "imports.sessions.error"
            assert response["code"] == "invalid_request"
        valid = await rpc(ws, "imports.sessions", {"limit": 1, "offset": 0})
        assert valid["type"] == "imports.sessions.ok"
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_noop_run_preserves_session_order(tmp_path):
    home = make_home(tmp_path)
    make_large_codex(home, 1, prefix="third")
    manager = make_manager(tmp_path, home)
    await manager.run()
    first_order = [item["thread_id"] for item in manager.sessions(limit=10)["sessions"]]
    await manager.run()
    second_order = [item["thread_id"] for item in manager.sessions(limit=10)["sessions"]]
    assert first_order == second_order


@pytest.mark.asyncio
async def test_codex_rollout_identity_uses_payload_id(tmp_path):
    home = bare_codex_home(tmp_path)
    for index in range(2):
        write_jsonl(
            home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-shared-{index}.jsonl",
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": f"rollout-{index}",
                        "session_id": "shared-group",
                        "cwd": "/tmp/project",
                    },
                },
                codex_record(f"m-{index}", "user", f"message {index}", "2026-01-01T00:00:01Z"),
            ],
        )
    manager = make_manager(tmp_path, home)

    await manager.run()

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 2
    assert {thread["imported"]["group_id"] for thread in threads} == {"shared-group"}
    assert {thread["imported"]["session_id"] for thread in threads} == {
        "rollout-0:sessions/2026/01/01/rollout-shared-0",
        "rollout-1:sessions/2026/01/01/rollout-shared-1",
    }


@pytest.mark.asyncio
async def test_claude_subagent_identity_uses_file_key(tmp_path):
    home = tmp_path / "home"
    project = home / ".claude" / "projects" / "-tmp-project"
    write_jsonl(
        project / "parent.jsonl",
        [claude_record("p1", "user", "parent", "2026-01-02T00:00:00Z", session_id="parent-group")],
    )
    write_jsonl(
        project / "parent" / "subagents" / "agent-1.jsonl",
        [claude_record("a1", "assistant", "child", "2026-01-02T00:00:01Z", session_id="parent-group")],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "claude-code"]
    assert len(threads) == 2
    assert {thread["imported"]["group_id"] for thread in threads} == {"parent-group"}
    assert {thread["imported"]["session_id"] for thread in threads} == {
        "-tmp-project/parent",
        "-tmp-project/parent/subagents/agent-1",
    }


def test_corrupt_and_future_state_fail_closed(tmp_path):
    home = make_home(tmp_path)
    data = tmp_path / "broker" / "imports"
    data.mkdir(parents=True)
    (data / "state.json").write_text("{not json")
    manager = make_manager(tmp_path, home)

    assert manager.state_error is not None
    assert manager.state["auto_import"] is False
    assert set(manager.state["suppressed"]) == {spec.id for spec in manager.specs()}
    with pytest.raises(RuntimeError, match="import state is unavailable"):
        asyncio.run(manager.run())

    (data / "state.json").write_text(json.dumps({"schema_version": 999, "data": {}}))
    future = make_manager(tmp_path, home)
    assert future.state_error is not None
    assert future.state["auto_import"] is False


@pytest.mark.asyncio
async def test_metadata_heavy_messages_stay_within_real_quota(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-heavy.jsonl"
    long_id = "id-" + "x" * 5000
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": long_id, "session_id": "heavy", "cwd": "/tmp/project"},
        }
    ]
    for index in range(20):
        records.append(
            codex_record(
                f"{long_id}-{index}",
                "user",
                "y" * 100_000,
                "2026-01-01T00:00:01Z",
            )
        )
    write_jsonl(path, records)
    manager = make_manager(tmp_path, home, journal_max_bytes=1024 * 1024)

    result = await manager.run()

    assert manager.events.byte_size <= manager.events.max_bytes
    assert result["budget_blocked"] is True or result["has_more"] is True


@pytest.mark.asyncio
async def test_zero_limits_block_import_writes(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, journal_budget_bytes=0)

    result = await manager.run()

    assert result["budget_blocked"] is True
    assert manager.events.sequence == 0
    assert manager.thread_store.list() == []


@pytest.mark.asyncio
async def test_skill_discovery_stops_at_cap(tmp_path):
    home = make_home(tmp_path)
    for index in range(305):
        skill = home / ".claude" / "skills" / f"skill-{index}"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(f"---\nname: skill-{index}\ndescription: Test\n---\n")
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")
    assert len(claude["skills"]) == 100
    assert claude["skills_truncated"] is True


@pytest.mark.asyncio
async def test_malformed_urls_and_timestamps_do_not_abort_discovery(tmp_path):
    home = make_home(tmp_path)
    (home / ".gemini" / "config" / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"bad": {"serverUrl": "https://example.com:bad/mcp"}}})
    )
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl"
    append_jsonl(
        path,
        [
            {
                "timestamp": float("nan"),
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "id": "nan-time",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "nan"}],
                },
            }
        ],
    )
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    antigravity = next(item for item in inventory["harnesses"] if item["id"] == "antigravity")
    assert antigravity["known_sessions"][0]["conversation_id"] == "conversation-1"
    await manager.run()
    assert any(thread["harness_id"] == "codex" for thread in manager.thread_store.list())


@pytest.mark.asyncio
async def test_suppressed_harness_config_is_not_discovered(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    await manager.run()
    await manager.purge(["codex"])

    await manager.run()

    inventory = json.loads((tmp_path / "broker" / "imports" / "inventory.json").read_text())
    assert "codex" not in {item["id"] for item in inventory["data"]["harnesses"]}


@pytest.mark.asyncio
async def test_read_budget_makes_forward_progress_with_large_lines(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-large.jsonl"
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "large", "session_id": "large", "cwd": "/tmp/project"},
        }
    ]
    records.extend(codex_record(f"large-{index}", "user", "x" * 400_000, "2026-01-01T00:00:01Z") for index in range(3))
    write_jsonl(path, records)
    manager = make_manager(tmp_path, home, run_budget_bytes=1_000_000)

    offsets = []
    for _ in range(4):
        result = await manager.run()
        offsets.append(next(iter(manager.state["files"].values()))["offset"])
        if not result["has_more"]:
            break

    assert offsets[0] > 0
    assert offsets == sorted(offsets)
    assert result["has_more"] is False
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert len(manager.thread_store.messages[thread["thread_id"]]) == 6


@pytest.mark.asyncio
async def test_corrupt_state_reconcile_writes_nothing(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    state_path = tmp_path / "broker" / "imports" / "state.json"
    state_path.write_text("{broken")
    second = reopen_manager(tmp_path, home)
    before_events = second.events.sequence
    before_threads = set(second.thread_store.threads)
    before_bytes = state_path.read_bytes()

    await second._reconcile_suppressed()

    assert second.events.sequence == before_events
    assert set(second.thread_store.threads) == before_threads
    assert state_path.read_bytes() == before_bytes
    assert second.state_error is not None


@pytest.mark.asyncio
async def test_zero_run_budgets_checkpoint_without_writes(tmp_path):
    home = make_home(tmp_path)
    for kwargs in ({"run_budget_bytes": 0}, {"run_budget_messages": 0}):
        manager = make_manager(tmp_path, home, **kwargs)
        result = await manager.run()
        assert result["status"] == "checkpointed"
        assert result["has_more"] is True
        assert result["budget_blocked"] is False
        assert result["configs"] == {"harnesses": 0, "mcp_servers": 0, "skills": 0}
        assert result["next_retry_at_ms"] is None
        assert result["sessions"]["next_retry_at_ms"] is None
        assert result["sessions"]["pending_harnesses"] == []
        assert manager.events.sequence == 0
        assert manager.thread_store.list() == []
        assert manager.status()["state"] == "checkpointed"


@pytest.mark.asyncio
async def test_zero_session_limit_continues_large_file(tmp_path):
    home = bare_codex_home(tmp_path)
    make_large_codex(home, 5001, prefix="zero-cap")
    manager = make_manager(tmp_path, home, max_session_messages=0)

    first = await manager.run()
    record = next(iter(manager.state["files"].values()))
    assert first["has_more"] is True
    assert record["offset"] < record["size"]
    assert manager.thread_store.list() == []

    second = await manager.run()
    record = next(iter(manager.state["files"].values()))
    assert second["has_more"] is False
    assert record["offset"] == record["size"]
    assert record["skipped"] == 5001
    assert manager.thread_store.list() == []


@pytest.mark.asyncio
async def test_zero_session_limit_skips_messages_without_thread(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, max_session_messages=0)

    await manager.run()

    assert manager.thread_store.list() == []
    record = next(value for value in manager.state["files"].values() if value.get("group_id") == "codex-session")
    assert record["truncated"] is True
    assert record["messages"] == 0
    assert record["skipped"] >= 1


@pytest.mark.asyncio
async def test_thread_metadata_preflight_respects_small_quota(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-meta.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {
                    "id": "meta",
                    "session_id": "meta",
                    "cwd": "x" * 10_000,
                    "git": {"branch": "b" * 10_000},
                },
            },
            codex_record("meta-message", "user", "hello", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home, journal_max_bytes=5000)

    result = await manager.run()

    assert result["budget_blocked"] is True
    assert manager.events.sequence == 0
    assert manager.thread_store.list() == []


@pytest.mark.asyncio
async def test_pending_tombstone_recovers_after_quota_is_restored(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    first.events.max_bytes = first.events.byte_size
    result = await first.purge(["codex"])
    assert result["pending_tombstones"] == ["codex"]

    second = reopen_manager(tmp_path, home)
    await second._reconcile_suppressed()

    assert second.state["pending_tombstones"] == []
    assert {thread["harness_id"] for thread in second.thread_store.list()} == {"claude-code"}


@pytest.mark.asyncio
async def test_codex_duplicate_payload_ids_stay_separate(tmp_path):
    home = bare_codex_home(tmp_path)
    for stem in ("rollout-a", "rollout-b"):
        write_jsonl(
            home / ".codex" / "sessions" / "2026" / "01" / "01" / f"{stem}.jsonl",
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": "duplicate-id", "session_id": "group", "cwd": "/tmp/project"},
                },
                codex_record(f"{stem}-message", "user", stem, "2026-01-01T00:00:01Z"),
            ],
        )
    manager = make_manager(tmp_path, home)

    await manager.run()

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 2
    assert {thread["imported"]["session_id"] for thread in threads} == {
        "duplicate-id:sessions/2026/01/01/rollout-a",
        "duplicate-id:sessions/2026/01/01/rollout-b",
    }


@pytest.mark.asyncio
async def test_claude_nested_workflow_journals_stay_separate(tmp_path):
    home = tmp_path / "home"
    base = home / ".claude" / "projects" / "-tmp-project" / "parent" / "subagents" / "workflows"
    for workflow in ("wf_a", "wf_b"):
        write_jsonl(
            base / workflow / "journal.jsonl",
            [claude_record(f"{workflow}-1", "assistant", workflow, "2026-01-02T00:00:00Z", session_id="group")],
        )
    manager = make_manager(tmp_path, home)

    await manager.run()

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "claude-code"]
    assert len(threads) == 2
    assert len({thread["thread_id"] for thread in threads}) == 2


def test_structurally_invalid_state_fails_closed(tmp_path):
    home = make_home(tmp_path)
    data = tmp_path / "broker" / "imports"
    data.mkdir(parents=True)
    (data / "state.json").write_text(json.dumps({"schema_version": 1, "data": []}))

    manager = make_manager(tmp_path, home)

    assert manager.state_error is not None
    assert manager.state["auto_import"] is False
    assert set(manager.state["suppressed"]) == {spec.id for spec in manager.specs()}


def test_incomplete_and_future_inner_state_fails_closed(tmp_path):
    home = make_home(tmp_path)
    data = tmp_path / "broker" / "imports"
    data.mkdir(parents=True)
    complete = {
        "schema": 1,
        "auto_import": True,
        "harnesses": {},
        "suppressed": {},
        "pending_tombstones": [],
        "files": {},
        "last_run": None,
    }
    for payload in (
        {"schema_version": 1, "data": {}},
        {"schema_version": 1, "data": {**complete, "schema": 999}},
    ):
        (data / "state.json").write_text(json.dumps(payload))
        manager = make_manager(tmp_path, home)
        assert manager.state_error is not None
        assert manager.state["auto_import"] is False
        assert set(manager.state["suppressed"]) == {spec.id for spec in manager.specs()}


@pytest.mark.asyncio
async def test_partial_tail_survives_budget_stop(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-tail-budget.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "tail-budget", "session_id": "tail-budget", "cwd": "/tmp/project"},
            },
            codex_record("tail-budget-1", "user", "one", "2026-01-01T00:00:01Z"),
            codex_record("tail-budget-2", "assistant", "two", "2026-01-01T00:00:02Z"),
        ],
    )
    with path.open("ab") as handle:
        handle.write(b'{"incomplete":')
    manager = make_manager(
        tmp_path,
        home,
        run_budget_messages=1,
        incomplete_grace_ms=60_000,
    )

    await manager.run()

    record = manager.state["files"][f"codex:{path}"]
    assert record["incomplete_since_ms"] is not None
    reopened = reopen_manager(
        tmp_path,
        home,
        run_budget_messages=1,
        incomplete_grace_ms=60_000,
    )
    assert reopened.state_error is None
    assert reopened.state["files"][f"codex:{path}"]["incomplete_since_ms"] is not None


@pytest.mark.asyncio
async def test_growing_oversized_line_uses_incomplete_grace(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-growing.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "growing", "session_id": "growing", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(metadata.encode())
        handle.write(b'{"x":"' + b"a" * (MAX_JSONL_LINE_BYTES + 10))
    manager = make_manager(tmp_path, home, incomplete_grace_ms=60_000)

    first = await manager.run()

    record = manager.state["files"][f"codex:{path}"]
    assert first["has_more"] is True
    assert record["offset"] > len(metadata.encode())
    assert record["skip_line"] is True
    assert record["incomplete_since_ms"] is None
    assert record["abandoned"] is False
    with path.open("ab") as handle:
        handle.write(b'"}\n')

    second = await manager.run()

    record = manager.state["files"][f"codex:{path}"]
    assert second["has_more"] is False
    assert record["offset"] == path.stat().st_size
    assert record["skipped"] == 1


def test_session_file_cap_keeps_newest(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    paths = []
    for index, name in enumerate(("old.jsonl", "middle.jsonl", "new.jsonl"), start=1):
        path = home / ".codex" / "sessions" / "2026" / "01" / "01" / name
        write_jsonl(path, [{"type": "session_meta", "payload": {"id": name}}])
        os.utime(path, (index, index))
        paths.append(path)
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 2)
    manager = make_manager(tmp_path, home)

    selected = manager._session_files(manager.specs()[0])

    assert [path.name for path in selected] == ["new.jsonl", "middle.jsonl"]


def test_read_jsonl_batch_stops_before_budget_crossing_record(tmp_path):
    path = tmp_path / "batch.jsonl"
    first = b'{"id": 1}\n'
    second = b'{"id": 2}\n'
    path.write_bytes(first + second)

    records, next_offset, _, _, _, _, _, _ = HarnessImportManager._read_jsonl_batch(path, 0, 1, 100)

    assert len(records) == 1
    assert next_offset == len(first)


@pytest.mark.asyncio
async def test_malformed_line_not_double_counted_across_budget_stop(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-malformed-budget.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "malformed-budget", "session_id": "malformed-budget", "cwd": "/tmp/project"},
            },
            codex_record("one", "user", "one", "2026-01-01T00:00:01Z"),
        ],
    )
    with path.open("ab") as handle:
        handle.write(b"not json\n")
        handle.write((json.dumps(codex_record("two", "assistant", "two", "2026-01-01T00:00:02Z")) + "\n").encode())
    manager = make_manager(tmp_path, home, run_budget_messages=1)

    first = await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert first["sessions"]["messages"] == 1
    assert record["skipped"] == 0

    manager.run_budget_messages = 100
    second = await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert second["sessions"]["messages"] == 1
    assert record["skipped"] == 1


@pytest.mark.asyncio
async def test_long_source_path_is_bounded_in_metadata(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / ("d" * 250) / "rollout.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "long-path", "session_id": "long-path", "cwd": "/tmp/project"},
            },
            codex_record("long-path-message", "user", "hello", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    message = manager.thread_store.messages[thread["thread_id"]][0]
    assert len(message["metadata"]["import"]["source_file"]) <= 71


@pytest.mark.asyncio
async def test_configs_false_returns_zeroed_shape(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)

    result = await manager.run(configs=False)

    assert result["configs"] == {"harnesses": 0, "mcp_servers": 0, "skills": 0}


def test_state_shape_rejects_boolean_schema_and_bad_records(tmp_path):
    home = make_home(tmp_path)
    data = tmp_path / "broker" / "imports"
    data.mkdir(parents=True)
    complete = {
        "schema": 1,
        "auto_import": True,
        "harnesses": {},
        "suppressed": {},
        "pending_tombstones": [],
        "files": {},
        "last_run": None,
        "active_run": None,
    }
    for payload in (
        {**complete, "schema": True},
        {**complete, "schema": 1.0},
        {**complete, "files": {"codex:path": {}}},
        {
            **complete,
            "last_run": {
                "status": "completed",
                "trigger": "manual",
                "started_at_ms": 0,
                "journal_bytes": "large",
            },
        },
    ):
        (data / "state.json").write_text(json.dumps(payload))
        manager = make_manager(tmp_path, home)
        assert manager.state_error is not None
        assert manager.state["auto_import"] is False


@pytest.mark.asyncio
async def test_redacted_candidate_budget_accounts_for_expansion(tmp_path, monkeypatch):
    monkeypatch.setattr(imports_module, "IMPORT_LIFECYCLE_RESERVE_BYTES", 0)
    secret = "abcd"

    def make_expansion_home(root: Path) -> Path:
        home = bare_codex_home(root)
        path = home / ".codex" / "sessions" / "2026" / "01" / "01" / (secret * 50) / "rollout.jsonl"
        write_jsonl(
            path,
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": "expand", "session_id": "expand", "cwd": "/tmp/project"},
                },
                codex_record("expand-message", "user", "hello", "2026-01-01T00:00:01Z"),
            ],
        )
        return home

    baseline_home = make_expansion_home(tmp_path / "baseline")
    baseline = make_manager(tmp_path / "baseline", baseline_home)
    baseline.redactor.add_secret(secret)
    baseline_result = await baseline.run()
    budget = baseline_result["journal_bytes"] - 1

    limited_home = make_expansion_home(tmp_path / "limited")
    limited = make_manager(tmp_path / "limited", limited_home, journal_budget_bytes=budget)
    limited.redactor.add_secret(secret)
    result = await limited.run()

    assert result["journal_bytes"] <= budget


@pytest.mark.asyncio
async def test_discovery_during_import_does_not_crash(tmp_path):
    home = make_home(tmp_path)
    make_large_codex(home, 200, prefix="concurrent-discovery")
    manager = make_manager(tmp_path, home)

    async def discover_repeatedly():
        for _ in range(25):
            await asyncio.to_thread(manager.discover)

    await asyncio.gather(manager.run(), discover_repeatedly())


@pytest.mark.asyncio
async def test_corrupt_state_startup_writes_nothing(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    state_path = tmp_path / "broker" / "imports" / "state.json"
    state_path.write_text("{broken")
    second = reopen_manager(tmp_path, home)
    before_events = second.events.sequence
    before_threads = set(second.thread_store.threads)
    before_bytes = state_path.read_bytes()

    second.start()
    await asyncio.sleep(0.1)
    await second.stop()

    assert second.events.sequence == before_events
    assert set(second.thread_store.threads) == before_threads
    assert state_path.read_bytes() == before_bytes


@pytest.mark.asyncio
async def test_large_thread_metadata_is_bounded_and_preflighted(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-meta.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {
                    "id": "meta",
                    "session_id": "meta",
                    "cwd": "x" * 400_000,
                    "git": {"branch": "b" * 400_000},
                },
            },
            codex_record("meta-message", "user", "hello", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home, journal_max_bytes=1024 * 1024)

    await manager.run()

    assert manager.events.byte_size <= manager.events.max_bytes
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert len(thread["project"]) == 1000
    assert len(thread["branch"]) == 200


@pytest.mark.asyncio
async def test_deeply_nested_and_long_key_settings_do_not_abort(tmp_path):
    home = make_home(tmp_path)
    nested = '{"a":' + "[" * 100_000 + "0" + "]" * 100_000 + "}"
    (home / ".claude" / "settings.json").write_text(nested)
    (home / ".cursor").mkdir()
    (home / ".cursor" / "mcp.json").write_text(json.dumps({"k" * 100_000: "value"}))
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()

    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")
    settings_entry = next(item for item in claude["config_files"] if item["path"].endswith("settings.json"))
    assert settings_entry["parse_error"] == "invalid configuration"
    cursor = next(item for item in inventory["harnesses"] if item["id"] == "cursor")
    assert cursor["settings"][".cursor/mcp.json"]["truncated"] is True


@pytest.mark.asyncio
async def test_budget_split_multipart_message_resumes_all_parts(tmp_path):
    from openbrowser.broker.imports import _chunk_text

    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-large.jsonl"
    text = "x" * 450_000
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "large", "session_id": "large", "cwd": "/tmp/project"},
            },
            codex_record("large-message", "user", text, "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)
    metadata, _ = manager._codex_metadata(path)
    thread, _ = await manager.thread_store.import_thread(
        {
            "source": "codex",
            "session_id": metadata["session_id"],
            "group_id": metadata["group_id"],
            "title": "Large message",
            "project": "/tmp/project",
            "branch": "",
            "model_id": "",
            "source_path": str(path),
            "source_ts": metadata["timestamp"],
        }
    )
    chunks = _chunk_text(text)
    first_key = f"codex:{metadata['session_id']}:large-message:1"
    await manager.thread_store.import_message(
        thread["thread_id"],
        {
            "role": "user",
            "kind": "chat",
            "content": chunks[0],
            "metadata": {
                "import": {
                    "source": "codex",
                    "session_id": metadata["session_id"],
                    "source_message_id": "large-message",
                    "key": first_key,
                    "part": 1,
                    "parts": len(chunks),
                    "source_path": str(path),
                }
            },
            "ts": 1,
        },
    )
    key = f"codex:{path}"
    manager.state["files"][key] = {
        "source": "codex",
        "session_id": metadata["session_id"],
        "group_id": metadata["group_id"],
        "thread_id": thread["thread_id"],
        "path": str(path),
        "project": "/tmp/project",
        "branch": "",
        "model": "",
        "title": "Large message",
        "source_ts": metadata["timestamp"],
        "offset": 0,
        "size": path.stat().st_size,
        "mtime_ms": int(path.stat().st_mtime * 1000),
        "messages": 0,
        "parts": 1,
        "skipped": 0,
        "complete": False,
        "truncated": False,
        "updated_at_ms": 1,
    }
    manager._save_state()

    await manager.run()

    stored = manager.thread_store.messages[thread["thread_id"]]
    assert [message["metadata"]["import"]["part"] for message in stored] == [1, 2, 3]
    record = manager.state["files"][key]
    assert record["messages"] == 1
    assert record["parts"] == 3
    assert record["complete"] is True


@pytest.mark.asyncio
async def test_incomplete_first_line_persists_grace_then_abandons(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-partial-first.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"partial":')
    manager = make_manager(tmp_path, home, incomplete_grace_ms=60_000)

    first = await manager.run()
    key = f"codex:{path}"
    record = manager.state["files"][key]
    assert first["has_more"] is True
    assert record["incomplete_since_ms"] > 0
    assert record["complete"] is False
    assert record["abandoned"] is False

    manager.state["files"][key]["incomplete_since_ms"] = 0
    second = await manager.run()
    record = manager.state["files"][key]
    assert second["has_more"] is False
    assert record["abandoned"] is True
    assert record["complete"] is True
    assert record["skipped"] == 1


@pytest.mark.asyncio
async def test_abandoned_malformed_tail_is_retryable_then_skipped(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-tail.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "tail", "session_id": "tail", "cwd": "/tmp/project"},
            },
            codex_record("tail-message", "user", "valid", "2026-01-01T00:00:01Z"),
        ],
    )
    with path.open("ab") as handle:
        handle.write(b'{"incomplete":')
    patient = make_manager(tmp_path, home, incomplete_grace_ms=3_600_000)
    first = await patient.run()
    assert first["has_more"] is True
    record = next(iter(patient.state["files"].values()))
    assert record["offset"] < record["size"]
    assert record["incomplete_since_ms"] is not None

    impatient = make_manager(tmp_path, home, incomplete_grace_ms=0)
    second = await impatient.run()
    record = next(iter(impatient.state["files"].values()))
    assert second["has_more"] is False
    assert record["abandoned"] is True
    assert record["complete"] is True
    assert record["offset"] == record["size"]
    assert record["skipped"] == 1


def test_nested_invalid_state_fails_closed(tmp_path):
    home = make_home(tmp_path)
    data = tmp_path / "broker" / "imports"
    data.mkdir(parents=True)
    for index, payload in enumerate(
        [
            {"schema_version": 1, "data": {"suppressed": {"codex": "invalid"}}},
            {"schema_version": 1, "data": {"harnesses": {"codex": "false"}}},
            {"schema_version": 1, "data": {"files": {"x": []}}},
            {"schema_version": 1, "data": {"pending_tombstones": [1]}},
        ]
    ):
        (data / "state.json").write_text(json.dumps(payload))
        manager = make_manager(tmp_path, home)
        assert manager.state_error is not None, index
        assert manager.state["auto_import"] is False
        assert set(manager.state["suppressed"]) == {spec.id for spec in manager.specs()}


@pytest.mark.asyncio
async def test_import_rpc_rejects_null_harnesses_without_writes(tmp_path):
    home = make_home(tmp_path)
    server, task, port, _ = await start_broker(tmp_path, import_home=home)
    try:
        ws = await connect(port)
        await pair(ws)
        before = await rpc(ws, "imports.status")
        run_response = await rpc(ws, "imports.run", {"harnesses": None})
        purge_response = await rpc(ws, "imports.purge", {"harnesses": None})
        after = await rpc(ws, "imports.status")
        assert run_response["type"] == "imports.run.error"
        assert purge_response["type"] == "imports.purge.error"
        assert after["payload"]["sessions_imported"] == before["payload"]["sessions_imported"]
        assert after["payload"]["journal_bytes"] == before["payload"]["journal_bytes"]
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_deeply_nested_cache_and_session_lines_are_skipped(tmp_path):
    home = make_home(tmp_path)
    cache = home / ".gemini" / "antigravity-cli" / "cache" / "last_conversations.json"
    cache.write_text('{"a":' + "[" * 100_000 + "0" + "]" * 100_000 + "}")
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-one.jsonl"
    with path.open("a") as handle:
        handle.write('{"a":' + "[" * 100_000 + "0" + "]" * 100_000 + "}\n")
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    antigravity = next(item for item in inventory["harnesses"] if item["id"] == "antigravity")
    assert antigravity["known_sessions"] == []
    await manager.run()
    assert any(thread["harness_id"] == "codex" for thread in manager.thread_store.list())
    record = next(value for value in manager.state["files"].values() if value.get("source") == "codex")
    assert record["skipped"] >= 1


async def raw_rpc(ws, message_type, payload):
    await ws.send(json.dumps({"v": 1, "type": message_type, "id": "raw-null", "payload": payload}))
    while True:
        message = json.loads(await ws.recv())
        if message.get("id") == "raw-null":
            return message


@pytest.mark.asyncio
async def test_envelope_null_payload_is_rejected_without_writes(tmp_path):
    home = make_home(tmp_path)
    server, task, port, _ = await start_broker(tmp_path, import_home=home)
    try:
        ws = await connect(port)
        await pair(ws)
        before = await rpc(ws, "imports.status")
        for payload in (None, False, 0, "", []):
            run_response = await raw_rpc(ws, "imports.run", payload)
            purge_response = await raw_rpc(ws, "imports.purge", payload)
            assert run_response["type"] == "imports.run.error"
            assert run_response["code"] == "invalid_request"
            assert purge_response["type"] == "imports.purge.error"
            assert purge_response["code"] == "invalid_request"
        after = await rpc(ws, "imports.status")
        assert after["payload"]["journal_bytes"] == before["payload"]["journal_bytes"]
        assert after["payload"]["sessions_imported"] == before["payload"]["sessions_imported"]
        await ws.close()
    finally:
        await stop_broker(server, task)


def test_nested_field_types_fail_closed(tmp_path):
    home = make_home(tmp_path)
    data = tmp_path / "broker" / "imports"
    data.mkdir(parents=True)
    for index, record in enumerate(
        [
            {"title": {"bad": 1}},
            {"project": ["bad"]},
            {"source_ts": "oops"},
            {"mtime_ms": True},
            {"complete": "yes"},
        ]
    ):
        (data / "state.json").write_text(json.dumps({"schema_version": 1, "data": {"files": {"x": record}}}))
        manager = make_manager(tmp_path, home)
        assert manager.state_error is not None, index
        assert manager.state["auto_import"] is False
        assert set(manager.state["suppressed"]) == {spec.id for spec in manager.specs()}


@pytest.mark.asyncio
async def test_real_journal_budget_split_resumes_multipart_message(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-large.jsonl"
    text = "x" * 450_000
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "large", "session_id": "large", "cwd": "/tmp/project"},
            },
            codex_record("large-message", "user", text, "2026-01-01T00:00:01Z"),
        ],
    )
    baseline = make_manager(tmp_path, home)
    await baseline.run()
    thread_event = next(event for event in baseline.events.events if event["event"] == "thread.created")
    part_events = [event for event in baseline.events.events if event["event"] == "thread.message"]
    thread_bytes = len(json.dumps(thread_event, sort_keys=True, separators=(",", ":")).encode())
    part_payload = part_events[0]["payload"]
    part_bytes = len(
        json.dumps(
            {"thread_id": part_payload["thread_id"], "message": part_payload["message"]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )

    limited_home = bare_codex_home(tmp_path / "limited")
    limited_path = limited_home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-large.jsonl"
    write_jsonl(
        limited_path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "large", "session_id": "large", "cwd": "/tmp/project"},
            },
            codex_record("large-message", "user", text, "2026-01-01T00:00:01Z"),
        ],
    )
    limited = make_manager(
        tmp_path / "limited",
        limited_home,
        journal_budget_bytes=thread_bytes + part_bytes + 4096 + IMPORT_LIFECYCLE_RESERVE_BYTES,
    )

    first = await limited.run()
    stored = [
        message
        for messages in limited.thread_store.messages.values()
        for message in messages
        if message["metadata"].get("import", {}).get("source_message_id") == "large-message"
    ]
    assert first["budget_blocked"] is True
    assert [message["metadata"]["import"]["part"] for message in stored] == [1]

    limited.journal_budget_bytes = 512 * 1024 * 1024
    second = await limited.run()
    stored = [
        message
        for messages in limited.thread_store.messages.values()
        for message in messages
        if message["metadata"].get("import", {}).get("source_message_id") == "large-message"
    ]
    assert second["has_more"] is False
    assert [message["metadata"]["import"]["part"] for message in stored] == [1, 2, 3]
    record = next(iter(limited.state["files"].values()))
    assert record["messages"] == 1
    assert record["parts"] == 3
    assert record["complete"] is True


@pytest.mark.asyncio
async def test_redaction_stable_identity_survives_restart(tmp_path):
    home = bare_codex_home(tmp_path)
    secret_id = "sk-abcdefghijklmnop1234"
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-identity.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": secret_id, "session_id": secret_id, "cwd": "/tmp/project"},
            },
            codex_record(secret_id, "user", "secret identity", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)

    first = await manager.run()
    assert first["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert secret_id not in json.dumps(thread)
    assert secret_id not in json.dumps(manager.state["files"])
    assert secret_id not in json.dumps(manager.sessions(limit=10))
    for record in manager.state["files"].values():
        record["offset"] = 0
    manager._save_state()

    reopened = reopen_manager(tmp_path, home)
    second = await reopened.run()

    assert second["sessions"]["messages"] == 0
    assert sum(len(messages) for messages in reopened.thread_store.messages.values()) == 1


@pytest.mark.asyncio
async def test_idless_messages_in_same_group_do_not_collide(tmp_path):
    home = bare_codex_home(tmp_path)
    for index in range(2):
        write_jsonl(
            home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-idless-{index}.jsonl",
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": f"rollout-{index}",
                        "session_id": "shared-group",
                        "cwd": "/tmp/project",
                    },
                },
                {
                    "timestamp": "2026-01-01T00:00:01Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "same id-less content"}],
                    },
                },
            ],
        )
    manager = make_manager(tmp_path, home)

    await manager.run()

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 2
    assert sum(len(manager.thread_store.messages[thread["thread_id"]]) for thread in threads) == 2


def test_archive_fingerprint_rejects_same_edges_different_middle(tmp_path):
    home = bare_codex_home(tmp_path)
    active = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-fingerprint.jsonl"
    archive = home / ".codex" / "archived_sessions" / "2026" / "01" / "01" / "rollout-fingerprint.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "fingerprint", "session_id": "fingerprint", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    body = bytearray(b"x" * 300_000)
    body[: len(metadata)] = metadata.encode()
    active.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    active.write_bytes(body)
    divergent = bytearray(body)
    divergent[150_000:150_010] = b"y" * 10
    archive.write_bytes(divergent)
    manager = make_manager(tmp_path, home)

    active_metadata = manager._codex_metadata(active)[0]
    archive_metadata = manager._codex_metadata(archive)[0]

    assert active_metadata["session_id"] != archive_metadata["session_id"]
    assert "archived_sessions" in archive_metadata["session_id"]


@pytest.mark.asyncio
async def test_archive_alias_dedupes_counts(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-same.jsonl")
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "same", "session_id": "same", "cwd": "/tmp/project"},
        },
        codex_record("same-message", "user", "same", "2026-01-01T00:00:01Z"),
    ]
    write_jsonl(home / ".codex" / "sessions" / relative, records)
    write_jsonl(home / ".codex" / "archived_sessions" / relative, records)
    manager = make_manager(tmp_path, home)

    result = await manager.run()

    assert result["sessions"]["sessions"] == 1
    assert result["sessions"]["messages"] == 1
    assert result["sessions"]["parts"] == 1
    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 1
    assert len(manager.thread_store.messages[threads[0]["thread_id"]]) == 1
    sessions = manager.sessions(limit=10)["sessions"]
    assert len(sessions) == 1
    assert sessions[0]["messages"] == 1


def test_discovery_response_is_byte_bounded(tmp_path):
    home = make_home(tmp_path)
    for index in range(3):
        skill = home / ".claude" / "skills" / f"big-{index}"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(f"---\nname: {'n' * 400_000}\ndescription: Test\n---\n")
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()

    encoded = json.dumps(inventory).encode("utf-8")
    assert len(encoded) < 1_048_576
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")
    assert all(len(skill["name"]) <= 200 for skill in claude["skills"])


@pytest.mark.asyncio
async def test_state_save_failure_does_not_wedge_running(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_bytes=0)
    original = manager._save_state
    calls = {"count": 0}

    def fail_once():
        calls["count"] += 1
        if calls[count_key] == 1:
            raise OSError("disk full")
        return original()

    count_key = "count"
    manager._save_state = fail_once
    with pytest.raises(OSError, match="disk full"):
        await manager.run()
    assert manager.running is False

    manager._save_state = original
    result = await manager.run()
    assert result["status"] == "checkpointed"


def test_non_finite_and_invalid_unicode_values_stay_strict_json(tmp_path):
    home = make_home(tmp_path)
    (home / ".claude" / "settings.json").write_text('{"ratio": NaN, "limit": Infinity, "bad\\ud800key": "value"}')
    (home / ".claude.json").write_text('{"mcpServers": {"bad\\ud800name": {"command": "run"}}}')
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()

    json.dumps(inventory, allow_nan=False)
    json.dumps(inventory, ensure_ascii=False).encode("utf-8")
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")
    assert claude["settings"][".claude/settings.json"]["parse_error"] == "unsupported settings structure"


def test_secret_named_settings_fields_are_redacted(tmp_path):
    home = make_home(tmp_path)
    (home / ".claude" / "settings.json").write_text(
        json.dumps(
            {
                "key": "plain-key",
                "access_key": "plain-access",
                "signature": "plain-signature",
                "authorization": "plain-authorization",
            }
        )
    )
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")
    settings = claude["settings"][".claude/settings.json"]
    assert settings == {
        "key": "[REDACTED]",
        "access_key": "[REDACTED]",
        "signature": "[REDACTED]",
        "authorization": "[REDACTED]",
    }


def test_multibyte_discovery_stays_under_rpc_budget(tmp_path):
    home = make_home(tmp_path)
    server = {"command": "run", "args": ["值" * 200 for _ in range(8)]}
    for _ in range(15):
        (home / ".gemini" / "config" / "mcp_config.json").write_text(
            json.dumps({"mcpServers": {f"server-{n}": server for n in range(15)}})
        )
    manager = make_manager(tmp_path, home)
    manager.state["last_run"] = {"status": "completed", "error": "x" * 2_000_000}

    inventory = manager.discover()

    encoded = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert len(encoded) <= 900_000
    assert inventory["last_run"] is None


@pytest.mark.asyncio
async def test_divergent_archive_copies_do_not_merge(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-divergent.jsonl")
    active = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "divergent", "session_id": "group", "cwd": "/tmp/project"},
        },
        codex_record("a", "user", "active", "2026-01-01T00:00:01Z"),
        codex_record("b", "assistant", "active two", "2026-01-01T00:00:02Z"),
    ]
    archive = [
        active[0],
        codex_record("a", "user", "active", "2026-01-01T00:00:01Z"),
        codex_record("c", "assistant", "archive", "2026-01-01T00:00:03Z"),
    ]
    write_jsonl(home / ".codex" / "sessions" / relative, active)
    write_jsonl(home / ".codex" / "archived_sessions" / relative, archive)
    manager = make_manager(tmp_path, home)

    await manager.run()

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 2
    contents = {
        thread["imported"]["session_id"]: [
            message["content"] for message in manager.thread_store.messages[thread["thread_id"]]
        ]
        for thread in threads
    }
    active_contents = next(value for key, value in contents.items() if ":sessions/" in key)
    archive_contents = next(value for key, value in contents.items() if ":archived_sessions/" in key)
    assert active_contents == ["active", "active two"]
    assert archive_contents == ["active", "archive"]


@pytest.mark.asyncio
async def test_invalid_unicode_session_metadata_does_not_abort_import(tmp_path):
    home = bare_codex_home(tmp_path)
    surrogate = "\ud800"
    codex = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-bad-unicode.jsonl"
    write_jsonl(
        codex,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {
                    "id": f"bad-{surrogate}",
                    "session_id": f"bad-{surrogate}",
                    "cwd": f"/tmp/{surrogate}",
                    "git": {"branch": f"branch-{surrogate}"},
                },
            },
            codex_record("bad-unicode-message", "user", "bad metadata message", "2026-01-01T00:00:01Z"),
        ],
    )
    second_bad = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-bad-unicode-2.jsonl"
    write_jsonl(
        second_bad,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {
                    "id": "bad-\ud801",
                    "session_id": "bad-\ud801",
                    "cwd": "/tmp/project",
                },
            },
            codex_record("bad-unicode-message-2", "user", "second bad metadata", "2026-01-01T00:00:01Z"),
        ],
    )
    good = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-good-unicode.jsonl"
    write_jsonl(
        good,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "good", "session_id": "good", "cwd": "/tmp/project"},
            },
            codex_record("good-unicode-message", "user", "good metadata message", "2026-01-01T00:00:01Z"),
        ],
    )
    claude = home / ".claude" / "projects" / "-tmp-project" / "bad-unicode.jsonl"
    claude_record_value = claude_record("claude-bad-unicode", "user", "claude bad metadata", "2026-01-01T00:00:01Z")
    claude_record_value["sessionId"] = f"claude-{surrogate}"
    claude_record_value["cwd"] = f"/tmp/{surrogate}"
    claude_record_value["gitBranch"] = f"branch-{surrogate}"
    write_jsonl(claude, [claude_record_value])
    manager = make_manager(tmp_path, home)

    result = await manager.run()

    assert result["status"] in ("completed", "checkpointed")
    contents = [message["content"] for messages in manager.thread_store.messages.values() for message in messages]
    assert "bad metadata message" in contents
    assert "second bad metadata" in contents
    assert "good metadata message" in contents
    assert "claude bad metadata" in contents
    session_ids = {
        thread["imported"]["session_id"] for thread in manager.thread_store.list() if thread["harness_id"] == "codex"
    }
    assert len(session_ids) == 3
    payloads = {
        "state": (tmp_path / "broker" / "imports" / "state.json").read_text(),
        "inventory": (tmp_path / "broker" / "imports" / "inventory.json").read_text(),
        "journal": (tmp_path / "broker" / "events.jsonl").read_text(),
        "sessions": json.dumps(manager.sessions(limit=20), ensure_ascii=False),
    }
    for name, value in payloads.items():
        assert surrogate not in value, name
        assert "\\ud800" not in value.lower(), name


@pytest.mark.asyncio
async def test_scoped_runs_preserve_unselected_pending_sessions(tmp_path):
    home = bare_codex_home(tmp_path)
    (home / ".claude" / "projects").mkdir(parents=True, exist_ok=True)
    for index in range(3):
        write_jsonl(
            home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-pending-{index}.jsonl",
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": f"pending-{index}",
                        "session_id": f"pending-{index}",
                        "cwd": "/tmp/project",
                    },
                },
                codex_record(f"pending-{index}-u", "user", f"question {index}", "2026-01-01T00:00:01Z"),
                codex_record(f"pending-{index}-a", "assistant", f"answer {index}", "2026-01-01T00:00:02Z"),
            ],
        )
    manager = make_manager(tmp_path, home, run_budget_messages=3)

    first = await manager.run(harness_ids=["codex"])
    assert first["has_more"] is True
    assert first["pending_harnesses"] == ["codex"]

    config_only = await manager.run(sessions=False)
    assert config_only["has_more"] is True
    assert config_only["pending_harnesses"] == ["codex"]
    status = manager.status()
    assert status["state"] == "checkpointed"
    assert status["has_more"] is True

    other_harness = await manager.run(harness_ids=["claude-code"])
    assert other_harness["has_more"] is True
    assert other_harness["pending_harnesses"] == ["codex"]

    finished = await manager.run()
    assert finished["has_more"] is False
    assert manager.status()["state"] == "completed"
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 6


@pytest.mark.asyncio
async def test_noop_rerun_skips_unchanged_file_and_full_journal_scan(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-noop.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "noop", "session_id": "noop", "cwd": "/tmp/project"},
            },
            codex_record("noop-message", "user", "noop", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)
    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    manager.thread_store.messages[thread["thread_id"]].extend(
        {"content": "padding", "metadata": {"import": {"source_message_id": f"pad-{index}"}}} for index in range(20_000)
    )

    async def forbidden_import(*args, **kwargs):
        raise AssertionError("unchanged file was re-read")

    def forbidden_scan(*args, **kwargs):
        raise AssertionError("full thread scan")

    monkeypatch.setattr(manager, "_import_file", forbidden_import)
    monkeypatch.setattr(manager, "_complete_source_ids", forbidden_scan)
    result = await manager.run()

    assert result["status"] == "completed"
    assert result["sessions"]["messages"] == 0
    assert result["sessions"]["parts"] == 0


@pytest.mark.asyncio
async def test_fingerprint_reads_are_charged_and_cached(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-fingerprint-budget.jsonl")
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "fingerprint-budget", "session_id": "fingerprint-budget", "cwd": "/tmp/project"},
        },
        codex_record("fingerprint-budget-message", "user", "hello", "2026-01-01T00:00:01Z"),
        {"pad": "a" * 1_000_000},
    ]
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    write_jsonl(active, records)
    write_jsonl(archive, records)
    manager = make_manager(tmp_path, home)

    await manager.run()
    first_read = manager._run_read_bytes
    await manager.run()
    second_read = manager._run_read_bytes

    assert first_read >= 2_000_000
    assert second_read < first_read


@pytest.mark.asyncio
async def test_resumed_oversized_line_stops_at_budget_before_next_record(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-resume-bound.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "resume-bound", "session_id": "resume-bound", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    oversized = b'{"x":"' + b"a" * (2 * MAX_JSONL_LINE_BYTES + 100) + b'"}\n'
    valid = (
        json.dumps(codex_record("resume-message", "user", "after oversized", "2026-01-01T00:00:01Z")) + "\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(metadata.encode() + oversized)
    manager = make_manager(tmp_path, home)
    await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert record["skip_line"] is True

    with path.open("ab") as handle:
        handle.write(valid)
    manager.run_budget_bytes = 1
    for _ in range(4):
        await manager.run()
        record = manager.state["files"][f"codex:{path}"]
        if not record["skip_line"]:
            break

    record = manager.state["files"][f"codex:{path}"]
    assert record["skip_line"] is False
    assert record["offset"] == len(metadata.encode()) + len(oversized)
    assert record["messages"] == 0

    manager.run_budget_bytes = DEFAULT_RUN_BYTES
    await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert record["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]] == ["after oversized"]


@pytest.mark.asyncio
async def test_oversized_line_read_is_bounded_by_one_record(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-huge-line.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(b'{"x":"' + b"a" * (MAX_JSONL_LINE_BYTES + 10))
    manager = make_manager(tmp_path, home, run_budget_bytes=1)

    await manager.run()

    assert manager._run_read_bytes <= MAX_JSONL_LINE_BYTES + 1024 * 1024 + path.stat().st_size + 1024


@pytest.mark.asyncio
async def test_zero_cap_preserves_incomplete_and_abandoned_state(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-zero-tail.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "zero-tail", "session_id": "zero-tail", "cwd": "/tmp/project"},
            },
            codex_record("zero-tail-message", "user", "one", "2026-01-01T00:00:01Z"),
        ],
    )
    with path.open("ab") as handle:
        handle.write(b'{"incomplete":')
    manager = make_manager(
        tmp_path,
        home,
        max_session_messages=0,
        incomplete_grace_ms=0,
    )

    await manager.run()

    record = manager.state["files"][f"codex:{path}"]
    assert record["abandoned"] is True
    reopened = reopen_manager(
        tmp_path,
        home,
        max_session_messages=0,
        incomplete_grace_ms=0,
    )
    assert reopened.state_error is None
    assert reopened.state["files"][f"codex:{path}"]["abandoned"] is True


@pytest.mark.asyncio
async def test_stale_active_run_save_failure_does_not_wedge_running(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    manager.state["active_run"] = {"started_at_ms": 1, "trigger": "test"}
    manager._save_state()
    original = manager._save_state
    calls = {"count": 0}

    def fail_once():
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("state unavailable")
        return original()

    manager._save_state = fail_once
    with pytest.raises(OSError, match="state unavailable"):
        await manager.run()
    assert manager.running is False

    manager._save_state = original
    result = await manager.run()
    assert result["status"] != "already_running"


@pytest.mark.asyncio
async def test_duplicate_message_id_with_different_content_is_preserved(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-duplicate-id.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "duplicate-id", "session_id": "duplicate-id", "cwd": "/tmp/project"},
            },
            codex_record("same-id", "user", "first", "2026-01-01T00:00:01Z"),
            codex_record("same-id", "assistant", "second", "2026-01-01T00:00:02Z"),
        ],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    messages = manager.thread_store.messages[thread["thread_id"]]
    assert [message["content"] for message in messages] == ["first", "second"]
    assert len({message["metadata"]["import"]["source_message_id"] for message in messages}) == 2


@pytest.mark.asyncio
async def test_token_shaped_path_is_not_persisted_raw(tmp_path):
    home = bare_codex_home(tmp_path)
    secret = "sk-abcdefghijklmnop1234"
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / secret / "rollout.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "token-path", "session_id": "token-path", "cwd": "/tmp/project"},
            },
            codex_record("token-path-message", "user", "hello", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)

    await manager.run()

    state_text = (tmp_path / "broker" / "imports" / "state.json").read_text()
    inventory_text = (tmp_path / "broker" / "imports" / "inventory.json").read_text()
    journal_text = (tmp_path / "broker" / "events.jsonl").read_text()
    sessions_text = json.dumps(manager.sessions(limit=10))
    assert secret not in state_text
    assert secret not in inventory_text
    assert secret not in journal_text
    assert secret not in sessions_text
    await manager.run()
    assert sum(len(messages) for messages in manager.thread_store.messages.values()) == 1


@pytest.mark.asyncio
async def test_disabled_harness_clears_retry_status(tmp_path):
    home = make_home(tmp_path)
    blocked = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-blocked.jsonl"
    write_jsonl(
        blocked,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "blocked", "session_id": "blocked", "cwd": "/tmp/project"},
            },
            codex_record("blocked-message", "user", "blocked", "2026-01-01T00:00:01Z"),
        ],
    )
    blocked.chmod(0)
    try:
        manager = make_manager(tmp_path, home)
        await manager.run()
        assert manager.status()["pending_files"]
        manager.set_harness_enabled("codex", False)
        status = manager.status()
        assert status["pending_files"] == []
        assert status["abandoned_files"] == []
        assert status["has_more"] is False
    finally:
        blocked.chmod(0o600)


def test_settings_truncation_summary_is_bounded(tmp_path):
    home = make_home(tmp_path)
    settings = {f"{index}-" + "k" * 200: "v" for index in range(100)}
    (home / ".claude" / "settings.json").write_text(json.dumps(settings))
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()

    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")
    encoded = json.dumps(claude["settings"][".claude/settings.json"], separators=(",", ":")).encode()
    assert len(encoded) <= 4096


@pytest.mark.asyncio
async def test_checkpoint_and_active_run_survive_cancellation(tmp_path):
    home = bare_codex_home(tmp_path)
    for index in range(2):
        write_jsonl(
            home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-checkpoint-{index}.jsonl",
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": f"checkpoint-{index}", "session_id": "checkpoint", "cwd": "/tmp/project"},
                },
                codex_record(f"checkpoint-{index}-message", "user", "checkpoint", "2026-01-01T00:00:01Z"),
            ],
        )
    manager = make_manager(tmp_path, home)
    manager.checkpoint_interval_ms = 0
    original = manager._import_file
    calls = 0
    second_started = asyncio.Event()

    async def block_second(spec, path, state):
        nonlocal calls
        calls += 1
        if calls == 2:
            second_started.set()
            await asyncio.sleep(3600)
        return await original(spec, path, state)

    manager._import_file = block_second
    task = asyncio.create_task(manager.run())
    await asyncio.wait_for(second_started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    persisted = json.loads((tmp_path / "broker" / "imports" / "state.json").read_text())["data"]
    assert persisted["active_run"] is not None
    assert len(persisted["files"]) == 1
    reopened = reopen_manager(tmp_path, home)
    assert reopened.status()["state"] == "failed"
    assert reopened.status()["last_error"] == "import interrupted"

    checkpointed = reopen_manager(tmp_path, home, run_budget_messages=0)
    result = await checkpointed.run()
    assert result["status"] == "checkpointed"
    reopened_again = reopen_manager(tmp_path, home, run_budget_messages=0)
    assert reopened_again.status()["state"] == "checkpointed"


@pytest.mark.asyncio
async def test_unreadable_file_abandons_after_retry_limit(tmp_path):
    home = make_home(tmp_path)
    blocked = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-blocked.jsonl"
    write_jsonl(
        blocked,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "blocked", "session_id": "blocked", "cwd": "/tmp/project"},
            },
            codex_record("blocked-message", "user", "blocked", "2026-01-01T00:00:01Z"),
        ],
    )
    blocked.chmod(0)
    try:
        manager = make_manager(tmp_path, home)
        first = await manager.run()
        key = f"codex:{blocked}"
        assert first["next_retry_at_ms"] == manager.state["files"][key]["retry_after_ms"]
        manager.state["files"][key]["retry_count"] = MAX_IMPORT_FILE_RETRIES - 1
        manager.state["files"][key]["retry_after_ms"] = 0
        manager._save_state()

        result = await manager.run()

        record = manager.state["files"][key]
        assert record["abandoned"] is True
        assert result["has_more"] is False
        assert result["sessions"]["abandoned_files"] == 1
        status = manager.status()
        assert status["pending_files"] == []
        assert status["abandoned_files"]
    finally:
        blocked.chmod(0o600)


@pytest.mark.asyncio
async def test_unreadable_session_does_not_starve_other_files(tmp_path):
    home = make_home(tmp_path)
    blocked = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-blocked.jsonl"
    write_jsonl(
        blocked,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "blocked", "session_id": "blocked", "cwd": "/tmp/project"},
            },
            codex_record("blocked-message", "user", "blocked", "2026-01-01T00:00:01Z"),
        ],
    )
    blocked.chmod(0)
    try:
        manager = make_manager(tmp_path, home)
        result = await manager.run()
        assert result["sessions"]["messages"] == 4
        blocked_record = next(value for value in manager.state["files"].values() if value.get("path") == str(blocked))
        assert blocked_record["error"]
        assert blocked_record["retry_after_ms"] > 0
        status = manager.status()
        assert status["pending_files"]
        assert status["has_more"] is True
        assert status["last_error"]
    finally:
        blocked.chmod(0o600)
    manager.state["files"][f"codex:{blocked}"]["retry_after_ms"] = 0
    await manager.run()
    assert any(
        thread["imported"]["session_id"].startswith("blocked:")
        for thread in manager.thread_store.list()
        if thread["harness_id"] == "codex"
    )
    assert manager.status()["pending_files"] == []


@pytest.mark.asyncio
async def test_deleted_incomplete_file_is_abandoned(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-deleted.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "deleted", "session_id": "deleted", "cwd": "/tmp/project"},
            },
            codex_record("deleted-message", "user", "before delete", "2026-01-01T00:00:01Z"),
        ],
    )
    with path.open("ab") as handle:
        handle.write(b'{"partial":')
    manager = make_manager(tmp_path, home, incomplete_grace_ms=60_000)
    first = await manager.run()
    assert first["has_more"] is True

    path.unlink()
    config_only = await manager.run(sessions=False)
    assert config_only["has_more"] is False
    assert config_only["pending_harnesses"] == []
    second = await manager.run()

    assert second["has_more"] is False
    assert second["pending_harnesses"] == []
    record = manager.state["files"][f"codex:{path}"]
    assert record["abandoned"] is True
    assert manager.status()["has_more"] is False
    assert manager.status()["state"] == "completed"


@pytest.mark.asyncio
async def test_truncated_incomplete_file_settles(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-truncated.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "truncated", "session_id": "truncated", "cwd": "/tmp/project"},
            },
            codex_record("truncated-message", "user", "before truncate", "2026-01-01T00:00:01Z"),
        ],
    )
    with path.open("ab") as handle:
        handle.write(b'{"partial":')
    manager = make_manager(tmp_path, home, incomplete_grace_ms=60_000)
    await manager.run()

    path.write_bytes(b"")
    result = await manager.run()

    assert result["has_more"] is False
    record = manager.state["files"][f"codex:{path}"]
    assert record["complete"] is True
    assert record["truncated"] is True
    assert manager.status()["has_more"] is False
    assert manager.status()["state"] == "completed"


@pytest.mark.asyncio
async def test_noop_skip_uses_nanosecond_mtime(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-mtime.jsonl"
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "mtime", "session_id": "mtime", "cwd": "/tmp/project"},
    }
    write_jsonl(
        path,
        [metadata, codex_record("mtime-message", "user", "before", "2026-01-01T00:00:01Z")],
    )
    base_ns = 1_700_000_000_000_000_000
    os.utime(path, ns=(base_ns, base_ns))
    manager = make_manager(tmp_path, home)
    await manager.run()

    write_jsonl(
        path,
        [metadata, codex_record("mtime-message", "user", "after!", "2026-01-01T00:00:01Z")],
    )
    os.utime(path, ns=(base_ns, base_ns + 500_000))
    result = await manager.run()

    contents = [message["content"] for messages in manager.thread_store.messages.values() for message in messages]
    assert "before" in contents
    assert "after!" in contents
    assert result["sessions"]["messages"] == 1


@pytest.mark.asyncio
async def test_non_utf8_filenames_do_not_collide(tmp_path):
    home = bare_codex_home(tmp_path)
    claude_dir = home / ".claude" / "projects" / "-tmp-project"
    claude_dir.mkdir(parents=True, exist_ok=True)
    codex_dir = home / ".codex" / "sessions" / "2026" / "01" / "01"
    codex_dir.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for suffix, label in ((b"\xff", "claude one"), (b"\xfe", "claude two")):
            raw_path = os.fsencode(claude_dir) + b"/rollout-" + suffix + b".jsonl"
            record = claude_record(f"claude-{label}", "user", label, "2026-01-01T00:00:01Z", session_id="shared")
            data = (json.dumps(record) + "\n").encode()
            fd = os.open(raw_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            created.append(raw_path)
        for suffix, label in ((b"\xff", "codex one"), (b"\xfe", "codex two")):
            raw_path = os.fsencode(codex_dir) + b"/rollout-" + suffix + b".jsonl"
            records = [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": "shared", "session_id": "shared", "cwd": "/tmp/project"},
                },
                codex_record(f"codex-{label}", "user", label, "2026-01-01T00:00:01Z"),
            ]
            data = "".join(json.dumps(item) + "\n" for item in records).encode()
            fd = os.open(raw_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            created.append(raw_path)
    except OSError as error:
        pytest.skip(f"non-UTF-8 filenames are not supported here: {error}")
    manager = make_manager(tmp_path, home)

    await manager.run()

    codex_threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    claude_threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "claude-code"]
    assert len(codex_threads) == 2
    assert len(claude_threads) == 2
    contents = {message["content"] for messages in manager.thread_store.messages.values() for message in messages}
    assert {"claude one", "claude two", "codex one", "codex two"} <= contents
    assert all([await asyncio.to_thread(os.path.exists, raw_path) for raw_path in created])


def test_surrogate_filename_identity_does_not_collide():
    first = imports_module._bounded_id("rollout-\udcff")
    second = imports_module._bounded_id("rollout-\udcfe")

    assert first.startswith("sha256-")
    assert second.startswith("sha256-")
    assert first != second


@pytest.mark.asyncio
async def test_changed_multipart_message_preserves_both_versions(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-multipart-change.jsonl"
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "multipart-change", "session_id": "multipart-change", "cwd": "/tmp/project"},
    }
    original = "A" * 200_000 + "B" * 200_000
    changed = original + "C" * 10
    write_jsonl(path, [metadata, codex_record("multipart", "user", original, "2026-01-01T00:00:01Z")])
    manager = make_manager(tmp_path, home)
    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    thread_id = thread["thread_id"]
    assert len(manager.thread_store.messages[thread_id]) == 2

    write_jsonl(path, [metadata, codex_record("multipart", "user", changed, "2026-01-01T00:00:01Z")])
    await manager.run()

    messages = manager.thread_store.messages[thread_id]
    by_source: dict[str, list[str]] = {}
    for message in messages:
        source_id = message["metadata"]["import"]["source_message_id"]
        by_source.setdefault(source_id, []).append(message["content"])
    assert len(by_source) == 2
    assert sorted(len(parts) for parts in by_source.values()) == [2, 3]
    assert sorted("".join(parts) for parts in by_source.values()) == sorted([original, changed])


@pytest.mark.asyncio
async def test_reordered_multipart_chunks_are_not_deduplicated(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-multipart-reorder.jsonl"
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "multipart-reorder", "session_id": "multipart-reorder", "cwd": "/tmp/project"},
    }
    original = "A" * 200_000 + "B" * 200_000
    reordered = "B" * 200_000 + "A" * 200_000
    write_jsonl(path, [metadata, codex_record("multipart", "user", original, "2026-01-01T00:00:01Z")])
    manager = make_manager(tmp_path, home)
    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    thread_id = thread["thread_id"]

    write_jsonl(path, [metadata, codex_record("multipart", "user", reordered, "2026-01-01T00:00:01Z")])
    await manager.run()

    by_source: dict[str, list[str]] = {}
    for message in manager.thread_store.messages[thread_id]:
        source_id = message["metadata"]["import"]["source_message_id"]
        by_source.setdefault(source_id, []).append(message["content"])
    assert len(by_source) == 2
    assert sorted("".join(parts) for parts in by_source.values()) == sorted([original, reordered])


@pytest.mark.asyncio
async def test_partial_same_size_rewrite_does_not_mix_history(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-partial-rewrite.jsonl"
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "partial-rewrite", "session_id": "partial-rewrite", "cwd": "/tmp/project"},
    }
    write_jsonl(
        path,
        [
            metadata,
            codex_record("first", "user", "first", "2026-01-01T00:00:01Z"),
            codex_record("second", "assistant", "second", "2026-01-01T00:00:02Z"),
        ],
    )
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    first = await manager.run()
    assert first["has_more"] is True

    write_jsonl(
        path,
        [
            metadata,
            codex_record("first", "user", "FIRST", "2026-01-01T00:00:01Z"),
            codex_record("second", "assistant", "second", "2026-01-01T00:00:02Z"),
        ],
    )
    manager.run_budget_messages = 10
    await manager.run()

    by_source: dict[str, list[str]] = {}
    for messages in manager.thread_store.messages.values():
        for message in messages:
            source_id = message["metadata"]["import"]["source_message_id"]
            by_source.setdefault(source_id, []).append(message["content"])
    assert "first" in by_source
    assert "FIRST" in {content for parts in by_source.values() for content in parts}
    assert len([key for key in by_source if key.startswith("first") or key == "first"]) == 2
    assert sum("second" in parts for parts in by_source.values()) == 1


def test_checkpoint_fingerprint_reads_are_charged(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-fingerprint.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "fingerprint", "session_id": "fingerprint", "cwd": "/tmp/project"},
            },
            codex_record("fingerprint-message", "user", "fingerprint", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)
    stat = path.stat()
    manager._run_read_bytes = 0

    manager._save_file_state(
        "codex:fingerprint",
        manager.specs()[0],
        path,
        {"session_id": "fingerprint", "group_id": "fingerprint", "source_file": "fingerprint"},
        None,
        stat.st_size,
        stat,
        0,
        0,
        0,
        "fingerprint",
        complete=True,
    )

    assert manager._run_read_bytes == stat.st_size


@pytest.mark.asyncio
async def test_complete_same_size_rewrite_with_preserved_mtime_is_reimported(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-complete-rewrite.jsonl"
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "complete-rewrite", "session_id": "complete-rewrite", "cwd": "/tmp/project"},
    }
    write_jsonl(
        path,
        [metadata, codex_record("complete-rewrite-message", "user", "before", "2026-01-01T00:00:01Z")],
    )
    original_stat = path.stat()
    manager = make_manager(tmp_path, home)
    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    thread_id = thread["thread_id"]

    await asyncio.sleep(0.02)
    write_jsonl(
        path,
        [metadata, codex_record("complete-rewrite-message", "user", "after!", "2026-01-01T00:00:01Z")],
    )
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    await manager.run()

    contents = [message["content"] for message in manager.thread_store.messages[thread_id]]
    assert "before" in contents
    assert "after!" in contents


@pytest.mark.asyncio
async def test_incomplete_scan_does_not_abandon_partial_file(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-scan-error.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "scan-error", "session_id": "scan-error", "cwd": "/tmp/project"},
            },
            codex_record("scan-error-message", "user", "scan error", "2026-01-01T00:00:01Z"),
        ],
    )
    with path.open("ab") as handle:
        handle.write(b'{"partial":')
    manager = make_manager(tmp_path, home, incomplete_grace_ms=60_000)
    await manager.run()
    original = manager._plain_in_status

    def flaky(path_arg, root):
        if path_arg == path:
            return "error"
        return original(path_arg, root)

    monkeypatch.setattr(manager, "_plain_in_status", flaky)
    session_run = await manager.run()
    assert session_run["has_more"] is True
    assert manager.state["files"][f"codex:{path}"]["abandoned"] is False

    config_only = await manager.run(sessions=False)
    assert config_only["has_more"] is True
    assert manager.state["files"][f"codex:{path}"]["abandoned"] is False

    monkeypatch.setattr(manager, "_plain_in_status", original)
    with path.open("ab") as handle:
        handle.write(b"1}")
    finished = await manager.run()
    assert finished["has_more"] is False
    assert manager.status()["has_more"] is False
    assert manager.state["files"][f"codex:{path}"]["abandoned"] is False
    assert manager.state["files"][f"codex:{path}"]["complete"] is True


@pytest.mark.asyncio
async def test_archive_alias_diverges_after_same_size_rewrite(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-alias-rewrite.jsonl")
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "alias-rewrite", "session_id": "alias-rewrite", "cwd": "/tmp/project"},
    }
    write_jsonl(
        active,
        [metadata, codex_record("alias-rewrite-message", "user", "ORIGINAL", "2026-01-01T00:00:01Z")],
    )
    write_jsonl(
        archive,
        [metadata, codex_record("alias-rewrite-message", "user", "ORIGINAL", "2026-01-01T00:00:01Z")],
    )
    manager = make_manager(tmp_path, home)
    await manager.run()
    assert len([thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]) == 1
    original_stat = active.stat()

    await asyncio.sleep(0.02)
    write_jsonl(
        active,
        [metadata, codex_record("alias-rewrite-message", "user", "CHANGED!", "2026-01-01T00:00:01Z")],
    )
    os.utime(active, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    await manager.run()
    await manager.run()

    active_record = manager.state["files"][_file_key("codex", active)]
    archive_record = manager.state["files"][_file_key("codex", archive)]
    assert active_record["session_id"] != archive_record["session_id"]
    assert active_record["thread_id"] != archive_record["thread_id"]
    active_contents = [message["content"] for message in manager.thread_store.messages[active_record["thread_id"]]]
    archive_contents = [message["content"] for message in manager.thread_store.messages[archive_record["thread_id"]]]
    assert "CHANGED!" in active_contents
    assert "ORIGINAL" in active_contents
    assert archive_contents == ["ORIGINAL"]


@pytest.mark.asyncio
async def test_file_disappearing_after_enumeration_is_retryable(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-vanishes.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "vanishes", "session_id": "vanishes", "cwd": "/tmp/project"},
            },
            codex_record("vanishes-message", "user", "vanishes", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)
    original_import = manager._import_file

    async def unlink_before_import(spec, path_arg, state):
        if path_arg == path:
            path.unlink()
        return await original_import(spec, path_arg, state)

    monkeypatch.setattr(manager, "_import_file", unlink_before_import)
    result = await manager.run()

    assert result["status"] == "checkpointed"
    assert result["has_more"] is True
    record = manager.state["files"][f"codex:{path}"]
    assert record["complete"] is False
    assert record["abandoned"] is False
    assert record["retry_count"] == 1
    assert record["error"]

    monkeypatch.setattr(manager, "_import_file", original_import)
    await manager.run()
    assert manager.state["files"][f"codex:{path}"]["abandoned"] is True
    assert manager.status()["has_more"] is False


@pytest.mark.asyncio
async def test_archive_alias_breaks_when_changed_file_has_no_record(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-alias-no-record.jsonl")
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "alias-no-record", "session_id": "alias-no-record", "cwd": "/tmp/project"},
    }
    write_jsonl(
        active,
        [metadata, codex_record("alias-no-record-message", "user", "ORIGINAL", "2026-01-01T00:00:01Z")],
    )
    write_jsonl(
        archive,
        [metadata, codex_record("alias-no-record-message", "user", "ORIGINAL", "2026-01-01T00:00:01Z")],
    )
    manager = make_manager(tmp_path, home)
    await manager.run()
    original_stat = active.stat()
    active.unlink()
    manager.state["files"].pop(_file_key("codex", active))
    manager._save_state()

    await asyncio.sleep(0.02)
    write_jsonl(
        active,
        [metadata, codex_record("alias-no-record-message", "user", "CHANGED!", "2026-01-01T00:00:01Z")],
    )
    os.utime(active, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    await manager.run()
    await manager.run()

    active_record = manager.state["files"][_file_key("codex", active)]
    archive_record = manager.state["files"][_file_key("codex", archive)]
    assert active_record["thread_id"] != archive_record["thread_id"]
    active_contents = [message["content"] for message in manager.thread_store.messages[active_record["thread_id"]]]
    archive_contents = [message["content"] for message in manager.thread_store.messages[archive_record["thread_id"]]]
    assert "CHANGED!" in active_contents
    assert archive_contents == ["ORIGINAL"]


def test_fingerprint_growth_is_bounded_and_charged(tmp_path, monkeypatch):
    path = tmp_path / "growing.jsonl"
    path.write_bytes(b"a" * 10)
    original_open = Path.open

    class GrowingFile:
        def __init__(self, handle):
            self.handle = handle
            self.first = True

        def read(self, size=-1):
            data = self.handle.read(size)
            if self.first:
                with original_open(path, "ab") as output:
                    output.write(b"b" * 100)
                self.first = False
            return data

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def fileno(self):
            return self.handle.fileno()

        def seek(self, *args):
            return self.handle.seek(*args)

    def fake_open(self, mode="r", *args, **kwargs):
        handle = original_open(self, mode, *args, **kwargs)
        if self == path and mode == "rb":
            return GrowingFile(handle)
        return handle

    monkeypatch.setattr(Path, "open", fake_open)
    manager = make_manager(tmp_path, tmp_path)
    digest, bytes_read, _complete = manager._fingerprint_resumable(path, 1_000_000)

    assert digest is None
    assert bytes_read == 10


@pytest.mark.asyncio
async def test_archive_side_same_size_rewrite_splits_alias_thread(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-archive-side-rewrite.jsonl")
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "archive-side", "session_id": "archive-side", "cwd": "/tmp/project"},
    }
    write_jsonl(
        active,
        [metadata, codex_record("archive-side-message", "user", "ORIGINAL", "2026-01-01T00:00:01Z")],
    )
    write_jsonl(
        archive,
        [metadata, codex_record("archive-side-message", "user", "ORIGINAL", "2026-01-01T00:00:01Z")],
    )
    manager = make_manager(tmp_path, home)
    await manager.run()
    assert len([thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]) == 1
    original_stat = archive.stat()

    await asyncio.sleep(0.02)
    write_jsonl(
        archive,
        [metadata, codex_record("archive-side-message", "user", "CHANGED!", "2026-01-01T00:00:01Z")],
    )
    os.utime(archive, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    await manager.run()
    await manager.run()

    active_record = manager.state["files"][_file_key("codex", active)]
    archive_record = manager.state["files"][_file_key("codex", archive)]
    assert active_record["thread_id"] != archive_record["thread_id"]
    active_contents = [message["content"] for message in manager.thread_store.messages[active_record["thread_id"]]]
    archive_contents = [message["content"] for message in manager.thread_store.messages[archive_record["thread_id"]]]
    assert active_contents == ["ORIGINAL"]
    assert archive_contents == ["CHANGED!"]


@pytest.mark.asyncio
async def test_first_import_archive_pair_defers_before_metadata(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-budget-pair.jsonl")
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "budget-pair", "session_id": "budget-pair", "cwd": "/tmp/project"},
    }
    write_jsonl(
        active,
        [
            metadata,
            codex_record("budget-pair-message", "user", "hello", "2026-01-01T00:00:01Z"),
            {"pad": "x" * (2 * 1024 * 1024)},
        ],
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(active.read_bytes())
    os.utime(active, (1_000_000_000, 1_000_000_000))
    os.utime(archive, (2_000_000_000, 2_000_000_000))
    budget = 64 * 1024
    manager = make_manager(tmp_path, home, run_budget_bytes=budget)

    first = await manager.run()

    assert first["has_more"] is True
    assert manager._run_read_bytes <= budget
    assert manager.state["files"] == {}
    assert manager.thread_store.list() == []

    manager.run_budget_bytes = DEFAULT_RUN_BYTES
    for _ in range(20):
        result = await manager.run()
        if not result["has_more"]:
            break

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 1
    assert [message["content"] for message in manager.thread_store.messages[threads[0]["thread_id"]]] == ["hello"]
    canonical_session_id = "budget-pair:sessions/2026/01/01/rollout-budget-pair"
    active_record = manager.state["files"][_file_key("codex", active)]
    archive_record = manager.state["files"][_file_key("codex", archive)]
    assert active_record["session_id"] == canonical_session_id
    assert archive_record["session_id"] == canonical_session_id
    assert active_record["thread_id"] == threads[0]["thread_id"]
    assert archive_record["thread_id"] == threads[0]["thread_id"]


def test_fingerprint_cache_bypassed_when_change_time_unavailable(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-cache.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "cache", "session_id": "cache", "cwd": "/tmp/project"},
            },
            codex_record("cache-message", "user", "before", "2026-01-01T00:00:01Z"),
        ],
    )
    resumable = make_manager(tmp_path, home)
    first_resumable, first_bytes, first_complete = resumable._fingerprint_resumable(path, 1_000_000)
    assert first_resumable is not None
    assert first_complete is True
    assert first_bytes > 0
    original_stat = path.stat()

    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "cache", "session_id": "cache", "cwd": "/tmp/project"},
            },
            codex_record("cache-message", "user", "after!", "2026-01-01T00:00:01Z"),
        ],
    )
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    monkeypatch.setattr(imports_module.os, "name", "nt")
    second_resumable, second_bytes, second_complete = resumable._fingerprint_resumable(path, 1_000_000)

    assert second_complete is True
    assert second_resumable is not None
    assert second_resumable != first_resumable
    assert second_bytes > 0


def test_fingerprint_cache_uses_windows_change_token_when_available(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-change-token.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "change-token", "session_id": "change-token", "cwd": "/tmp/project"},
            },
            codex_record("change-token-message", "user", "before", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)
    token = {"value": 100}
    monkeypatch.setattr(imports_module.os, "name", "nt")
    monkeypatch.setattr(imports_module, "_windows_change_time_token", lambda _path: token["value"])
    first, first_bytes, first_complete = manager._fingerprint_resumable(path, 1_000_000)
    assert first is not None
    assert first_complete is True
    assert first_bytes > 0

    cached, cached_bytes, cached_complete = manager._fingerprint_resumable(path, 1_000_000)
    assert cached == first
    assert cached_complete is True
    assert cached_bytes == 0

    original_stat = path.stat()
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "change-token", "session_id": "change-token", "cwd": "/tmp/project"},
            },
            codex_record("change-token-message", "user", "after!", "2026-01-01T00:00:01Z"),
        ],
    )
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    token["value"] = 101
    changed, changed_bytes, changed_complete = manager._fingerprint_resumable(path, 1_000_000)
    assert changed is not None
    assert changed != first
    assert changed_complete is True
    assert changed_bytes > 0


def test_windows_complete_file_skip_verifies_boundary_fingerprint(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-complete-windows.jsonl"
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "complete-windows", "session_id": "complete-windows", "cwd": "/tmp/project"},
    }
    write_jsonl(path, [metadata, codex_record("complete-windows-message", "user", "before", "2026-01-01T00:00:01Z")])
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    key = f"codex:{path}"
    original = manager.state["files"][key]
    assert original["complete"] is True
    original_stat = path.stat()

    write_jsonl(path, [metadata, codex_record("complete-windows-message", "user", "after!", "2026-01-01T00:00:01Z")])
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    current_stat = path.stat()
    manager.state["files"][key]["ctime_ns"] = max(0, int(current_stat.st_ctime_ns))
    manager._save_state()

    calls = []
    original_fingerprint = manager._offset_fingerprint

    def counted(path_arg, offset, window=65536):
        calls.append((str(path_arg), int(offset)))
        return original_fingerprint(path_arg, offset, window)

    monkeypatch.setattr(manager, "_offset_fingerprint", counted)
    fake_os = type(os)("windows-os")
    fake_os.__dict__.update(os.__dict__)
    fake_os.name = "nt"
    monkeypatch.setattr(imports_module, "os", fake_os)
    result = asyncio.run(manager.run())

    assert calls, "the Windows complete-file branch must verify the boundary fingerprint"
    assert result["sessions"]["messages"] >= 1
    assert manager.state["files"][key]["offset"] == current_stat.st_size

    calls.clear()
    unchanged = asyncio.run(manager.run())
    assert calls, "the unchanged Windows complete-file path must verify the boundary fingerprint"
    assert unchanged["sessions"]["messages"] == 0
    assert unchanged["status"] == "completed"
    assert manager.state["files"][key]["offset"] == current_stat.st_size


def test_string_mcp_command_flags_are_redacted(tmp_path):
    home = bare_codex_home(tmp_path)
    config = home / ".gemini" / "config" / "mcp_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "split": {"command": "uvx server --api-key correct-horse"},
                    "assignment": {"command": "uvx server --token=correct-horse"},
                }
            }
        )
    )
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()

    encoded = json.dumps(inventory)
    assert "correct-horse" not in encoded
    assert "[REDACTED]" in encoded


def test_instruction_file_over_limit_is_reported_skipped(tmp_path):
    home = make_home(tmp_path)
    instruction = home / ".codex" / "AGENTS.md"
    instruction.write_text("x" * (1024 * 1024 + 1))
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()

    codex = next(item for item in inventory["harnesses"] if item["id"] == "codex")
    entry = next(item for item in codex["instruction_files"] if item["path"] == str(instruction))
    assert entry["bytes"] == 1024 * 1024 + 1
    assert entry["skipped"] is True
    assert entry["reason"] == "too_large"
    assert "sha256" not in entry


@pytest.mark.asyncio
async def test_valid_messages_before_oversized_line_are_not_lost(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-before-oversized.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "before-oversized", "session_id": "before-oversized", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    before = json.dumps(codex_record("before-message", "user", "keep me", "2026-01-01T00:00:01Z")) + "\n"
    oversized = b'{"x":"' + b"a" * (MAX_JSONL_LINE_BYTES + 10) + b'"}\n'
    after = json.dumps(codex_record("after-message", "assistant", "after", "2026-01-01T00:00:02Z")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(metadata.encode() + before.encode() + oversized + after.encode())
    manager = make_manager(tmp_path, home)

    for _ in range(6):
        result = await manager.run()
        if not result["has_more"]:
            break

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    record = manager.state["files"][f"codex:{path}"]
    assert "keep me" in contents
    assert "after" in contents
    assert record["complete"] is True
    assert record["skipped"] == 1


@pytest.mark.asyncio
async def test_unterminated_oversized_line_grace_settles(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-unterminated.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "unterminated", "session_id": "unterminated", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(metadata.encode() + b'{"x":"' + b"a" * (MAX_JSONL_LINE_BYTES + 10))
    manager = make_manager(tmp_path, home, incomplete_grace_ms=0)

    first = await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert first["has_more"] is True
    assert record["skip_line"] is True
    assert record["abandoned"] is False

    second = await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert second["has_more"] is False
    assert record["skip_line"] is False
    assert record["complete"] is True
    assert record["abandoned"] is True
    assert record["incomplete_since_ms"] is None
    assert record["skipped"] == 1


@pytest.mark.asyncio
async def test_same_size_rewrite_clears_stale_skip_line(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-rewrite-skip.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "rewrite-skip", "session_id": "rewrite-skip", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    original = metadata.encode() + b'{"x":"' + b"a" * (MAX_JSONL_LINE_BYTES + 10)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(original)
    manager = make_manager(tmp_path, home)
    await manager.run()
    assert manager.state["files"][f"codex:{path}"]["skip_line"] is True

    first = json.dumps(codex_record("rewrite-first", "user", "first line", "2026-01-01T00:00:01Z")) + "\n"
    second = json.dumps(codex_record("rewrite-second", "assistant", "second line", "2026-01-01T00:00:02Z")) + "\n"
    filler_overhead = len(first.encode()) + len(second.encode()) + len(b'{"pad":""}\n')
    filler_length = len(original) - filler_overhead
    assert filler_length > 0
    replacement = first.encode() + b'{"pad":"' + b"b" * filler_length + b'"}\n' + second.encode()
    assert len(replacement) == len(original)
    path.write_bytes(replacement)
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10))

    for _ in range(4):
        result = await manager.run()
        if not result["has_more"]:
            break

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    record = manager.state["files"][f"codex:{path}"]
    assert "first line" in contents
    assert "second line" in contents
    assert record["skip_line"] is False
    assert record["complete"] is True


@pytest.mark.asyncio
async def test_negative_source_timestamp_does_not_fail_closed_on_restart(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-negative-ts.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "1960-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {
                    "id": "negative-ts",
                    "session_id": "negative-ts",
                    "cwd": "/tmp/project",
                    "timestamp": "1960-01-01T00:00:00Z",
                },
            },
            codex_record("negative-message", "user", "old", "1960-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home)
    await manager.run()

    record = manager.state["files"][f"codex:{path}"]
    assert record["source_ts"] == 0
    reopened = reopen_manager(tmp_path, home)
    assert reopened.state_error is None


@pytest.mark.asyncio
async def test_alias_divergence_does_not_double_count_skipped(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-alias-skipped.jsonl")
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "alias-skipped", "session_id": "alias-skipped", "cwd": "/tmp/project"},
    }
    content = (
        json.dumps(metadata)
        + "\n"
        + json.dumps(codex_record("alias-skipped-message", "user", "ORIGINAL", "2026-01-01T00:00:01Z"))
        + "\n{bad json}\n"
    )
    active.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    active.write_text(content)
    archive.write_text(content)
    manager = make_manager(tmp_path, home)
    await manager.run()
    assert manager.state["files"][f"codex:{active}"]["skipped"] == 1
    original_stat = active.stat()

    changed = content.replace("ORIGINAL", "CHANGED!")
    assert len(changed) == len(content)
    archive.write_text(changed)
    os.utime(archive, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    await manager.run()
    await manager.run()

    active_record = manager.state["files"][f"codex:{active}"]
    archive_record = manager.state["files"][f"codex:{archive}"]
    assert active_record["skipped"] == 1
    assert archive_record["skipped"] == 1


@pytest.mark.asyncio
async def test_corrupt_state_pending_tombstone_reconciles_after_quota_restored(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    state_path = tmp_path / "broker" / "imports" / "state.json"
    state_path.write_text("{broken")

    second = reopen_manager(tmp_path, home)
    assert second.state_error is not None
    second.events.max_bytes = second.events.byte_size
    result = await second.purge(["codex"])
    assert result["pending_tombstones"] == ["codex"]
    assert second.thread_store.imported_threads("codex") == []
    corrupt_bytes = state_path.read_bytes()

    third = reopen_manager(tmp_path, home)
    assert third.state_error is not None
    assert third.thread_store.imported_threads("codex")
    await third._reconcile_suppressed()

    assert third.thread_store.imported_threads("codex") == []
    assert state_path.read_bytes() == corrupt_bytes
    _, suppression = read_versioned(tmp_path / "broker" / "imports" / "suppression.json")
    assert "codex" not in suppression["pending_tombstones"]


def test_oversized_read_is_bounded_by_one_chunk_with_prior_records(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-bound.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "bound", "session_id": "bound", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(metadata.encode() + b'{"x":"' + b"a" * (2 * MAX_JSONL_LINE_BYTES + 10))

    records, _offset, _oversized, _malformed, _incomplete, bytes_read, _skipped, skip_line = (
        HarnessImportManager._read_jsonl_batch(path, 0, 1024, 5000)
    )

    assert len(records) == 1
    assert bytes_read <= len(metadata.encode()) + MAX_JSONL_LINE_BYTES + 1
    assert skip_line is True


def test_claude_project_mcp_cap_reports_truncation(tmp_path):
    home = bare_codex_home(tmp_path)
    projects = {f"/project/{index}": {} for index in range(101)}
    projects["/project/100"] = {"mcpServers": {"late": {"command": "run"}}}
    (home / ".claude.json").write_text(json.dumps({"projects": projects}))
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")

    assert claude["mcp_servers_truncated"] is True


def test_claude_project_mcp_parse_window_is_per_file(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    projects = {
        f"/project/{index}": {"mcpServers": {f"server-{item}": "invalid" for item in range(20)}} for index in range(100)
    }
    (home / ".claude.json").write_text(json.dumps({"projects": projects}))
    calls = 0
    original = imports_module._mcp_server

    def counting(name, config, source, redactor):
        nonlocal calls
        calls += 1
        return original(name, config, source, redactor)

    monkeypatch.setattr(imports_module, "_mcp_server", counting)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")

    assert calls == 1000
    assert claude["mcp_servers_truncated"] is True


def test_claude_project_mcp_exact_cap_is_not_truncated(tmp_path):
    home = bare_codex_home(tmp_path)
    projects = {
        "/project/exact": {"mcpServers": {f"server-{index}": {"command": "run"} for index in range(MAX_MCP_SERVERS)}}
    }
    (home / ".claude.json").write_text(json.dumps({"projects": projects}))
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")

    assert len(claude["mcp_servers"]) == MAX_MCP_SERVERS
    assert claude["mcp_servers_truncated"] is False


@pytest.mark.asyncio
async def test_message_budget_before_oversized_does_not_skip_next_message(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-budget-oversized.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "budget-oversized", "session_id": "budget-oversized", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    first = json.dumps(codex_record("budget-first", "user", "first", "2026-01-01T00:00:01Z")) + "\n"
    second = json.dumps(codex_record("budget-second", "assistant", "second", "2026-01-01T00:00:02Z")) + "\n"
    oversized = b'{"x":"' + b"a" * (MAX_JSONL_LINE_BYTES + 10) + b'"}\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(metadata.encode() + first.encode() + second.encode() + oversized)
    manager = make_manager(tmp_path, home, run_budget_messages=1)

    first_run = await manager.run()
    assert first_run["sessions"]["messages"] == 1
    record = manager.state["files"][f"codex:{path}"]
    assert record["skip_line"] is False

    for _ in range(5):
        result = await manager.run()
        if not result["has_more"]:
            break

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    record = manager.state["files"][f"codex:{path}"]
    assert contents == ["first", "second"]
    assert record["skipped"] == 1
    assert record["complete"] is True


@pytest.mark.asyncio
async def test_pre_1970_file_mtime_does_not_restart_import(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-old-mtime.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "old-mtime", "session_id": "old-mtime", "cwd": "/tmp/project"},
            },
            codex_record("old-mtime-message", "user", "hello", "2026-01-01T00:00:01Z"),
        ],
    )
    os.utime(path, (-315619200, -315619200))
    manager = make_manager(tmp_path, home)

    first = await manager.run()
    assert first["sessions"]["messages"] == 1
    record = manager.state["files"][f"codex:{path}"]
    assert record["mtime_ns"] == 0
    assert record["ctime_ns"] >= 0

    second = await manager.run()
    assert second["sessions"]["messages"] == 0
    assert manager._run_read_bytes == 0
    reopened = reopen_manager(tmp_path, home)
    assert reopened.state_error is None


@pytest.mark.asyncio
async def test_archive_append_divergence_splits_alias_thread(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-alias-append.jsonl")
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    metadata = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": "alias-append", "session_id": "alias-append", "cwd": "/tmp/project"},
    }
    first = codex_record("alias-append-1", "user", "one", "2026-01-01T00:00:01Z")
    second = codex_record("alias-append-2", "assistant", "two", "2026-01-01T00:00:02Z")
    third = codex_record("alias-append-3", "user", "three", "2026-01-01T00:00:03Z")
    write_jsonl(active, [metadata, first, second])
    write_jsonl(archive, [metadata, first, second])
    manager = make_manager(tmp_path, home)
    await manager.run()
    assert len([thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]) == 1

    append_jsonl(archive, [third])
    await manager.run()
    await manager.run()

    active_record = manager.state["files"][_file_key("codex", active)]
    archive_record = manager.state["files"][_file_key("codex", archive)]
    assert active_record["session_id"] != archive_record["session_id"]
    assert active_record["thread_id"] != archive_record["thread_id"]
    active_contents = [message["content"] for message in manager.thread_store.messages[active_record["thread_id"]]]
    archive_contents = [message["content"] for message in manager.thread_store.messages[archive_record["thread_id"]]]
    assert active_contents == ["one", "two"]
    assert archive_contents == ["one", "two", "three"]


@pytest.mark.asyncio
async def test_zero_source_timestamp_is_stable_across_incremental_runs(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-zero-ts.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "1960-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {
                    "id": "zero-ts",
                    "session_id": "zero-ts",
                    "cwd": "/tmp/project",
                    "timestamp": "1960-01-01T00:00:00Z",
                },
            },
            codex_record("zero-ts-1", "user", "old one", "1960-01-01T00:00:01Z"),
            codex_record("zero-ts-2", "assistant", "old two", "1960-01-01T00:00:02Z"),
        ],
    )
    manager = make_manager(tmp_path, home, run_budget_messages=1)

    await manager.run()
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert thread["created_at_ms"] == 0
    assert [message["ts"] for message in manager.thread_store.messages[thread["thread_id"]]] == [0]

    await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert record["source_ts"] == 0
    assert [message["ts"] for message in manager.thread_store.messages[thread["thread_id"]]] == [0, 0]


@pytest.mark.asyncio
async def test_session_cap_and_abandoned_files_are_reported(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    for index in range(4):
        path = home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-cap-{index}.jsonl"
        write_jsonl(
            path,
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": f"cap-{index}",
                        "session_id": f"cap-{index}",
                        "cwd": "/tmp/project",
                    },
                },
                codex_record(f"cap-message-{index}", "user", f"message {index}", "2026-01-01T00:00:01Z"),
            ],
        )
        os.utime(path, (index + 1, index + 1))
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 3)
    manager = make_manager(tmp_path, home)

    result = await manager.run()
    inventory = manager.discover()
    codex = next(item for item in inventory["harnesses"] if item["id"] == "codex")

    assert result["sessions"]["session_files_truncated"] is True
    assert codex["session_files_truncated"] is True
    assert result["sessions"]["sessions"] == 3

    key = next(iter(manager.state["files"]))
    manager.state["files"][key]["abandoned"] = True
    manager.state["files"][key]["complete"] = False
    manager._save_state()
    second = await manager.run()

    assert second["has_more"] is False
    assert second["sessions"]["abandoned_files"] == 0
    assert manager.status()["abandoned_files_total"] == 1


@pytest.mark.asyncio
async def test_grace_expiry_with_message_budget_keeps_valid_messages(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-grace-budget.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "grace-budget", "session_id": "grace-budget", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    first = json.dumps(codex_record("grace-first", "user", "first", "2026-01-01T00:00:01Z")) + "\n"
    second = json.dumps(codex_record("grace-second", "assistant", "second", "2026-01-01T00:00:02Z")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(metadata.encode() + first.encode() + second.encode() + b'{"partial":')
    manager = make_manager(tmp_path, home, run_budget_messages=1, incomplete_grace_ms=0)

    first_run = await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert first_run["sessions"]["messages"] == 1
    assert record["abandoned"] is False
    assert record["offset"] < record["size"]

    for _ in range(4):
        result = await manager.run()
        if not result["has_more"]:
            break

    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    record = manager.state["files"][f"codex:{path}"]
    assert contents == ["first", "second"]
    assert record["complete"] is True
    assert record["abandoned"] is True
    assert record["skipped"] == 1


def test_equal_length_secret_redaction_is_order_independent():
    from openbrowser.broker.redaction import Redactor

    first = Redactor()
    first.add_secret("topsecret")
    first.add_secret("secretary")
    second = Redactor()
    second.add_secret("secretary")
    second.add_secret("topsecret")

    assert first.text("xxtopsecretaryyy") == second.text("xxtopsecretaryyy")


@pytest.mark.asyncio
async def test_recovery_purge_writes_only_selected_suppression(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    (tmp_path / "broker" / "imports" / "state.json").write_text("{broken")
    second = reopen_manager(tmp_path, home)
    assert second.state_error is not None

    await second.purge(["codex"])

    _, suppression = read_versioned(tmp_path / "broker" / "imports" / "suppression.json")
    assert set(suppression["suppressed"]) == {"codex"}


@pytest.mark.asyncio
async def test_suppressed_only_recovery_deletes_replayed_projection(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    state_path = tmp_path / "broker" / "imports" / "state.json"
    state_path.write_text("{broken")
    write_versioned(
        tmp_path / "broker" / "imports" / "suppression.json",
        {"suppressed": {"codex": 1}, "pending_tombstones": []},
    )
    second = reopen_manager(tmp_path, home)
    assert second.state_error is not None
    assert second.thread_store.imported_threads("codex")

    await second._reconcile_suppressed()

    assert second.thread_store.imported_threads("codex") == []


@pytest.mark.asyncio
async def test_grace_expired_complete_file_appends_incrementally(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-grace-append.jsonl"
    metadata = (
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "grace-append", "session_id": "grace-append", "cwd": "/tmp/project"},
            }
        )
        + "\n"
    )
    first = json.dumps(codex_record("grace-append-1", "user", "one", "2026-01-01T00:00:01Z")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(metadata.encode() + first.encode() + b'{"partial":')
    manager = make_manager(tmp_path, home, incomplete_grace_ms=0)
    await manager.run()
    record = manager.state["files"][f"codex:{path}"]
    assert record["complete"] is True
    assert record["abandoned"] is True

    with path.open("ab") as handle:
        handle.write(b'"value"}\n')
        handle.write(
            (json.dumps(codex_record("grace-append-2", "assistant", "two", "2026-01-01T00:00:02Z")) + "\n").encode()
        )
    second = await manager.run()

    record = manager.state["files"][f"codex:{path}"]
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert second["sessions"]["messages"] == 1
    assert contents == ["one", "two"]
    assert record["abandoned"] is False
    assert record["complete"] is True


@pytest.mark.asyncio
async def test_recovery_purge_clears_selected_stale_tombstone(tmp_path):
    home = make_home(tmp_path)
    first = make_manager(tmp_path, home)
    await first.run()
    state_path = tmp_path / "broker" / "imports" / "state.json"
    state_path.write_text("{broken")
    write_versioned(
        tmp_path / "broker" / "imports" / "suppression.json",
        {"suppressed": {"codex": 1}, "pending_tombstones": ["codex"]},
    )
    second = reopen_manager(tmp_path, home)
    assert second.state_error is not None

    result = await second.purge(["codex"])

    _, suppression = read_versioned(tmp_path / "broker" / "imports" / "suppression.json")
    assert result["pending_tombstones"] == []
    assert suppression["pending_tombstones"] == []


@pytest.mark.asyncio
async def test_early_exit_session_shapes_include_truncation_flags(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)

    no_sessions = await manager.run(sessions=False)
    assert no_sessions["sessions"]["session_files_truncated"] is False
    assert no_sessions["sessions"]["abandoned_files"] == 0

    paused = make_manager(tmp_path, home, journal_budget_bytes=0)
    paused_result = await paused.run()
    assert paused_result["status"] == "paused_budget"
    assert paused_result["sessions"]["session_files_truncated"] is False
    assert paused_result["sessions"]["abandoned_files"] == 0


@pytest.mark.asyncio
async def test_purge_preserves_unselected_pending_status(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    await manager.run(harness_ids=["claude-code"])
    before = manager.status()
    assert before["has_more"] is True
    assert set(before["last_run"]["pending_harnesses"]) == {"claude-code", "codex"}

    await manager.purge(["codex"])
    after = manager.status()

    assert after["has_more"] is True
    assert after["last_run"]["pending_harnesses"] == ["claude-code"]
    assert after["state"] == "checkpointed"


@pytest.mark.asyncio
async def test_paused_budget_nested_has_more_matches_top_level(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    await manager.run(harness_ids=["claude-code"])
    manager.journal_budget_bytes = 0

    result = await manager.run()

    assert result["status"] == "paused_budget"
    assert result["has_more"] is True
    assert result["sessions"]["has_more"] is True
    assert result["next_retry_at_ms"] is None
    assert result["sessions"]["next_retry_at_ms"] is None
    assert result["sessions"]["pending_harnesses"] == result["pending_harnesses"]


@pytest.mark.asyncio
async def test_purge_updates_nested_last_run_sessions(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-nested.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "nested", "session_id": "nested", "cwd": "/tmp/project"},
            },
            codex_record("nested-1", "user", "one", "2026-01-01T00:00:01Z"),
            codex_record("nested-2", "assistant", "two", "2026-01-01T00:00:02Z"),
        ],
    )
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    await manager.run(harness_ids=["codex"])
    before = manager.status()
    assert before["last_run"]["sessions"]["has_more"] is True

    await manager.purge(["codex"])
    after = manager.status()

    assert after["has_more"] is False
    assert after["last_run"]["sessions"]["has_more"] is False
    assert after["last_run"]["sessions"]["session_files_truncated"] is False


@pytest.mark.asyncio
async def test_status_totals_exceed_capped_lists(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    for index in range(25):
        manager.state["files"][f"codex:fake-{index}"] = {
            "source": "codex",
            "session_id": f"fake-{index}",
            "group_id": f"fake-{index}",
            "source_file": f"fake-{index}",
            "thread_id": None,
            "path": f"/tmp/fake-{index}",
            "project": "",
            "branch": "",
            "model": "",
            "title": "",
            "source_ts": 0,
            "offset": 0,
            "size": 1,
            "mtime_ms": 0,
            "mtime_ns": 0,
            "ctime_ns": 0,
            "offset_sha256": None,
            "messages": 0,
            "parts": 0,
            "skipped": 0,
            "complete": False,
            "truncated": False,
            "incomplete_since_ms": None,
            "abandoned": True,
            "skip_line": False,
            "updated_at_ms": 1,
            "retry_after_ms": None,
            "retry_count": 0,
            "first_error_ms": None,
        }
    manager._save_state()

    status = manager.status()

    assert status["abandoned_files_total"] == 25
    assert len(status["abandoned_files"]) == 20


@pytest.mark.asyncio
async def test_scoped_sessions_false_preserves_cap_warning(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    for index in range(2):
        path = home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-cap-scope-{index}.jsonl"
        write_jsonl(
            path,
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": f"cap-scope-{index}",
                        "session_id": f"cap-scope-{index}",
                        "cwd": "/tmp/project",
                    },
                },
                codex_record(
                    f"cap-scope-message-{index}",
                    "user",
                    f"message {index}",
                    "2026-01-01T00:00:01Z",
                ),
            ],
        )
        os.utime(path, (index + 1, index + 1))
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    manager = make_manager(tmp_path, home)

    first = await manager.run()
    assert first["sessions"]["session_files_truncated"] is True

    second = await manager.run(sessions=False)
    assert second["sessions"]["session_files_truncated"] is True
    assert manager.status()["last_run"]["sessions"]["session_files_truncated"] is True


@pytest.mark.asyncio
async def test_purge_truncated_harness_clears_warning_for_remaining(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    extra = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-extra.jsonl"
    write_jsonl(
        extra,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "extra", "session_id": "extra", "cwd": "/tmp/project"},
            },
            codex_record("extra-message", "user", "extra", "2026-01-01T00:00:01Z"),
        ],
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    await manager.run(harness_ids=["codex"])
    await manager.run(harness_ids=["claude-code"])
    assert manager.status()["last_run"]["sessions"]["session_files_truncated"] is True

    await manager.purge(["codex"])
    after = manager.status()

    assert after["last_run"]["pending_harnesses"] == ["claude-code"]
    assert after["last_run"]["sessions"]["session_files_truncated"] is False


def test_sensitive_session_names_are_skipped(tmp_path):
    home = bare_codex_home(tmp_path)
    directory = home / ".codex" / "sessions" / "2026" / "01" / "01"
    for name in (
        "passwords.jsonl",
        "keys.jsonl",
        "id_rsa.jsonl",
        "id_ed25519.jsonl",
        "keychain.jsonl",
        "apikey.jsonl",
        "privatekey.jsonl",
        "oauth.jsonl",
        "authorization.jsonl",
        "myid_rsa.jsonl",
        "author.jsonl",
        "secretary.jsonl",
        "tokenizer.jsonl",
        "rollout-safe.jsonl",
    ):
        write_jsonl(
            directory / name,
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": name, "session_id": name, "cwd": "/tmp/project"},
                }
            ],
        )
    manager = make_manager(tmp_path, home)

    selected = manager._session_files(manager.specs()[0])

    assert {path.name for path in selected} == {
        "author.jsonl",
        "secretary.jsonl",
        "tokenizer.jsonl",
        "rollout-safe.jsonl",
    }


@pytest.mark.asyncio
async def test_purge_partial_tombstone_counts_live_removals(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    for index in range(6):
        await manager.thread_store.import_thread(
            {"source": "codex", "session_id": f"purge-count-{index}", "title": "purge"}
        )
    assert len(manager.thread_store.imported_threads("codex")) == 6
    manager.events.max_bytes = manager.events.byte_size + 1

    result = await manager.purge(["codex"])

    assert result["deleted"] == 6
    assert result["pending_tombstones"] == ["codex"]
    assert manager.thread_store.imported_threads("codex") == []


@pytest.mark.asyncio
async def test_purge_updates_nested_pending_harnesses(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    await manager.run(harness_ids=["codex"])
    assert manager.status()["last_run"]["sessions"]["pending_harnesses"]

    await manager.purge(["codex"])
    after = manager.status()

    assert after["last_run"]["pending_harnesses"] == ["claude-code"]
    assert after["last_run"]["sessions"]["pending_harnesses"] == ["claude-code"]


@pytest.mark.asyncio
async def test_purge_keeps_cap_warning_for_untouched_harness(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    for index in range(2):
        path = home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-keep-cap-{index}.jsonl"
        write_jsonl(
            path,
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {
                        "id": f"keep-cap-{index}",
                        "session_id": f"keep-cap-{index}",
                        "cwd": "/tmp/project",
                    },
                },
                codex_record(
                    f"keep-cap-message-{index}",
                    "user",
                    f"message {index}",
                    "2026-01-01T00:00:01Z",
                ),
            ],
        )
        os.utime(path, (index + 1, index + 1))
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    manager = make_manager(tmp_path, home)
    first = await manager.run()
    assert first["sessions"]["session_files_truncated"] is True

    await manager.purge(["antigravity"])
    after = manager.status()

    assert after["last_run"]["sessions"]["session_files_truncated"] is True


@pytest.mark.asyncio
async def test_purge_clears_nested_abandoned_count_for_remaining(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    await manager.run(harness_ids=["codex"])
    key = next(iter(manager.state["files"]))
    manager.state["files"][key]["abandoned"] = True
    manager.state["files"][key]["complete"] = False
    manager._save_state()
    manager.state["last_run"]["sessions"]["abandoned_files"] = 1
    manager._save_state()

    await manager.purge(["codex"])
    after = manager.status()

    assert after["last_run"]["sessions"]["abandoned_files"] == 0


@pytest.mark.asyncio
async def test_purge_preserves_untouched_abandoned_warning(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    await manager.run(harness_ids=["codex"])
    manager.state["files"]["claude-code:fake-abandoned"] = {
        "source": "claude-code",
        "session_id": "fake-abandoned",
        "group_id": "fake-abandoned",
        "source_file": "fake-abandoned",
        "thread_id": None,
        "path": "/tmp/fake-abandoned",
        "project": "",
        "branch": "",
        "model": "",
        "title": "",
        "source_ts": 0,
        "offset": 0,
        "size": 1,
        "mtime_ms": 0,
        "mtime_ns": 0,
        "ctime_ns": 0,
        "offset_sha256": None,
        "messages": 0,
        "parts": 0,
        "skipped": 0,
        "complete": False,
        "truncated": False,
        "incomplete_since_ms": None,
        "abandoned": True,
        "skip_line": False,
        "updated_at_ms": 1,
        "retry_after_ms": None,
        "retry_count": 0,
        "first_error_ms": None,
    }
    manager._save_state()

    await manager.purge(["codex"])
    after = manager.status()

    assert after["last_run"]["sessions"]["abandoned_files"] == 1
    assert after["abandoned_files_total"] == 1


OPENCODE_SECRET = "sk-opencode-credential-secret-98765"


def make_opencode_db(
    home: Path,
    *,
    legacy: bool = True,
    projection: bool = False,
    malformed: bool = False,
    dual_write: bool = False,
) -> Path:
    db = home / ".local" / "share" / "opencode" / "opencode.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE session (
            id text PRIMARY KEY,
            project_id text,
            parent_id text,
            slug text,
            directory text,
            path text,
            title text,
            version text,
            model text,
            time_created integer,
            time_updated integer,
            time_archived integer
        );
        CREATE TABLE message (
            id text PRIMARY KEY,
            session_id text,
            time_created integer,
            time_updated integer,
            data text
        );
        CREATE TABLE part (
            id text PRIMARY KEY,
            message_id text,
            session_id text,
            time_created integer,
            time_updated integer,
            data text
        );
        CREATE TABLE session_message (
            id text PRIMARY KEY,
            session_id text,
            type text,
            seq integer,
            time_created integer,
            time_updated integer,
            data text
        );
        CREATE TABLE account (
            id text PRIMARY KEY,
            email text,
            access_token text,
            refresh_token text
        );
        CREATE TABLE credential (
            id text PRIMARY KEY,
            value text
        );
        CREATE TABLE control_account (
            email text,
            access_token text
        );
        CREATE TABLE session_share (
            session_id text PRIMARY KEY,
            secret text
        );
        """
    )
    created = 1797760000000
    updated = 1797760001000
    connection.execute(
        "INSERT INTO session VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "oc-legacy",
            "global",
            None,
            "legacy-session",
            "/tmp/opencode-project",
            "tmp/opencode-project",
            "OpenCode legacy task",
            "1.0.0",
            json.dumps({"id": "claude-sonnet-4-5", "providerID": "anthropic"}),
            created,
            updated,
            None,
        ),
    )
    if legacy:
        connection.execute(
            "INSERT INTO message VALUES (?,?,?,?,?)",
            (
                "oc-m1",
                "oc-legacy",
                created + 1,
                created + 1,
                json.dumps({"role": "user", "time": {"created": created + 1}}),
            ),
        )
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                "oc-p1",
                "oc-m1",
                "oc-legacy",
                created + 1,
                created + 1,
                json.dumps({"type": "text", "text": "OpenCode question"}),
            ),
        )
        connection.execute(
            "INSERT INTO message VALUES (?,?,?,?,?)",
            (
                "oc-m2",
                "oc-legacy",
                created + 2,
                created + 2,
                json.dumps({"role": "assistant", "time": {"created": created + 2}}),
            ),
        )
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                "oc-p2",
                "oc-m2",
                "oc-legacy",
                created + 2,
                created + 2,
                json.dumps({"type": "text", "text": "OpenCode answer"}),
            ),
        )
        connection.execute(
            "INSERT INTO message VALUES (?,?,?,?,?)",
            (
                "oc-m3",
                "oc-legacy",
                created + 3,
                created + 3,
                json.dumps({"role": "assistant", "time": {"created": created + 3}}),
            ),
        )
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                "oc-p3",
                "oc-m3",
                "oc-legacy",
                created + 3,
                created + 3,
                json.dumps({"type": "tool", "tool": "bash"}),
            ),
        )
        if malformed:
            connection.execute(
                "INSERT INTO message VALUES (?,?,?,?,?)",
                ("oc-bad", "oc-legacy", created + 4, created + 4, "not-json"),
            )
    if projection:
        connection.execute(
            "INSERT INTO session VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "oc-projection",
                "global",
                None,
                "projection-session",
                "/tmp/opencode-projection",
                "tmp/opencode-projection",
                "New session - 2026-12-20T00:00:00.000Z",
                "1.0.0",
                json.dumps({"id": "gpt-5", "providerID": "openai"}),
                created + 10,
                updated + 10,
                None,
            ),
        )
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                "oc-sm1",
                "oc-projection",
                "user",
                1,
                created + 11,
                created + 11,
                json.dumps(
                    {
                        "time": {"created": created + 11},
                        "text": "Projection question",
                    }
                ),
            ),
        )
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                "oc-sm2",
                "oc-projection",
                "assistant",
                2,
                created + 12,
                created + 12,
                json.dumps(
                    {
                        "time": {"created": created + 12},
                        "content": [{"type": "text", "text": "Projection answer"}],
                    }
                ),
            ),
        )
    connection.execute(
        "INSERT INTO account VALUES (?,?,?,?)",
        ("account-1", "private@example.com", OPENCODE_SECRET, OPENCODE_SECRET),
    )
    connection.execute(
        "INSERT INTO credential VALUES (?,?)",
        ("credential-1", OPENCODE_SECRET),
    )
    connection.execute(
        "INSERT INTO control_account VALUES (?,?)",
        ("private@example.com", OPENCODE_SECRET),
    )
    connection.execute(
        "INSERT INTO session_share VALUES (?,?)",
        ("oc-legacy", OPENCODE_SECRET),
    )
    if dual_write:
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                "oc-dual-sm1",
                "oc-legacy",
                "user",
                1,
                created + 1,
                created + 1,
                json.dumps(
                    {
                        "time": {"created": created + 1},
                        "text": "OpenCode question",
                    }
                ),
            ),
        )
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                "oc-dual-sm2",
                "oc-legacy",
                "assistant",
                2,
                created + 2,
                created + 2,
                json.dumps(
                    {
                        "time": {"created": created + 2},
                        "content": [{"type": "text", "text": "OpenCode answer"}],
                    }
                ),
            ),
        )
    connection.commit()
    connection.close()
    return db


def test_import_sessions_normalizes_legacy_source_revision(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    for record in manager.state["files"].values():
        record.pop("source_revision", None)
    manager._save_state()
    reopened = make_manager(tmp_path, home)
    asyncio.run(reopened.run())

    sessions = reopened.sessions(limit=10)["sessions"]

    assert sessions
    assert all(session["source_revision"] == "" for session in sessions)


def test_import_sessions_response_has_uniform_source_revision(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())

    sessions = manager.sessions(limit=10)["sessions"]

    assert sessions
    assert all("source_revision" in session for session in sessions)
    assert all(isinstance(session["source_revision"], str) for session in sessions)


def test_opencode_discovery_and_import_are_automatic_and_private(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home, projection=True)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    by_id = {item["id"]: item for item in inventory["harnesses"]}
    assert by_id["opencode"]["installed"] is True
    assert by_id["opencode"]["sessions_supported"] is True
    assert by_id["opencode"]["session_files"] == 2
    assert by_id["opencode"]["settings_truncated"] is False
    assert OPENCODE_SECRET not in json.dumps(inventory)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 5
    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "opencode"]
    assert len(threads) == 2
    by_title = {thread["title"]: thread for thread in threads}
    legacy = manager.thread_store.get(by_title["OpenCode legacy task"]["thread_id"])
    assert [message["content"] for message in legacy["messages"]] == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
    ]
    assert legacy["messages"][2]["metadata"]["tools"] == ["bash"]
    assert legacy["project"] == "/tmp/opencode-project"
    assert legacy["model_id"] == "claude-sonnet-4-5"
    projection = manager.thread_store.get(by_title["Projection question"]["thread_id"])
    assert [message["content"] for message in projection["messages"]] == [
        "Projection question",
        "Projection answer",
    ]
    encoded = json.dumps(manager.thread_store.messages)
    assert OPENCODE_SECRET not in encoded
    assert "private@example.com" not in encoded
    events = (tmp_path / "broker" / "events.jsonl").read_text()
    assert OPENCODE_SECRET not in events
    assert "private@example.com" not in events

    second = asyncio.run(manager.run())
    assert second["sessions"]["messages"] == 0
    assert len(manager.thread_store.list()) == 2


def test_opencode_projection_appends_incrementally(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    manager = make_manager(tmp_path, home)

    first = asyncio.run(manager.run())
    assert first["sessions"]["messages"] == 2
    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
        (
            "oc-sm3",
            "oc-projection",
            "user",
            3,
            1797760002000,
            1797760002000,
            json.dumps(
                {
                    "time": {"created": 1797760002000},
                    "text": "Projection follow up",
                }
            ),
        ),
    )
    connection.execute(
        "UPDATE session SET time_updated = ? WHERE id = ?",
        (1797760002000, "oc-projection"),
    )
    connection.commit()
    connection.close()

    second = asyncio.run(manager.run())
    assert second["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "Projection question",
        "Projection answer",
        "Projection follow up",
    ]


def test_opencode_run_budget_resumes_without_duplicates(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home, run_budget_messages=1)

    statuses = []
    for _ in range(4):
        result = asyncio.run(manager.run())
        statuses.append(result["status"])
        if result["status"] == "completed":
            break
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
    ]
    assert statuses[-1] == "completed"
    assert sum(1 for _ in manager.thread_store.get(thread["thread_id"])["messages"]) == 3


def test_opencode_session_cap_is_explicit(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home, max_session_messages=1)

    result = asyncio.run(manager.run())
    assert result["status"] == "completed"
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert len(manager.thread_store.get(thread["thread_id"])["messages"]) == 1
    sessions = manager.sessions()["sessions"]
    assert sessions[0]["truncated"] is True
    assert sessions[0]["complete"] is True
    assert sessions[0]["skipped"] == 2


def test_opencode_malformed_rows_are_counted_and_skipped(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home, malformed=True)
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 3
    assert result["sessions"]["skipped"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert len(manager.thread_store.get(thread["thread_id"])["messages"]) == 3


def test_opencode_db_symlink_is_not_read(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside.db"
    make_opencode_db(tmp_path / "source-home")
    (tmp_path / "source-home" / ".local" / "share" / "opencode" / "opencode.db").replace(outside)
    target = home / ".local" / "share" / "opencode" / "opencode.db"
    target.parent.mkdir(parents=True)
    target.symlink_to(outside)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    by_id = {item["id"]: item for item in inventory["harnesses"]}
    assert by_id["opencode"]["installed"] is True
    assert by_id["opencode"]["session_files"] == 0
    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 0
    assert manager.thread_store.list() == []


def test_opencode_jsonc_config_is_parsed_and_redacted(tmp_path):
    home = tmp_path / "home"
    config = home / ".config" / "opencode" / "opencode.jsonc"
    config.parent.mkdir(parents=True)
    config.write_text(
        """{
  // local MCP server
  "mcp": {
    "local": {
      "type": "local",
      "command": ["npx", "-y", "package", "--api-key", "sk-opencode-credential-secret-98765"],
      "environment": {"API_KEY": "sk-opencode-credential-secret-98765"},
    },
  },
}
"""
    )
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    by_id = {item["id"]: item for item in inventory["harnesses"]}
    assert by_id["opencode"]["config_files"][1]["path"].endswith("opencode.jsonc")
    assert by_id["opencode"]["mcp_servers"][0]["name"] == "local"
    assert by_id["opencode"]["mcp_servers"][0]["env_keys"] == ["API_KEY"]
    assert OPENCODE_SECRET not in json.dumps(inventory)


def test_opencode_credential_tables_are_denied_by_authorizer(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    manager = make_manager(tmp_path, home)

    for table in ("account", "credential", "control_account", "session_share"):
        with pytest.raises(sqlite3.DatabaseError):
            manager._open_session_db(db).execute(f"SELECT * FROM {table}").fetchall()


def test_opencode_schema_fingerprint_is_reported(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    store = next(item for item in inventory["harnesses"] if item["id"] == "opencode")["session_store"]
    assert store["kind"] == "sqlite"
    assert store["user_version"] == 0
    assert store["tables"] == ["message", "part", "session", "session_message"]
    assert len(store["sha256"]) == 64


def test_opencode_dual_write_uses_legacy_once_and_survives_restart(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home, dual_write=True)
    first_manager = make_manager(tmp_path, home)

    first = asyncio.run(first_manager.run())
    assert first["sessions"]["messages"] == 3
    thread = next(item for item in first_manager.thread_store.list() if item["harness_id"] == "opencode")
    thread_id = thread["thread_id"]
    message_ids = [message["message_id"] for message in first_manager.thread_store.get(thread_id)["messages"]]
    assert [message["content"] for message in first_manager.thread_store.get(thread_id)["messages"]] == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
    ]

    second_manager = make_manager(tmp_path, home)
    second = asyncio.run(second_manager.run())
    assert second["sessions"]["messages"] == 0
    assert [message["message_id"] for message in second_manager.thread_store.get(thread_id)["messages"]] == message_ids


def test_opencode_changed_part_is_preserved_as_new_version(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    thread_id = thread["thread_id"]

    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE part SET data = ?, time_updated = ? WHERE id = ?",
        (
            json.dumps({"type": "text", "text": "OpenCode revised answer"}),
            1797760009999,
            "oc-p2",
        ),
    )
    connection.commit()
    connection.close()

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 1
    contents = [message["content"] for message in manager.thread_store.get(thread_id)["messages"]]
    assert contents == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
        "OpenCode revised answer",
    ]


def test_opencode_byte_budget_resumes_without_duplicates(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home, run_budget_bytes=1)

    statuses = []
    for _ in range(4):
        result = asyncio.run(manager.run())
        statuses.append(result["status"])
        if result["status"] == "completed":
            break
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
    ]
    assert statuses[-1] == "completed"


def test_opencode_token_shaped_session_id_is_redaction_stable(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = home / ".local" / "share" / "opencode" / "opencode.db"
    db.parent.mkdir(parents=True)
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE session (
            id text PRIMARY KEY,
            parent_id text,
            title text,
            directory text,
            model text,
            time_created integer,
            time_updated integer
        );
        CREATE TABLE message (
            id text PRIMARY KEY,
            session_id text,
            time_created integer,
            time_updated integer,
            data text
        );
        CREATE TABLE part (
            id text PRIMARY KEY,
            message_id text,
            session_id text,
            time_created integer,
            time_updated integer,
            data text
        );
        CREATE TABLE session_message (
            id text PRIMARY KEY,
            session_id text,
            type text,
            seq integer,
            time_created integer,
            time_updated integer,
            data text
        );
        """
    )
    token_id = "sk-abcdefghijklmnop1234"
    connection.execute(
        "INSERT INTO session VALUES (?,?,?,?,?,?,?)",
        (token_id, None, "Token session", "/tmp/token", "", 1, 2),
    )
    connection.execute(
        "INSERT INTO message VALUES (?,?,?,?,?)",
        ("token-message", token_id, 1, 1, json.dumps({"role": "user"})),
    )
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "token-part",
            "token-message",
            token_id,
            1,
            1,
            json.dumps({"type": "text", "text": "Token-safe question"}),
        ),
    )
    connection.commit()
    connection.close()
    first_manager = make_manager(tmp_path, home)
    first = asyncio.run(first_manager.run())
    assert first["sessions"]["messages"] == 1
    thread = next(item for item in first_manager.thread_store.list() if item["harness_id"] == "opencode")
    message_id = first_manager.thread_store.get(thread["thread_id"])["messages"][0]["message_id"]
    state_text = (tmp_path / "broker" / "imports" / "state.json").read_text()
    journal_text = (tmp_path / "broker" / "events.jsonl").read_text()
    assert token_id not in state_text
    assert token_id not in journal_text

    second_manager = make_manager(tmp_path, home)
    second = asyncio.run(second_manager.run())
    assert second["sessions"]["messages"] == 0
    assert second_manager.thread_store.get(thread["thread_id"])["messages"][0]["message_id"] == message_id


def test_opencode_malformed_part_is_counted_and_skipped(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        ("oc-bad-part", "oc-m2", "oc-legacy", 1797760000003, 1797760000003, "not-json"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 3
    assert result["sessions"]["skipped"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
    ]


def test_opencode_budget_stop_does_not_abandon_unreached_sessions(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, projection=True)
    manager = make_manager(tmp_path, home)

    initial = asyncio.run(manager.run())
    assert initial["status"] == "completed"
    assert initial["sessions"]["messages"] == 5
    legacy_before = next(
        value
        for value in manager.state["files"].values()
        if value.get("source") == "opencode" and value.get("session_id") == "oc-legacy"
    )
    assert legacy_before["complete"] is True

    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE session SET time_updated = ? WHERE id = ?",
        (1797760099999, "oc-projection"),
    )
    for seq, message_id, text in (
        (3, "oc-sm3", "Projection third"),
        (4, "oc-sm4", "Projection fourth"),
    ):
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                message_id,
                "oc-projection",
                "user",
                seq,
                1797760099999 + seq,
                1797760099999 + seq,
                json.dumps(
                    {
                        "time": {"created": 1797760099999 + seq},
                        "text": text,
                    }
                ),
            ),
        )
    connection.commit()
    connection.close()
    manager.run_budget_messages = 1
    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"
    legacy_after = next(
        value
        for value in manager.state["files"].values()
        if value.get("source") == "opencode" and value.get("session_id") == "oc-legacy"
    )
    assert legacy_after["complete"] is True
    assert legacy_after["abandoned"] is False
    assert legacy_after["error"] is None

    manager.run_budget_messages = 10
    second = asyncio.run(manager.run())
    assert second["status"] == "completed"
    assert all(
        value.get("complete") and not value.get("abandoned")
        for value in manager.state["files"].values()
        if value.get("source") == "opencode"
    )


def test_opencode_reread_does_not_inflate_skipped(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home, malformed=True)
    manager = make_manager(tmp_path, home)

    first = asyncio.run(manager.run())
    assert first["sessions"]["skipped"] == 1
    assert manager.sessions()["sessions"][0]["skipped"] == 1

    connection = sqlite3.connect(home / ".local" / "share" / "opencode" / "opencode.db")
    connection.execute(
        "UPDATE session SET time_updated = ? WHERE id = ?",
        (1797760099999, "oc-legacy"),
    )
    connection.commit()
    connection.close()
    second = asyncio.run(manager.run())
    assert second["sessions"]["messages"] == 0
    assert manager.sessions()["sessions"][0]["skipped"] == 1


def test_opencode_corrupt_database_retries_then_abandons(tmp_path):
    home = tmp_path / "home"
    db = home / ".local" / "share" / "opencode" / "opencode.db"
    db.parent.mkdir(parents=True)
    db.write_text("not a sqlite database")
    manager = make_manager(tmp_path, home)

    for _ in range(MAX_IMPORT_FILE_RETRIES):
        result = asyncio.run(manager.run())
        key = manager._database_sentinel_key(next(spec for spec in manager.specs() if spec.id == "opencode"))
        record = manager.state["files"][key]
        if record.get("abandoned"):
            break
        record["retry_after_ms"] = 0
    assert result["sessions"]["abandoned_files"] == 1
    assert record["abandoned"] is True
    assert record["retry_count"] == MAX_IMPORT_FILE_RETRIES
    assert record["complete"] is False

    stable = asyncio.run(manager.run())
    assert stable["sessions"]["abandoned_files"] == 0
    assert manager.state["files"][key]["retry_count"] == MAX_IMPORT_FILE_RETRIES


def test_opencode_projection_empty_assistant_is_user_only(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE session_message SET data = ? WHERE id = ?",
        (
            json.dumps(
                {
                    "time": {"created": 1797760000012},
                    "content": [],
                    "finish": "error",
                }
            ),
            "oc-sm2",
        ),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "Projection question"
    ]


def test_opencode_schema_drift_is_retried_and_abandoned(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute("DROP TABLE part")
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "opencode")
    key = manager._database_sentinel_key(spec)

    for _ in range(MAX_IMPORT_FILE_RETRIES):
        result = asyncio.run(manager.run())
        record = manager.state["files"][key]
        if record.get("abandoned"):
            break
        record["retry_after_ms"] = 0
    assert result["sessions"]["abandoned_files"] == 1
    assert record["abandoned"] is True
    assert record["retry_count"] == MAX_IMPORT_FILE_RETRIES
    assert "part table is missing" in record["error"]


def test_opencode_legacy_schema_without_projection_table_is_supported(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute("DROP TABLE session_message")
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 3
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert len(manager.thread_store.get(thread["thread_id"])["messages"]) == 3


def test_opencode_negative_timestamps_are_clamped_and_restart_safe(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = home / ".local" / "share" / "opencode" / "opencode.db"
    db.parent.mkdir(parents=True)
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE session (
            id text PRIMARY KEY,
            parent_id text,
            title text,
            directory text,
            model text,
            time_created integer,
            time_updated integer
        );
        CREATE TABLE message (
            id text PRIMARY KEY,
            session_id text,
            time_created integer,
            time_updated integer,
            data text
        );
        CREATE TABLE part (
            id text PRIMARY KEY,
            message_id text,
            session_id text,
            time_created integer,
            time_updated integer,
            data text
        );
        CREATE TABLE session_message (
            id text PRIMARY KEY,
            session_id text,
            type text,
            seq integer,
            time_created integer,
            time_updated integer,
            data text
        );
        """
    )
    connection.execute(
        "INSERT INTO session VALUES (?,?,?,?,?,?,?)",
        ("oc-negative", None, "Negative", "/tmp/negative", "", -3000, -2000),
    )
    connection.execute(
        "INSERT INTO message VALUES (?,?,?,?,?)",
        (
            "oc-negative-m1",
            "oc-negative",
            -1000,
            -1000,
            json.dumps({"role": "user", "time": {"created": -1000}}),
        ),
    )
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "oc-negative-p1",
            "oc-negative-m1",
            "oc-negative",
            -1000,
            -1000,
            json.dumps({"type": "text", "text": "Before epoch"}),
        ),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 1
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert record["source_ts"] == 0
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert thread["created_at_ms"] == 0

    restarted = make_manager(tmp_path, home)
    assert restarted.state_error is None
    again = asyncio.run(restarted.run())
    assert again["sessions"]["messages"] == 0


def test_opencode_malformed_row_budget_resume_does_not_inflate_skipped(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home, malformed=True)
    manager = make_manager(tmp_path, home, run_budget_messages=1)

    observed = []
    for _ in range(5):
        result = asyncio.run(manager.run())
        observed.append(manager.sessions()["sessions"][0]["skipped"])
        if result["status"] == "completed":
            break
    assert observed == sorted(observed)
    assert observed[-1] == 1
    assert result["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert len(manager.thread_store.get(thread["thread_id"])["messages"]) == 3


def test_session_discovery_does_not_walk_symlinked_root_outside_home(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside"
    sessions = outside / "sessions" / "2026"
    sessions.mkdir(parents=True)
    (sessions / "rollout-outside.jsonl").write_text("{}\n")
    (home / ".codex").symlink_to(outside, target_is_directory=True)
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "codex")

    assert manager._session_files(spec) == []
    assert manager._last_session_scan_complete["codex"] is True
    result = asyncio.run(manager.run(harness_ids=["codex"]))
    assert result["status"] == "completed"
    assert result["has_more"] is False
    assert result["pending_harnesses"] == []
    assert result["sessions"]["messages"] == 0
    assert manager.status()["has_more"] is False
    assert manager.thread_store.list() == []


def test_symlinked_session_directory_is_skipped_without_continuation(tmp_path):
    home = tmp_path / "home"
    sessions = home / ".codex" / "sessions" / "2026"
    sessions.mkdir(parents=True)
    write_jsonl(
        sessions / "rollout-safe.jsonl",
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "safe", "cwd": "/tmp/project"},
            },
            codex_record("safe-message", "user", "Safe", "2026-01-01T00:00:01Z"),
        ],
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    (sessions / "linked").symlink_to(outside, target_is_directory=True)
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "codex")

    assert len(manager._session_files(spec)) == 1
    assert manager._last_session_scan_complete["codex"] is True
    result = asyncio.run(manager.run(harness_ids=["codex"]))
    assert result["status"] == "completed"
    assert result["has_more"] is False
    assert result["pending_harnesses"] == []
    assert result["sessions"]["messages"] == 1
    assert manager.status()["has_more"] is False


def test_opencode_byte_budget_uses_utf8_bytes(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE part SET data = ? WHERE id = ?",
        (json.dumps({"type": "text", "text": "é" * 1_000_000}), "oc-p1"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    batch = manager._opencode_message_batch(db, "oc-legacy", 0, max_bytes=2_100_000, max_messages=10)
    assert batch["bytes"] > 2_000_000
    assert len(batch["messages"]) == 1
    assert batch["budget_stopped"] is True


def test_conflict_identity_survives_insertion_before_duplicate_ids(tmp_path):
    home = tmp_path / "home"
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-dup.jsonl"
    path.parent.mkdir(parents=True)
    meta = {
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {
            "session_id": "dup-session",
            "cwd": "/tmp/project",
            "timestamp": "2026-01-01T00:00:00Z",
        },
    }
    first = codex_record("dup", "user", "First version", "2026-01-01T00:00:01Z")
    second = codex_record("dup", "assistant", "Second version", "2026-01-01T00:00:02Z")
    write_jsonl(path, [meta, first, second])
    manager = make_manager(tmp_path, home)

    initial = asyncio.run(manager.run())
    assert initial["sessions"]["messages"] == 2
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "First version",
        "Second version",
    ]

    inserted = codex_record("other", "user", "Inserted", "2026-01-01T00:00:00Z")
    write_jsonl(path, [meta, inserted, first, second])
    rerun = asyncio.run(manager.run())
    assert rerun["sessions"]["messages"] == 1
    assert [message["content"] for message in manager.thread_store.get(thread["thread_id"])["messages"]] == [
        "First version",
        "Second version",
        "Inserted",
    ]


def test_claude_zero_timestamp_is_not_replaced_by_later_record(tmp_path):
    home = tmp_path / "home"
    path = home / ".claude" / "projects" / "-tmp-project" / "zero.jsonl"
    path.parent.mkdir(parents=True)
    records = [
        {
            "type": "user",
            "sessionId": "zero-session",
            "cwd": "/tmp/project",
            "uuid": "zero-1",
            "timestamp": "1960-01-01T00:00:00Z",
            "message": {"role": "user", "content": [{"type": "text", "text": "Zero"}]},
        },
        {
            "type": "assistant",
            "sessionId": "zero-session",
            "cwd": "/tmp/project",
            "uuid": "zero-2",
            "timestamp": "2026-01-01T00:00:00Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Later"}],
            },
        },
    ]
    write_jsonl(path, records)
    os.utime(path, (0, 0))
    manager = make_manager(tmp_path, home)

    metadata, _ = manager._claude_metadata(path)
    assert metadata["timestamp"] == 0
    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 2
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "claude-code")
    assert thread["created_at_ms"] == 0


def test_discovery_reports_known_sessions_and_settings_truncation(tmp_path):
    home = tmp_path / "home"
    cache = home / ".gemini" / "antigravity-cli" / "cache"
    cache.mkdir(parents=True)
    (cache / "last_conversations.json").write_text(
        json.dumps({f"/workspace/{index}": f"conversation-{index}" for index in range(21)})
    )
    (home / ".gemini" / "settings.json").write_text(
        json.dumps(
            {
                "blob": "x" * 5000,
                "items": [f"item-{index}-" + "y" * 100 for index in range(100)],
            }
        )
    )
    config = home / ".gemini" / "config" / "mcp_config.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}" + " " * (1024 * 1024))
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    antigravity = next(item for item in inventory["harnesses"] if item["id"] == "antigravity")
    assert antigravity["known_sessions_truncated"] is True
    assert len(antigravity["known_sessions"]) == 20
    assert antigravity["settings"][".gemini/settings.json"]["truncated"] is True
    config_entry = next(item for item in antigravity["config_files"] if item["path"].endswith("mcp_config.json"))
    assert config_entry["skipped"] == "larger than 1 MiB"


def test_skill_read_is_bounded_to_512_kib(tmp_path):
    home = tmp_path / "home"
    skill = home / ".codex" / "skills" / "large" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    body = "---\nname: large\ndescription: Large skill\n---\n" + "x" * 600_000
    skill.write_text(body)
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    codex = next(item for item in inventory["harnesses"] if item["id"] == "codex")
    entry = next(item for item in codex["skills"] if item["name"] == "large")
    expected = hashlib.sha256(skill.read_bytes()[: 512 * 1024]).hexdigest()
    assert entry["sha256"] == expected


def test_session_scan_cap_is_not_a_file_truncation_warning(tmp_path, monkeypatch):
    home = tmp_path / "home"
    sessions = home / ".codex" / "sessions" / "2026"
    sessions.mkdir(parents=True)
    for index in range(3):
        (sessions / f"note-{index}.txt").write_text("not a session")
    monkeypatch.setattr(imports_module, "MAX_SESSION_SCAN_ENTRIES", 2)
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "codex")

    assert manager._session_files(spec) == []
    assert manager._last_session_scan_complete["codex"] is False
    assert manager._last_session_scan_truncated["codex"] is False
    result = asyncio.run(manager.run(harness_ids=["codex"]))
    assert result["has_more"] is False
    assert result["sessions"]["session_files_truncated"] is False
    assert result["sessions"]["session_scan_truncated"] is True


def test_opencode_null_and_non_monotonic_timestamps_still_import_new_rows(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = NULL WHERE id = ?", ("oc-legacy",))
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    first = asyncio.run(manager.run())
    assert first["sessions"]["messages"] == 3

    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO message VALUES (?,?,?,?,?)",
        (
            "oc-old-time",
            "oc-legacy",
            1,
            1,
            json.dumps({"role": "user", "time": {"created": 1}}),
        ),
    )
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "oc-old-time-part",
            "oc-old-time",
            "oc-legacy",
            1,
            1,
            json.dumps({"type": "text", "text": "Older timestamp"}),
        ),
    )
    connection.commit()
    connection.close()

    second = asyncio.run(manager.run())
    assert second["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert (
        manager.thread_store.get(thread["thread_id"], message_limit=10)["messages"][-1]["content"] == "Older timestamp"
    )


def test_opencode_part_skip_count_preserves_each_bad_part(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    for index in range(3):
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                f"oc-bad-part-{index}",
                "oc-m2",
                "oc-legacy",
                1797760000100 + index,
                1797760000100 + index,
                "not-json",
            ),
        )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 3
    assert result["sessions"]["skipped"] == 3
    assert manager.sessions()["sessions"][0]["skipped"] == 3


def test_opencode_abandoned_database_does_not_report_pending(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute("DROP TABLE part")
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "opencode")
    key = manager._database_sentinel_key(spec)
    result = None
    for _ in range(MAX_IMPORT_FILE_RETRIES):
        result = asyncio.run(manager.run(harness_ids=["opencode"]))
        record = manager.state["files"][key]
        if record.get("abandoned"):
            break
        record["retry_after_ms"] = 0
    assert result is not None
    assert result["status"] == "completed"
    assert result["has_more"] is False
    assert "opencode" not in result["pending_harnesses"]
    assert record["abandoned"] is True

    connection = sqlite3.connect(db)
    connection.execute(
        """
        CREATE TABLE part (
            id text PRIMARY KEY,
            message_id text,
            session_id text,
            time_created integer,
            time_updated integer,
            data text
        )
        """
    )
    connection.commit()
    connection.close()
    assert manager._sqlite_pending(spec) is False
    result = asyncio.run(manager.run(harness_ids=["codex"]))
    assert "opencode" not in result["pending_harnesses"]


def test_opencode_reimport_after_cap_increase_restores_history(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home, max_session_messages=1)

    first = asyncio.run(manager.run())
    assert first["sessions"]["messages"] == 1
    assert manager.sessions()["sessions"][0]["truncated"] is True

    manager.max_session_messages = 100
    second = asyncio.run(manager.run(reimport=True))
    assert second["sessions"]["messages"] == 2
    session = manager.sessions()["sessions"][0]
    assert session["truncated"] is False
    assert session["complete"] is True
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert len(manager.thread_store.messages[thread["thread_id"]]) == 3


def test_opencode_byte_budget_stops_before_next_session(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, projection=True)
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message WHERE id = 'oc-sm2'")
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, run_budget_bytes=1)

    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"
    assert first["sessions"]["messages"] == 1
    assert len(manager.thread_store.list()) == 1

    second = asyncio.run(manager.run())
    assert second["sessions"]["messages"] == 1
    assert len(manager.thread_store.list()) == 2


def test_opencode_same_cap_reimport_does_not_count_imported_as_skipped(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home, max_session_messages=1)

    first = asyncio.run(manager.run())
    assert first["sessions"]["messages"] == 1
    assert manager.sessions()["sessions"][0]["skipped"] == 2

    second = asyncio.run(manager.run(reimport=True))
    assert second["sessions"]["messages"] == 0
    assert manager.sessions()["sessions"][0]["skipped"] == 2


def test_opencode_abandoned_database_ignores_checkpointed_children(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, projection=True)
    original = db.read_bytes()
    manager = make_manager(tmp_path, home, run_budget_messages=1)

    checkpoint = asyncio.run(manager.run())
    assert checkpoint["status"] == "checkpointed"
    assert any(
        value.get("source") == "opencode" and not value.get("complete") for value in manager.state["files"].values()
    )

    db.write_text("not a sqlite database")
    spec = next(spec for spec in manager.specs() if spec.id == "opencode")
    key = manager._database_sentinel_key(spec)
    result = None
    for _ in range(MAX_IMPORT_FILE_RETRIES):
        result = asyncio.run(manager.run())
        record = manager.state["files"][key]
        if record.get("abandoned"):
            break
        record["retry_after_ms"] = 0
    assert result is not None
    assert result["status"] == "completed"
    assert result["has_more"] is False
    assert "opencode" not in result["pending_harnesses"]
    assert manager.status()["has_more"] is False

    child = next(
        value
        for value in manager.state["files"].values()
        if value.get("source") == "opencode" and value.get("session_id") != "__database__"
    )
    child["error"] = "child failure must not outlive its database"
    child["retry_after_ms"] = 4_000_000_000_000
    manager._save_state()
    status = manager.status()
    assert status["pending_files_total"] == 0
    assert status["abandoned_files_total"] == 1
    assert status["abandoned_files"][0]["path"] == str(db)
    assert status["next_retry_at_ms"] is None
    assert status["has_more"] is False

    db.write_bytes(original)
    manager.run_budget_messages = 10
    recovered = asyncio.run(manager.run(harness_ids=["opencode"], reimport=True))
    assert recovered["sessions"]["messages"] > 0
    assert "opencode" not in recovered["pending_harnesses"]


def test_jsonl_cap_eviction_does_not_leave_phantom_pending(tmp_path, monkeypatch):
    home = tmp_path / "home"
    sessions = home / ".codex" / "sessions" / "2026" / "01" / "01"
    sessions.mkdir(parents=True)
    first = sessions / "rollout-first.jsonl"
    second = sessions / "rollout-second.jsonl"
    write_jsonl(
        first,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "first", "cwd": "/tmp/project"},
            },
            codex_record("first-1", "user", "First one", "2026-01-01T00:00:01Z"),
            codex_record("first-2", "assistant", "First two", "2026-01-01T00:00:02Z"),
        ],
    )
    write_jsonl(
        second,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "second", "cwd": "/tmp/project"},
            },
            codex_record("second-1", "user", "Second one", "2026-01-01T00:00:01Z"),
        ],
    )
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    asyncio.run(manager.run(harness_ids=["codex"]))
    evicted_key = f"codex:{first}"
    manager.state["files"][evicted_key]["error"] = "evicted failure"
    manager.state["files"][evicted_key]["retry_after_ms"] = 4_000_000_000_000
    manager._save_state()

    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    os.utime(second, (2_000_000_000, 2_000_000_000))
    result = asyncio.run(manager.run(harness_ids=["codex"]))
    assert result["status"] == "completed"
    assert result["sessions"]["messages"] == 0
    assert "codex" not in result["pending_harnesses"]
    assert manager.state["files"][evicted_key]["scan_excluded"] is True
    status = manager.status()
    assert status["pending_files_total"] == 0
    assert status["abandoned_files_total"] == 0
    assert status["next_retry_at_ms"] is None
    assert status["has_more"] is False


def test_evicted_archive_alias_does_not_create_phantom_pending(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    active = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-alias.jsonl"
    archive = home / ".codex" / "archived_sessions" / "2026" / "01" / "01" / "rollout-alias.jsonl"
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "alias", "session_id": "alias", "cwd": "/tmp/project"},
        },
        codex_record("alias-1", "user", "Alias question", "2026-01-01T00:00:01Z"),
    ]
    write_jsonl(active, records)
    write_jsonl(archive, records)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run(harness_ids=["codex"]))

    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    os.utime(active, (2_000_000_000, 2_000_000_000))
    os.utime(archive, (1_000_000_000, 1_000_000_000))
    asyncio.run(manager.run(harness_ids=["codex"]))
    archive_record = manager.state["files"][f"codex:{archive}"]
    assert archive_record["scan_excluded"] is True

    write_jsonl(
        archive,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "divergent", "session_id": "divergent", "cwd": "/tmp/project"},
            },
            codex_record("divergent-1", "user", "Divergent", "2026-01-01T00:00:01Z"),
        ],
    )
    append_jsonl(
        active,
        [codex_record("alias-2", "assistant", "Alias answer", "2026-01-01T00:00:02Z")],
    )
    os.utime(active, (3_000_000_000, 3_000_000_000))
    result = asyncio.run(manager.run(harness_ids=["codex"]))

    assert result["status"] == "completed"
    assert result["has_more"] is False
    assert result["pending_harnesses"] == []
    assert manager.status()["pending_files_total"] == 0
    assert manager.status()["has_more"] is False


def test_opencode_cap_eviction_does_not_leave_phantom_pending(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home, projection=True)
    manager = make_manager(tmp_path, home, run_budget_messages=10)
    asyncio.run(manager.run())
    spec = next(spec for spec in manager.specs() if spec.id == "opencode")
    evicted_key = manager._db_session_key(spec, "oc-legacy")
    manager.state["files"][evicted_key]["error"] = "evicted failure"
    manager.state["files"][evicted_key]["retry_after_ms"] = 4_000_000_000_000
    manager._save_state()

    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    result = asyncio.run(manager.run())
    assert result["status"] == "completed"
    assert "opencode" not in result["pending_harnesses"]
    assert manager.state["files"][evicted_key]["scan_excluded"] is True
    status = manager.status()
    assert status["pending_files_total"] == 0
    assert status["abandoned_files_total"] == 0
    assert status["next_retry_at_ms"] is None
    assert status["has_more"] is False


@pytest.mark.asyncio
async def test_purge_does_not_restore_scan_excluded_abandoned_count(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    for index in range(2):
        path = home / ".codex" / "sessions" / "2026" / "01" / "01" / f"rollout-purge-cap-{index}.jsonl"
        write_jsonl(
            path,
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": f"purge-cap-{index}", "session_id": f"purge-cap-{index}"},
                },
                codex_record(f"purge-cap-{index}-message", "user", "message", "2026-01-01T00:00:01Z"),
            ],
        )
        os.utime(path, (index + 1, index + 1))
    manager = make_manager(tmp_path, home)
    await manager.run(harness_ids=["codex"])
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    await manager.run(harness_ids=["codex"])
    evicted = next(value for value in manager.state["files"].values() if value.get("scan_excluded"))
    evicted["abandoned"] = True
    evicted["complete"] = False
    manager._save_state()
    assert manager.status()["abandoned_files_total"] == 0

    await manager.purge(["claude-code"])

    assert manager.status()["last_run"]["sessions"]["abandoned_files"] == 0


def test_claude_database_named_session_does_not_suppress_other_pending(tmp_path):
    home = bare_codex_home(tmp_path)
    claude = home / ".claude" / "projects"
    write_jsonl(
        claude / "__database__.jsonl",
        [claude_record("database-named", "user", "Database named", "2026-01-01T00:00:01Z")],
    )
    with (claude / "__database__.jsonl").open("a") as handle:
        handle.write('{"partial":')
    write_jsonl(
        claude / "other.jsonl",
        [claude_record("other", "user", "Other pending", "2026-01-01T00:00:02Z")],
    )
    os.utime(claude / "__database__.jsonl", (2_000_000_000, 2_000_000_000))
    os.utime(claude / "other.jsonl", (1_000_000_000, 1_000_000_000))
    manager = make_manager(tmp_path, home, run_budget_messages=1, incomplete_grace_ms=60_000)
    asyncio.run(manager.run(harness_ids=["claude-code"]))
    record = manager.state["files"][f"claude-code:{claude / '__database__.jsonl'}"]
    assert record["session_id"] == "__database__"
    record["abandoned"] = True
    record["complete"] = False
    manager._save_state()

    result = asyncio.run(manager.run(harness_ids=["codex"]))

    assert result["has_more"] is True
    assert "claude-code" in result["pending_harnesses"]
    assert manager.status()["has_more"] is True


def test_opencode_deeply_nested_part_is_skipped_without_failing_run(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE part SET data = ? WHERE id = ?",
        ("[" * 100_000 + "0" + "]" * 100_000, "oc-p2"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())

    assert result["status"] == "completed"
    assert result["sessions"]["messages"] == 2
    assert result["sessions"]["skipped"] == 1
    assert manager.state["last_run"]["status"] == "completed"


def test_claude_mcp_valid_server_after_50_invalid_entries_is_discovered(tmp_path):
    home = bare_codex_home(tmp_path)
    servers = {f"bad-{index}": "invalid" for index in range(50)}
    servers["good"] = {"command": "run"}
    (home / ".claude.json").write_text(json.dumps({"mcpServers": servers}))
    manager = make_manager(tmp_path, home)

    inventory = manager.discover()
    claude = next(item for item in inventory["harnesses"] if item["id"] == "claude-code")

    assert [server["name"] for server in claude["mcp_servers"]] == ["good"]
    assert claude["mcp_servers_truncated"] is False


@pytest.mark.asyncio
async def test_zero_budget_status_settles_when_all_harnesses_are_disabled(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_bytes=0)
    await manager.run()
    for spec in manager.specs():
        manager.set_harness_enabled(spec.id, False)

    status = manager.status()

    assert status["has_more"] is False
    assert status["state"] == "completed"


def test_zero_session_file_cap_does_not_index_empty_heap(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-zero-cap.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"session_id": "zero-cap", "cwd": "/tmp/project"},
            },
            codex_record("zero-cap-message", "user", "Zero cap", "2026-01-01T00:00:01Z"),
        ],
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 0)
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "codex")

    assert manager._session_files(spec) == []
    assert manager._last_session_scan_truncated["codex"] is True


def test_file_symlink_is_not_authoritative_deletion_evidence(tmp_path):
    home = bare_codex_home(tmp_path)
    path = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-symlink.jsonl"
    write_jsonl(
        path,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "symlink", "session_id": "symlink", "cwd": "/tmp/project"},
            },
            codex_record("symlink-message", "user", "Symlink", "2026-01-01T00:00:01Z"),
        ],
    )
    with path.open("a") as handle:
        handle.write('{"partial":')
    manager = make_manager(tmp_path, home, incomplete_grace_ms=60_000)
    asyncio.run(manager.run(harness_ids=["codex"]))
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n")
    path.unlink()
    path.symlink_to(outside)

    result = asyncio.run(manager.run(harness_ids=["codex"]))

    assert result["status"] == "completed"
    assert result["has_more"] is False
    assert manager._last_session_scan_security_excluded["codex"] is True
    record = manager.state["files"][f"codex:{path}"]
    assert record["scan_excluded"] is True
    assert record["abandoned"] is False
    status = manager.status()
    assert status["pending_files_total"] == 0
    assert status["abandoned_files_total"] == 0


def test_security_excluded_scan_does_not_resurrect_evicted_records(tmp_path, monkeypatch):
    home = bare_codex_home(tmp_path)
    sessions = home / ".codex" / "sessions" / "2026" / "01" / "01"
    first = sessions / "rollout-first.jsonl"
    second = sessions / "rollout-second.jsonl"
    for path, session_id in ((first, "first"), (second, "second")):
        write_jsonl(
            path,
            [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": session_id, "session_id": session_id, "cwd": "/tmp/project"},
                },
                codex_record(f"{session_id}-message", "user", session_id, "2026-01-01T00:00:01Z"),
            ],
        )
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run(harness_ids=["codex"]))
    monkeypatch.setattr(imports_module, "MAX_SESSION_FILES", 1)
    os.utime(second, (2_000_000_000, 2_000_000_000))
    os.utime(first, (1_000_000_000, 1_000_000_000))
    asyncio.run(manager.run(harness_ids=["codex"]))
    evicted = manager.state["files"][f"codex:{first}"]
    assert evicted["scan_excluded"] is True
    evicted["error"] = "evicted"
    manager._save_state()

    outside = tmp_path / "outside-sessions"
    outside.mkdir()
    os.rename(sessions, tmp_path / "saved-sessions")
    sessions.symlink_to(outside, target_is_directory=True)
    result = asyncio.run(manager.run(harness_ids=["codex"]))

    assert result["status"] == "completed"
    assert result["has_more"] is False
    assert manager.state["files"][f"codex:{first}"]["scan_excluded"] is True
    assert manager.state["files"][f"codex:{first}"]["abandoned"] is False
    status = manager.status()
    assert status["pending_files_total"] == 0
    assert status["abandoned_files_total"] == 0


def test_session_scan_cap_counts_directories_and_stops_cleanly(tmp_path, monkeypatch):
    home = tmp_path / "home"
    sessions = home / ".codex" / "sessions"
    for index in range(5):
        (sessions / f"dir-{index}").mkdir(parents=True)
    monkeypatch.setattr(imports_module, "MAX_SESSION_SCAN_ENTRIES", 2)
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "codex")

    assert manager._session_files(spec) == []
    assert manager._last_session_scan_limited["codex"] is True
    assert manager._last_session_scan_complete["codex"] is False
    first = asyncio.run(manager.run(harness_ids=["codex"]))
    assert first["status"] == "completed"
    assert first["has_more"] is False
    assert first["sessions"]["session_scan_truncated"] is True
    second = asyncio.run(manager.run(harness_ids=["codex"]))
    assert second["status"] == "completed"
    assert second["sessions"]["session_scan_truncated"] is True


def test_opencode_part_row_cap_bounds_metadata_and_counts_skipped(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    for index in range(4):
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                f"oc-capped-part-{index}",
                "oc-m2",
                "oc-legacy",
                1797760002000 + index,
                1797760002000 + index,
                json.dumps({"type": "text", "text": f"capped-{index}"}),
            ),
        )
    connection.commit()
    connection.close()
    monkeypatch.setattr(imports_module, "MAX_OPENCODE_PART_ROWS", 3)
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())

    assert result["sessions"]["messages"] == 3
    assert result["sessions"]["skipped"] == 2
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    message = manager.thread_store.get(thread["thread_id"], message_limit=10)["messages"][1]
    assert "OpenCode answer" in message["content"]
    assert "capped-0" in message["content"]
    assert "capped-1" in message["content"]
    assert "capped-2" not in message["content"]
    assert manager.sessions()["sessions"][0]["skipped"] == 2


def test_opencode_real_database_named_session_does_not_collide_with_sentinel(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET id = ? WHERE id = ?", ("__database__", "oc-projection"))
    connection.execute(
        "UPDATE session_message SET session_id = ? WHERE session_id = ?",
        ("__database__", "oc-projection"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "opencode")

    result = asyncio.run(manager.run())

    assert result["status"] == "completed"
    assert result["sessions"]["messages"] == 2
    assert manager._database_sentinel_key(spec) not in manager.state["files"]
    real_key = manager._db_session_key(spec, "__database__")
    assert real_key in manager.state["files"]
    assert manager.state["files"][real_key]["session_id"] == "__database__"


def test_opencode_real_database_titled_session_does_not_migrate_to_sentinel(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE session SET id = ?, title = ?, directory = ?, model = ? WHERE id = ?",
        ("__database__", "OpenCode database", "", "", "oc-projection"),
    )
    connection.execute(
        "UPDATE session_message SET session_id = ? WHERE session_id = ?",
        ("__database__", "oc-projection"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "opencode")

    first = asyncio.run(manager.run())
    second = asyncio.run(manager.run())

    assert first["sessions"]["messages"] == 2
    assert second["sessions"]["messages"] == 0
    assert manager._database_sentinel_key(spec) not in manager.state["files"]
    assert manager._db_session_key(spec, "__database__") in manager.state["files"]


def test_opencode_empty_database_named_session_does_not_migrate_to_sentinel(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE session SET id = ?, title = ?, directory = ?, model = ? WHERE id = ?",
        ("__database__", "OpenCode database", "", "", "oc-projection"),
    )
    connection.execute("DELETE FROM session_message WHERE session_id = ?", ("oc-projection",))
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    spec = next(spec for spec in manager.specs() if spec.id == "opencode")

    first = asyncio.run(manager.run())
    second = asyncio.run(manager.run())

    assert first["status"] == "completed"
    assert second["status"] == "completed"
    assert second["has_more"] is False
    assert manager._database_sentinel_key(spec) not in manager.state["files"]
    assert manager._db_session_key(spec, "__database__") in manager.state["files"]


def test_opencode_cap_revision_change_counts_unread_from_zero(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    manager = make_manager(tmp_path, home, max_session_messages=1)
    first = asyncio.run(manager.run())
    assert first["sessions"]["skipped"] == 2
    assert manager.sessions()["sessions"][0]["offset"] == 3

    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO message VALUES (?,?,?,?,?)",
        (
            "oc-m4",
            "oc-legacy",
            1797760004000,
            1797760004000,
            json.dumps({"role": "assistant", "time": {"created": 1797760004000}}),
        ),
    )
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "oc-p4",
            "oc-m4",
            "oc-legacy",
            1797760004000,
            1797760004000,
            json.dumps({"type": "text", "text": "Fourth"}),
        ),
    )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760004000, "oc-legacy"))
    connection.commit()
    connection.close()

    second = asyncio.run(manager.run())

    assert second["status"] == "completed"
    assert manager.sessions()["sessions"][0]["skipped"] == 3


def test_opencode_legacy_to_projection_migration_does_not_duplicate(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)

    first = asyncio.run(manager.run())
    assert first["sessions"]["messages"] == 3
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()

    second = asyncio.run(manager.run())

    assert second["status"] == "completed"
    assert second["sessions"]["messages"] == 0
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]] == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
    ]


def test_opencode_cap_revision_append_preserves_part_level_skips(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "oc-bad-extra",
            "oc-m1",
            "oc-legacy",
            1797760000001,
            1797760000001,
            "not-json",
        ),
    )
    connection.execute(
        "UPDATE part SET data = ? WHERE id = ?",
        ("not-json", "oc-p1"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, max_session_messages=1)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    baseline = manager.sessions()["sessions"][0]["skipped"]
    assert baseline == 3

    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO message VALUES (?,?,?,?,?)",
        (
            "oc-m4",
            "oc-legacy",
            1797760004000,
            1797760004000,
            json.dumps({"role": "assistant", "time": {"created": 1797760004000}}),
        ),
    )
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "oc-p4",
            "oc-m4",
            "oc-legacy",
            1797760004000,
            1797760004000,
            json.dumps({"type": "text", "text": "Fourth"}),
        ),
    )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760004000, "oc-legacy"))
    connection.commit()
    connection.close()

    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break

    assert manager.sessions()["sessions"][0]["skipped"] == baseline + 1


def test_opencode_cap_paths_agree_for_empty_first_row(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message")
    rows = [
        ("sm-u1", "user", 1, {"time": {"created": 1797760000001}, "text": "One"}),
        ("sm-empty", "assistant", 2, {"time": {"created": 1797760000002}, "content": []}),
        ("sm-u2", "user", 3, {"time": {"created": 1797760000003}, "text": "Two"}),
    ]
    for row_id, kind, seq, payload in rows:
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                row_id,
                "oc-projection",
                kind,
                seq,
                1797760000000 + seq,
                1797760000000 + seq,
                json.dumps(payload),
            ),
        )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760000003, "oc-projection"))
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, max_session_messages=1)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    first_skipped = manager.sessions()["sessions"][0]["skipped"]

    asyncio.run(manager.run(reimport=True))

    assert first_skipped == 1
    assert manager.sessions()["sessions"][0]["skipped"] == first_skipped


def test_opencode_cap_paths_agree_with_invalid_part(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        ("oc-bad-extra", "oc-m2", "oc-legacy", 1797760000002, 1797760000002, "not-json"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, max_session_messages=1)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    first_skipped = manager.sessions()["sessions"][0]["skipped"]

    asyncio.run(manager.run(reimport=True))

    assert manager.sessions()["sessions"][0]["skipped"] == first_skipped


def test_opencode_cap_scan_charges_read_budget(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home, max_session_messages=0, run_budget_bytes=1)
    calls = 0

    def fake_batch(path, session_id, offset, max_bytes, max_messages):
        nonlocal calls
        calls += 1
        return {
            "messages": [],
            "next_offset": offset + 1,
            "total": 2,
            "skipped": 0,
            "skipped_offsets": [],
            "part_skipped_counts": {},
            "bytes": 2,
            "complete": False,
            "budget_stopped": False,
            "source": "legacy",
        }

    monkeypatch.setattr(manager, "_opencode_message_batch", fake_batch)
    result = asyncio.run(manager.run())

    assert calls == 1
    assert result["status"] == "checkpointed"
    assert result["has_more"] is True
    assert manager._run_read_bytes == 2


def test_opencode_cap_scan_2001_rows_skips_2000_under_default_and_byte_budgets(tmp_path):
    def run_case(name, budget):
        case_root = tmp_path / name
        case_root.mkdir()
        home = case_root / "home"
        home.mkdir()
        db = make_opencode_db(home, legacy=False)
        _insert_projection_rows(
            db,
            "oc-legacy",
            [(f"cap-{index}", "user", index + 1, f"row {index}") for index in range(2001)],
        )
        manager = make_manager(case_root, home, max_session_messages=1, run_budget_bytes=budget)
        offsets = []
        for _ in range(10):
            result = asyncio.run(manager.run())
            record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
            offsets.append(int(record["scan_offset"]))
            if not result["has_more"]:
                break
        assert result["status"] == "completed"
        assert record["complete"] is True
        assert record["scan_importable"] == 2001
        assert record["skipped"] == 2000
        return offsets

    default_offsets = run_case("default-budget", None)
    byte_offsets = run_case("one-byte-budget", 1)

    assert default_offsets[-1] == 0
    assert byte_offsets[-1] == 2001
    assert len(byte_offsets) > 1
    assert byte_offsets == sorted(set(byte_offsets))


def test_opencode_cap_reimport_is_idempotent_with_part_skips(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        ("oc-bad-extra", "oc-m1", "oc-legacy", 1797760000001, 1797760000001, "not-json"),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, max_session_messages=1)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    baseline = manager.sessions()["sessions"][0]["skipped"]

    asyncio.run(manager.run(reimport=True))

    assert manager.sessions()["sessions"][0]["skipped"] == baseline


def test_opencode_cap_reimport_is_idempotent_with_empty_rows(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message")
    rows = [
        ("sm-empty", "assistant", 1, {"time": {"created": 1797760000001}, "content": []}),
        ("sm-u1", "user", 2, {"time": {"created": 1797760000002}, "text": "One"}),
        ("sm-u2", "user", 3, {"time": {"created": 1797760000003}, "text": "Two"}),
    ]
    for row_id, kind, seq, payload in rows:
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                row_id,
                "oc-projection",
                kind,
                seq,
                1797760000000 + seq,
                1797760000000 + seq,
                json.dumps(payload),
            ),
        )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760000003, "oc-projection"))
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, max_session_messages=1)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    baseline = manager.sessions()["sessions"][0]["skipped"]

    asyncio.run(manager.run(reimport=True))

    assert manager.sessions()["sessions"][0]["skipped"] == baseline


def test_opencode_cap_revision_append_with_empty_rows_increases_by_one(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False, projection=True)
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message")
    rows = [
        ("sm-u1", "user", 1, {"time": {"created": 1797760000001}, "text": "One"}),
        ("sm-empty", "assistant", 2, {"time": {"created": 1797760000002}, "content": []}),
        ("sm-u2", "user", 3, {"time": {"created": 1797760000003}, "text": "Two"}),
        ("sm-u3", "user", 4, {"time": {"created": 1797760000004}, "text": "Three"}),
    ]
    for row_id, kind, seq, payload in rows:
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                row_id,
                "oc-projection",
                kind,
                seq,
                1797760000000 + seq,
                1797760000000 + seq,
                json.dumps(payload),
            ),
        )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760000004, "oc-projection"))
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, max_session_messages=2)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    baseline = manager.sessions()["sessions"][0]["skipped"]

    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
        (
            "sm-u4",
            "oc-projection",
            "user",
            5,
            1797760000005,
            1797760000005,
            json.dumps({"time": {"created": 1797760000005}, "text": "Four"}),
        ),
    )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760000005, "oc-projection"))
    connection.commit()
    connection.close()
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break

    assert manager.sessions()["sessions"][0]["skipped"] == baseline + 1


def test_opencode_cap_migration_waits_for_reconciliation(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home, max_session_messages=1)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()

    asyncio.run(manager.run())
    manager.max_session_messages = 100
    result = asyncio.run(manager.run(reimport=True))

    assert result["status"] == "completed"
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents == ["OpenCode question", "OpenCode answer"]


def test_opencode_partial_migration_does_not_duplicate_tool_marker(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    manager.run_budget_messages = 1

    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break

    assert result["status"] == "completed"
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents == ["OpenCode question", "OpenCode answer", "Tool call: bash"]


def test_opencode_cap_branch_retries_on_sqlite_error(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home, max_session_messages=0)

    def fail(*args, **kwargs):
        raise sqlite3.DatabaseError("cap scan failed")

    monkeypatch.setattr(manager, "_opencode_message_batch", fail)
    result = asyncio.run(manager.run())

    assert result["status"] == "checkpointed"
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert record["retry_count"] == 1
    assert record["retry_after_ms"] > 0
    assert record["error"] == "cap scan failed"


def test_opencode_migration_does_not_suppress_incomplete_multipart(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    long_text = "x" * 250_010
    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE part SET data = ? WHERE id = ?",
        (json.dumps({"type": "text", "text": long_text}), "oc-p2"),
    )
    connection.execute(
        "UPDATE session_message SET data = ? WHERE id = ?",
        (
            json.dumps(
                {
                    "time": {"created": 1797760000002},
                    "content": [{"type": "text", "text": long_text}],
                }
            ),
            "oc-dual-sm2",
        ),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, journal_budget_bytes=240_000)

    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    manager.journal_budget_bytes = 10_000_000

    second = asyncio.run(manager.run())

    assert second["status"] == "completed"
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assistant_parts = {}
    for message in manager.thread_store.messages[thread["thread_id"]]:
        if message["role"] != "assistant":
            continue
        source_message = message["metadata"]["import"]["source_message_id"]
        assistant_parts[source_message] = assistant_parts.get(source_message, 0) + len(message["content"])
    assert 250_010 in assistant_parts.values()


def test_opencode_reads_more_than_1000_parts(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    connection = sqlite3.connect(db)
    for index in range(1001):
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                f"oc-many-{index}",
                "oc-m2",
                "oc-legacy",
                1797760001000 + index,
                1797760001000 + index,
                json.dumps({"type": "text", "text": f"part-{index}"}),
            ),
        )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)

    result = asyncio.run(manager.run())
    assert result["sessions"]["messages"] == 3
    assert result["sessions"]["skipped"] == 0
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    message = manager.thread_store.get(thread["thread_id"], message_limit=10)["messages"][1]
    assert "part-1000" in message["content"]
    assert manager.sessions()["sessions"][0]["complete"] is True
    assert manager.sessions()["sessions"][0]["truncated"] is False


def test_early_exit_nested_pending_matches_top_level(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home, run_budget_messages=1)
    asyncio.run(manager.run(harness_ids=["codex"]))
    record = next(iter(manager.state["files"].values()))
    record["retry_after_ms"] = 4_000_000_000_000

    manager.run_budget_bytes = 0
    result = asyncio.run(manager.run(sessions=False))
    assert result["pending_harnesses"] == result["sessions"]["pending_harnesses"]
    assert result["next_retry_at_ms"] == result["sessions"]["next_retry_at_ms"]
    assert result["sessions"]["pending_harnesses"]


@pytest.mark.asyncio
async def test_quota_failed_purge_reimport_does_not_duplicate(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    await manager.run()
    manager.events.max_bytes = manager.events.byte_size
    first = await manager.purge(["codex"])
    assert first["pending_tombstones"] == ["codex"]

    manager.events.max_bytes = None
    await manager.run(reimport=True)

    reopened = reopen_manager(tmp_path, home)
    codex_threads = [thread for thread in reopened.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(codex_threads) == 1
    contents = [message["content"] for message in reopened.thread_store.messages[codex_threads[0]["thread_id"]]]
    assert contents == ["Codex question", "Codex answer"]

    reopened.events.max_bytes = reopened.events.byte_size
    again = await reopened.purge(["codex"])
    assert again["pending_tombstones"] == ["codex"]
    second = await reopened.purge(["codex"])
    assert second["pending_tombstones"] == ["codex"]

    reopened.events.max_bytes = None
    await reopened._reconcile_suppressed()
    assert reopened.state["pending_tombstones"] == []
    final = reopen_manager(tmp_path, home)
    assert all(thread["harness_id"] != "codex" for thread in final.thread_store.list())


def test_opencode_cap_scan_resumes_from_persisted_cursor(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    connection = sqlite3.connect(db)
    for index in range(5):
        created = 1797760000000 + index
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (
                f"cap-{index}",
                "oc-legacy",
                "user",
                index,
                created,
                created,
                json.dumps({"text": f"row {index}", "time": {"created": created}}),
            ),
        )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home, max_session_messages=1, run_budget_bytes=1)
    original = manager._opencode_message_batch

    def limited(path, session_id, offset, max_bytes, max_messages):
        return original(path, session_id, offset, max_bytes, min(max_messages, 2))

    monkeypatch.setattr(manager, "_opencode_message_batch", limited)
    scan_offsets = []
    for _ in range(10):
        result = asyncio.run(manager.run())
        record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
        scan_offsets.append(int(record.get("scan_offset", 0)))
        if result["status"] in {"completed", "paused_budget"}:
            break

    assert scan_offsets == sorted(scan_offsets)
    assert scan_offsets[-1] == 5
    assert record["offset"] == 1
    assert record["messages"] == 1
    assert record["skipped"] == 4
    assert record["complete"] is True
    assert record["truncated"] is True


def test_purge_clears_scan_limit_warning_for_purged_harness(tmp_path, monkeypatch):
    home = tmp_path / "home"
    sessions = home / ".codex" / "sessions" / "2026"
    sessions.mkdir(parents=True)
    for index in range(3):
        (sessions / f"note-{index}.txt").write_text("not a session")
    monkeypatch.setattr(imports_module, "MAX_SESSION_SCAN_ENTRIES", 2)
    manager = make_manager(tmp_path, home)
    result = asyncio.run(manager.run(harness_ids=["codex"]))
    assert result["sessions"]["session_scan_truncated"] is True

    asyncio.run(manager.purge(["codex"]))

    assert manager.status()["last_run"]["sessions"]["session_scan_truncated"] is False


def test_opencode_migration_dedupes_projection_with_timestamp_skew(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    first = asyncio.run(manager.run())
    assert first["sessions"]["messages"] == 3

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    for row_id, seq in (("oc-dual-sm1", 1), ("oc-dual-sm2", 2)):
        skewed = 1797760000000 + seq - 3100
        payload = (
            {"time": {"created": skewed}, "text": "OpenCode question"}
            if seq == 1
            else {"time": {"created": skewed}, "content": [{"type": "text", "text": "OpenCode answer"}]}
        )
        connection.execute(
            "UPDATE session_message SET time_created = ?, time_updated = ?, data = ? WHERE id = ?",
            (skewed, skewed, json.dumps(payload), row_id),
        )
    connection.commit()
    connection.close()

    second = asyncio.run(manager.run())

    assert second["status"] == "completed"
    assert second["sessions"]["messages"] == 0
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    assert [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]] == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
    ]


def test_large_archive_alias_dedupes_identical_files(tmp_path):
    home = bare_codex_home(tmp_path)
    relative = Path("2026/01/01/rollout-large-alias.jsonl")
    active = home / ".codex" / "sessions" / relative
    archive = home / ".codex" / "archived_sessions" / relative
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "large-alias", "session_id": "large-alias", "cwd": "/tmp/project"},
        }
    ]
    padding = "x" * 2000
    for index in range(4600):
        records.append(codex_record(f"large-{index}", "user", f"{padding}-{index}", "2026-01-01T00:00:01Z"))
    write_jsonl(active, records)
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(active.read_bytes())
    assert active.stat().st_size > 8 * 1024 * 1024
    manager = make_manager(tmp_path, home, run_budget_bytes=64 * 1024 * 1024)

    for _ in range(20):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break

    threads = [thread for thread in manager.thread_store.list() if thread["harness_id"] == "codex"]
    assert len(threads) == 1
    assert len(manager.thread_store.messages[threads[0]["thread_id"]]) == 4600


def test_large_fingerprint_detects_middle_change(tmp_path):
    source = tmp_path / "source.bin"
    other = tmp_path / "other.bin"
    body = bytearray(b"a" * (9 * 1024 * 1024))
    source.write_bytes(body)
    changed = bytearray(body)
    changed[4 * 1024 * 1024 : 4 * 1024 * 1024 + 16] = b"b" * 16
    other.write_bytes(changed)

    manager = make_manager(tmp_path, tmp_path)
    first, first_bytes, first_complete = manager._fingerprint_resumable(source, len(body) + 1)
    second, second_bytes, second_complete = manager._fingerprint_resumable(other, len(body) + 1)

    assert first is not None
    assert second is not None
    assert first != second
    assert first_complete is True
    assert second_complete is True
    assert first_bytes == len(body)
    assert second_bytes == len(body)


def test_archive_fingerprint_resumes_within_run_budget(tmp_path):
    home = bare_codex_home(tmp_path)
    active = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-budget.jsonl"
    archive = home / ".codex" / "archived_sessions" / "2026" / "01" / "01" / "rollout-budget.jsonl"
    body = b"x" * (2 * 1024 * 1024 + 123)
    active.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    active.write_bytes(body)
    archive.write_bytes(body)
    budget = 256 * 1024
    manager = make_manager(tmp_path, home, run_budget_bytes=budget)
    spec = next(item for item in manager.specs() if item.id == "codex")
    max_read = 0
    max_elapsed = 0.0

    for _ in range(40):
        manager._run_read_bytes = 0
        started = time.perf_counter()
        alias = manager._alias_record(spec, active)
        elapsed = time.perf_counter() - started
        max_read = max(max_read, manager._run_read_bytes)
        max_elapsed = max(max_elapsed, elapsed)
        assert manager._run_read_bytes <= budget
        if alias != imports_module.ALIAS_PENDING:
            break

    assert alias is None
    active_entry = manager._fingerprint_blocks[str(active)]
    archive_entry = manager._fingerprint_blocks[str(archive)]
    assert active_entry["complete"] is True
    assert archive_entry["complete"] is True
    assert active_entry["digest"] == archive_entry["digest"]
    assert max_read <= budget
    assert max_elapsed < 2.0


def test_scan_limit_warning_survives_config_only_run(tmp_path, monkeypatch):
    home = tmp_path / "home"
    sessions = home / ".codex" / "sessions" / "2026"
    sessions.mkdir(parents=True)
    for index in range(3):
        (sessions / f"note-{index}.txt").write_text("not a session")
    monkeypatch.setattr(imports_module, "MAX_SESSION_SCAN_ENTRIES", 2)
    manager = make_manager(tmp_path, home)
    first = asyncio.run(manager.run(harness_ids=["codex"]))
    assert first["sessions"]["session_scan_truncated"] is True

    second = asyncio.run(manager.run(sessions=False))

    assert second["sessions"]["session_scan_truncated"] is True


def test_missing_file_stat_is_transient_not_security_exclusion(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    manager = make_manager(tmp_path, home)

    assert manager._plain_in_status(home / "missing.jsonl", home) == "error"


def test_state_error_redacts_secret_shaped_unknown_field(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    write_versioned(manager.state_path, {**manager.state, SECRET: 1})

    reopened = reopen_manager(tmp_path, home)

    assert reopened.state_error is not None
    assert SECRET not in reopened.state_error
    assert "[REDACTED_API_KEY]" in reopened.state_error


def _insert_projection_rows(db, session_id, rows):
    connection = sqlite3.connect(db)
    for row_id, kind, seq, text in rows:
        created = 1797760000000 + seq
        payload = {"time": {"created": created}}
        if kind == "user":
            payload["text"] = text
        else:
            payload["content"] = [{"type": "text", "text": text}]
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (row_id, session_id, kind, seq, created, created, json.dumps(payload)),
        )
    connection.commit()
    connection.close()


def _replace_projection_rows(db, session_id, rows, *, malformed_indexes=()):
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message WHERE session_id = ?", (session_id,))
    for index, (row_id, kind, seq, text) in enumerate(rows):
        created = 1797760000000 + seq
        payload = {"time": {"created": created}}
        if kind == "user":
            payload["text"] = text
        else:
            payload["content"] = [{"type": "text", "text": text}]
        data = "not-json" if index in malformed_indexes else json.dumps(payload)
        connection.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
            (row_id, session_id, kind, seq, created, created, data),
        )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, session_id))
    connection.commit()
    connection.close()


def _run_until_settled(manager, limit=20):
    for _ in range(limit):
        result = asyncio.run(manager.run())
        if not result["has_more"]:
            return result
    raise AssertionError("import did not settle")


def test_opencode_same_source_budget_resume_keeps_repeated_messages(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    rows = []
    for index in range(2001):
        text = "repeat me" if index in (0, 2000) else f"message {index}"
        rows.append((f"repeat-{index}", "user", index + 1, text))
    _insert_projection_rows(db, "oc-legacy", rows)
    manager = make_manager(tmp_path, home, run_budget_messages=2000)

    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"
    assert first["sessions"]["messages"] == 2000
    second = asyncio.run(manager.run())

    assert second["status"] == "completed"
    assert second["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert len(contents) == 2001
    assert contents[0] == "repeat me"
    assert contents[-1] == "repeat me"


def test_opencode_migration_revision_change_does_not_reimport_suppressed(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    assert asyncio.run(manager.run())["sessions"]["messages"] == 3
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    assert asyncio.run(manager.run())["sessions"]["messages"] == 0

    _insert_projection_rows(db, "oc-legacy", [("oc-new", "user", 3, "new projection message")])
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    third = asyncio.run(manager.run())

    assert third["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents == ["OpenCode question", "OpenCode answer", "Tool call: bash", "new projection message"]


def test_opencode_mixed_source_imports_projection_only_rows(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=True)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [
            ("copy-user", "user", 1, "OpenCode question"),
            ("copy-assistant", "assistant", 2, "OpenCode answer"),
            ("projection-new", "user", 3, "Projection-only follow-up"),
        ],
    )
    manager = make_manager(tmp_path, home, max_session_messages=10)

    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert result["status"] == "completed"
    assert record["source_mode"] == "mixed"
    assert contents == ["OpenCode question", "OpenCode answer", "Tool call: bash", "Projection-only follow-up"]

    _insert_projection_rows(db, "oc-legacy", [("projection-newer", "user", 4, "Newest projection row")])
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    asyncio.run(manager.run())

    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
        "Projection-only follow-up",
        "Newest projection row",
    ]


def test_opencode_mixed_cap_counts_unique_rows(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=True)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [
            ("copy-user", "user", 1, "OpenCode question"),
            ("copy-assistant", "assistant", 2, "OpenCode answer"),
            ("projection-new-1", "user", 3, "Projection-only one"),
            ("projection-new-2", "user", 4, "Projection-only two"),
        ],
    )
    manager = make_manager(tmp_path, home, max_session_messages=4)

    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["source_mode"] == "mixed"
    assert record["truncated"] is True
    assert record["skipped"] == 1


def test_opencode_mixed_cap_counts_over_cap_legacy_fingerprints(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    connection = sqlite3.connect(db)
    created = 1797760000000
    for index, text_value in enumerate(("one", "two", "three"), start=1):
        connection.execute(
            "INSERT INTO message VALUES (?,?,?,?,?)",
            (
                f"legacy-{index}",
                "oc-legacy",
                created + index,
                created + index,
                json.dumps({"role": "user", "time": {"created": created + index}}),
            ),
        )
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                f"legacy-part-{index}",
                f"legacy-{index}",
                "oc-legacy",
                created + index,
                created + index,
                json.dumps({"type": "text", "text": text_value}),
            ),
        )
    connection.commit()
    connection.close()
    _insert_projection_rows(
        db,
        "oc-legacy",
        [
            ("copy-1", "user", 1, "one"),
            ("copy-2", "user", 2, "two"),
            ("copy-3", "user", 3, "three"),
            ("projection-only", "user", 4, "four"),
        ],
    )
    manager = make_manager(tmp_path, home, max_session_messages=2)

    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert result["status"] == "completed"
    assert record["source_mode"] == "mixed"
    assert contents == ["one", "two"]
    assert record["messages"] == 2
    assert record["skipped"] == 2
    assert record["import_importable"] == 4
    assert record["scan_importable"] == 4
    assert record["truncated"] is True


def test_opencode_mixed_cap_over_cap_legacy_survives_batch_boundaries(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    connection = sqlite3.connect(db)
    created = 1797760000000
    for index, text_value in enumerate(("one", "two", "three"), start=1):
        connection.execute(
            "INSERT INTO message VALUES (?,?,?,?,?)",
            (
                f"legacy-{index}",
                "oc-legacy",
                created + index,
                created + index,
                json.dumps({"role": "user", "time": {"created": created + index}}),
            ),
        )
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                f"legacy-part-{index}",
                f"legacy-{index}",
                "oc-legacy",
                created + index,
                created + index,
                json.dumps({"type": "text", "text": text_value}),
            ),
        )
    connection.commit()
    connection.close()
    _insert_projection_rows(
        db,
        "oc-legacy",
        [
            ("copy-1", "user", 1, "one"),
            ("copy-2", "user", 2, "two"),
            ("copy-3", "user", 3, "three"),
            ("projection-only", "user", 4, "four"),
        ],
    )
    manager = make_manager(tmp_path, home, max_session_messages=2, run_budget_bytes=1)

    for _ in range(20):
        result = asyncio.run(manager.run())
        if not result["has_more"]:
            break

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert result["status"] == "completed"
    assert contents == ["one", "two"]
    assert record["skipped"] == 2
    assert record["import_importable"] == 2
    assert record["scan_importable"] == 4

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    manager.max_session_messages = 100
    for _ in range(20):
        result = asyncio.run(manager.run(reimport=True))
        if not result["has_more"]:
            break

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert result["status"] == "completed"
    assert contents == ["one", "two", "three", "four"]
    assert record["skipped"] == 0


def test_opencode_partial_migration_keeps_new_repeated_messages(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    assert asyncio.run(manager.run())["sessions"]["messages"] == 3
    manager.run_budget_messages = 1
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    _insert_projection_rows(
        db,
        "oc-legacy",
        [
            ("oc-dual-sm3", "user", 3, "OpenCode question"),
            ("oc-dual-sm4", "user", 4, "OpenCode question"),
        ],
    )

    first = asyncio.run(manager.run())
    assert first["sessions"]["messages"] == 1
    manager.run_budget_messages = None
    second = asyncio.run(manager.run())

    assert second["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents == [
        "OpenCode question",
        "OpenCode answer",
        "Tool call: bash",
        "OpenCode question",
        "OpenCode question",
    ]


def test_opencode_cap_increase_reconciles_scan_accounting(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    rows = [(f"cap-inc-{index}", "user", index + 1, f"{'x' * 100}-{index}") for index in range(3001)]
    _insert_projection_rows(db, "oc-legacy", rows)
    manager = make_manager(tmp_path, home, max_session_messages=2000, run_budget_bytes=400_000)
    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert record["messages"] == 2000
    assert record["skipped"] == 0
    assert record["scan_offset"] == 1000

    manager.max_session_messages = 5000
    manager.run_budget_bytes = None
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 3001
    assert record["skipped"] == 0
    assert record["truncated"] is False
    assert record["scan_offset"] == 0


def test_opencode_cap_decrease_recomputes_skipped(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    rows = [(f"cap-dec-{index}", "user", index + 1, f"{'x' * 100}-{index}") for index in range(3001)]
    _insert_projection_rows(db, "oc-legacy", rows)
    manager = make_manager(tmp_path, home, max_session_messages=2000, run_budget_bytes=400_000)
    asyncio.run(manager.run())

    manager.max_session_messages = 2500
    manager.run_budget_bytes = None
    for _ in range(20):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 2500
    assert record["skipped"] == 501
    assert record["truncated"] is True
    assert record["scan_offset"] == 0


def test_opencode_cap_change_after_completed_cap_scan(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"cap-done-{index}", "user", index + 1, f"row {index}") for index in range(3001)],
    )
    manager = make_manager(tmp_path, home, max_session_messages=2000)
    first = asyncio.run(manager.run())
    assert first["status"] == "completed"
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert record["complete"] is True
    assert record["messages"] == 2000
    assert record["skipped"] == 1001
    assert record["truncated"] is True

    manager.max_session_messages = 5000
    second = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert second["status"] == "completed"
    assert record["messages"] == 3001
    assert record["skipped"] == 0
    assert record["truncated"] is False
    assert record["scan_offset"] == 0


def test_opencode_cap_delta_of_one_converges_in_one_run(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"cap-one-{index}", "user", index + 1, f"row {index}") for index in range(3001)],
    )
    manager = make_manager(tmp_path, home, max_session_messages=2000)
    asyncio.run(manager.run())

    manager.max_session_messages = 2001
    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 2001
    assert record["skipped"] == 1000
    assert record["truncated"] is True
    assert record["scan_offset"] == 0


def test_opencode_edited_suppressed_projection_row_is_reimported(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    assert asyncio.run(manager.run())["sessions"]["messages"] == 0

    connection = sqlite3.connect(db)
    connection.execute(
        "UPDATE session_message SET data = ? WHERE id = ?",
        (json.dumps({"time": {"created": 1797760000001}, "text": "Edited question"}), "oc-dual-sm1"),
    )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    result = asyncio.run(manager.run())

    assert result["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert "Edited question" in contents


def test_opencode_migration_round_trip_does_not_suppress_new_repeated_content(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    legacy_messages = connection.execute("SELECT * FROM message").fetchall()
    legacy_parts = connection.execute("SELECT * FROM part").fetchall()
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    assert asyncio.run(manager.run())["sessions"]["messages"] == 0

    connection = sqlite3.connect(db)
    connection.executemany("INSERT INTO message VALUES (?,?,?,?,?)", legacy_messages)
    connection.executemany("INSERT INTO part VALUES (?,?,?,?,?,?)", legacy_parts)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760008000, "oc-legacy"))
    connection.commit()
    connection.close()
    assert asyncio.run(manager.run())["status"] == "completed"

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    _insert_projection_rows(db, "oc-legacy", [("oc-new-q", "user", 3, "OpenCode question")])
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    result = asyncio.run(manager.run())

    assert result["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents.count("OpenCode question") == 2
    assert contents[-1] == "OpenCode question"


def test_migration_state_does_not_break_session_page_budget(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    manager.state["files"][key]["migration_fingerprints"] = {f"key-{index}": 1 for index in range(6000)}
    manager.state["files"][key]["migration_suppressed"] = {
        f"sm:{index}": {"fingerprint": f"fingerprint-{index}", "mode": "session_message"} for index in range(6000)
    }
    manager._save_state()
    reopened = reopen_manager(tmp_path, home)

    page = reopened.sessions(limit=1)

    assert len(page["sessions"]) == 1
    assert "migration_fingerprints" not in page["sessions"][0]
    assert "migration_suppressed" not in page["sessions"][0]


def test_opencode_cap_change_after_migration_uses_represented_rows(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    _insert_projection_rows(
        db,
        "oc-legacy",
        [
            ("oc-dual-sm3", "user", 3, "new question one"),
            ("oc-dual-sm4", "assistant", 4, "new answer two"),
        ],
    )
    asyncio.run(manager.run())
    _insert_projection_rows(db, "oc-legacy", [("oc-new", "user", 5, "new question three")])
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()

    manager.max_session_messages = 4
    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 5
    assert record["skipped"] == 1
    assert record["truncated"] is True


def test_opencode_cap_hit_scan_error_uses_retry_path(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"cap-err-{index}", "user", index + 1, f"row {index}") for index in range(3001)],
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_MESSAGES", 3000)
    manager = make_manager(tmp_path, home, max_session_messages=2000)
    original_scan = manager._opencode_skipped_under_cap

    def fail(*args, **kwargs):
        raise sqlite3.DatabaseError("cap scan failed")

    monkeypatch.setattr(manager, "_opencode_skipped_under_cap", fail)
    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "checkpointed"
    assert result["has_more"] is True
    assert record["complete"] is False
    assert record["error"] == "cap scan failed"
    assert record["retry_count"] == 1
    assert record["retry_after_ms"] > 0

    retry_key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    manager.state["files"][retry_key]["retry_after_ms"] = 0
    monkeypatch.setattr(manager, "_opencode_skipped_under_cap", original_scan)
    result = asyncio.run(manager.run())
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 2000
    assert record["skipped"] == 1002
    assert record["complete"] is True


def test_opencode_first_import_crash_preserves_source_mode(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    original = manager.thread_store.import_message
    calls = 0

    async def crash_after_two(*args, **kwargs):
        nonlocal calls
        stored = await original(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated crash")
        return stored

    manager.thread_store.import_message = crash_after_two
    try:
        asyncio.run(manager.run())
    except RuntimeError:
        pass
    finally:
        manager.thread_store.import_message = original

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    reopened = reopen_manager(tmp_path, home)
    result = asyncio.run(reopened.run())

    assert result["sessions"]["messages"] == 0
    thread = next(item for item in reopened.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in reopened.thread_store.messages[thread["thread_id"]]]
    assert contents == ["OpenCode question", "OpenCode answer"]


def test_opencode_round_trip_edited_suppressed_row_restores_count(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    legacy_messages = connection.execute("SELECT * FROM message").fetchall()
    legacy_parts = connection.execute("SELECT * FROM part").fetchall()
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.executemany("INSERT INTO message VALUES (?,?,?,?,?)", legacy_messages)
    connection.executemany("INSERT INTO part VALUES (?,?,?,?,?,?)", legacy_parts)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760008000, "oc-legacy"))
    connection.commit()
    connection.close()
    asyncio.run(manager.run())

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.execute(
        "UPDATE session_message SET data = ? WHERE id = ?",
        (json.dumps({"time": {"created": 1797760000001}, "text": "Edited question"}), "oc-dual-sm1"),
    )
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    _insert_projection_rows(db, "oc-legacy", [("oc-new-q", "user", 3, "OpenCode question")])
    result = asyncio.run(manager.run())

    assert result["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert "Edited question" in contents
    assert contents.count("OpenCode question") == 1


def test_opencode_round_trip_deleted_suppressed_row_restores_count(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    legacy_messages = connection.execute("SELECT * FROM message").fetchall()
    legacy_parts = connection.execute("SELECT * FROM part").fetchall()
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.executemany("INSERT INTO message VALUES (?,?,?,?,?)", legacy_messages)
    connection.executemany("INSERT INTO part VALUES (?,?,?,?,?,?)", legacy_parts)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760008000, "oc-legacy"))
    connection.commit()
    connection.close()
    asyncio.run(manager.run())

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.execute("DELETE FROM session_message WHERE id = ?", ("oc-dual-sm1",))
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    _insert_projection_rows(db, "oc-legacy", [("oc-new-q", "user", 3, "OpenCode question")])
    result = asyncio.run(manager.run())

    assert result["sessions"]["messages"] == 0
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents.count("OpenCode question") == 1


def test_opencode_legacy_list_suppression_consumes_one_occurrence(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO message VALUES (?,?,?,?,?)",
        ("legacy-q", "oc-legacy", 1797760000001, 1797760000001, json.dumps({"role": "user"})),
    )
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "legacy-p",
            "legacy-q",
            "oc-legacy",
            1797760000001,
            1797760000001,
            json.dumps({"type": "text", "text": "repeat"}),
        ),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    _insert_projection_rows(
        db,
        "oc-legacy",
        [("sm1", "user", 1, "repeat"), ("sm2", "user", 2, "repeat")],
    )
    key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    manager.state["files"][key]["migration_suppressed"] = ["sm:sm1"]
    manager._save_state()

    result = asyncio.run(manager.run())

    assert result["sessions"]["messages"] == 1
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert contents == ["repeat", "repeat"]


def test_opencode_cap_accounting_suppresses_duplicate_projection_rows(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    connection = sqlite3.connect(db)
    for index in range(5):
        created = 1797760000000 + index
        connection.execute(
            "INSERT INTO message VALUES (?,?,?,?,?)",
            (f"legacy-{index}", "oc-legacy", created, created, json.dumps({"role": "user"})),
        )
        connection.execute(
            "INSERT INTO part VALUES (?,?,?,?,?,?)",
            (
                f"legacy-p-{index}",
                f"legacy-{index}",
                "oc-legacy",
                created,
                created,
                json.dumps({"type": "text", "text": "repeat"}),
            ),
        )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    rows = [(f"dup-{index}", "user", index + 1, "repeat") for index in range(5)]
    rows += [(f"new-{index}", "user", index + 6, f"new {index}") for index in range(5)]
    _insert_projection_rows(db, "oc-legacy", rows)
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()

    manager.max_session_messages = 6
    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 6
    assert record["skipped"] == 4
    assert record["truncated"] is True


def test_opencode_cap_change_to_projection_counts_over_cap_rows(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    manager.max_session_messages = 2
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    _insert_projection_rows(
        db,
        "oc-legacy",
        [
            ("copy-q", "user", 1, "OpenCode question"),
            ("copy-a", "assistant", 2, "OpenCode answer"),
            ("copy-tool", "assistant", 3, "Tool call: bash"),
        ],
    )

    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["skipped"] == 1
    assert record["truncated"] is True


def test_opencode_hard_crash_preserves_source_mode(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, dual_write=True)
    script = r"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, "tests")
from test_broker_imports import make_manager

tmp_path = Path(sys.argv[1])
home = tmp_path / "home"
manager = make_manager(tmp_path, home)
original = manager.thread_store.import_message
calls = 0

async def crash_after_two(*args, **kwargs):
    global calls
    stored = await original(*args, **kwargs)
    calls += 1
    if calls == 2:
        os._exit(0)
    return stored

manager.thread_store.import_message = crash_after_two
asyncio.run(manager.run())
"""
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    reopened = reopen_manager(tmp_path, home)
    record = next(value for value in reopened.state["files"].values() if value.get("source") == "opencode")
    assert record["source_mode"] == "mixed"
    assert record["thread_id"]

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    result = asyncio.run(reopened.run())

    assert result["sessions"]["messages"] == 0
    thread = next(item for item in reopened.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in reopened.thread_store.messages[thread["thread_id"]]]
    assert contents == ["OpenCode question", "OpenCode answer"]


def test_opencode_cap_decrease_after_completed_cap(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [("cap-down-1", "user", 1, "one"), ("cap-down-2", "user", 2, "two")],
    )
    manager = make_manager(tmp_path, home, max_session_messages=2)
    asyncio.run(manager.run())

    manager.max_session_messages = 1
    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 2
    assert record["skipped"] == 1
    assert record["truncated"] is True


def test_opencode_cap_paths_agree_after_migration(tmp_path):
    outcomes = []
    for legacy_count in (3, 5):
        home = tmp_path / f"home-{legacy_count}"
        home.mkdir()
        db = make_opencode_db(home, legacy=False)
        connection = sqlite3.connect(db)
        for index in range(legacy_count):
            created = 1797760000000 + index
            connection.execute(
                "INSERT INTO message VALUES (?,?,?,?,?)",
                (f"legacy-{index}", "oc-legacy", created, created, json.dumps({"role": "user"})),
            )
            connection.execute(
                "INSERT INTO part VALUES (?,?,?,?,?,?)",
                (
                    f"legacy-p-{index}",
                    f"legacy-{index}",
                    "oc-legacy",
                    created,
                    created,
                    json.dumps({"type": "text", "text": f"legacy {index}"}),
                ),
            )
        connection.commit()
        connection.close()
        manager = make_manager(tmp_path, home, max_session_messages=legacy_count)
        asyncio.run(manager.run())
        connection = sqlite3.connect(db)
        connection.execute("DELETE FROM message")
        connection.execute("DELETE FROM part")
        connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
        connection.commit()
        connection.close()
        _insert_projection_rows(
            db,
            "oc-legacy",
            [(f"new-{index}", "user", index + 1, f"new {index}") for index in range(10)],
        )
        manager.max_session_messages = 4
        asyncio.run(manager.run())
        record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
        outcomes.append(record["skipped"])

    assert outcomes[0] == outcomes[1] == 6


def test_opencode_cap_scan_resumes_before_cap(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"resume-{index}", "user", index + 1, f"{'x' * 100}-{index}") for index in range(3001)],
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_MESSAGES", 3000)
    manager = make_manager(tmp_path, home, max_session_messages=2000)
    original_scan = manager._opencode_skipped_under_cap
    calls = 0

    def partial_scan(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            manager.run_budget_bytes = 1
            try:
                return original_scan(*args, **kwargs)
            finally:
                manager.run_budget_bytes = None
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(manager, "_opencode_skipped_under_cap", partial_scan)
    first = asyncio.run(manager.run())
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert first["status"] == "checkpointed"
    assert record["scan_offset"] == 1000
    assert record["skipped"] == 0

    manager.max_session_messages = 500
    second = asyncio.run(manager.run())
    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert second["status"] == "completed"
    assert record["skipped"] == 2501
    assert record["scan_offset"] == 3001


def test_opencode_token_row_id_is_not_persisted_raw(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    connection = sqlite3.connect(db)
    connection.execute(
        "INSERT INTO message VALUES (?,?,?,?,?)",
        ("legacy-q", "oc-legacy", 1797760000001, 1797760000001, json.dumps({"role": "user"})),
    )
    connection.execute(
        "INSERT INTO part VALUES (?,?,?,?,?,?)",
        (
            "legacy-p",
            "legacy-q",
            "oc-legacy",
            1797760000001,
            1797760000001,
            json.dumps({"type": "text", "text": "repeat"}),
        ),
    )
    connection.commit()
    connection.close()
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM message")
    connection.execute("DELETE FROM part")
    connection.commit()
    connection.close()
    token_id = "sk-abcdefghijklmnop1234"
    _insert_projection_rows(db, "oc-legacy", [(token_id, "user", 1, "repeat")])
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()

    asyncio.run(manager.run())

    state_text = manager.state_path.read_text()
    journal_text = manager.events.path.read_text()
    assert token_id not in state_text
    assert token_id not in journal_text


def test_jsonl_cap_uses_current_source_rows_after_rewrite(tmp_path):
    home = tmp_path / "home"
    session = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-cap.jsonl"
    write_jsonl(
        session,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "session_meta",
                "payload": {"id": "cap-rewrite", "session_id": "cap-rewrite", "cwd": "/tmp/project"},
            },
            codex_record("old-1", "user", "old one", "2026-01-01T00:00:01Z"),
            codex_record("old-2", "assistant", "old two", "2026-01-01T00:00:02Z"),
        ],
    )
    manager = make_manager(tmp_path, home, max_session_messages=2)
    asyncio.run(manager.run())
    rewritten = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "cap-rewrite", "session_id": "cap-rewrite", "cwd": "/tmp/project"},
        }
    ]
    rewritten.extend(codex_record(f"new-{index}", "user", f"new {index}", "2026-01-01T00:00:03Z") for index in range(6))
    write_jsonl(session, rewritten)

    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "codex")
    assert result["status"] == "completed"
    assert record["skipped"] == 4
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "codex")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert "new 0" in contents
    assert "new 1" in contents
    assert "new 2" not in contents


def test_opencode_cap_uses_current_source_rows_after_delete_and_append(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"row-{index}", "user", index + 1, f"row {index}") for index in range(4)],
    )
    manager = make_manager(tmp_path, home, max_session_messages=5)
    asyncio.run(manager.run())
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message WHERE id IN (?, ?)", ("row-0", "row-1"))
    connection.commit()
    connection.close()
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"new-{index}", "user", index + 5, f"new {index}") for index in range(5)],
    )
    connection = sqlite3.connect(db)
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()

    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["skipped"] == 2
    thread = next(item for item in manager.thread_store.list() if item["harness_id"] == "opencode")
    contents = [message["content"] for message in manager.thread_store.messages[thread["thread_id"]]]
    assert "new 1" in contents
    assert "new 2" in contents


def test_reimport_state_save_failure_does_not_wedge_running(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    manager.state["pending_tombstones"] = ["codex"]
    manager._save_state()
    original = manager._save_state

    def fail_save():
        raise OSError("disk full")

    monkeypatch.setattr(manager, "_save_state", fail_save)
    try:
        asyncio.run(manager.run(reimport=True))
    except OSError:
        pass
    else:
        raise AssertionError("expected state save failure")
    monkeypatch.setattr(manager, "_save_state", original)

    result = asyncio.run(manager.run())

    assert result["status"] != "already_running"


def test_scan_counter_fields_are_validated(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    key = next(iter(manager.state["files"]))
    manager.state["files"][key]["scan_importable"] = "bad"
    write_versioned(manager.state_path, manager.state)
    before = manager.state_path.read_bytes()

    reopened = reopen_manager(tmp_path, home)

    assert reopened.state_error is not None
    assert reopened.state["auto_import"] is False
    try:
        asyncio.run(reopened.run())
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected fail-closed state")
    assert manager.state_path.read_bytes() == before


def test_jsonl_cap_change_reconciles_completed_file(tmp_path):
    home = tmp_path / "home"
    session = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-cap-change.jsonl"
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "cap-change", "session_id": "cap-change", "cwd": "/tmp/project"},
        }
    ]
    records.extend(
        codex_record(f"cap-{index}", "user", f"message {index}", "2026-01-01T00:00:01Z") for index in range(3)
    )
    write_jsonl(session, records)
    manager = make_manager(tmp_path, home, max_session_messages=1)
    asyncio.run(manager.run())

    manager.max_session_messages = 2
    increased = asyncio.run(manager.run())
    record = next(value for value in manager.state["files"].values() if value.get("source") == "codex")
    assert increased["status"] == "completed"
    assert record["skipped"] == 1

    manager.max_session_messages = 1
    decreased = asyncio.run(manager.run())
    record = next(value for value in manager.state["files"].values() if value.get("source") == "codex")
    assert decreased["status"] == "completed"
    assert record["skipped"] == 2
    assert record["truncated"] is True


def test_budget_stop_does_not_count_unappended_message_for_cap(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"budget-{index}", "user", index + 1, f"message {index}") for index in range(5)],
    )
    manager = make_manager(tmp_path, home, max_session_messages=3, run_budget_messages=1)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 3
    assert record["skipped"] == 2
    assert record["scan_importable"] == 5


def test_jsonl_budget_stop_does_not_count_unappended_message_for_cap(tmp_path):
    home = tmp_path / "home"
    session = home / ".codex" / "sessions" / "2026" / "01" / "01" / "rollout-budget-cap.jsonl"
    records = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "type": "session_meta",
            "payload": {"id": "budget-cap", "session_id": "budget-cap", "cwd": "/tmp/project"},
        }
    ]
    records.extend(
        codex_record(f"budget-{index}", "user", f"message {index}", "2026-01-01T00:00:01Z") for index in range(5)
    )
    write_jsonl(session, records)
    manager = make_manager(tmp_path, home, max_session_messages=3, run_budget_messages=1)
    for _ in range(10):
        result = asyncio.run(manager.run())
        if result["status"] in {"completed", "paused_budget"}:
            break

    record = next(value for value in manager.state["files"].values() if value.get("source") == "codex")
    assert result["status"] == "completed"
    assert record["messages"] == 3
    assert record["skipped"] == 2
    assert record["scan_importable"] == 5


def test_already_at_cap_scan_error_at_zero_keeps_error_skip(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    make_opencode_db(home, legacy=False)
    manager = make_manager(tmp_path, home, max_session_messages=0)
    original = manager._opencode_skipped_under_cap
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.DatabaseError("cap scan failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "_opencode_skipped_under_cap", fail_once)
    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"
    retry_key = next(
        key
        for key, value in manager.state["files"].items()
        if value.get("source") == "opencode" and value.get("session_id") == "oc-legacy"
    )
    manager.state["files"][retry_key]["retry_after_ms"] = 0

    second = asyncio.run(manager.run())

    record = next(
        value
        for value in manager.state["files"].values()
        if value.get("source") == "opencode" and value.get("session_id") == "oc-legacy"
    )
    assert second["status"] == "completed"
    assert record["skipped"] == 1


def test_recovery_purge_preserves_fail_closed_suppression(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    manager.suppression_path.write_text("{broken")
    reopened = reopen_manager(tmp_path, home)
    assert reopened.state_error is not None

    asyncio.run(reopened.purge(["codex"]))
    _, data = read_versioned(reopened.suppression_path)

    assert set(data["suppressed"]) == {spec.id for spec in reopened.specs()}
    final = reopen_manager(tmp_path, home)
    assert final.state["auto_import"] is False
    assert set(final.state["suppressed"]) == {spec.id for spec in final.specs()}


def test_reimport_failure_restores_suppression(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    manager.state["suppressed"]["codex"] = 1
    manager._save_state()
    manager._save_suppression()
    original = manager._save_suppression

    def fail_save():
        raise OSError("disk full")

    monkeypatch.setattr(manager, "_save_suppression", fail_save)
    try:
        asyncio.run(manager.run(reimport=True))
    except OSError:
        pass
    else:
        raise AssertionError("expected reimport save failure")

    assert manager.state["suppressed"]["codex"] == 1
    monkeypatch.setattr(manager, "_save_suppression", original)
    result = asyncio.run(manager.run())
    assert result["status"] != "already_running"


def test_missing_scan_counters_fail_closed(tmp_path):
    home = make_home(tmp_path)
    manager = make_manager(tmp_path, home)
    asyncio.run(manager.run())
    key = next(iter(manager.state["files"]))
    for field in ("scan_importable", "scan_malformed", "scan_error_skips"):
        manager.state["files"][key].pop(field, None)
    write_versioned(manager.state_path, manager.state)
    before = manager.state_path.read_bytes()

    reopened = reopen_manager(tmp_path, home)

    assert reopened.state_error is not None
    assert reopened.state["auto_import"] is False
    try:
        asyncio.run(reopened.run())
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected fail-closed state")
    assert manager.state_path.read_bytes() == before


def test_opencode_partial_cap_scan_does_not_bypass_cap(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"partial-{index}", "user", index + 1, f"{'x' * 100}-{index}") for index in range(3001)],
    )
    manager = make_manager(tmp_path, home, max_session_messages=2000, run_budget_bytes=400_000)
    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"

    second = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert second["status"] == "completed"
    assert record["messages"] == 2000
    assert record["skipped"] == 1001
    assert record["truncated"] is True
    assert record["scan_offset"] == 3001


def test_opencode_cap_increase_survives_batch_error(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"cap-retry-{index}", "user", index + 1, f"row {index}") for index in range(20)],
    )
    manager = make_manager(tmp_path, home, max_session_messages=5)
    asyncio.run(manager.run())
    manager.max_session_messages = 10
    original = manager._opencode_message_batch
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.DatabaseError("batch read failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "_opencode_message_batch", fail_once)
    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"
    failed = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert failed["messages"] == 5
    assert failed["message_cap"] == 5
    monkeypatch.setattr(manager, "_opencode_message_batch", original)
    retry_key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    manager.state["files"][retry_key]["retry_after_ms"] = 0

    second = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert second["status"] == "completed"
    assert record["messages"] == 10
    assert record["skipped"] == 10
    assert record["message_cap"] == 10


def test_opencode_source_shrink_survives_batch_error(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"shrink-{index}", "user", index + 1, f"row {index}") for index in range(20)],
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_MESSAGES", 5)
    manager = make_manager(tmp_path, home, max_session_messages=10)
    for _ in range(3):
        setup = asyncio.run(manager.run())
        if not setup["has_more"]:
            break
    key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    before = dict(manager.state["files"][key])
    assert before["messages"] == 10
    assert before["scan_offset"] == 20
    assert before["scan_importable"] == 20
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message WHERE seq > 8")
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    original = manager._opencode_message_batch
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.DatabaseError("batch read failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "_opencode_message_batch", fail_once)
    first = asyncio.run(manager.run())
    assert first["status"] == "checkpointed"
    failed = manager.state["files"][key]
    assert failed["source_ts"] == before["source_ts"]
    assert failed["source_revision"] == before["source_revision"]
    monkeypatch.setattr(manager, "_opencode_message_batch", original)
    manager.state["files"][key]["retry_after_ms"] = 0

    for _ in range(3):
        second = asyncio.run(manager.run())
        if not second["has_more"]:
            break
    record = manager.state["files"][key]
    assert second["status"] == "completed"
    assert record["skipped"] == 0
    assert record["truncated"] is False
    assert record["scan_importable"] == 8
    assert record["offset"] == 8


def test_opencode_parts_survive_mid_import_exception(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _insert_projection_rows(
        db,
        "oc-legacy",
        [(f"parts-{index}", "user", index + 1, f"message {index}") for index in range(5)],
    )
    manager = make_manager(tmp_path, home)
    original = manager.thread_store.import_message
    calls = 0

    async def fail_after_two(*args, **kwargs):
        nonlocal calls
        stored = await original(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated crash")
        return stored

    manager.thread_store.import_message = fail_after_two
    try:
        asyncio.run(manager.run())
    except RuntimeError:
        pass
    finally:
        manager.thread_store.import_message = original

    result = asyncio.run(manager.run())

    record = next(value for value in manager.state["files"].values() if value.get("source") == "opencode")
    assert result["status"] == "completed"
    assert record["messages"] == 5
    assert record["parts"] == 5


def test_opencode_preappend_checkpoint_resets_source_scan_accounting(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _replace_projection_rows(
        db,
        "oc-legacy",
        [(f"old-{index}", "user", index + 1, f"old {index}") for index in range(11)],
        malformed_indexes={10},
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_MESSAGES", 2)
    manager = make_manager(tmp_path, home, max_session_messages=2)
    _run_until_settled(manager)
    key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    before = manager.state["files"][key]
    assert before["scan_malformed"] == 1
    assert before["scan_offset"] == 11

    _replace_projection_rows(
        db,
        "oc-legacy",
        [(f"new-{index}", "user", index + 1, f"new {index}") for index in range(8)],
    )
    manager.max_session_messages = 10
    original = manager.thread_store.import_message

    async def fail_first(*args, **kwargs):
        raise RuntimeError("simulated crash")

    manager.thread_store.import_message = fail_first
    try:
        asyncio.run(manager.run())
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected pre-append crash")
    finally:
        manager.thread_store.import_message = original

    _run_until_settled(manager)

    record = manager.state["files"][key]
    assert record["complete"] is True
    assert record["scan_malformed"] == 0
    assert record["scan_importable"] == 8
    assert record["skipped"] == 0
    assert record["offset"] == 8


def test_opencode_preappend_checkpoint_does_not_reuse_old_cap_scan_cursor(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _replace_projection_rows(
        db,
        "oc-legacy",
        [(f"old-{index}", "user", index + 1, f"old {index}") for index in range(10)],
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_MESSAGES", 2)
    manager = make_manager(tmp_path, home, max_session_messages=2)
    _run_until_settled(manager)
    key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    before = manager.state["files"][key]
    assert before["scan_offset"] == 10
    assert before["scan_importable"] == 10

    _replace_projection_rows(
        db,
        "oc-legacy",
        [(f"new-{index}", "user", index + 1, f"new {index}") for index in range(8)],
    )
    manager.max_session_messages = 5
    original = manager.thread_store.import_message

    async def fail_first(*args, **kwargs):
        raise RuntimeError("simulated crash")

    manager.thread_store.import_message = fail_first
    try:
        asyncio.run(manager.run())
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected pre-append crash")
    finally:
        manager.thread_store.import_message = original

    manager.max_session_messages = 0
    _run_until_settled(manager)

    record = manager.state["files"][key]
    assert record["complete"] is True
    assert record["scan_importable"] == 8
    assert record["skipped"] == 8
    assert record["truncated"] is True


def test_opencode_partial_cap_scan_does_not_keep_old_source_import_ordinal(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = make_opencode_db(home, legacy=False)
    _replace_projection_rows(
        db,
        "oc-legacy",
        [(f"old-{index}", "user", index + 1, f"old {index}") for index in range(3000)],
    )
    monkeypatch.setattr(imports_module, "MAX_SESSION_MESSAGES", 50)
    manager = make_manager(tmp_path, home, max_session_messages=10)
    _run_until_settled(manager)
    key = next(key for key, value in manager.state["files"].items() if value.get("source") == "opencode")
    before = manager.state["files"][key]
    assert before["import_importable"] == 50
    assert before["scan_importable"] == 3000

    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM session_message WHERE seq > 2000")
    connection.execute("UPDATE session SET time_updated = ? WHERE id = ?", (1797760009000, "oc-legacy"))
    connection.commit()
    connection.close()
    manager.max_session_messages = 0
    original_scan = manager._opencode_skipped_under_cap

    def partial_scan(*args, **kwargs):
        manager.run_budget_bytes = 1
        return original_scan(*args, **kwargs)

    manager._opencode_skipped_under_cap = partial_scan
    try:
        result = asyncio.run(manager.run())
    finally:
        manager._opencode_skipped_under_cap = original_scan
        manager.run_budget_bytes = None

    deferred = manager.state["files"][key]
    assert result["status"] == "checkpointed"
    assert deferred["complete"] is False
    assert deferred["scan_offset"] == 1000
    assert deferred["scan_importable"] == 1000
    assert deferred["import_importable"] == 0

    _run_until_settled(manager)

    record = manager.state["files"][key]
    assert record["complete"] is True
    assert record["scan_offset"] == 2000
    assert record["scan_importable"] == 2000
    assert record["import_importable"] == 0
    assert record["skipped"] == 2000
