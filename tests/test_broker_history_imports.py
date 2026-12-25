import json
from pathlib import Path

import pytest
from broker_test_utils import connect, pair, rpc, start_broker, stop_broker

from openbrowser.broker import imports as imports_module


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def set_mtime_order(older: Path, newer: Path) -> None:
    import os

    now = os.path.getmtime(newer)
    os.utime(older, (now - 100, now - 100))
    os.utime(newer, (now, now))


@pytest.mark.asyncio
async def test_antigravity_history_imports_transcript_full_and_skips_subagent_dispatch(tmp_path):
    home = tmp_path / "home"
    base = home / ".gemini" / "antigravity-cli"
    logs = base / "brain" / "conv-1" / ".system_generated" / "logs"
    records = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "<USER_REQUEST>Investigate timeout</USER_REQUEST>",
            "created_at": "2026-12-01T10:00:00Z",
        },
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "content": "Checking timeout handling.\nuser\n<USER_REQUEST>echo</USER_REQUEST>",
            "created_at": "2026-12-01T10:00:05Z",
        },
        {
            "step_index": 2,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "<USER_REQUEST>[Orca: workspace context updated for this session]</USER_REQUEST>",
            "created_at": "2026-12-01T10:00:10Z",
        },
        {
            "step_index": 3,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "content": "Retry backoff is safe.",
            "created_at": "2026-12-01T10:00:15Z",
        },
    ]
    write_jsonl(logs / "transcript_full.jsonl", records)
    # The fallback transcript must not duplicate the session when transcript_full exists.
    write_jsonl(logs / "transcript.jsonl", records)
    # A chunk-only duplicate must not be imported as another session.
    write_jsonl(logs / "chunks" / "transcript_full" / "chunk_1.jsonl", records)

    subagent = base / "brain" / "conv-2" / ".system_generated" / "logs" / "transcript_full.jsonl"
    write_jsonl(
        subagent,
        [
            {
                "step_index": 0,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "content": "<SYSTEM_MESSAGE>subagent dispatch</SYSTEM_MESSAGE>",
                "created_at": "2026-12-01T10:01:00Z",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "I should not be imported without a user turn.",
                "created_at": "2026-12-01T10:01:02Z",
            },
        ],
    )
    (base / "cache").mkdir(parents=True)
    (base / "projects.json").write_text(json.dumps({"/tmp/project": "proj-1"}))
    (base / "cache" / "conversation_metadata.json").write_text(
        json.dumps(
            {
                "conversations": {
                    "conv-1": {
                        "summary": {
                            "Title": "Timeout investigation",
                            "ProjectID": "proj-1",
                            "WorkspaceURIs": ["file:///tmp/project"],
                        }
                    }
                }
            }
        )
    )

    server, task, port, secret = await start_broker(tmp_path, import_home=home)
    try:
        ws = await connect(port)
        await pair(ws, secret)
        discovered = (await rpc(ws, "imports.discover"))["payload"]
        antigravity = next(item for item in discovered["harnesses"] if item["id"] == "antigravity")
        assert antigravity["sessions_supported"] is True
        assert antigravity["session_files"] == 2
        ran = await rpc(ws, "imports.run", {"harnesses": ["antigravity"], "sessions": True, "configs": False})
        assert ran["payload"]["sessions"]["sessions"] == 1, ran
        listed = (await rpc(ws, "imports.sessions", {"limit": 20}))["payload"]["sessions"]
        assert len(listed) == 1
        thread_id = listed[0]["thread_id"]
        detail = (await rpc(ws, "thread.get", {"thread_id": thread_id}))["payload"]
        assert detail["title"] == "Timeout investigation"
        assert detail["project"] == "/tmp/project"
        assert [message["role"] for message in detail["messages"]] == ["user", "assistant", "assistant"]
        assert detail["messages"][0]["content"] == "Investigate timeout"
        assert detail["messages"][1]["content"] == "Checking timeout handling."
        assert detail["messages"][2]["content"] == "Retry backoff is safe."
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_cursor_agent_transcript_imports_and_uses_chat_metadata(tmp_path):
    home = tmp_path / "home"
    cursor = home / ".cursor"
    parent = cursor / "projects" / "-tmp-project" / "agent-transcripts" / "parent-1" / "parent-1.jsonl"
    write_jsonl(
        parent,
        [
            {
                "role": "user",
                "timestamp": "2026-12-02T10:00:00Z",
                "message": {
                    "content": [{"type": "text", "text": "<timestamp>2026-12-02T10:00:00Z</timestamp>Fix login"}]
                },
            },
            {
                "role": "assistant",
                "timestamp": "2026-12-02T10:00:02Z",
                "message": {"content": [{"type": "text", "text": "Fixed the login flow."}]},
            },
        ],
    )
    child = cursor / "projects" / "-tmp-project" / "agent-transcripts" / "parent-1" / "subagents" / "child-1.jsonl"
    write_jsonl(
        child,
        [
            {
                "role": "user",
                "timestamp": "2026-12-02T10:01:00Z",
                "content": "<user_query>Check the tests</user_query>",
            },
            {"role": "assistant", "timestamp": "2026-12-02T10:01:02Z", "content": "Tests passed."},
        ],
    )
    (cursor / "chats" / "workspace-hash" / "parent-1").mkdir(parents=True)
    (cursor / "chats" / "workspace-hash" / "parent-1" / "meta.json").write_text(
        json.dumps(
            {
                "title": "Login fix",
                "cwd": "/tmp/project",
                "createdAtMs": 1767225600000,
                "updatedAtMs": 1767225602000,
            }
        )
    )
    (cursor / "statsig-cache.json").write_text(json.dumps({"secret": "sk-should-not-be-imported-1234567890"}))

    server, task, port, secret = await start_broker(tmp_path, import_home=home)
    try:
        ws = await connect(port)
        await pair(ws, secret)
        ran = await rpc(ws, "imports.run", {"harnesses": ["cursor"], "sessions": True, "configs": False})
        assert ran["payload"]["sessions"]["sessions"] == 2, ran
        sessions = (await rpc(ws, "imports.sessions", {"limit": 20}))["payload"]["sessions"]
        by_title = {item.get("title"): item for item in sessions}
        parent_session = by_title["Login fix"]
        child_session = next(item for item in sessions if item.get("session_id") != parent_session["session_id"])
        assert parent_session["project"] == "/tmp/project"
        assert child_session["group_id"] == parent_session["group_id"]
        detail = (await rpc(ws, "thread.get", {"thread_id": parent_session["thread_id"]}))["payload"]
        assert [message["content"] for message in detail["messages"]] == ["Fix login", "Fixed the login flow."]
        child_detail = (await rpc(ws, "thread.get", {"thread_id": child_session["thread_id"]}))["payload"]
        assert [message["content"] for message in child_detail["messages"]] == ["Check the tests", "Tests passed."]
        assert "sk-should-not-be-imported" not in json.dumps(detail)
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_antigravity_ide_root_multi_batch_skip_and_metadata_refresh(tmp_path):
    home = tmp_path / "home"
    ide_root = home / ".gemini" / "antigravity-ide"
    ide_logs = ide_root / "brain" / "ide-1" / ".system_generated" / "logs"
    ide_transcript = ide_logs / "transcript_full.jsonl"
    write_jsonl(
        ide_transcript,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>IDE question</USER_REQUEST>",
                "created_at": "2026-12-03T10:00:00Z",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "IDE answer",
                "created_at": "2026-12-03T10:00:02Z",
            },
        ],
    )
    (ide_root / "projects.json").write_text(json.dumps({"/tmp/project-a": "p1"}))
    metadata_path = ide_root / "cache" / "conversation_metadata.json"
    metadata_path.parent.mkdir(parents=True)
    metadata_path.write_text(
        json.dumps(
            {
                "conversations": {
                    "ide-1": {"summary": {"Title": "Initial IDE title", "ProjectID": "p1"}},
                }
            }
        )
    )

    cli_logs = home / ".gemini" / "antigravity-cli" / "brain" / "big-1" / ".system_generated" / "logs"
    big_transcript = cli_logs / "transcript_full.jsonl"
    big_records = [
        {
            "step_index": 0,
            "source": "SYSTEM",
            "type": "SYSTEM_MESSAGE",
            "content": "<SYSTEM_MESSAGE>dispatch</SYSTEM_MESSAGE>",
        }
    ]
    big_records.extend(
        {"source": "PADDING", "type": "OTHER", "content": f"{index}-" + "x" * 5000} for index in range(200)
    )
    big_records.append(
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "content": "This second-batch assistant row must stay skipped.",
        }
    )
    write_jsonl(big_transcript, big_records)
    set_mtime_order(ide_transcript, big_transcript)

    server, task, port, secret = await start_broker(tmp_path, import_home=home)
    server.imports.run_budget_bytes = 400_000
    try:
        ws = await connect(port)
        await pair(ws, secret)
        first = await rpc(ws, "imports.run", {"harnesses": ["antigravity"], "sessions": True, "configs": False})
        assert first["payload"]["has_more"] is True, first
        big_key = next(key for key in server.imports.state["files"] if "big-1" in key)
        big_state = server.imports.state["files"][big_key]
        assert big_state["skip_dispatch"] is True, big_state
        assert big_state["complete"] is False
        assert big_state["offset"] < big_state["size"]
        assert big_state["messages"] == 0
        await ws.close()
    finally:
        await stop_broker(server, task)

    # Restart the broker to prove the multi-batch dispatch skip is durable.
    server, task, port, secret = await start_broker(tmp_path, import_home=home)
    server.imports.run_budget_bytes = 400_000
    try:
        ws = await connect(port)
        await pair(ws, secret)
        for _ in range(30):
            ran = await rpc(ws, "imports.run", {"harnesses": ["antigravity"], "sessions": True, "configs": False})
            if not ran["payload"]["has_more"]:
                break
        else:
            raise AssertionError("antigravity import did not finish")
        big_state = server.imports.state["files"][big_key]
        assert big_state["complete"] is True
        assert big_state["skip_dispatch"] is True
        assert big_state["messages"] == 0
        sessions = (await rpc(ws, "imports.sessions", {"limit": 20}))["payload"]["sessions"]
        assert len(sessions) == 1, sessions
        assert sessions[0]["group_id"] == "ide-1"
        assert sessions[0]["title"] == "Initial IDE title"
        assert sessions[0]["project"] == "/tmp/project-a"

        metadata_path.write_text(
            json.dumps(
                {
                    "conversations": {
                        "ide-1": {"summary": {"Title": "Refreshed IDE title", "ProjectID": "p2"}},
                    }
                }
            )
        )
        (ide_root / "projects.json").write_text(json.dumps({"/tmp/project-b": "p2"}))
        with ide_transcript.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "step_index": 2,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "content": "IDE follow-up",
                        "created_at": "2026-12-03T10:00:05Z",
                    }
                )
                + "\n"
            )
        for _ in range(10):
            ran = await rpc(ws, "imports.run", {"harnesses": ["antigravity"], "sessions": True, "configs": False})
            if not ran["payload"]["has_more"]:
                break
        else:
            raise AssertionError("antigravity metadata refresh did not finish")
        sessions = (await rpc(ws, "imports.sessions", {"limit": 20}))["payload"]["sessions"]
        assert len(sessions) == 1, sessions
        assert sessions[0]["title"] == "Refreshed IDE title"
        assert sessions[0]["project"] == "/tmp/project-b"
        detail = (await rpc(ws, "thread.get", {"thread_id": sessions[0]["thread_id"]}))["payload"]
        assert detail["title"] == "Refreshed IDE title"
        assert detail["project"] == "/tmp/project-b"
        assert [message["content"] for message in detail["messages"]] == [
            "IDE question",
            "IDE answer",
            "IDE follow-up",
        ]
        assert big_state["messages"] == 0
        assert all(thread.get("group_id") != "big-1" for thread in (await rpc(ws, "thread.list"))["payload"]["threads"])
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_cursor_metadata_cache_refreshes_and_attempt_cap_is_bounded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    cursor = home / ".cursor"
    sessions = []
    for index in range(5):
        session = (
            cursor / "projects" / "-tmp-project" / "agent-transcripts" / f"session-{index}" / f"session-{index}.jsonl"
        )
        write_jsonl(
            session,
            [
                {"role": "user", "timestamp": "2026-12-02T10:00:00Z", "content": f"Question {index}"},
                {"role": "assistant", "timestamp": "2026-12-02T10:00:02Z", "content": f"Answer {index}"},
            ],
        )
        chats = cursor / "chats" / "-tmp-project" / f"session-{index}"
        chats.mkdir(parents=True)
        (chats / "meta.json").write_text(json.dumps({"title": f"Title {index}", "cwd": "/tmp/project"}))
        sessions.append(chats / "meta.json")
    server, task, port, secret = await start_broker(tmp_path, import_home=home)
    try:
        monkeypatch.setattr(imports_module, "MAX_CURSOR_META_ENTRIES", 3)
        server.imports._cursor_meta_cache = None
        bounded = server.imports._cursor_meta_index()
        assert len(bounded) == 3
        scan = server.imports._metadata_scan_state("cursor")
        assert scan["warmed"] is False
        assert scan["position"] == "-tmp-project/session-2"
        sessions[0].write_text(json.dumps({"title": "Refreshed title", "cwd": "/tmp/project"}))
        ws = await connect(port)
        await pair(ws, secret)
        await rpc(ws, "imports.run", {"harnesses": ["cursor"], "sessions": False, "configs": True})
        resumed = server.imports._cursor_meta_index()
        assert set(resumed) == {f"session-{index}" for index in range(5)}
        scan = server.imports._metadata_scan_state("cursor")
        assert scan["warmed"] is True
        assert scan["position"] == ""
        await rpc(ws, "imports.run", {"harnesses": ["cursor"], "sessions": False, "configs": True})
        refreshed = server.imports._cursor_meta_index()
        assert refreshed["session-0"]["title"] == "Refreshed title"
        assert refreshed["session-3"]["title"] == "Title 3"
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_cursor_metadata_scan_budget_advances_cursor_and_retains_entries(tmp_path, monkeypatch):
    home = tmp_path / "home"
    cursor = home / ".cursor"
    for index in range(12):
        chat = cursor / "chats" / "-tmp-project" / f"session-{index:02d}"
        chat.mkdir(parents=True)
        (chat / "meta.json").write_text(
            json.dumps({"title": f"Chat {index}", "cwd": "/tmp/project", "padding": "x" * 40_000})
        )
    session = cursor / "projects" / "-tmp-project" / "agent-transcripts" / "session-00" / "session-00.jsonl"
    write_jsonl(session, [{"role": "user", "timestamp": "2026-12-02T10:00:00Z", "content": "hello"}])

    server, task, port, secret = await start_broker(tmp_path, import_home=home)
    monkeypatch.setattr(imports_module, "MAX_METADATA_READ_BYTES", 70_000)
    try:
        imports = server.imports
        first = imports._cursor_meta_index()
        assert set(first) == {"session-00"}
        scan = imports._metadata_scan_state("cursor")
        assert scan["warmed"] is False
        assert scan["position"] == "-tmp-project/session-00"
        assert 0 < imports._run_metadata_bytes <= imports_module.MAX_METADATA_READ_BYTES
        assert imports._run_read_bytes >= imports._run_metadata_bytes
        assert imports._has_more is True

        ws = await connect(port)
        await pair(ws, secret)
        imported_when_incomplete = []
        for _ in range(40):
            ran = await rpc(ws, "imports.run", {"harnesses": ["cursor"], "sessions": True, "configs": False})
            if not imports._metadata_scan_state("cursor").get("warmed"):
                listed = (await rpc(ws, "imports.sessions", {"limit": 5}))["payload"]["sessions"]
                imported_when_incomplete.extend(listed)
            assert imports._run_metadata_bytes <= imports_module.MAX_METADATA_READ_BYTES
            if not ran["payload"]["has_more"]:
                break
        else:
            raise AssertionError("cursor metadata scan did not finish")
        assert imported_when_incomplete == []
        scan = imports._metadata_scan_state("cursor")
        assert scan["warmed"] is True
        assert scan["position"] == ""
        listed = (await rpc(ws, "imports.sessions", {"limit": 5}))["payload"]["sessions"]
        assert len(listed) == 1 and listed[0]["title"] == "Chat 0", listed
        assert len(imports._cursor_meta_index()) == 12

        # A new sweep revalidates by mtime and size, so unchanged metadata is not re-read.
        await rpc(ws, "imports.run", {"harnesses": ["cursor"], "sessions": False, "configs": True})
        assert imports._metadata_scan_state("cursor")["warmed"] is True
        imports._cursor_meta_index()
        assert imports._run_metadata_bytes == 0
        await ws.close()
    finally:
        await stop_broker(server, task)
