#!/usr/bin/env python3
"""Install the four agents through the broker on a clean home folder.

Starts the compiled broker with a temporary home folder and a temporary data folder,
pairs the way the extension does, asks setup.status, then asks agent.install for Codex,
Claude Code, Cursor and OpenCode. Each install must reach the done progress event, and
setup.status must then report the agent installed with its version.

The broker's home folder is a temporary folder, so the computer's own agents and
settings never take part. Writes a JSON receipt and exits 1 when an agent is missing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import websockets

EXT_ID = "a" * 32
EXT_ORIGIN = f"chrome-extension://{EXT_ID}"
AGENTS = ("codex", "claude-code", "cursor", "opencode")
DEFAULT_SECONDS = 900.0
READY_SECONDS = 30.0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def broker_binary(value: str | None) -> Path:
    if value:
        path = Path(value)
        if sys.platform == "win32" and not path.exists():
            with_exe = path.with_name(path.name + ".exe")
            if with_exe.exists():
                return with_exe
        return path
    name = "openbrowser-broker.exe" if sys.platform == "win32" else "openbrowser-broker"
    return Path("rust") / "target" / "debug" / name


class Rpc:
    """One paired connection. Events that arrive while a reply is awaited are kept."""

    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self.events: list[dict[str, Any]] = []

    async def call(self, msg_type: str, payload: dict[str, Any], seconds: float = 30.0) -> dict[str, Any]:
        request_id = uuid.uuid4().hex[:12]
        frame = {"v": 1, "type": msg_type, "id": request_id, "payload": payload}
        await self.ws.send(json.dumps(frame))
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{msg_type}: reply timeout")
            message = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=remaining))
            if message.get("type") == "event":
                self.events.append(message)
                continue
            if message.get("id") == request_id:
                return message

    async def wait_event(
        self, event_name: str, agent_id: str, states: tuple[str, ...], seconds: float
    ) -> dict[str, Any]:
        def matches(message: dict[str, Any]) -> bool:
            return (
                message.get("type") == "event"
                and message.get("event") == event_name
                and message.get("payload", {}).get("agent_id") == agent_id
                and message.get("payload", {}).get("state") in states
            )

        for index, message in enumerate(self.events):
            if matches(message):
                return self.events.pop(index)
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{agent_id}: {event_name} timeout")
            message = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=remaining))
            if message.get("type") == "event":
                self.events.append(message)
                if matches(message):
                    self.events.remove(message)
                    return message


async def wait_ready(ready: Path, child: Any, seconds: float = READY_SECONDS) -> dict[str, Any]:
    """Wait for the broker's ready file, in a worker so the event loop stays free."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = await asyncio.to_thread(ready.is_file)
        if found:
            body = await asyncio.to_thread(ready.read_text)
            return json.loads(body)
        if child.returncode is not None:
            raise RuntimeError(f"broker exited with code {child.returncode} before its ready file")
        await asyncio.sleep(0.1)
    raise TimeoutError("the broker did not write its ready file")


async def run(args: argparse.Namespace) -> dict[str, Any]:
    broker = broker_binary(args.broker).resolve()
    if not broker.is_file():
        raise FileNotFoundError(f"broker binary not found: {broker}")
    work = Path(tempfile.mkdtemp(prefix="openbrowser-agent-install-"))
    home = work / "home"
    data = work / "data"
    home.mkdir()
    data.mkdir()
    secret = "test-broker-install-secret-0123456789abcdef"
    secret_file = work / "pairing-secret"
    secret_file.write_text(secret + "\n")
    ready = work / "ready.json"
    port = free_port()
    log_path = work / "broker.log"
    env = dict(os.environ)
    env["OPENBROWSER_BROKER_SECRET_BACKEND"] = "file"
    env["NO_COLOR"] = "1"
    command = [
        str(broker),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--data-dir",
        str(data),
        "--extension-id",
        EXT_ID,
        "--pairing-secret-file",
        str(secret_file),
        "--harness-home",
        str(home),
        "--no-auto-import",
        "--ready-file",
        str(ready),
    ]
    if args.hermetic:
        command.append("--no-local-harness-discovery")
    receipt: dict[str, Any] = {
        "schema": "openbrowser-broker-agent-install-check-v1",
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "broker": str(broker),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agents": [],
        "ok": False,
    }
    child = None
    log = await asyncio.to_thread(log_path.open, "wb")
    try:
        child = await asyncio.create_subprocess_exec(
            *command,
            stdout=log,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=os.name != "nt",
        )
        await wait_ready(ready, child)
        async with websockets.connect(
            f"ws://127.0.0.1:{port}",
            origin=EXT_ORIGIN,
            max_size=16 * 1024 * 1024,
            open_timeout=15,
        ) as ws:
            rpc = Rpc(ws)
            paired = await rpc.call("pair", {"secret": secret})
            if paired.get("type") != "pair.ok":
                raise RuntimeError(f"pairing failed: {paired}")
            status = await rpc.call("setup.status", {})
            if status.get("type") != "setup.status.ok":
                raise RuntimeError(f"setup.status failed: {status}")
            before = {agent["id"]: agent for agent in status["payload"]["agents"]}
            receipt["clean_start"] = not any(bool(agent.get("installed")) for agent in before.values())
            for agent_id in args.agents:
                started = time.monotonic()
                row: dict[str, Any] = {
                    "id": agent_id,
                    "installed_before": bool(before.get(agent_id, {}).get("installed")),
                }
                receipt["agents"].append(row)
                try:
                    reply = await rpc.call("agent.install", {"agent_id": agent_id})
                    if reply.get("type") != "agent.install.ok":
                        raise RuntimeError(f"agent.install refused: {reply}")
                    row["started"] = bool(reply["payload"].get("started"))
                    event = await rpc.wait_event("agent.install.progress", agent_id, ("done", "failed"), args.seconds)
                    row["state"] = event["payload"].get("state")
                    row["error"] = event["payload"].get("error")
                    if row["state"] != "done":
                        raise RuntimeError(f"install failed: {row['error']}")
                    after = await rpc.call("setup.status", {}, seconds=60)
                    if after.get("type") != "setup.status.ok":
                        raise RuntimeError(f"setup.status failed: {after}")
                    found = next(a for a in after["payload"]["agents"] if a["id"] == agent_id)
                    row["installed_after"] = bool(found.get("installed"))
                    row["version"] = found.get("version")
                    row["ready"] = bool(found.get("ready"))
                    if not row["installed_after"]:
                        raise RuntimeError("setup.status does not see the agent after its install")
                    if not row.get("version"):
                        raise RuntimeError("the installed agent did not answer its version command")
                    row["ok"] = True
                except Exception as error:
                    row["ok"] = False
                    row["error"] = row.get("error") or f"{type(error).__name__}: {error}"
                finally:
                    row["seconds"] = round(time.monotonic() - started, 2)
                    print(json.dumps(row), flush=True)
        receipt["ok"] = all(agent.get("ok") for agent in receipt["agents"])
    except Exception as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
        receipt["ok"] = False
    finally:
        if child is not None and child.returncode is None:
            child.terminate()
            try:
                await asyncio.wait_for(child.wait(), timeout=10)
            except TimeoutError:
                child.kill()
                await child.wait()
        await asyncio.to_thread(log.close)
        tail = await asyncio.to_thread(log_path.read_text, "utf-8", "replace") if log_path.is_file() else ""
        receipt["broker_log_tail"] = tail[-2000:]
        receipt["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if args.output:
            await asyncio.to_thread(Path(args.output).write_text, json.dumps(receipt, indent=1))
        await asyncio.to_thread(shutil.rmtree, work, True)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", help="path to the openbrowser-broker binary")
    parser.add_argument("--output", help="write the JSON receipt here")
    parser.add_argument("--agents", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="seconds one install may take")
    parser.add_argument(
        "--hermetic",
        action="store_true",
        help="look for agents only inside the temporary home, for a computer that has agents already",
    )
    args = parser.parse_args()
    receipt = asyncio.run(run(args))
    summary = {
        "ok": receipt.get("ok"),
        "agents": [
            {
                "id": agent.get("id"),
                "ok": agent.get("ok"),
                "version": agent.get("version"),
                "seconds": agent.get("seconds"),
                "error": agent.get("error"),
            }
            for agent in receipt.get("agents", [])
        ],
        "error": receipt.get("error"),
    }
    print(json.dumps(summary), flush=True)
    return 0 if receipt.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
