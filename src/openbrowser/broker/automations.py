"""Scheduled work that creates durable threads and approval requests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from .protocol import new_id, now_ms
from .store import read_versioned, write_versioned


class AutomationStore:
    def __init__(self, path: Path, emit, thread_store, terminal_manager) -> None:
        self.path = path
        self.emit = emit
        self.thread_store = thread_store
        self.terminal_manager = terminal_manager
        self.automations: dict[str, dict[str, Any]] = {}
        _, data = read_versioned(path)
        if isinstance(data, list):
            self.automations = {
                item["automation_id"]: item
                for item in data
                if isinstance(item, dict) and isinstance(item.get("automation_id"), str)
            }
        self.running: set[str] = set()
        self._running = self.running
        self.task: asyncio.Task | None = None
        recovered = False
        for automation in self.automations.values():
            if automation.get("run_state") == "running":
                automation["run_state"] = "in_doubt"
                recovered = True
        if recovered:
            self._save()

    def _save(self) -> None:
        write_versioned(self.path, list(self.automations.values()))

    def list(self) -> list[dict[str, Any]]:
        return sorted(self.automations.values(), key=lambda item: item.get("next_run_at_ms", 0))

    async def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()[:120]
        if not name:
            raise ValueError("automation name is required")
        interval = int(payload.get("interval_seconds", 3600))
        if interval < 5 or interval > 365 * 24 * 3600:
            raise ValueError("interval_seconds must be between 5 and 31536000")
        argv = payload.get("argv")
        if argv is not None and (
            not isinstance(argv, list) or not all(isinstance(item, str) and item for item in argv)
        ):
            raise ValueError("argv must be a string array")
        automation = {
            "automation_id": new_id(),
            "name": name,
            "prompt": str(payload.get("prompt") or "")[:10000],
            "argv": argv,
            "cwd": str(payload.get("cwd") or ""),
            "interval_seconds": interval,
            "enabled": bool(payload.get("enabled", True)),
            "created_at_ms": now_ms(),
            "last_run_at_ms": None,
            "next_run_at_ms": now_ms() + interval * 1000,
        }
        previous = dict(self.automations)
        self.automations[automation["automation_id"]] = automation
        try:
            self._save()
            await self.emit("automation.created", {"automation": automation})
        except Exception:
            self.automations = previous
            self._save()
            raise
        return automation

    async def update(self, automation_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        automation = self.automations.get(automation_id)
        if automation is None:
            raise ValueError("unknown automation")
        previous = {key: dict(value) for key, value in self.automations.items()}
        if "enabled" in patch:
            automation["enabled"] = bool(patch["enabled"])
        if "interval_seconds" in patch:
            interval = int(patch["interval_seconds"])
            if interval < 5 or interval > 365 * 24 * 3600:
                raise ValueError("invalid interval_seconds")
            automation["interval_seconds"] = interval
            automation["next_run_at_ms"] = now_ms() + interval * 1000
        if "name" in patch:
            automation["name"] = str(patch["name"])[:120]
        try:
            self._save()
            await self.emit("automation.updated", {"automation": automation})
        except Exception:
            self.automations = previous
            self._save()
            raise
        return automation

    async def delete(self, automation_id: str) -> dict[str, Any]:
        previous = dict(self.automations)
        automation = self.automations.pop(automation_id, None)
        if automation is None:
            raise ValueError("unknown automation")
        try:
            self._save()
            await self.emit("automation.deleted", {"automation_id": automation_id})
        except Exception:
            self.automations = previous
            self._save()
            raise
        return {"automation_id": automation_id, "deleted": True}

    def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(1)
                await self._run_due(now_ms())
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(1)

    async def _run_due(self, now: int) -> None:
        """Run each due automation at most once, never concurrently with itself."""
        for automation in list(self.automations.values()):
            automation_id = automation.get("automation_id")
            if not isinstance(automation_id, str) or automation_id in self.running:
                continue
            if not automation.get("enabled") or int(automation.get("next_run_at_ms", 0)) > now:
                continue
            await self._run(automation, now)

    async def _run(self, automation: dict[str, Any], now: int) -> None:
        automation_id = str(automation["automation_id"])
        if automation_id in self.running:
            return
        self.running.add(automation_id)
        automation["last_run_at_ms"] = now
        automation["run_id"] = new_id()
        automation["run_slot_ms"] = now
        automation["run_state"] = "running"
        # Claim the next slot before side effects so a crash cannot re-fire it.
        automation["next_run_at_ms"] = now + int(automation["interval_seconds"]) * 1000
        self._save()
        try:
            await self._execute(automation)
            automation["run_state"] = "completed"
        except Exception:
            automation["run_state"] = "failed"
            raise
        finally:
            automation["next_run_at_ms"] = now_ms() + int(automation["interval_seconds"]) * 1000
            self.running.discard(automation_id)
            self._save()

    async def _execute(self, automation: dict[str, Any]) -> None:
        thread = await self.thread_store.create(
            {
                "title": f"Automation: {automation['name']}",
                "project": automation.get("cwd", ""),
                "permission_mode": "supervised",
            }
        )
        if automation.get("prompt"):
            await self.thread_store.append_message(
                thread["thread_id"], {"role": "user", "kind": "automation", "content": automation["prompt"]}
            )
        request_id = None
        if automation.get("argv"):
            request = self.terminal_manager.request(
                {
                    "argv": automation["argv"],
                    "cwd": automation.get("cwd") or str(Path.cwd()),
                    "env_keys": [],
                    "permission_mode": "supervised",
                    "provenance": {"kind": "automation", "automation_id": automation["automation_id"]},
                    "timeout_seconds": 300,
                    "thread_id": thread["thread_id"],
                }
            )
            request_id = request.request_id
            await self.emit(
                "approval.requested",
                {
                    "request_id": request.request_id,
                    "command_hash": request.command_hash,
                    "argv": request.argv,
                    "cwd": request.cwd,
                    "env_keys": request.env_keys,
                    "permission_mode": request.permission_mode,
                    "provenance": request.provenance,
                },
            )
        await self.emit(
            "automation.fired",
            {
                "automation_id": automation["automation_id"],
                "thread_id": thread["thread_id"],
                "request_id": request_id,
                "requires_approval": request_id is not None,
            },
        )
