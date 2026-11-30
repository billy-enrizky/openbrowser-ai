"""Lane-level native program preflight.

The native runtime is selected per cell for a whole lane, never per row. Before the first sample the
runner writes each candidate program with a fixture-shaped origin and the run-owned storage-state
path, runs the measured binary's ``__recognize-program`` subcommand on it, and keeps a cell native
only when every required role is recognized on that exact binary. Rows then carry the same
``native_preflight`` record, and a Python row inside a native-declared cell invalidates the lane.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .native_provenance import NativeProvenanceError, validate_preflight

logger = logging.getLogger(__name__)

ORIGIN = "http://127.0.0.1:50001"
STORAGE = "/tmp/run/storage_state.json"
RECOGNIZER_VERSION = "native-program-v2"

ROLES: dict[str, tuple[str, ...]] = {
    "wizard": ("execute",),
    "modal": ("execute",),
    "download": ("execute",),
    "tabs": ("execute",),
    "auth": ("login", "read"),
}


def _programs() -> dict[str, dict[str, str]]:
    from .adapters.openbrowser import _fast_download, _fast_login, _fast_modal, _fast_tabs, _fast_wizard, _read_account

    return {
        "wizard": {"execute": _fast_wizard(ORIGIN + "/wizard")},
        "modal": {"execute": _fast_modal(ORIGIN + "/modal")},
        "download": {"execute": _fast_download(ORIGIN + "/download")},
        "tabs": {"execute": _fast_tabs(ORIGIN + "/tabs")},
        "auth": {
            "login": _fast_login(ORIGIN + "/login", STORAGE),
            "read": _read_account(ORIGIN + "/account"),
        },
    }


def _recognize(binary: Path, program: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [str(binary), "__recognize-program", str(program)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    for line in reversed(completed.stdout.splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise NativeProvenanceError(
        f"__recognize-program produced no JSON (rc {completed.returncode}): {completed.stderr[-300:]}"
    )


def run_preflight(
    binary: Path,
    workdir: Path,
    *,
    expected_binary_sha256: str | None = None,
    recognizer_version: str = RECOGNIZER_VERSION,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Recognize every M2 program on ``binary`` and return ``task -> role -> record``."""
    if not binary.exists():
        raise NativeProvenanceError(f"native binary not found for preflight: {binary}")
    binary_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    if expected_binary_sha256 is not None and binary_sha != expected_binary_sha256:
        raise NativeProvenanceError(
            f"preflight binary {binary_sha[:12]} does not match the pinned entry {expected_binary_sha256[:12]}"
        )
    workdir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for task, roles in _programs().items():
        task_results: dict[str, dict[str, Any]] = {}
        for role, source in roles.items():
            path = workdir / f"preflight-{task}-{role}.py"
            path.write_text(source)
            payload = _recognize(binary, path)
            record = validate_preflight(payload, expected_binary_sha256=binary_sha)
            if record["ok"] and record["recognizer_version"] != recognizer_version:
                record = {
                    "ok": False,
                    "reason": f"recognizer {record['recognizer_version']} != pinned {recognizer_version}",
                    "recognizer_version": record["recognizer_version"],
                }
            task_results[role] = record
        results[task] = task_results
    return results


def declared_cells(
    requested: Sequence[tuple[str, str]],
    preflights: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Split requested cells into native-declared and Python-declared with reasons."""
    declared: list[tuple[str, str]] = []
    undeclared: list[dict[str, str]] = []
    for arm, task in requested:
        roles = preflights.get(task) or {}
        failed = [role for role in ROLES.get(task, ()) if not (roles.get(role) or {}).get("ok")]
        if failed:
            undeclared.append({"cell": f"{arm}:{task}", "reason": f"preflight not native for roles {failed}"})
            continue
        declared.append((arm, task))
    return declared, undeclared


def cell_preflight(
    preflights: Mapping[str, Mapping[str, Mapping[str, Any]]], task: str
) -> dict[str, dict[str, Any]]:
    """Return the row-level preflight record for one task."""
    return {role: dict(record) for role, record in (preflights.get(task) or {}).items()}
