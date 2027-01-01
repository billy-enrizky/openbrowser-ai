"""Every explicit state machine in the package must be registered.

The human registry lives in ``local_docs/program/state-machines/registry.md``.
This test enforces the same contract in CI with a tracked manifest. A new
module that defines a phase, state, or status enum, or a machine, lease, probe,
lifecycle, loop, or watchdog class, fails this test until it is registered as a
machine or declared stateless with a reason.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src" / "openbrowser"
MANIFEST_PATH = ROOT / "tests" / "state_machine_manifest.json"
ENUM_HINTS = ("Phase", "State", "Status")
CLASS_SUFFIXES = ("Machine", "Lease", "Probe", "Lifecycle", "Loop", "Watchdog")
MACHINE_ID = re.compile(r"^M\d{2}[a-z]?$")


def load_manifest() -> dict[str, dict[str, object]]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def str_state_singletons(tree: ast.AST, class_name: str) -> int:
    """Count ``ClassName.MEMBER = ClassName("...")`` module-level singletons.

    The config status fast path replaces ``enum.StrEnum`` with a ``str``
    subclass that carries pre-built singleton members so importing the module
    avoids the enum import graph. Such a class is still a state enum, so the
    scanner must keep detecting it.
    """
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if not (isinstance(func, ast.Name) and func.id == class_name):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == class_name
                and target.attr.isupper()
            ):
                count += 1
    return count


def scan_candidates() -> dict[str, list[str]]:
    candidates: dict[str, list[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        hits: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = {getattr(base, "id", getattr(base, "attr", "")) for base in node.bases}
            if bases & {"Enum", "StrEnum", "IntEnum"} and any(hint in node.name for hint in ENUM_HINTS):
                hits.append(node.name)
            if (
                "str" in bases
                and any(hint in node.name for hint in ENUM_HINTS)
                and str_state_singletons(tree, node.name) >= 2
            ):
                hits.append(node.name)
            if node.name.endswith(CLASS_SUFFIXES):
                hits.append(node.name)
        if hits:
            candidates[path.relative_to(SRC).as_posix()] = hits
    return candidates


def test_every_stateful_candidate_is_registered() -> None:
    manifest = load_manifest()
    candidates = scan_candidates()
    missing = sorted(set(candidates) - set(manifest))
    assert not missing, (
        "unregistered stateful modules: "
        + ", ".join(f"{path} ({', '.join(candidates[path])})" for path in missing)
        + ". Add them to tests/state_machine_manifest.json as a machine or a stateless reason."
    )


def test_manifest_entries_exist_and_are_explicit() -> None:
    manifest = load_manifest()
    problems = []
    for relative, entry in manifest.items():
        if not (SRC / relative).is_file():
            problems.append(f"{relative}: missing file")
            continue
        has_machines = "machines" in entry
        has_stateless = "stateless" in entry
        if has_machines == has_stateless:
            problems.append(f"{relative}: exactly one of machines or stateless is required")
            continue
        if has_machines:
            machines = entry["machines"]
            if not isinstance(machines, list) or not machines:
                problems.append(f"{relative}: machines must be a non-empty list")
            else:
                for machine in machines:
                    if not isinstance(machine, str) or not MACHINE_ID.match(machine):
                        problems.append(f"{relative}: invalid machine id {machine!r}")
        elif not isinstance(entry["stateless"], str) or not entry["stateless"].strip():
            problems.append(f"{relative}: stateless reason must be a non-empty string")
    assert not problems, "; ".join(problems)


def test_no_manifest_entry_misses_a_candidate() -> None:
    """A manifest entry for a file with no detected machine is allowed but audited."""
    candidates = scan_candidates()
    stale = sorted(set(load_manifest()) - set(candidates))
    assert stale == [], f"manifest entries no longer detected as stateful: {stale}"


def test_str_singleton_state_classes_stay_stateful() -> None:
    candidates = scan_candidates()
    assert "config_lifecycle.py" in candidates
    assert "ConfigFilePhase" in candidates["config_lifecycle.py"]
