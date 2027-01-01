"""Read and write the M2 native pin manifest (``openbrowser-native-pins-v1``).

Gate 2 captures the pins from real receipts; gates 3 and 4 consume the file instead of re-deriving
pins. The file binds the recognizer version, the installed binary, the launch spec, every program's
template hash, and one template argv hash per cell role. Its own hash is frozen in a sidecar so a
lane cannot silently run against different pins.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .native_provenance import SCHEMA_V4, NativeProvenanceError, is_hex64

SCHEMA = "openbrowser-native-pins-v1"
SCHEMA_V2 = "openbrowser-native-pins-v2"
SCHEMA_V3 = "openbrowser-native-pins-v3"
ENGINE_LIGHTWEIGHT = "lightweight-interactive"
ROLE_EXECUTE = "execute"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NativeProvenanceError(message)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def build_pins(
    *,
    recognizer_version: str,
    binary_sha256: str,
    spec_sha256: str,
    goldens_digest: str,
    program_templates: Mapping[str, Mapping[str, str]],
    role_argv_templates: Mapping[str, Mapping[str, str]] | None = None,
    schema: str = SCHEMA,
    catalog_hash: str | None = None,
    role_sequences: Mapping[str, Sequence[str]] | None = None,
    engine: str | None = None,
) -> dict[str, Any]:
    """Build a validated pins manifest.

    ``program_templates`` maps program -> {variant: template_sha256}; ``role_argv_templates`` maps
    ``arm:task`` -> {role: argv_template_sha256}.
    """
    _require(schema in (SCHEMA, SCHEMA_V2, SCHEMA_V3), f"unexpected pins schema: {schema!r}")
    _require(isinstance(recognizer_version, str) and recognizer_version.strip() != "", "recognizer version required")
    _require(is_hex64(binary_sha256), "binary_sha256 must be 64 lowercase hex characters")
    _require(is_hex64(spec_sha256), "spec_sha256 must be 64 lowercase hex characters")
    _require(is_hex64(goldens_digest), "goldens_digest must be 64 lowercase hex characters")
    programs: dict[str, dict[str, str]] = {}
    distinct: set[str] = set()
    for program, variants in program_templates.items():
        _require(bool(variants), f"program {program} has no variants")
        hashes = set(variants.values())
        _require(len(hashes) == 1, f"program {program} variants disagree on the template hash")
        for variant, digest in variants.items():
            _require(is_hex64(digest), f"{program}-{variant} template hash must be 64 lowercase hex characters")
        programs[program] = {"template_sha256": hashes.pop(), "variants": dict(sorted(variants.items()))}
        distinct.add(programs[program]["template_sha256"])
    roles: dict[str, Any] = {}
    if schema == SCHEMA_V3:
        _require(engine == ENGINE_LIGHTWEIGHT, "v3 pins must declare the lightweight engine")
        _require(role_argv_templates in (None, {}), "v3 lightweight pins must not carry launch argv templates")
        _require(role_sequences is not None, "v3 pins require per-cell role sequences")
        for cell, sequence in role_sequences.items():
            _require(":" in cell, f"role pin key must be arm:task, got {cell!r}")
            names = list(sequence)
            _require(bool(names), f"cell {cell} has no roles")
            _require(all(isinstance(name, str) and name for name in names), f"cell {cell} has a malformed role")
            _require(len(set(names)) == len(names), f"cell {cell} repeats a role")
            roles[cell] = names
    else:
        _require(engine is None, "only v3 pins may declare an engine")
        _require(role_sequences is None, "per-cell role sequences require v3 pins")
        _require(role_argv_templates is not None, "pins require per-role argv templates")
        for cell, by_role in role_argv_templates.items():
            _require(":" in cell, f"role pin key must be arm:task, got {cell!r}")
            _require(bool(by_role), f"cell {cell} has no role argv templates")
            for role, digest in by_role.items():
                _require(is_hex64(digest), f"{cell} role {role} argv template must be 64 lowercase hex characters")
            roles[cell] = dict(by_role)
    if schema == SCHEMA_V2:
        _require(is_hex64(catalog_hash), "an MCP pins manifest requires the native catalog hash")
    if schema == SCHEMA_V3:
        _require(is_hex64(catalog_hash), "a lightweight pins manifest requires the native catalog hash")
    pins: dict[str, Any] = {
        "schema": schema,
        "recognizer_version": recognizer_version,
        "binary_sha256": binary_sha256,
        "spec_sha256": spec_sha256,
        "goldens_digest": goldens_digest,
        "programs": dict(sorted(programs.items())),
        "roles": dict(sorted(roles.items())),
        "program_count": len(programs),
        "distinct_program_templates": len(distinct),
    }
    if catalog_hash is not None:
        pins["catalog_hash"] = catalog_hash
    if schema == SCHEMA_V3:
        pins["engine"] = ENGINE_LIGHTWEIGHT
        pins["receipt_schema"] = SCHEMA_V4
    pins["pins_sha256"] = hashlib.sha256(_canonical(pins).encode()).hexdigest()
    return pins


def write_pins(path: Path, pins: Mapping[str, Any]) -> Path:
    """Write the pins manifest and its ``.sha256`` sidecar; return the path."""
    digest = pins.get("pins_sha256")
    _require(is_hex64(digest), "pins manifest has no valid pins_sha256")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(pins), indent=2, sort_keys=True) + "\n")
    path.with_name(path.name + ".sha256").write_text(f"{digest}\n")
    return path


def load_pins(path: Path) -> dict[str, Any]:
    """Load and verify the pins manifest, its self-hash, and its sidecar."""
    data = json.loads(path.read_text())
    _require(isinstance(data, dict), "pins manifest must be an object")
    schema = data.get("schema")
    _require(schema in (SCHEMA, SCHEMA_V2, SCHEMA_V3), f"unexpected pins schema: {schema!r}")
    if schema == SCHEMA_V2:
        _require(is_hex64(data.get("catalog_hash")), "MCP pins manifest has no valid catalog hash")
    if schema == SCHEMA_V3:
        _require(data.get("engine") == ENGINE_LIGHTWEIGHT, "lightweight pins manifest has no engine identity")
        _require(data.get("receipt_schema") == SCHEMA_V4, "lightweight pins manifest has no v4 receipt schema")
        _require(is_hex64(data.get("catalog_hash")), "lightweight pins manifest has no valid catalog hash")
        roles = data.get("roles")
        _require(isinstance(roles, dict) and bool(roles), "lightweight pins manifest has no roles")
        for cell, sequence in roles.items():
            _require(isinstance(cell, str) and ":" in cell, f"role pin key must be arm:task, got {cell!r}")
            _require(
                isinstance(sequence, list)
                and bool(sequence)
                and all(isinstance(role, str) and role for role in sequence)
                and len(set(sequence)) == len(sequence),
                f"lightweight pins cell {cell} has a malformed role sequence",
            )
    digest = data.get("pins_sha256")
    _require(is_hex64(digest), "pins manifest has no valid pins_sha256")
    body = {key: value for key, value in data.items() if key != "pins_sha256"}
    _require(hashlib.sha256(_canonical(body).encode()).hexdigest() == digest, "pins manifest self-hash mismatch")
    sidecar = path.with_name(path.name + ".sha256")
    _require(sidecar.exists(), f"pins sidecar missing: {sidecar.name}")
    _require(sidecar.read_text().strip() == digest, "pins sidecar does not match the manifest")
    return data


def cell_templates(pins: Mapping[str, Any]) -> dict[str, str]:
    """Return ``arm:task -> template_sha256`` for templates with one program per cell."""
    templates: dict[str, str] = {}
    programs = pins.get("programs") or {}
    for cell, roles in role_sequences(pins).items():
        if len(roles) != 1:
            continue
        task = cell.split(":", 1)[1]
        program = programs.get(task)
        if program is not None:
            templates[cell] = program["template_sha256"]
    return templates


def role_argv_templates(pins: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Return ``arm:task -> {role: argv_template_sha256}``."""
    if pins.get("schema") == SCHEMA_V3:
        return {}
    return {cell: dict(roles) for cell, roles in (pins.get("roles") or {}).items()}


def role_sequences(pins: Mapping[str, Any]) -> dict[str, list[str]]:
    """Return ``arm:task -> ordered role names`` for every pins schema."""
    roles = pins.get("roles") or {}
    if pins.get("schema") == SCHEMA_V3:
        return {cell: list(sequence) for cell, sequence in roles.items()}
    return {cell: list(by_role) for cell, by_role in roles.items()}


def is_lightweight_pins(pins: Mapping[str, Any]) -> bool:
    """Return whether these pins declare the lightweight engine and v4 receipts."""
    return pins.get("schema") == SCHEMA_V3


def invocation_program_templates(pins: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Return ``arm:task -> {role: program_template_sha256}`` for multi-invocation cells."""
    programs = pins.get("programs") or {}
    templates: dict[str, dict[str, str]] = {}
    for cell, roles in role_sequences(pins).items():
        if len(roles) <= 1:
            continue
        task = cell.split(":", 1)[1]
        by_role: dict[str, str] = {}
        for role in roles:
            program_name = {"login": "auth-login", "read": "auth-read"}.get(role, task)
            program = programs.get(program_name)
            if program is None:
                raise NativeProvenanceError(f"pins are missing program {program_name} for {cell} role {role}")
            by_role[role] = program["template_sha256"]
        templates[cell] = by_role
    return templates


def require_complete(pins: Mapping[str, Any], *, programs: Sequence[str], cells: Sequence[str]) -> None:
    """Fail unless the manifest covers every expected program and cell."""
    have_programs = set(pins.get("programs") or {})
    _require(have_programs == set(programs), f"pins cover programs {sorted(have_programs)}, expected {sorted(programs)}")
    sequences = role_sequences(pins)
    for cell in cells:
        _require(cell in sequences, f"pins are missing role templates for {cell}")
