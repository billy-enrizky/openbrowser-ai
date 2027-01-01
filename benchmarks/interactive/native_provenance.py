"""Validate native-runtime provenance before a benchmark row can claim native execution.

The native runtime is allowed to fall back to Python. A fallback row is a Python row and must
never support a native CPU claim. This module is the fail-closed gate between a runtime receipt
and the benchmark row that records it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

logger = logging.getLogger(__name__)

SCHEMA_V1 = "openbrowser-native-runtime-receipt-v1"
SCHEMA_V2 = "openbrowser-native-runtime-receipt-v2"
SCHEMA_V3 = "openbrowser-native-runtime-receipt-v3"
SCHEMA_V4 = "openbrowser-native-runtime-receipt-v4"
ENGINE_LIGHTWEIGHT = "lightweight-interactive"
SCHEMA = SCHEMA_V1  # frozen M1 flat-path schema
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")
_V4_CLI_KEYS = frozenset(
    {
        "schema",
        "engine",
        "recognizer_version",
        "program_sha256",
        "program_template_sha256",
        "binary_sha256",
        "spec_sha256",
        "native_executed",
        "fallback_reason",
        "surface",
    }
)
_V4_MCP_KEYS = _V4_CLI_KEYS | {"context_id"}
_V4_FORBIDDEN_KEYS = frozenset(
    {"browser", "browser_identity", "effective_launch", "action_program", "action_program_sha256"}
)


class NativeProvenanceError(ValueError):
    """A row cannot support a native claim."""


def receipts_from_output(stdout: str) -> list[dict[str, Any]]:
    """Return every native receipt printed by one measured arm, in invocation order.

    A task may invoke the CLI more than once (auth login + reset-before read); each invocation prints its own JSON
    line, and the row must be able to prove every invocation was native.
    """
    receipts: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, Mapping) and isinstance(payload.get("_native_runtime"), Mapping):
            receipts.append(dict(payload["_native_runtime"]))
    return receipts


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NativeProvenanceError(message)


def is_hex64(value: Any) -> bool:
    """Return whether a value is a 64-character lowercase hex digest."""
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def _hex64(value: Any, field: str) -> str:
    _require(is_hex64(value), f"{field} must be 64 lowercase hex characters")
    return cast(str, value)


def validate_receipt(receipt: Mapping[str, Any], *, declared_native: bool) -> dict[str, Any]:
    """Validate one runtime receipt and return the row-level provenance fields.

    With ``declared_native=True`` the receipt must prove native execution. A fallback receipt is
    rejected because it cannot be part of a native-claimed cell.
    """
    schema = receipt.get("schema")
    _require(
        schema in (SCHEMA_V1, SCHEMA_V2, SCHEMA_V3, SCHEMA_V4),
        f"unexpected receipt schema: {schema!r}",
    )
    if schema == SCHEMA_V4:
        return _validate_lightweight_receipt(receipt, declared_native=declared_native)
    is_v3 = schema == SCHEMA_V3
    is_v2 = schema in (SCHEMA_V2, SCHEMA_V3)
    binary_sha = _hex64(receipt.get("binary_sha256"), "binary_sha256")
    recognizer = receipt.get("recognizer_version")
    _require(isinstance(recognizer, str) and recognizer.strip() != "", "recognizer_version must be non-empty")
    native = receipt.get("native_executed")
    _require(isinstance(native, bool), "native_executed must be a boolean")
    fallback = receipt.get("fallback_reason")
    program = receipt.get("action_program")
    program_sha = receipt.get("action_program_sha256")
    spec_sha = receipt.get("spec_sha256")
    browser_identity = _validated_browser_identity(receipt.get("browser") or receipt.get("browser_identity"))
    effective_launch = _validated_effective_launch(receipt.get("effective_launch"), require_template=is_v2)
    program_template_sha: str | None = None
    if is_v2:
        program_sha = receipt.get("program_sha256")
        program_template_sha = receipt.get("program_template_sha256")
        _require(program is None, "v2 receipts identify the program by hash, not by an embedded action program")
    surface: str | None = None
    context_id: str | None = None
    if is_v3:
        surface = receipt.get("surface")
        _require(surface == "mcp", "v3 receipts are MCP-surface receipts")
        context_id = receipt.get("context_id")
        _require(
            isinstance(context_id, str) and len(context_id) == 32 and all(c in "0123456789abcdef" for c in context_id),
            "v3 receipts need a 32-hex context_id",
        )
    if native:
        _require(fallback is None, "native receipt must not carry a fallback reason")
        _require(_hex64(spec_sha, "spec_sha256") == spec_sha, "native receipt needs the launch spec hash")
        if is_v2:
            _require(_hex64(program_sha, "program_sha256") == program_sha, "native receipt needs the raw program hash")
            _require(
                _hex64(program_template_sha, "program_template_sha256") == program_template_sha,
                "native receipt needs the program template hash",
            )
            _require(isinstance(browser_identity, Mapping), "v2 native receipt needs a browser identity block")
            _require(
                isinstance(effective_launch, Mapping)
                and "argv_template_sha256" in effective_launch
                and "blank_page_policy" in effective_launch,
                "v2 native receipt needs the effective launch template and policy",
            )
        else:
            _require(
                isinstance(program, (Mapping, list)) and bool(program), "native receipt needs a non-empty action_program"
            )
            expected = canonical_program_sha256(cast("Mapping[str, Any] | list[Any]", program))
            _require(
                _hex64(program_sha, "action_program_sha256") == expected,
                "action_program_sha256 does not match the canonical action program",
            )
    else:
        _require(isinstance(fallback, str) and fallback.strip() != "", "fallback receipt needs a reason")
        _require(program is None and program_sha is None, "fallback receipt must not carry an action program or hash")
        _require(spec_sha is None, "fallback receipt must not carry a launch spec hash")
    if declared_native:
        _require(bool(native), f"native cell contains a Python fallback row: {fallback}")
    result = {
        "schema": schema,
        "binary_sha256": binary_sha,
        "recognizer_version": cast(str, recognizer).strip(),
        "action_program": program,
        "action_program_sha256": program_sha,
        "action_program_template_sha256": program_template_sha,
        "spec_sha256": spec_sha,
        "browser_identity": browser_identity,
        "effective_launch": effective_launch,
        "native_executed": native,
        "fallback_reason": fallback,
    }
    if is_v3:
        result["surface"] = surface
        result["context_id"] = context_id
    return result


def _validate_lightweight_receipt(receipt: Mapping[str, Any], *, declared_native: bool) -> dict[str, Any]:
    """Validate a v4 lightweight-engine receipt and return common provenance fields.

    The lightweight engine has no browser process, so v4 carries an explicit engine identity instead of a browser
    identity or launch argv. It must never carry any Chrome-launch field; the exact key check keeps a v4 receipt
    from being confused with a v2/v3 browser receipt.
    """
    surface = receipt.get("surface")
    _require(surface in ("cli", "mcp"), "v4 receipt surface must be cli or mcp")
    forbidden = sorted(_V4_FORBIDDEN_KEYS.intersection(receipt))
    _require(not forbidden, f"v4 receipt must not carry browser-launch fields: {forbidden}")
    required = _V4_MCP_KEYS if surface == "mcp" else _V4_CLI_KEYS
    missing = sorted(required.difference(receipt))
    extra = sorted(set(receipt).difference(required))
    _require(not missing, f"v4 receipt is missing keys: {missing}")
    _require(not extra, f"v4 receipt has unexpected keys: {extra}")
    engine = receipt.get("engine")
    _require(
        engine == ENGINE_LIGHTWEIGHT,
        f"v4 receipt engine must be {ENGINE_LIGHTWEIGHT!r}",
    )
    binary_sha = _hex64(receipt.get("binary_sha256"), "binary_sha256")
    recognizer = receipt.get("recognizer_version")
    _require(isinstance(recognizer, str) and recognizer.strip() != "", "recognizer_version must be non-empty")
    program_sha = _hex64(receipt.get("program_sha256"), "program_sha256")
    program_template_sha = _hex64(receipt.get("program_template_sha256"), "program_template_sha256")
    native = receipt.get("native_executed")
    _require(native is True, "v4 receipts record completed native execution")
    fallback = receipt.get("fallback_reason")
    _require(fallback is None, "v4 receipt must not carry a fallback reason")
    spec_sha = receipt.get("spec_sha256")
    if spec_sha is None:
        _require(not declared_native, "v4 native receipt needs the launch spec hash")
    else:
        _require(_hex64(spec_sha, "spec_sha256") == spec_sha, "spec_sha256 must be 64 lowercase hex characters")
    context_id: str | None = None
    if surface == "mcp":
        context_id = receipt.get("context_id")
        _require(
            isinstance(context_id, str) and bool(HEX32.fullmatch(context_id)),
            "v4 MCP receipts need a 32-hex context_id",
        )
    result: dict[str, Any] = {
        "schema": SCHEMA_V4,
        "engine": ENGINE_LIGHTWEIGHT,
        "binary_sha256": binary_sha,
        "recognizer_version": cast(str, recognizer).strip(),
        "action_program": None,
        "action_program_sha256": program_sha,
        "action_program_template_sha256": program_template_sha,
        "spec_sha256": spec_sha,
        "browser_identity": None,
        "effective_launch": None,
        "native_executed": True,
        "fallback_reason": None,
        "surface": surface,
    }
    if context_id is not None:
        result["context_id"] = context_id
    return result


def _validated_browser_identity(value: Any) -> dict[str, Any] | None:
    """Validate an optional per-invocation browser identity block (receipt key `browser`)."""
    if value is None:
        return None
    _require(isinstance(value, Mapping), "browser must be an object")
    pid = value.get("pid")
    _require(isinstance(pid, int) and not isinstance(pid, bool) and pid > 0, "browser.pid must be positive")
    start = value.get("start_time")
    _require(
        isinstance(start, (int, float)) and not isinstance(start, bool) and math.isfinite(start) and start > 0,
        "browser.start_time must be finite and positive",
    )
    executable = value.get("executable")
    executable_sha = value.get("executable_sha256")
    _require(
        (isinstance(executable, str) and executable.strip() != "") or is_hex64(executable_sha),
        "browser needs an executable name or executable_sha256",
    )
    transport = value.get("transport")
    _require(transport in ("pipe", "port"), "browser.transport must be pipe or port")
    return {
        "pid": pid,
        "start_time": float(start),
        "executable": executable if isinstance(executable, str) else None,
        "executable_sha256": executable_sha if is_hex64(executable_sha) else None,
        "transport": transport,
    }


def _validated_effective_launch(value: Any, *, require_template: bool = False) -> dict[str, Any] | None:
    """Validate the effective launch block (argv digests plus the policy outcome)."""
    if value is None:
        return None
    _require(isinstance(value, Mapping), "effective_launch must be an object")
    argv_sha = _hex64(value.get("argv_sha256"), "effective_launch.argv_sha256")
    appended = value.get("blank_page_appended")
    pristine = value.get("profile_pristine")
    _require(isinstance(appended, bool), "effective_launch.blank_page_appended must be a boolean")
    _require(isinstance(pristine, bool), "effective_launch.profile_pristine must be a boolean")
    launch: dict[str, Any] = {
        "argv_sha256": argv_sha,
        "blank_page_appended": appended,
        "profile_pristine": pristine,
    }
    template = value.get("argv_template_sha256")
    if require_template:
        launch["argv_template_sha256"] = _hex64(template, "effective_launch.argv_template_sha256")
        policy = value.get("blank_page_policy")
        _require(policy in ("pristine", "always", "never"), "effective_launch.blank_page_policy is invalid")
        launch["blank_page_policy"] = policy
    elif template is not None:
        launch["argv_template_sha256"] = _hex64(template, "effective_launch.argv_template_sha256")
    return launch


def validate_invocation_receipts(
    receipts_with_roles: Sequence[Mapping[str, Any]],
    *,
    expected_templates: Mapping[str, str],
    expected_binary_sha256: str | None = None,
    expected_recognizer_version: str | None = None,
    expected_argv_sha256: Mapping[str, str] | None = None,
    require_distinct_identities: bool = False,
    allow_lightweight: bool = False,
    expected_surface: str | None = None,
) -> list[dict[str, Any]]:
    """Validate a multi-invocation cell sequence (for example auth login then reset-before read).

    The pin order defines the expected invocation order. Every phase must be native, carry the pinned template,
    share one binary, and share one launch spec (the session is one engine with one spec). With
    ``require_distinct_identities`` every phase must carry a validated browser identity and no two phases may share
    one identity, which is how a reset-before phase proves it ran on a fresh browser.
    """
    expected_roles = list(expected_templates.keys())
    _require(bool(expected_roles), "invocation pins are empty")
    _require(
        all(isinstance(entry, Mapping) for entry in receipts_with_roles),
        "invocation receipts must be objects",
    )
    roles = [entry.get("role") for entry in receipts_with_roles]
    _require(
        roles == expected_roles,
        f"invocation sequence {roles} does not match the pinned roles {expected_roles}",
    )
    validated_phases: list[dict[str, Any]] = []
    spec_hashes: set[str] = set()
    binary_hashes: set[str] = set()
    schemas: set[str] = set()
    for entry in receipts_with_roles:
        role = entry["role"]
        receipt = entry.get("receipt")
        _require(isinstance(receipt, Mapping), f"invocation {role} has no receipt")
        validated = validate_receipt(cast("Mapping[str, Any]", receipt), declared_native=True)
        if expected_recognizer_version is not None:
            _require(
                validated["recognizer_version"] == expected_recognizer_version,
                f"invocation {role} recognizer version does not match the pinned engine",
            )
        template = validated.get("action_program_template_sha256") or canonical_program_template_sha256(
            validated["action_program"]
        )
        _require(
            template == expected_templates[role],
            f"invocation {role} action program template hash does not match its pin",
        )
        if expected_binary_sha256 is not None:
            _require(
                validated["binary_sha256"] == expected_binary_sha256,
                f"invocation {role} binary hash does not match the installed entry",
            )
        binary_hashes.add(validated["binary_sha256"])
        spec_hashes.add(validated["spec_sha256"])
        schemas.add(validated["schema"])
        validated_phases.append({"role": role, **validated})
    _require(len(schemas) == 1, "invocations span multiple receipt schemas")
    is_lightweight = SCHEMA_V4 in schemas
    if is_lightweight:
        _require(allow_lightweight, "v4 lightweight invocations require the explicit lightweight validation mode")
        _require(
            expected_argv_sha256 is None,
            "v4 lightweight invocations have no effective launch argv pins",
        )
        _require(
            not require_distinct_identities,
            "v4 lightweight invocations have no browser identity to distinguish",
        )
        surfaces = {phase.get("surface") for phase in validated_phases}
        _require(len(surfaces) == 1, "v4 invocations span multiple surfaces")
        if expected_surface is not None:
            _require(
                surfaces == {expected_surface},
                f"v4 invocation surface {sorted(surfaces)} does not match {expected_surface!r}",
            )
        if surfaces == {"mcp"}:
            contexts = {phase.get("context_id") for phase in validated_phases}
            _require(len(contexts) == 1, "v4 MCP invocations must share one context_id")
    else:
        if expected_argv_sha256 is not None:
            for phase in validated_phases:
                pinned = expected_argv_sha256.get(phase["role"])
                _require(pinned is not None, f"invocation {phase['role']} has no pinned effective argv hash")
                launch = phase.get("effective_launch")
                _require(isinstance(launch, Mapping), f"invocation {phase['role']} has no effective launch block")
                launch = cast("Mapping[str, Any]", launch)
                observed = launch.get("argv_template_sha256") or launch["argv_sha256"]
                _require(
                    observed == pinned,
                    f"invocation {phase['role']} effective argv template hash does not match its pin",
                )
    _require(len(binary_hashes) == 1, "invocations span multiple binary hashes")
    _require(len(spec_hashes) == 1, "invocations span multiple launch specs")
    if require_distinct_identities and not is_lightweight:
        identities = []
        for phase in validated_phases:
            identity = phase.get("browser_identity")
            _require(isinstance(identity, Mapping), f"invocation {phase['role']} has no browser identity")
            identity = cast("Mapping[str, Any]", identity)
            identities.append((identity["pid"], identity["start_time"]))
            _require(
                isinstance(phase.get("effective_launch"), Mapping),
                f"invocation {phase['role']} has no effective launch block",
            )
        _require(len(set(identities)) == len(identities), "invocations must run on distinct browser identities")
    return validated_phases


def attach_receipt(row: dict[str, Any], receipt: Mapping[str, Any], *, declared_native: bool) -> dict[str, Any]:
    """Attach validated provenance to a row and return the row."""
    row["native_runtime"] = validate_receipt(receipt, declared_native=declared_native)
    return row


def assert_rows_native(
    rows: Sequence[Mapping[str, Any]],
    *,
    declared_native: bool,
    expected_binary_sha256: str | None = None,
    expected_program_sha256: str | None = None,
    expected_program_template_sha256: str | None = None,
    expected_cell_program_templates: Mapping[str, str] | None = None,
    expected_recognizer_version: str | None = None,
    expected_spec_sha256: str | None = None,
    require_browser_identity: bool = False,
    required_transport: str | None = None,
) -> None:
    """Fail closed if a native-claimed lane contains a row without native proof.

    ``expected_binary_sha256`` binds the receipt to the installed native binary. When supplied,
    ``expected_program_sha256`` binds every row to the exact recognized action program. A row with
    arbitrary valid-format hashes is rejected.
    """
    if not declared_native:
        logger.info("native provenance declared off; rows may be Python")
        return
    _require(bool(rows), "native lane has no rows")
    if expected_binary_sha256 is not None:
        _hex64(expected_binary_sha256, "expected_binary_sha256")
    if expected_program_sha256 is not None:
        _hex64(expected_program_sha256, "expected_program_sha256")
    if expected_program_template_sha256 is not None:
        _hex64(expected_program_template_sha256, "expected_program_template_sha256")
    if expected_cell_program_templates is not None:
        for cell, digest in expected_cell_program_templates.items():
            _require(isinstance(cell, str) and ":" in cell, "cell template pins must be arm:task keys")
            _hex64(digest, f"expected_cell_program_templates[{cell}]")
    if expected_spec_sha256 is not None:
        _hex64(expected_spec_sha256, "expected_spec_sha256")
    if expected_recognizer_version is not None:
        _require(
            isinstance(expected_recognizer_version, str) and expected_recognizer_version.strip() != "",
            "expected_recognizer_version must be non-empty",
        )
    for index, row in enumerate(rows):
        provenance = row.get("native_runtime")
        _require(isinstance(provenance, Mapping), f"row {index} lacks native_runtime provenance")
        validated = validate_receipt(cast("Mapping[str, Any]", provenance), declared_native=True)
        _require(validated["fallback_reason"] is None, f"row {index} carries a fallback reason")
        if expected_recognizer_version is not None:
            _require(
                validated["recognizer_version"] == expected_recognizer_version,
                f"row {index} recognizer version does not match the pinned engine",
            )
        if expected_binary_sha256 is not None:
            _require(
                validated["binary_sha256"] == expected_binary_sha256,
                f"row {index} binary hash does not match the installed native binary",
            )
        if expected_program_sha256 is not None:
            _require(
                validated["action_program_sha256"] == expected_program_sha256,
                f"row {index} action program hash does not match the recognized program",
            )
        def _template() -> str:
            return validated.get("action_program_template_sha256") or canonical_program_template_sha256(
                validated["action_program"]
            )

        if expected_program_template_sha256 is not None:
            _require(
                _template() == expected_program_template_sha256,
                f"row {index} action program template hash does not match the pre-registered program",
            )
        if expected_cell_program_templates is not None:
            cell = f"{row.get('arm')}:{row.get('task')}"
            pinned = expected_cell_program_templates.get(cell)
            _require(pinned is not None, f"row {index} cell {cell} has no pinned program template")
            _require(
                _template() == pinned,
                f"row {index} action program template hash does not match the cell pin for {cell}",
            )
        if require_browser_identity:
            identity = validated.get("browser_identity")
            _require(isinstance(identity, Mapping), f"row {index} lacks a browser identity block")
            identity = cast("Mapping[str, Any]", identity)
            if required_transport is not None:
                _require(
                    identity["transport"] == required_transport,
                    f"row {index} browser transport {identity['transport']!r} is not the required {required_transport!r}",
                )
        if expected_spec_sha256 is not None:
            _require(
                validated["spec_sha256"] == expected_spec_sha256,
                f"row {index} launch spec hash does not match the emitted spec",
            )


LOCAL_ORIGIN = re.compile(r"http://127\.0\.0\.1:\d{1,5}")
RUN_OWNED_STATE = re.compile(r"/[^\s\"']*/storage_state\.json")


def program_template(program: Any) -> Any:
    """Return the action program with the ephemeral fixture origin normalized.

    The adapter embeds the fixture's random port in the navigate URL, so the raw program hash changes per sample.
    The template replaces only the loopback origin; every other op, key, literal, and ordering stays exact.
    """
    if isinstance(program, Mapping):
        return {key: program_template(value) for key, value in program.items()}
    if isinstance(program, list):
        return [program_template(value) for value in program]
    if isinstance(program, str):
        normalized = RUN_OWNED_STATE.sub("<run>/storage_state.json", program)
        return LOCAL_ORIGIN.sub("http://127.0.0.1:<fixture>", normalized)
    return program


def canonical_program_template_sha256(program: Mapping[str, Any] | list[Any]) -> str:
    """Canonical digest of the program with the fixture origin normalized."""
    return canonical_program_sha256(program_template(program))


def canonical_program_sha256(program: Mapping[str, Any] | list[Any]) -> str:
    """Canonical digest of the recognized action IR."""
    payload = json.dumps(program, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


PROFILE_ARG = "--user-data-dir="
INSTANCE_ARG = "--openbrowser-instance-id="


def argv_template(argv: Sequence[Any]) -> list[str]:
    """Return the launch argv with per-sample values replaced by placeholders.

    The profile directory and the ownership instance id are fresh for every sample, so a pin on the
    raw argv could match at most one sample. The template keeps every other argument byte-exact.
    """
    template: list[str] = []
    for argument in argv:
        if not isinstance(argument, str):
            raise NativeProvenanceError("launch argv entries must be strings")
        if argument.startswith(PROFILE_ARG):
            template.append(PROFILE_ARG + "<profile>")
        elif argument.startswith(INSTANCE_ARG):
            template.append(INSTANCE_ARG + "<instance>")
        else:
            template.append(argument)
    return template


def argv_template_sha256(argv: Sequence[Any]) -> str:
    """Canonical hash of the launch argv template, excluding argv[0]."""
    template = argv_template(argv)
    if not template:
        raise NativeProvenanceError("launch argv is empty")
    payload = json.dumps(template[1:], separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_preflight(payload: Mapping[str, Any], *, expected_binary_sha256: str | None = None) -> dict[str, Any]:
    """Validate one ``__recognize-program`` preflight result and return the row-level record."""
    _require(isinstance(payload, Mapping), "preflight result must be an object")
    ok = payload.get("ok")
    _require(isinstance(ok, bool), "preflight ok must be a boolean")
    recognizer = payload.get("recognizer_version")
    _require(isinstance(recognizer, str) and recognizer.strip() != "", "preflight recognizer_version must be non-empty")
    if not ok:
        reason = payload.get("reason")
        _require(isinstance(reason, str) and reason.strip() != "", "failed preflight needs a reason")
        return {"ok": False, "reason": reason, "recognizer_version": recognizer}
    record = {
        "ok": True,
        "recognizer_version": recognizer,
        "program_sha256": _hex64(payload.get("program_sha256"), "preflight program_sha256"),
        "program_template_sha256": _hex64(
            payload.get("program_template_sha256"), "preflight program_template_sha256"
        ),
        "binary_sha256": _hex64(payload.get("binary_sha256"), "preflight binary_sha256"),
    }
    if expected_binary_sha256 is not None:
        _require(
            record["binary_sha256"] == expected_binary_sha256,
            "preflight ran on a different binary than the installed entry",
        )
    return record


def receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Canonical digest of a receipt for evidence manifests."""
    payload = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def receipt_from_reported(reported: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """Return the runtime receipt carried inside the task-reported JSON, if present.

    The native runtime adds one reserved key to the same stdout JSON the adapter already parses,
    so the benchmark adapter needs no change to pass provenance through.
    """
    if not isinstance(reported, Mapping):
        return None
    value = reported.get("_native_runtime")
    return value if isinstance(value, Mapping) else None


def provenance_from_reported(reported: Mapping[str, Any] | None, *, declared_native: bool) -> dict[str, Any] | None:
    """Validate provenance from a row's reported JSON.

    A native-declared cell with no receipt is Python and fails closed. When native is not declared,
    a missing receipt is allowed and returns None.
    """
    receipt = receipt_from_reported(reported)
    if receipt is None:
        if declared_native:
            raise NativeProvenanceError("native cell row has no _native_runtime receipt")
        return None
    return validate_receipt(receipt, declared_native=declared_native)
