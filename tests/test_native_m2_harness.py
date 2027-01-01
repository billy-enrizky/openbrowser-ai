"""Focused tests for the M2 native harness: argv template pins, preflight, pins file, and fixtures."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.interactive import m2_ir_reference as reference
from benchmarks.interactive import native_pins
from benchmarks.interactive.native_preflight import declared_cells
from benchmarks.interactive.native_provenance import (
    NativeProvenanceError,
    argv_template,
    argv_template_sha256,
    validate_preflight,
    validate_receipt,
)

REPO = Path(__file__).resolve().parents[1]
CRATE = REPO / "src/openbrowser/native_client/rust"
FIXTURES = CRATE / "tests/native_programs"
GOLDENS = REPO / "local_docs/benchmark_supervision/native-runtime/m2-ir-goldens.json"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_argv_template_normalizes_per_sample_values_only() -> None:
    first = [
        "/bin/openbrowser-ai",
        "--user-data-dir=/tmp/a/profile",
        "--use-mock-keychain",
        "--openbrowser-instance-id=abc",
    ]
    second = [
        "/bin/openbrowser-ai",
        "--user-data-dir=/tmp/b/profile",
        "--use-mock-keychain",
        "--openbrowser-instance-id=def",
    ]
    assert argv_template(first) == [
        "/bin/openbrowser-ai",
        "--user-data-dir=<profile>",
        "--use-mock-keychain",
        "--openbrowser-instance-id=<instance>",
    ]
    assert argv_template_sha256(first) == argv_template_sha256(second)


def test_argv_template_changes_when_any_other_argument_changes() -> None:
    base = ["/bin/openbrowser-ai", "--headless", "--user-data-dir=/tmp/a/profile"]
    other = ["/bin/openbrowser-ai", "--headless=new", "--user-data-dir=/tmp/a/profile"]
    assert argv_template_sha256(base) != argv_template_sha256(other)


def test_validate_preflight_accepts_native_result_and_rejects_wrong_binary() -> None:
    payload = {
        "ok": True,
        "recognizer_version": "native-program-v2",
        "program_sha256": "a" * 64,
        "program_template_sha256": "b" * 64,
        "binary_sha256": "c" * 64,
        "ir": {"kind": "module"},
    }
    record = validate_preflight(payload, expected_binary_sha256="c" * 64)
    assert record == {
        "ok": True,
        "recognizer_version": "native-program-v2",
        "program_sha256": "a" * 64,
        "program_template_sha256": "b" * 64,
        "binary_sha256": "c" * 64,
    }
    with pytest.raises(NativeProvenanceError):
        validate_preflight(payload, expected_binary_sha256="d" * 64)
    with pytest.raises(NativeProvenanceError):
        validate_preflight({**payload, "program_template_sha256": None})


def test_validate_preflight_keeps_failure_reason() -> None:
    record = validate_preflight(
        {"ok": False, "reason": "unsupported attribute", "recognizer_version": "native-program-v2"}
    )
    assert record == {"ok": False, "reason": "unsupported attribute", "recognizer_version": "native-program-v2"}


def test_pins_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    pins = native_pins.build_pins(
        recognizer_version="native-program-v2",
        binary_sha256="a" * 64,
        spec_sha256="b" * 64,
        goldens_digest="c" * 64,
        program_templates={"wizard": {"a": "d" * 64, "b": "d" * 64, "c": "d" * 64}},
        role_argv_templates={"openbrowser-fast:wizard": {"execute": "e" * 64}},
    )
    path = native_pins.write_pins(tmp_path / "native-pins.json", pins)
    loaded = native_pins.load_pins(path)
    assert loaded["pins_sha256"] == pins["pins_sha256"]
    assert native_pins.cell_templates(loaded) == {"openbrowser-fast:wizard": "d" * 64}
    assert native_pins.role_argv_templates(loaded) == {"openbrowser-fast:wizard": {"execute": "e" * 64}}
    native_pins.require_complete(loaded, programs=["wizard"], cells=["openbrowser-fast:wizard"])

    body = json.loads(path.read_text())
    body["binary_sha256"] = "f" * 64
    path.write_text(json.dumps(body))
    with pytest.raises(NativeProvenanceError):
        native_pins.load_pins(path)


def test_lightweight_pins_v3_round_trip_role_sequences_and_catalog(tmp_path: Path) -> None:
    pins = native_pins.build_pins(
        schema=native_pins.SCHEMA_V3,
        engine=native_pins.ENGINE_LIGHTWEIGHT,
        catalog_hash="9" * 64,
        recognizer_version="native-program-v2",
        binary_sha256="a" * 64,
        spec_sha256="b" * 64,
        goldens_digest="c" * 64,
        program_templates={
            "wizard": {"a": "d" * 64},
            "auth-login": {"a": "e" * 64},
            "auth-read": {"a": "f" * 64},
        },
        role_sequences={
            "openbrowser-fast:wizard": ["execute"],
            "openbrowser-fast:auth": ["login", "read"],
        },
        role_argv_templates={},
    )
    path = native_pins.write_pins(tmp_path / "native-pins-v3.json", pins)
    loaded = native_pins.load_pins(path)

    assert native_pins.is_lightweight_pins(loaded) is True
    assert loaded["receipt_schema"] == "openbrowser-native-runtime-receipt-v4"
    assert native_pins.role_sequences(loaded) == {
        "openbrowser-fast:wizard": ["execute"],
        "openbrowser-fast:auth": ["login", "read"],
    }
    assert native_pins.role_argv_templates(loaded) == {}
    assert native_pins.cell_templates(loaded) == {"openbrowser-fast:wizard": "d" * 64}
    assert native_pins.invocation_program_templates(loaded) == {
        "openbrowser-fast:auth": {"login": "e" * 64, "read": "f" * 64}
    }
    native_pins.require_complete(
        loaded,
        programs=["wizard", "auth-login", "auth-read"],
        cells=["openbrowser-fast:wizard", "openbrowser-fast:auth"],
    )

    body = json.loads(path.read_text())
    body["roles"]["openbrowser-fast:auth"] = ["login"]
    path.write_text(json.dumps(body))
    with pytest.raises(NativeProvenanceError, match="self-hash"):
        native_pins.load_pins(path)


def test_lightweight_pins_v3_reject_argv_templates_and_missing_catalog() -> None:
    with pytest.raises(NativeProvenanceError, match="must not carry launch argv"):
        native_pins.build_pins(
            schema=native_pins.SCHEMA_V3,
            engine=native_pins.ENGINE_LIGHTWEIGHT,
            catalog_hash="9" * 64,
            recognizer_version="native-program-v2",
            binary_sha256="a" * 64,
            spec_sha256="b" * 64,
            goldens_digest="c" * 64,
            program_templates={"wizard": {"a": "d" * 64}},
            role_sequences={"openbrowser-fast:wizard": ["execute"]},
            role_argv_templates={"openbrowser-fast:wizard": {"execute": "e" * 64}},
        )
    with pytest.raises(NativeProvenanceError, match="catalog hash"):
        native_pins.build_pins(
            schema=native_pins.SCHEMA_V3,
            engine=native_pins.ENGINE_LIGHTWEIGHT,
            catalog_hash=None,
            recognizer_version="native-program-v2",
            binary_sha256="a" * 64,
            spec_sha256="b" * 64,
            goldens_digest="c" * 64,
            program_templates={"wizard": {"a": "d" * 64}},
            role_sequences={"openbrowser-fast:wizard": ["execute"]},
        )


def test_pins_reject_variant_disagreement() -> None:
    with pytest.raises(NativeProvenanceError):
        native_pins.build_pins(
            recognizer_version="native-program-v2",
            binary_sha256="a" * 64,
            spec_sha256="b" * 64,
            goldens_digest="c" * 64,
            program_templates={"wizard": {"a": "d" * 64, "b": "e" * 64}},
            role_argv_templates={"openbrowser-fast:wizard": {"execute": "f" * 64}},
        )


def test_declared_cells_drops_failed_preflight_only() -> None:
    ok = {"ok": True, "binary_sha256": "a" * 64, "recognizer_version": "native-program-v2"}
    bad = {"ok": False, "reason": "unsupported", "recognizer_version": "native-program-v2"}
    preflights = {
        "wizard": {"execute": ok},
        "modal": {"execute": bad},
        "auth": {"login": ok, "read": bad},
    }
    declared, undeclared = declared_cells(
        [("openbrowser-fast", "wizard"), ("openbrowser-fast", "modal"), ("openbrowser-fast", "auth")], preflights
    )
    assert declared == [("openbrowser-fast", "wizard")]
    assert {entry["cell"] for entry in undeclared} == {"openbrowser-fast:modal", "openbrowser-fast:auth"}


def test_receipt_v2_requires_template_and_identity() -> None:
    receipt = {
        "schema": "openbrowser-native-runtime-receipt-v2",
        "native_executed": True,
        "fallback_reason": None,
        "recognizer_version": "native-program-v2",
        "program_sha256": "a" * 64,
        "program_template_sha256": "b" * 64,
        "binary_sha256": "c" * 64,
        "spec_sha256": "d" * 64,
        "effective_launch": {
            "argv_sha256": "e" * 64,
            "argv_template_sha256": "f" * 64,
            "blank_page_policy": "pristine",
            "blank_page_appended": False,
            "profile_pristine": False,
        },
        "browser": {"pid": 42, "start_time": 123.5, "executable_sha256": "1" * 64, "transport": "pipe"},
    }
    validated = validate_receipt(receipt, declared_native=True)
    assert validated["action_program_template_sha256"] == "b" * 64
    assert validated["browser_identity"]["transport"] == "pipe"
    with pytest.raises(NativeProvenanceError):
        validate_receipt(
            {key: value for key, value in receipt.items() if key != "program_template_sha256"}, declared_native=True
        )
    with pytest.raises(NativeProvenanceError):
        validate_receipt({**receipt, "browser": None}, declared_native=True)


def test_fixtures_match_the_adapter_programs() -> None:
    """A change to the benchmark programs must fail here until the fixtures and pins are recaptured."""
    from benchmarks.interactive.adapters.openbrowser import (
        _fast_download,
        _fast_login,
        _fast_modal,
        _fast_tabs,
        _fast_wizard,
        _read_account,
    )
    from benchmarks.interactive.native_preflight import ORIGIN, STORAGE

    programs = {
        "wizard": _fast_wizard(ORIGIN + "/wizard"),
        "modal": _fast_modal(ORIGIN + "/modal"),
        "download": _fast_download(ORIGIN + "/download"),
        "tabs": _fast_tabs(ORIGIN + "/tabs"),
        "auth-login": _fast_login(ORIGIN + "/login", STORAGE),
        "auth-read": _read_account(ORIGIN + "/account"),
    }
    for program, source in programs.items():
        assert (FIXTURES / f"{program}-a.py").read_text() == source, f"{program}-a fixture drifted from the adapter"


def test_goldens_artifact_is_frozen_and_consistent() -> None:
    if not GOLDENS.exists():
        pytest.skip("goldens artifact is captured by the benchmark harness, not the pytest tree")
    data = json.loads(GOLDENS.read_text())
    sidecar = GOLDENS.with_name(GOLDENS.name + ".sha256").read_text().strip()
    assert data["schema"] == "openbrowser-native-ir-goldens-v1"
    assert data["entry_count"] == 18
    assert data["distinct_template_hashes"] == 6
    assert data["all_match"] is True
    scope = data.get("digest_scope")
    if scope:
        body = {key: data[key] for key in scope}
    else:
        body = {key: value for key, value in data.items() if key != "digest"}
    assert _sha(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)) == data["digest"]
    assert sidecar == data["digest"]
    assert data["recognizer_version"] == reference.RECOGNIZER_VERSION


def test_engine_overhead_attribution_excludes_browser_and_worker() -> None:
    from benchmarks.interactive import m2_engine_overhead as overhead

    row = {
        "resources": {
            "processes": [
                {"name": "python3.12", "role": "worker", "observed_cpu_seconds": 1.0},
                {"name": "openbrowser-ai", "role": "child", "observed_cpu_seconds": 0.02},
                {
                    "name": "Google Chrome for Testing",
                    "role": "child",
                    "browser_main": True,
                    "observed_cpu_seconds": 5.0,
                },
                {"name": "Google Chrome for Testing Helper", "role": "child", "observed_cpu_seconds": 3.0},
                {"name": "node", "role": "child", "observed_cpu_seconds": 0.26},
            ]
        }
    }
    names = [process["name"] for process in overhead.engine_processes(row)]
    assert names == ["openbrowser-ai", "node"]


def test_engine_overhead_lane_filters_to_the_requested_arm(tmp_path: Path) -> None:
    from benchmarks.interactive import m2_engine_overhead as overhead

    def sample(arm: str, sample: int) -> str:
        return json.dumps(
            {
                "record_type": "sample",
                "arm": arm,
                "task": "wizard",
                "sample": sample,
                "ok": True,
                "resource_ok": True,
                "resources": {"processes": [{"name": "openbrowser-ai", "role": "child", "observed_cpu_seconds": 0.01}]},
            }
        )

    lane = tmp_path / "lane.jsonl"
    lane.write_text(
        "\n".join([sample("openbrowser-fast", 0), sample("playwright-mcp", 0), sample("openbrowser-fast", 1)])
    )
    loaded = overhead.load_lane(lane, "openbrowser-fast")
    assert [row["sample"] for row in loaded["wizard"]] == [0, 1]


def test_mcp_auth_stdout_keeps_login_and_read_on_separate_lines() -> None:
    """MCP tool text has no trailing newline; the adapter must not merge two payloads into one line."""
    from benchmarks.interactive.adapters.openbrowser_mcp import OpenBrowserMcpArm
    from benchmarks.interactive.native_provenance import receipts_from_output

    login = '{"_native_runtime": {"schema": "v3", "role": "login"}, "secret": ""}'
    read = '{"_native_runtime": {"schema": "v3", "role": "read"}, "secret": "ACCOUNT-SECRET-42"}'
    arm = OpenBrowserMcpArm(binary="/bin/true", fast_selectors=True)
    arm._result.stdout = login.rstrip("\n") + "\n" + read.rstrip("\n") + "\n"
    assert len(receipts_from_output(arm._result.stdout)) == 2
    assert arm._parse_last_json()["secret"] == "ACCOUNT-SECRET-42"


def test_resource_sample_root_is_short_for_deep_workdirs(tmp_path: Path) -> None:
    """The transient sample root must stay short enough for Playwright CLI sockets."""

    from benchmarks.interactive import resource_compare

    deep = tmp_path / ("d" * 60)
    deep.mkdir(parents=True)
    observed = {}
    original = resource_compare.tempfile.TemporaryDirectory

    def spy(*args, **kwargs):
        observed["dir"] = kwargs.get("dir")
        return original(*args, **kwargs)

    resource_compare.tempfile.TemporaryDirectory = spy
    try:
        with contextlib.suppress(Exception):
            resource_compare.run_sample("wizard", "openbrowser-fast", 0, workdir=deep, interval=0.05, worker_timeout=5)
    finally:
        resource_compare.tempfile.TemporaryDirectory = original
    assert observed.get("dir") == Path("/tmp")
