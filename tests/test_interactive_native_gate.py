"""Focused tests for the fail-closed native gate in the resource lane."""

from __future__ import annotations

import json
import sys

import pytest

from benchmarks.interactive import native_provenance
from benchmarks.interactive import resource_compare as module

BINARY = "a" * 64
_MISSING = object()
OTHER_BINARY = "b" * 64
PROGRAM = [{"op": "navigate", "url": "/download"}, {"op": "click", "selector": "#download-report"}]
SPEC = "d" * 64


@pytest.fixture(autouse=True)
def isolate_native_runner_environment(monkeypatch):
    """Contain env mutations made by in-process benchmark ``main`` calls."""
    for name in (
        "OPENBROWSER_BENCH_NATIVE_CELLS",
        "OPENBROWSER_BENCH_NATIVE_M2",
        "OPENBROWSER_BENCH_NATIVE_M3",
        "OPENBROWSER_NATIVE_SPEC",
    ):
        monkeypatch.delenv(name, raising=False)


def make_receipt(
    *,
    binary: str = BINARY,
    program: list | None = None,
    native: bool = True,
    fallback: str | None = None,
    program_sha: str | None = None,
) -> dict:
    action_program = PROGRAM if program is None else program
    digest = native_provenance.canonical_program_sha256(action_program) if program_sha is None else program_sha
    receipt = {
        "schema": "openbrowser-native-runtime-receipt-v2",
        "binary_sha256": binary,
        "recognizer_version": "native-program-v2",
        "program_sha256": digest if native else None,
        "program_template_sha256": (
            native_provenance.canonical_program_template_sha256(action_program) if native else None
        ),
        "native_executed": native,
        "fallback_reason": fallback,
        "spec_sha256": SPEC if native else None,
        "effective_launch": {
            "argv_sha256": "c" * 64,
            "argv_template_sha256": "e" * 64,
            "blank_page_policy": "pristine",
            "blank_page_appended": False,
            "profile_pristine": False,
        },
        "browser": {
            "pid": 4242,
            "start_time": 1796024000.5,
            "executable_sha256": "f" * 64,
            "transport": "pipe",
        },
    }
    return receipt


def make_row(
    *,
    arm: str = "openbrowser-fast",
    task: str = "download",
    sample: int = 0,
    receipt: object = _MISSING,
    reported: dict | None = None,
) -> dict:
    row = {
        "task": task,
        "arm": arm,
        "sample": sample,
        "ok": True,
        "resource_ok": True,
        "resources": {"service_identity_observed": True},
        "native_spec": {"sha256": SPEC},
        "native_spec_file": {"sha256": SPEC, "declared_sha256": SPEC, "verified": True},
        "reported": dict(reported or {}),
    }
    if receipt is not _MISSING:
        if arm == "openbrowser-mcp-fast" and isinstance(receipt, dict):
            receipt = {
                **receipt,
                "schema": "openbrowser-native-runtime-receipt-v3",
                "surface": "mcp",
                "context_id": "1" * 32,
            }
        row["reported"]["_native_runtime"] = receipt
    return row


def make_v4_receipt(
    *,
    arm: str = "openbrowser-fast",
    binary: str = BINARY,
    program_sha: str = "b" * 64,
    template_sha: str = "c" * 64,
    context_id: str | None = None,
) -> dict:
    surface = "mcp" if arm == "openbrowser-mcp-fast" else "cli"
    receipt = {
        "schema": "openbrowser-native-runtime-receipt-v4",
        "engine": "lightweight-interactive",
        "recognizer_version": "native-program-v2",
        "program_sha256": program_sha,
        "program_template_sha256": template_sha,
        "binary_sha256": binary,
        "spec_sha256": SPEC,
        "native_executed": True,
        "fallback_reason": None,
        "surface": surface,
    }
    if surface == "mcp":
        receipt["context_id"] = context_id or "1" * 32
    return receipt


def make_v4_row(
    *,
    arm: str = "openbrowser-fast",
    task: str = "download",
    sample: int = 0,
    receipt: dict | None = None,
    receipts: list[dict] | None = None,
    roles: list[str] | None = None,
) -> dict:
    primary = receipt or make_v4_receipt(arm=arm)
    row = {
        "task": task,
        "arm": arm,
        "sample": sample,
        "ok": True,
        "resource_ok": True,
        "resources": {"service_identity_observed": False},
        "native_spec": {"sha256": SPEC},
        "native_spec_file": {"sha256": SPEC, "declared_sha256": SPEC, "verified": True},
        "reported": {"_native_runtime": primary},
        "native_invocation_roles": roles or ["execute"],
    }
    if receipts is not None:
        row["native_receipts"] = receipts
    return row


def test_parse_native_cells_accepts_arm_task_and_deduplicates() -> None:
    assert module.parse_native_cells(None) == []
    assert module.parse_native_cells("") == []
    assert module.parse_native_cells("openbrowser-fast:download") == [("openbrowser-fast", "download")]
    assert module.parse_native_cells("a:t, b:u, a:t") == [("a", "t"), ("b", "u")]


@pytest.mark.parametrize("value", ["openbrowser-fast", "openbrowser-fast:", ":download", ","])
def test_parse_native_cells_rejects_malformed_values(value: str) -> None:
    with pytest.raises(ValueError):
        module.parse_native_cells(value)


def test_undeclared_lane_attaches_no_native_state() -> None:
    row = make_row()
    gate = module.apply_native_gate([row], [])
    assert gate == {"declared": False, "verified": True, "cells": [], "rows": 0, "failures": []}
    assert "native_required" not in row
    assert "native_runtime" not in row


def test_valid_receipt_attaches_provenance_and_verifies() -> None:
    row = make_row(receipt=make_receipt())
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")], expected_binary_sha256=BINARY)
    assert gate["verified"] is True
    assert gate["rows"] == 1
    assert gate["binary_sha256"] == BINARY
    assert gate["program_sha256s"] == [native_provenance.canonical_program_sha256(PROGRAM)]
    assert row["native_required"] is True
    assert row["native_verified"] is True
    assert row["native_runtime"]["native_executed"] is True


def test_spec_hash_pin_is_enforced() -> None:
    row = make_row(receipt=make_receipt())
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "download")],
        expected_spec_sha256="e" * 64,
    )
    assert gate["verified"] is False
    assert "launch spec hash" in row["native_error"]


def test_missing_emitted_spec_hash_fails_closed() -> None:
    row = make_row(receipt=make_receipt())
    row.pop("native_spec")
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "emitted launch spec" in row["native_error"]


def test_receipt_spec_must_match_emitted_spec() -> None:
    row = make_row(receipt=make_receipt())
    row["native_spec"] = {"sha256": "e" * 64}
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "receipt spec hash" in row["native_error"]


def test_unverified_spec_file_fails_closed() -> None:
    row = make_row(receipt=make_receipt())
    row["native_spec_file"] = {"sha256": SPEC, "declared_sha256": SPEC, "verified": False}
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "launch spec file" in row["native_error"]


def test_missing_service_identity_proof_fails_closed() -> None:
    row = make_row(receipt=make_receipt())
    row["resources"] = {"service_identity_observed": False}
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "service identity" in row["native_error"]


def test_missing_receipt_fails_closed() -> None:
    row = make_row()
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")], expected_binary_sha256=BINARY)
    assert gate["verified"] is False
    assert row["native_verified"] is False
    assert "missing _native_runtime receipt" in row["native_error"]
    assert gate["failures"][0]["task"] == "download"


def test_python_fallback_receipt_fails_closed() -> None:
    row = make_row(receipt=make_receipt(native=False, fallback="unrecognized_program"))
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert row["native_verified"] is False
    assert "fallback" in row["native_error"]


def test_binary_hash_must_match_the_bound_entry() -> None:
    row = make_row(receipt=make_receipt(binary=OTHER_BINARY))
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")], expected_binary_sha256=BINARY)
    assert gate["verified"] is False
    assert "binary_sha256" in row["native_error"]


def test_v4_lightweight_cli_and_mcp_rows_verify_without_browser_identity_or_service() -> None:
    cli = make_v4_row()
    mcp = make_v4_row(arm="openbrowser-mcp-fast", task="wizard")
    gate = module.apply_native_gate(
        [cli, mcp],
        [("openbrowser-fast", "download"), ("openbrowser-mcp-fast", "wizard")],
        expected_binary_sha256=BINARY,
        require_browser_identity=True,
        required_transport="pipe",
    )
    assert gate["verified"] is True
    assert cli["native_verified"] is True and mcp["native_verified"] is True
    assert cli["native_runtime"]["browser_identity"] is None
    assert cli["native_runtime"]["engine"] == "lightweight-interactive"
    assert mcp["native_runtime"]["surface"] == "mcp"


def test_v4_surface_must_match_the_fast_arm() -> None:
    wrong_surface = make_v4_receipt()
    wrong_surface["surface"] = "mcp"
    wrong_surface["context_id"] = "1" * 32
    row = make_v4_row(receipt=wrong_surface)
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "surface" in row["native_error"]

    wrong_arm = make_v4_row(arm="browser-use")
    gate = module.apply_native_gate([wrong_arm], [("browser-use", "download")])
    assert gate["verified"] is False
    assert "fast OpenBrowser arms" in wrong_arm["native_error"]


def test_v4_rejects_browser_launch_fields_and_invalid_context() -> None:
    receipt = make_v4_receipt()
    receipt["browser_identity"] = {"pid": 1}
    row = make_v4_row(receipt=receipt)
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "browser-launch fields" in row["native_error"]

    mcp_receipt = make_v4_receipt(arm="openbrowser-mcp-fast", context_id="1" * 31)
    row = make_v4_row(arm="openbrowser-mcp-fast", receipt=mcp_receipt)
    gate = module.apply_native_gate([row], [("openbrowser-mcp-fast", "download")])
    assert gate["verified"] is False
    assert "32-hex context_id" in row["native_error"]


def test_v4_still_requires_the_emitted_spec_file() -> None:
    row = make_v4_row()
    row["native_spec_file"] = {"sha256": SPEC, "declared_sha256": SPEC, "verified": False}
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "launch spec file" in row["native_error"]


def test_v4_auth_uses_role_pins_without_argv_or_browser_identity() -> None:
    login = {**make_v4_receipt(arm="openbrowser-mcp-fast"), "program_template_sha256": "e" * 64}
    read = {**make_v4_receipt(arm="openbrowser-mcp-fast"), "program_template_sha256": "f" * 64}
    row = make_v4_row(
        arm="openbrowser-mcp-fast",
        task="auth",
        receipt=read,
        receipts=[
            {"role": "login", "receipt": login},
            {"role": "read", "receipt": read},
        ],
        roles=["login", "read"],
    )
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-mcp-fast", "auth")],
        expected_invocation_templates={"openbrowser-mcp-fast:auth": {"login": "e" * 64, "read": "f" * 64}},
        require_browser_identity=True,
        required_transport="pipe",
    )
    assert gate["verified"] is True
    assert [phase["role"] for phase in row["native_invocation_phases"]] == ["login", "read"]
    assert row["native_invocation_phases"][0]["context_id"] == "1" * 32


def test_v4_auth_rejects_launch_argv_pins_and_role_mismatch() -> None:
    login = {**make_v4_receipt(), "program_template_sha256": "e" * 64}
    read = {**make_v4_receipt(), "program_template_sha256": "f" * 64}
    row = make_v4_row(
        task="auth",
        receipt=read,
        receipts=[
            {"role": "login", "receipt": login},
            {"role": "read", "receipt": read},
        ],
        roles=["login", "read"],
    )
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "auth")],
        expected_invocation_templates={"openbrowser-fast:auth": {"login": "e" * 64, "read": "f" * 64}},
        expected_invocation_argv={"openbrowser-fast:auth": {"login": "a" * 64, "read": "a" * 64}},
        require_browser_identity=True,
    )
    assert gate["verified"] is False
    assert "cannot use launch argv pins" in row["native_error"]

    bad_row = make_v4_row(
        task="auth",
        receipt=read,
        receipts=[
            {"role": "read", "receipt": read},
            {"role": "login", "receipt": login},
        ],
        roles=["read", "login"],
    )
    gate = module.apply_native_gate(
        [bad_row],
        [("openbrowser-fast", "auth")],
        expected_invocation_templates={"openbrowser-fast:auth": {"login": "e" * 64, "read": "f" * 64}},
        require_browser_identity=True,
    )
    assert gate["verified"] is False
    assert "does not match the pinned roles" in bad_row["native_error"]


def test_v4_auth_rejects_invocation_surface_and_reported_receipt_mismatch() -> None:
    login = {**make_v4_receipt(arm="openbrowser-mcp-fast"), "program_template_sha256": "e" * 64}
    read = {**make_v4_receipt(arm="openbrowser-mcp-fast"), "program_template_sha256": "f" * 64}
    primary = {**make_v4_receipt(), "program_template_sha256": "f" * 64}
    templates = {"openbrowser-fast:auth": {"login": "e" * 64, "read": "f" * 64}}
    row = make_v4_row(
        task="auth",
        receipt=primary,
        receipts=[{"role": "login", "receipt": login}, {"role": "read", "receipt": read}],
        roles=["login", "read"],
    )
    gate = module.apply_native_gate([row], [("openbrowser-fast", "auth")], expected_invocation_templates=templates)
    assert gate["verified"] is False
    assert "invocation surface" in row["native_error"]

    cli_login = {**make_v4_receipt(), "program_template_sha256": "e" * 64}
    cli_read = {**make_v4_receipt(), "program_template_sha256": "f" * 64}
    primary_with_other_hash = {**make_v4_receipt(), "program_template_sha256": "f" * 64, "program_sha256": "9" * 64}
    row = make_v4_row(
        task="auth",
        receipt=primary_with_other_hash,
        receipts=[{"role": "login", "receipt": cli_login}, {"role": "read", "receipt": cli_read}],
        roles=["login", "read"],
    )
    gate = module.apply_native_gate([row], [("openbrowser-fast", "auth")], expected_invocation_templates=templates)
    assert gate["verified"] is False
    assert "last invocation" in row["native_error"]


def test_v4_rejects_malformed_invocation_sequence_without_crashing() -> None:
    receipt = make_v4_receipt()
    row = make_v4_row(receipt=receipt)
    row["native_invocation_roles"] = "execute"
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "native_invocation_roles" in row["native_error"]

    row = make_v4_row(receipt=receipt, receipts=[{"role": "execute", "receipt": receipt}], roles=["execute"])
    row["native_receipts"].append({"role": "extra", "receipt": receipt})
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "do not match" in row["native_error"]

    row = make_v4_row(receipt=receipt, receipts=["not-a-dict"], roles=["execute"])
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "must be an object" in row["native_error"]

    other = {**receipt, "program_sha256": "9" * 64}
    row = make_v4_row(receipt=receipt, receipts=[{"role": "execute", "receipt": other}], roles=["execute"])
    gate = module.apply_native_gate([row], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert "last invocation" in row["native_error"]


def test_program_hash_pin_is_enforced() -> None:
    row = make_row(receipt=make_receipt())
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "download")],
        expected_program_sha256="c" * 64,
    )
    assert gate["verified"] is False
    assert "action program hash" in row["native_error"]


def test_rows_must_share_one_binary_hash() -> None:
    rows = [
        make_row(sample=0, receipt=make_receipt(binary=BINARY)),
        make_row(sample=1, receipt=make_receipt(binary=OTHER_BINARY)),
    ]
    gate = module.apply_native_gate(rows, [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert gate["binary_sha256"] is None
    assert any("multiple binary hashes" in failure["error"] for failure in gate["failures"])


def test_declared_cell_must_produce_rows() -> None:
    gate = module.apply_native_gate([make_row(arm="browser-use")], [("openbrowser-fast", "download")])
    assert gate["verified"] is False
    assert any("no rows" in failure["error"] for failure in gate["failures"])


def test_rows_outside_declared_cells_stay_python() -> None:
    native = make_row(receipt=make_receipt())
    python = make_row(arm="openbrowser-fast", task="tabs")
    gate = module.apply_native_gate([native, python], [("openbrowser-fast", "download")])
    assert gate["verified"] is True
    assert python["native_required"] is False
    assert python["native_verified"] is None
    assert "native_runtime" not in python


def test_summary_excludes_rows_that_failed_the_native_gate() -> None:
    good = make_row(sample=0, receipt=make_receipt())
    bad = make_row(sample=1)
    module.apply_native_gate([good, bad], [("openbrowser-fast", "download")])
    good["resources"] = {"peak_child_tree_rss_bytes": 10, "observed_child_cpu_seconds": 1.0}
    bad["resources"] = {"peak_child_tree_rss_bytes": 999, "observed_child_cpu_seconds": 99.0}
    summary = module.summarize_resources([good, bad], provenance_verified=True)[0]
    assert summary["resource_eligible"] == 1
    rss = summary["metrics"]["peak_child_tree_rss_bytes"]
    assert rss["median"] == 10


def _run_lane_harness(monkeypatch, tmp_path, samples: list[dict]):
    metadata = {"source_commit": "abc", "source_digest": "def"}
    monkeypatch.setattr(module, "source_manifest", lambda: metadata)
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": BINARY},
    )
    rows = iter(samples)

    def run_sample(task, arm, sample, **kwargs):
        record = next(rows)
        record.update(
            {
                "resources": {"service_identity_observed": True},
                "native_spec": {"sha256": SPEC},
                "native_spec_file": {"sha256": SPEC, "declared_sha256": SPEC, "verified": True},
                "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
                "worker_timed_out": False,
            }
        )
        return record

    monkeypatch.setattr(module, "run_sample", run_sample)
    return module


def test_run_lane_passes_native_gate_into_terminal_and_gate_out(monkeypatch, tmp_path) -> None:
    module = _run_lane_harness(monkeypatch, tmp_path, [make_row(receipt=make_receipt())])
    gate_out: dict = {}
    output = tmp_path / "results.jsonl"
    module.run_lane(
        ["openbrowser-fast"],
        ["download"],
        1,
        output,
        workdir=tmp_path / "runs",
        interval=0.02,
        worker_timeout=10,
        native_cells=[("openbrowser-fast", "download")],
        gate_out=gate_out,
    )
    terminal = [line for line in output.read_text().splitlines()]
    end = next(__import__("json").loads(line) for line in terminal if '"record_type": "end"' in line)
    assert end["native_gate"]["verified"] is True
    assert end["native_gate"]["expected_binary_sha256"] == BINARY
    assert gate_out["verified"] is True
    assert end["valid"] is True


def test_run_lane_without_native_binding_fails_closed(monkeypatch, tmp_path) -> None:
    module = _run_lane_harness(monkeypatch, tmp_path, [make_row(receipt=make_receipt())])
    monkeypatch.setattr(module, "binding_snapshot", lambda arms: {"verified": False, "reason": "entry_not_configured"})
    gate_out: dict = {}
    output = tmp_path / "results.jsonl"
    module.run_lane(
        ["openbrowser-fast"],
        ["download"],
        1,
        output,
        workdir=tmp_path / "runs",
        interval=0.02,
        worker_timeout=10,
        native_cells=[("openbrowser-fast", "download")],
        gate_out=gate_out,
    )
    end = next(
        __import__("json").loads(line) for line in output.read_text().splitlines() if '"record_type": "end"' in line
    )
    assert end["native_gate"]["verified"] is False
    assert end["valid"] is False
    assert gate_out["verified"] is False


def _fake_benchmark_record(task, arm, sample, receipt):
    record = {
        "run_id": f"{task}-{arm}-s{sample}",
        "task": task,
        "arm": arm,
        "sample": sample,
        "ok": True,
        "adapter_ok": True,
        "oracle_ok": True,
        "unavailable": False,
        "error": "",
        "latency_ms": 1.0,
        "tool_calls": 1,
        "process_starts": 1,
        "output_bytes": 1,
        "native_spec": {"sha256": SPEC},
        "native_spec_file": {"sha256": SPEC, "declared_sha256": SPEC, "verified": True},
        "reported": {},
    }
    if receipt is not None:
        record["reported"]["_native_runtime"] = receipt
    return record


def _run_benchmark_main(monkeypatch, tmp_path, *, receipt, native: bool):
    import sys

    from benchmarks.interactive import run_benchmark as runner

    monkeypatch.setattr(
        runner,
        "run_one",
        lambda task, arm, sample, workdir, keep, **kwargs: _fake_benchmark_record(task, arm, sample, receipt),
    )
    monkeypatch.setattr(runner, "_loads", lambda: [0.0, 0.0, 0.0])
    monkeypatch.setattr(runner, "host_playwright_cache", lambda: None)
    output = tmp_path / "latency.jsonl"
    argv = [
        "run_benchmark",
        "--arms",
        "openbrowser-fast",
        "--tasks",
        "download",
        "--samples",
        "1",
        "--output",
        str(output),
        "--workdir",
        str(tmp_path / "w"),
    ]
    if native:
        argv += [
            "--native-cells",
            "openbrowser-fast:download",
            "--native-program-sha256",
            native_provenance.canonical_program_sha256(PROGRAM),
            "--native-spec-sha256",
            SPEC,
            "--native-binary-sha256",
            BINARY,
            "--native-recognizer-version",
            "native-program-v2",
        ]
    monkeypatch.setattr(sys, "argv", argv)
    return runner.main(), output


def test_run_benchmark_native_gate_passes_and_writes_sidecar(monkeypatch, tmp_path, capsys) -> None:
    code, output = _run_benchmark_main(monkeypatch, tmp_path, receipt=make_receipt(), native=True)
    capsys.readouterr()
    assert code == 0
    import json

    row = json.loads(output.read_text().splitlines()[0])
    assert row["native_verified"] is True
    gate = json.loads(output.with_suffix(".native.json").read_text())
    assert gate["verified"] is True
    assert gate["expected_binary_sha256"] == BINARY


def test_run_benchmark_native_gate_fails_without_receipt(monkeypatch, tmp_path, capsys) -> None:
    code, output = _run_benchmark_main(monkeypatch, tmp_path, receipt=None, native=True)
    capsys.readouterr()
    assert code == 1
    gate = __import__("json").loads(output.with_suffix(".native.json").read_text())
    assert gate["verified"] is False


def test_run_benchmark_without_native_cells_keeps_plain_rows(monkeypatch, tmp_path, capsys) -> None:
    code, output = _run_benchmark_main(monkeypatch, tmp_path, receipt=None, native=False)
    capsys.readouterr()
    assert code == 0
    assert not output.with_suffix(".native.json").exists()


def test_parse_cell_templates_builds_a_cell_map() -> None:
    pins = module.parse_cell_templates(["openbrowser-fast:wizard:" + "1" * 64, "openbrowser-fast:modal:" + "2" * 64])
    assert pins == {"openbrowser-fast:wizard": "1" * 64, "openbrowser-fast:modal": "2" * 64}
    assert module.parse_cell_templates([]) == {}


@pytest.mark.parametrize(
    "value",
    ["openbrowser-fast:wizard", "openbrowser-fast:wizard:short", "openbrowser-fast:wizard:" + "Z" * 64],
)
def test_parse_cell_templates_rejects_malformed_pins(value: str) -> None:
    with pytest.raises(ValueError):
        module.parse_cell_templates([value])


def test_per_cell_program_template_pins_gate_each_cell() -> None:
    from benchmarks.interactive.native_provenance import canonical_program_template_sha256

    wizard_program = [{"op": "navigate", "url": "http://127.0.0.1:1111/wizard"}, {"op": "click", "selector": "#submit"}]
    modal_program = [
        {"op": "navigate", "url": "http://127.0.0.1:1111/modal"},
        {"op": "click", "selector": "#open-modal"},
    ]
    wizard = make_row(task="wizard", receipt=make_receipt(program=wizard_program))
    modal = make_row(task="modal", receipt=make_receipt(program=modal_program))
    pins = {
        "openbrowser-fast:wizard": canonical_program_template_sha256(wizard_program),
        "openbrowser-fast:modal": canonical_program_template_sha256(modal_program),
    }
    gate = module.apply_native_gate(
        [wizard, modal],
        [("openbrowser-fast", "wizard"), ("openbrowser-fast", "modal")],
        expected_cell_program_templates=pins,
    )
    assert gate["verified"] is True
    assert wizard["native_verified"] is True and modal["native_verified"] is True


def test_per_cell_pin_mismatch_and_missing_pin_fail_closed() -> None:
    from benchmarks.interactive.native_provenance import canonical_program_template_sha256

    program = [{"op": "navigate", "url": "http://127.0.0.1:1111/wizard"}]
    row = make_row(task="wizard", receipt=make_receipt(program=program))
    wrong = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "wizard")],
        expected_cell_program_templates={"openbrowser-fast:wizard": "9" * 64},
    )
    assert wrong["verified"] is False
    assert "cell pin" in row["native_error"]
    missing_row = make_row(task="wizard", receipt=make_receipt(program=program))
    missing = module.apply_native_gate(
        [missing_row],
        [("openbrowser-fast", "wizard")],
        expected_cell_program_templates={},
    )
    assert missing["verified"] is False
    assert "no pinned program template" in missing_row["native_error"]
    assert canonical_program_template_sha256(program) != "9" * 64


def test_recognizer_version_pin_is_enforced() -> None:
    row = make_row(receipt=make_receipt())
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "download")],
        expected_recognizer_version="native-program-v1",
    )
    assert gate["verified"] is False
    assert "recognizer version" in row["native_error"]


def test_run_benchmark_requires_binary_and_program_pins_for_native_cells(monkeypatch, tmp_path) -> None:
    import sys

    from benchmarks.interactive import run_benchmark as runner

    base = [
        "run_benchmark",
        "--arms",
        "openbrowser-fast",
        "--tasks",
        "download",
        "--samples",
        "1",
        "--output",
        str(tmp_path / "latency.jsonl"),
        "--workdir",
        str(tmp_path / "w"),
        "--native-cells",
        "openbrowser-fast:download",
    ]
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit):
        runner.main()
    monkeypatch.setattr(sys, "argv", [*base, "--native-binary-sha256", BINARY])
    with pytest.raises(SystemExit):
        runner.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [*base, "--native-binary-sha256", BINARY, "--native-program-sha256", "a" * 64],
    )
    with pytest.raises(SystemExit):
        runner.main()


def test_native_lane_argument_error_is_none_without_native_cells() -> None:
    class Args:
        native_binary_sha256 = None
        native_program_template_sha256 = None
        native_program_sha256 = None
        native_recognizer_version = None

    assert (
        module.native_lane_argument_error(
            Args(), [], cell_templates=None, invocation_templates=None, require_binary=True
        )
        is None
    )


def test_native_lane_argument_error_reports_each_missing_pin() -> None:
    class Args:
        native_binary_sha256 = None
        native_program_template_sha256 = None
        native_program_sha256 = None
        native_recognizer_version = None

    cells = [("openbrowser-fast", "download")]
    assert "binary" in module.native_lane_argument_error(
        Args(), cells, cell_templates=None, invocation_templates=None, require_binary=True
    )
    args = Args()
    args.native_binary_sha256 = BINARY
    assert "program" in module.native_lane_argument_error(
        args, cells, cell_templates=None, invocation_templates=None, require_binary=True
    )
    args.native_program_template_sha256 = "1" * 64
    assert "recognizer" in module.native_lane_argument_error(
        args, cells, cell_templates=None, invocation_templates=None, require_binary=True
    )
    args.native_recognizer_version = "native-program-v1"
    assert (
        module.native_lane_argument_error(
            args, cells, cell_templates=None, invocation_templates=None, require_binary=True
        )
        is None
    )


def test_multi_invocation_row_requires_per_role_pins() -> None:
    row = make_row(task="auth", receipt=make_receipt())
    row["native_invocation_roles"] = ["login", "read"]
    row["native_receipts"] = [
        {"role": "login", "receipt": make_receipt()},
        {"role": "read", "receipt": make_receipt()},
    ]
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "auth")],
        expected_cell_program_templates={"openbrowser-fast:auth": SPEC},
    )
    assert gate["verified"] is False
    assert "per-role pins" in row["native_error"]


def test_v4_auth_without_per_role_pins_fails_closed_even_without_roles_or_receipts() -> None:
    row = make_v4_row(task="auth", receipt=make_v4_receipt(), roles=[])
    row.pop("native_invocation_roles")
    gate = module.apply_native_gate([row], [("openbrowser-fast", "auth")])
    assert gate["verified"] is False
    assert "per-role pins" in row["native_error"]


def test_invocation_pinned_cell_does_not_need_a_cell_pin_in_a_combined_lane() -> None:
    from benchmarks.interactive.native_provenance import canonical_program_template_sha256

    login = [{"op": "login", "path": "/tmp/c-a/storage_state.json"}]
    read = [{"op": "read"}]
    login_receipt = make_receipt(program=login)
    launch = {
        "argv_sha256": "1" * 64,
        "argv_template_sha256": "1" * 64,
        "blank_page_policy": "pristine",
        "blank_page_appended": True,
        "profile_pristine": True,
    }
    login_receipt["browser"] = {"pid": 101, "start_time": 1.0, "executable": "chrome", "transport": "pipe"}
    login_receipt["effective_launch"] = dict(launch)
    read_receipt = make_receipt(program=read)
    read_receipt["browser"] = {"pid": 202, "start_time": 2.0, "executable": "chrome", "transport": "pipe"}
    read_receipt["effective_launch"] = {
        **launch,
        "argv_sha256": "2" * 64,
        "argv_template_sha256": "2" * 64,
        "blank_page_appended": False,
        "profile_pristine": False,
    }
    auth = make_row(task="auth", receipt=read_receipt)
    auth["native_invocation_roles"] = ["login", "read"]
    auth["native_receipts"] = [
        {"role": "login", "receipt": login_receipt},
        {"role": "read", "receipt": read_receipt},
    ]
    wizard = make_row(task="wizard", receipt=make_receipt(program=[{"op": "wizard"}]))
    gate = module.apply_native_gate(
        [auth, wizard],
        [("openbrowser-fast", "auth"), ("openbrowser-fast", "wizard")],
        expected_cell_program_templates={
            "openbrowser-fast:wizard": canonical_program_template_sha256([{"op": "wizard"}])
        },
        expected_invocation_templates={
            "openbrowser-fast:auth": {
                "login": canonical_program_template_sha256(login),
                "read": canonical_program_template_sha256(read),
            }
        },
        expected_invocation_argv={"openbrowser-fast:auth": {"login": "1" * 64, "read": "2" * 64}},
    )
    assert gate["verified"] is True


def test_invocation_pins_require_distinct_browser_identities() -> None:
    from benchmarks.interactive.native_provenance import canonical_program_template_sha256

    login = [{"op": "login"}]
    read = [{"op": "read"}]
    same = {"pid": 101, "start_time": 1.0, "executable": "chrome", "transport": "pipe"}
    launch = {
        "argv_sha256": "3" * 64,
        "argv_template_sha256": "3" * 64,
        "blank_page_policy": "pristine",
        "blank_page_appended": True,
        "profile_pristine": True,
    }
    receipts = []
    for role, program in (("login", login), ("read", read)):
        receipt = make_receipt(program=program)
        receipt["browser"] = dict(same)
        receipt["effective_launch"] = dict(launch)
        receipts.append({"role": role, "receipt": receipt})
    row = make_row(task="auth", receipt=receipts[-1]["receipt"])
    row["native_invocation_roles"] = ["login", "read"]
    row["native_receipts"] = receipts
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "auth")],
        expected_invocation_templates={
            "openbrowser-fast:auth": {
                "login": canonical_program_template_sha256(login),
                "read": canonical_program_template_sha256(read),
            }
        },
        expected_invocation_argv={"openbrowser-fast:auth": {"login": "3" * 64, "read": "3" * 64}},
    )
    assert gate["verified"] is False
    assert "distinct browser identities" in row["native_error"]


def test_invocation_pins_require_an_effective_launch_block() -> None:
    from benchmarks.interactive.native_provenance import canonical_program_template_sha256

    login = [{"op": "login"}]
    read = [{"op": "read"}]
    receipts = []
    for role, program, pid in (("login", login, 101), ("read", read, 202)):
        receipt = make_receipt(program=program)
        receipt["browser"] = {"pid": pid, "start_time": float(pid), "executable": "chrome", "transport": "pipe"}
        receipt.pop("effective_launch")
        receipts.append({"role": role, "receipt": receipt})
    row = make_row(task="auth", receipt=receipts[-1]["receipt"])
    row["native_invocation_roles"] = ["login", "read"]
    row["native_receipts"] = receipts
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "auth")],
        expected_invocation_templates={
            "openbrowser-fast:auth": {
                "login": canonical_program_template_sha256(login),
                "read": canonical_program_template_sha256(read),
            }
        },
        expected_invocation_argv={"openbrowser-fast:auth": {"login": "7" * 64, "read": "8" * 64}},
    )
    assert gate["verified"] is False
    assert "effective launch" in row["native_error"]


def test_invocation_launch_argv_pins_are_enforced() -> None:
    from benchmarks.interactive.native_provenance import canonical_program_template_sha256

    login = [{"op": "login"}]
    read = [{"op": "read"}]
    launch = {"blank_page_appended": True, "profile_pristine": True}
    receipts = []
    for role, program, pid, argv in (("login", login, 101, "4" * 64), ("read", read, 202, "5" * 64)):
        receipt = make_receipt(program=program)
        receipt["browser"] = {"pid": pid, "start_time": float(pid), "executable": "chrome", "transport": "pipe"}
        receipt["effective_launch"] = {
            "argv_sha256": argv,
            "argv_template_sha256": argv,
            "blank_page_policy": "pristine",
            **launch,
        }
        receipts.append({"role": role, "receipt": receipt})
    row = make_row(task="auth", receipt=receipts[-1]["receipt"])
    row["native_invocation_roles"] = ["login", "read"]
    row["native_receipts"] = receipts
    templates = {
        "openbrowser-fast:auth": {
            "login": canonical_program_template_sha256(login),
            "read": canonical_program_template_sha256(read),
        }
    }
    good = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "auth")],
        expected_invocation_templates=templates,
        expected_invocation_argv={"openbrowser-fast:auth": {"login": "4" * 64, "read": "5" * 64}},
    )
    assert good["verified"] is True
    bad_row = make_row(task="auth", receipt=receipts[-1]["receipt"])
    bad_row["native_invocation_roles"] = ["login", "read"]
    bad_row["native_receipts"] = receipts
    bad = module.apply_native_gate(
        [bad_row],
        [("openbrowser-fast", "auth")],
        expected_invocation_templates=templates,
        expected_invocation_argv={"openbrowser-fast:auth": {"login": "6" * 64, "read": "5" * 64}},
    )
    assert bad["verified"] is False
    assert "effective argv template hash" in bad_row["native_error"]


def test_browser_identity_and_pipe_transport_can_be_required() -> None:
    row = make_row(receipt=make_receipt())
    row["reported"]["_native_runtime"].pop("browser")
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "download")],
        require_browser_identity=True,
        required_transport="pipe",
    )
    assert gate["verified"] is False
    assert "browser identity" in row["native_error"]
    port_row = make_row(receipt=make_receipt())
    port_receipt = port_row["reported"]["_native_runtime"]
    port_receipt["browser"] = {"pid": 7, "start_time": 1.0, "executable": "chrome", "transport": "port"}
    gate = module.apply_native_gate(
        [port_row],
        [("openbrowser-fast", "download")],
        require_browser_identity=True,
        required_transport="pipe",
    )
    assert gate["verified"] is False
    assert "transport must be pipe" in port_row["native_error"]
    good_row = make_row(receipt=make_receipt())
    good_launch = good_row["reported"]["_native_runtime"]
    good_launch["browser"] = {"pid": 8, "start_time": 2.0, "executable": "chrome", "transport": "pipe"}
    gate = module.apply_native_gate(
        [good_row],
        [("openbrowser-fast", "download")],
        require_browser_identity=True,
        required_transport="pipe",
    )
    assert gate["verified"] is True


def test_launch_argv_pins_without_any_program_template_pin_fail_closed() -> None:
    row = make_row(receipt=make_receipt())
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "download")],
        expected_invocation_argv={"openbrowser-fast:download": {"execute": "1" * 64}},
    )
    assert gate["verified"] is False
    assert any("no matching program template pins" in failure["error"] for failure in gate["failures"])


def test_launch_argv_pins_with_a_single_role_cell_template_are_accepted() -> None:
    receipt = make_receipt()
    receipt["effective_launch"] = {
        "argv_sha256": "2" * 64,
        "argv_template_sha256": "1" * 64,
        "blank_page_policy": "pristine",
        "blank_page_appended": False,
        "profile_pristine": False,
    }
    row = make_row(receipt=receipt)
    gate = module.apply_native_gate(
        [row],
        [("openbrowser-fast", "download")],
        expected_cell_program_templates={
            "openbrowser-fast:download": __import__(
                "benchmarks.interactive.native_provenance", fromlist=["canonical_program_template_sha256"]
            ).canonical_program_template_sha256(PROGRAM)
        },
        expected_invocation_argv={"openbrowser-fast:download": {"execute": "1" * 64}},
    )
    assert gate["verified"] is True, gate["failures"]


def test_record_lightweight_engine_requires_every_invocation_receipt_to_be_v4() -> None:
    login = {**make_v4_receipt(), "program_template_sha256": "e" * 64}
    read = {**make_v4_receipt(), "program_template_sha256": "f" * 64}
    good = {
        "arm": "openbrowser-fast",
        "reported": {"_native_runtime": read},
        "native_invocation_roles": ["login", "read"],
        "native_receipts": [
            {"role": "login", "receipt": login},
            {"role": "read", "receipt": read},
        ],
    }
    assert module._record_lightweight_engine(good, "openbrowser-fast") is True
    assert module._record_lightweight_engine(good, "openbrowser-mcp-fast") is False
    assert module._record_lightweight_engine(good, "playwright-cli") is False

    mixed = {
        **good,
        "native_receipts": [
            {"role": "login", "receipt": {**login, "engine": "chromium"}},
            {"role": "read", "receipt": read},
        ],
    }
    assert module._record_lightweight_engine(mixed, "openbrowser-fast") is False
    mismatch = {**good, "reported": {"_native_runtime": {**read, "program_sha256": "9" * 64}}}
    assert module._record_lightweight_engine(mismatch, "openbrowser-fast") is False
    missing_invocations = {**good, "native_receipts": []}
    assert module._record_lightweight_engine(missing_invocations, "openbrowser-fast") is False


def test_run_benchmark_pin_capture_writes_v3_sidecar_for_v4_receipts(tmp_path, monkeypatch) -> None:
    from benchmarks.interactive import native_pins
    from benchmarks.interactive import run_benchmark as runner

    template = "c" * 64
    goldens = {
        "all_match": True,
        "digest": "f" * 64,
        "entries": [{"program": "wizard", "variant": "a", "template_sha256": template}],
    }
    goldens_path = tmp_path / "goldens.json"
    goldens_path.write_text(json.dumps(goldens))
    pins_path = tmp_path / "native-pins.json"
    output = tmp_path / "run.jsonl"

    def preflight(*args, **kwargs):
        return {"wizard": {"execute": {"ok": True, "binary_sha256": BINARY, "recognizer_version": "native-program-v2"}}}

    def run_one(task, arm, sample, workdir, keep, **kwargs):
        receipt = make_v4_receipt(program_sha=("1" if sample == 0 else "2") * 64, template_sha=template)
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "adapter_ok": True,
            "oracle_ok": True,
            "latency_ms": 1.0,
            "tool_calls": 1,
            "process_starts": 1,
            "output_bytes": 10,
            "stderr_bytes": 0,
            "browser_version": "",
            "unavailable": False,
            "error": "",
            "reported": {"quote": "Q-1", "_native_runtime": receipt},
            "native_spec": {"sha256": SPEC},
            "native_spec_file": {"sha256": SPEC, "declared_sha256": SPEC, "verified": True},
            "native_receipts": [{"role": "execute", "receipt": receipt}],
            "native_invocation_roles": ["execute"],
        }

    class Completed:
        returncode = 0
        stdout = json.dumps({"hash": "9" * 64, "tools": []})
        stderr = ""

    monkeypatch.setattr(
        "benchmarks.interactive.native_preflight.run_preflight",
        preflight,
    )
    monkeypatch.setattr("benchmarks.interactive.adapters.openbrowser._default_binary", lambda: "/fake/openbrowser")
    monkeypatch.setattr(runner, "run_one", run_one)
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: Completed())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmark",
            "--arms",
            "openbrowser-fast",
            "--tasks",
            "wizard",
            "--samples",
            "2",
            "--native-mixed",
            "--native-cells",
            "openbrowser-fast:wizard",
            "--native-cell-program-template",
            f"openbrowser-fast:wizard:{template}",
            "--native-binary-sha256",
            BINARY,
            "--native-recognizer-version",
            "native-program-v2",
            "--native-goldens",
            str(goldens_path),
            "--native-pin-capture",
            str(pins_path),
            "--workdir",
            str(tmp_path / "runs"),
            "--output",
            str(output),
        ],
    )

    assert runner.main() == 0
    loaded = native_pins.load_pins(pins_path)
    assert loaded["schema"] == native_pins.SCHEMA_V3
    assert loaded["engine"] == native_pins.ENGINE_LIGHTWEIGHT
    assert loaded["receipt_schema"] == "openbrowser-native-runtime-receipt-v4"
    assert loaded["catalog_hash"] == "9" * 64
    assert native_pins.role_sequences(loaded) == {"openbrowser-fast:wizard": ["execute"]}
    assert native_pins.role_argv_templates(loaded) == {}
    assert pins_path.with_name(pins_path.name + ".sha256").read_text().strip() == loaded["pins_sha256"]
