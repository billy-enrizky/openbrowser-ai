"""Fail-closed tests for native-runtime provenance."""

import pytest

from benchmarks.interactive.native_provenance import (
    NativeProvenanceError,
    assert_rows_native,
    attach_receipt,
    provenance_from_reported,
    validate_receipt,
)

BIN = "a" * 64
PROGRAM = "b" * 64
SPEC = "c" * 64


def native_receipt():
    program = [{"action": "navigate", "url": "http://127.0.0.1/modal"}]
    from benchmarks.interactive.native_provenance import canonical_program_sha256

    return {
        "schema": "openbrowser-native-runtime-receipt-v1",
        "binary_sha256": BIN,
        "recognizer_version": "native-actions-v1",
        "native_executed": True,
        "fallback_reason": None,
        "action_program": program,
        "action_program_sha256": canonical_program_sha256(program),
        "spec_sha256": SPEC,
    }


def fallback_receipt():
    return {
        "schema": "openbrowser-native-runtime-receipt-v1",
        "binary_sha256": BIN,
        "recognizer_version": "native-actions-v1",
        "native_executed": False,
        "fallback_reason": "unsupported_statement",
        "action_program": None,
        "action_program_sha256": None,
        "spec_sha256": None,
    }


def test_native_receipt_is_accepted():
    from benchmarks.interactive.native_provenance import canonical_program_sha256

    provenance = validate_receipt(native_receipt(), declared_native=True)
    assert provenance["native_executed"] is True
    assert provenance["action_program_sha256"] == canonical_program_sha256(provenance["action_program"])


def test_fallback_rejected_in_native_cell():
    with pytest.raises(NativeProvenanceError, match="Python fallback row"):
        validate_receipt(fallback_receipt(), declared_native=True)


def test_fallback_allowed_when_not_declared_native():
    provenance = validate_receipt(fallback_receipt(), declared_native=False)
    assert provenance["native_executed"] is False
    assert provenance["fallback_reason"] == "unsupported_statement"


@pytest.mark.parametrize("field", ["schema", "binary_sha256", "recognizer_version", "native_executed", "spec_sha256"])
def test_missing_required_field_rejected(field):
    receipt = native_receipt()
    receipt.pop(field)
    with pytest.raises(NativeProvenanceError):
        validate_receipt(receipt, declared_native=True)


@pytest.mark.parametrize("bad_hash", ["a" * 63, "A" * 64, "g" * 64, None, 5])
def test_bad_hash_rejected(bad_hash):
    receipt = native_receipt()
    receipt["binary_sha256"] = bad_hash
    with pytest.raises(NativeProvenanceError):
        validate_receipt(receipt, declared_native=True)


def test_native_requires_program_hash():
    receipt = native_receipt()
    receipt["action_program_sha256"] = None
    with pytest.raises(NativeProvenanceError, match="action_program_sha256"):
        validate_receipt(receipt, declared_native=True)


def test_native_with_fallback_reason_rejected():
    receipt = native_receipt()
    receipt["fallback_reason"] = "unsupported"
    with pytest.raises(NativeProvenanceError):
        validate_receipt(receipt, declared_native=True)


def test_rows_gate_rejects_missing_provenance():
    rows = [{"arm": "openbrowser-fast"}, {"arm": "openbrowser-fast"}]
    with pytest.raises(NativeProvenanceError, match="lacks native_runtime"):
        assert_rows_native(rows, declared_native=True)


def test_rows_gate_rejects_python_row():
    rows = [
        attach_receipt({"arm": "openbrowser-fast"}, native_receipt(), declared_native=True),
        {"arm": "openbrowser-fast", "native_runtime": validate_receipt(fallback_receipt(), declared_native=False)},
    ]
    with pytest.raises(NativeProvenanceError, match="Python fallback row"):
        assert_rows_native(rows, declared_native=True)


def test_rows_gate_accepts_all_native():
    rows = [attach_receipt({"arm": "openbrowser-fast"}, native_receipt(), declared_native=True) for _ in range(3)]
    assert_rows_native(rows, declared_native=True)


def test_rows_gate_noop_when_not_declared_native():
    assert_rows_native([{"arm": "openbrowser-fast"}], declared_native=False)


def test_receipt_from_reported_present():
    reported = {"selected": "Project Atlas", "_native_runtime": native_receipt()}
    provenance = provenance_from_reported(reported, declared_native=True)
    assert provenance is not None
    assert provenance["native_executed"] is True


def test_receipt_from_reported_missing_in_native_cell():
    with pytest.raises(NativeProvenanceError, match="no _native_runtime receipt"):
        provenance_from_reported({"selected": "Project Atlas"}, declared_native=True)


def test_receipt_from_reported_missing_allowed_when_not_declared():
    assert provenance_from_reported({"selected": "x"}, declared_native=False) is None


def test_receipt_from_reported_wrong_type():
    with pytest.raises(NativeProvenanceError, match="no _native_runtime receipt"):
        provenance_from_reported({"_native_runtime": "not-a-dict"}, declared_native=True)


def test_rows_gate_rejects_false_native_hash_without_binding():
    receipt = native_receipt()
    receipt["binary_sha256"] = "c" * 64
    rows = [attach_receipt({"arm": "openbrowser-fast"}, receipt, declared_native=True)]
    with pytest.raises(NativeProvenanceError, match="binary hash does not match"):
        assert_rows_native(rows, declared_native=True, expected_binary_sha256=BIN)


def test_rows_gate_rejects_false_program_hash():
    rows = [attach_receipt({"arm": "openbrowser-fast"}, native_receipt(), declared_native=True)]
    with pytest.raises(NativeProvenanceError, match="action program hash does not match"):
        assert_rows_native(rows, declared_native=True, expected_program_sha256="d" * 64)


def test_rows_gate_rejects_false_spec_hash():
    rows = [attach_receipt({"arm": "openbrowser-fast"}, native_receipt(), declared_native=True)]
    with pytest.raises(NativeProvenanceError, match="launch spec hash does not match"):
        assert_rows_native(rows, declared_native=True, expected_spec_sha256="e" * 64)


def test_rows_gate_accepts_matching_spec_hash():
    rows = [attach_receipt({"arm": "openbrowser-fast"}, native_receipt(), declared_native=True)]
    assert_rows_native(rows, declared_native=True, expected_spec_sha256=SPEC)


def test_rows_gate_rejects_hand_built_fallback_reason():
    row = {"arm": "openbrowser-fast", "native_runtime": {**native_receipt(), "fallback_reason": "x"}}
    with pytest.raises(NativeProvenanceError):
        assert_rows_native([row], declared_native=True)


def test_rows_gate_rejects_missing_recognizer():
    row = {"arm": "openbrowser-fast", "native_runtime": {**native_receipt(), "recognizer_version": ""}}
    with pytest.raises(NativeProvenanceError):
        assert_rows_native([row], declared_native=True)


def test_receipt_sha256_canonical():
    from benchmarks.interactive.native_provenance import receipt_sha256

    assert receipt_sha256(native_receipt()) == receipt_sha256(dict(reversed(list(native_receipt().items()))))


def test_program_template_normalizes_only_the_fixture_origin():
    from benchmarks.interactive.native_provenance import (
        canonical_program_template_sha256,
        program_template,
    )

    first = [{"op": "navigate", "url": "http://127.0.0.1:1111/download"}, {"op": "click", "selector": "#x"}]
    second = [{"op": "navigate", "url": "http://127.0.0.1:2222/download"}, {"op": "click", "selector": "#x"}]
    other = [{"op": "navigate", "url": "http://127.0.0.1:2222/elsewhere"}, {"op": "click", "selector": "#x"}]
    assert program_template(first)[0]["url"] == "http://127.0.0.1:<fixture>/download"
    assert canonical_program_template_sha256(first) == canonical_program_template_sha256(second)
    assert canonical_program_template_sha256(first) != canonical_program_template_sha256(other)


def test_rows_gate_rejects_a_different_template_program():
    from benchmarks.interactive.native_provenance import (
        canonical_program_sha256,
        canonical_program_template_sha256,
    )

    receipt = native_receipt()
    receipt["action_program"] = [{"op": "navigate", "url": "http://127.0.0.1:1/other"}]
    receipt["action_program_sha256"] = canonical_program_sha256(receipt["action_program"])
    row = attach_receipt({"arm": "openbrowser-fast"}, receipt, declared_native=True)
    pin = canonical_program_template_sha256([{"op": "navigate", "url": "http://127.0.0.1:9/download"}])
    with pytest.raises(NativeProvenanceError, match="template"):
        assert_rows_native([row], declared_native=True, expected_program_template_sha256=pin)


def test_rows_gate_accepts_a_matching_template_with_different_ports():
    from benchmarks.interactive.native_provenance import (
        canonical_program_sha256,
        canonical_program_template_sha256,
    )

    programs = [[{"op": "navigate", "url": f"http://127.0.0.1:{port}/download"}] for port in (1111, 2222)]
    rows = []
    for index, program in enumerate(programs):
        receipt = native_receipt()
        receipt["action_program"] = program
        receipt["action_program_sha256"] = canonical_program_sha256(program)
        rows.append(attach_receipt({"arm": "openbrowser-fast", "sample": index}, receipt, declared_native=True))
    pin = canonical_program_template_sha256(programs[0])
    assert_rows_native(rows, declared_native=True, expected_program_template_sha256=pin)


def test_receipts_from_output_returns_every_invocation_in_order():
    from benchmarks.interactive.native_provenance import receipts_from_output

    first = native_receipt()
    first["action_program"] = [{"op": "login"}]
    second = native_receipt()
    second["action_program"] = [{"op": "read"}]
    stdout = (
        "warning text\n"
        + __import__("json").dumps({"_native_runtime": first, "secret": "a"})
        + "\n"
        + __import__("json").dumps({"_native_runtime": second, "secret": "b"})
        + "\n"
    )
    receipts = receipts_from_output(stdout)
    assert [receipt["action_program"] for receipt in receipts] == [[{"op": "login"}], [{"op": "read"}]]


def test_receipts_from_output_is_empty_for_python_rows():
    from benchmarks.interactive.native_provenance import receipts_from_output

    assert receipts_from_output('{"secret": "a"}\nnoise\n') == []


def test_program_template_normalizes_run_owned_storage_state_paths():
    from benchmarks.interactive.native_provenance import canonical_program_template_sha256

    first = [{"op": "export", "path": "/tmp/c-aaa/storage_state.json"}]
    second = [{"op": "export", "path": "/private/tmp/c-bbb/storage_state.json"}]
    other = [{"op": "export", "path": "/tmp/c-aaa/other.json"}]
    assert canonical_program_template_sha256(first) == canonical_program_template_sha256(second)
    assert canonical_program_template_sha256(first) != canonical_program_template_sha256(other)


def test_rows_gate_rejects_a_mismatched_recognizer_version():
    row = attach_receipt({"arm": "openbrowser-fast"}, native_receipt(), declared_native=True)
    with pytest.raises(NativeProvenanceError, match="recognizer version"):
        assert_rows_native(row and [row], declared_native=True, expected_recognizer_version="native-program-v1")


def test_invocation_sequence_requires_pinned_roles_and_templates():
    from benchmarks.interactive.native_provenance import (
        canonical_program_template_sha256,
        validate_invocation_receipts,
    )

    login_program = [{"op": "login", "path": "/tmp/c-a/storage_state.json"}]
    read_program = [{"op": "read"}]
    entries = []
    for role, program in (("login", login_program), ("read", read_program)):
        receipt = native_receipt()
        receipt["action_program"] = program
        from benchmarks.interactive.native_provenance import canonical_program_sha256

        receipt["action_program_sha256"] = canonical_program_sha256(program)
        entries.append({"role": role, "receipt": receipt})
    pins = {
        "login": canonical_program_template_sha256(login_program),
        "read": canonical_program_template_sha256(read_program),
    }
    phases = validate_invocation_receipts(entries, expected_templates=pins, expected_binary_sha256=BIN)
    assert [phase["role"] for phase in phases] == ["login", "read"]
    with pytest.raises(NativeProvenanceError, match="does not match the pinned roles"):
        validate_invocation_receipts(list(reversed(entries)), expected_templates=pins)
    with pytest.raises(NativeProvenanceError, match="template hash"):
        validate_invocation_receipts(entries, expected_templates={"login": "9" * 64, "read": pins["read"]})
    fallback = native_receipt()
    fallback.update(
        {
            "native_executed": False,
            "fallback_reason": "unsupported",
            "action_program": None,
            "action_program_sha256": None,
            "spec_sha256": None,
        }
    )
    with pytest.raises(NativeProvenanceError):
        validate_invocation_receipts([{"role": "login", "receipt": fallback}, entries[1]], expected_templates=pins)
