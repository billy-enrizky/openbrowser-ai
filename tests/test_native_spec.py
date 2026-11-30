"""Focused tests for the native launch-spec emitter helpers."""

from __future__ import annotations

import hashlib
import json

import pytest

from benchmarks.interactive.adapters.native_spec import (
    NativeSpecError,
    canonical_sha256,
    spec_sha256,
    verify_spec_file,
)


def test_canonical_vectors_match_the_rust_implementation() -> None:
    # Vectors are copied from src/openbrowser/native_client/rust/src/canonical.rs tests.
    assert (
        canonical_sha256({"b": 1, "a": [True, None, "x"]}) == hashlib.sha256(b'{"a":[true,null,"x"],"b":1}').hexdigest()
    )
    assert canonical_sha256({"k": "\u00e9\n\x01"}) == hashlib.sha256(b'{"k":"\\u00e9\\n\\u0001"}').hexdigest()
    assert canonical_sha256("\U0001f600") == hashlib.sha256(b'"\\ud83d\\ude00"').hexdigest()


def test_spec_digest_ignores_only_the_digest_field() -> None:
    spec = {"schema": "s", "argv": ["--a"], "blank_page": True, "spec_sha256": "x" * 64}
    expected = canonical_sha256({"schema": "s", "argv": ["--a"], "blank_page": True})
    assert spec_sha256(spec) == expected


def test_verify_spec_file_accepts_a_matching_declaration(tmp_path) -> None:
    spec = {"schema": "s", "argv": ["--a"], "blank_page": False}
    spec["spec_sha256"] = spec_sha256(spec)
    path = tmp_path / "native-spec.json"
    path.write_text(json.dumps(spec))
    result = verify_spec_file(path)
    assert result["verified"] is True
    assert result["sha256"] == spec["spec_sha256"]


def test_verify_spec_file_rejects_tampering(tmp_path) -> None:
    spec = {"schema": "s", "argv": ["--a"], "blank_page": False}
    spec["spec_sha256"] = spec_sha256(spec)
    spec["argv"] = ["--b"]
    path = tmp_path / "native-spec.json"
    path.write_text(json.dumps(spec))
    result = verify_spec_file(path)
    assert result["verified"] is False
    assert result["declared_sha256"] != result["sha256"]


def test_verify_spec_file_rejects_non_objects(tmp_path) -> None:
    path = tmp_path / "native-spec.json"
    path.write_text("[]")
    with pytest.raises(NativeSpecError):
        verify_spec_file(path)
