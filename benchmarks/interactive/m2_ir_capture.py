#!/usr/bin/env python3
"""Capture the native-program IR golden artifact.

Fixtures are tracked in the native crate at ``tests/native_programs`` (six
programs, three variants each, plus one canonical byte fixture per IR node
kind). This script runs the Python reference recognizer
(``benchmarks/interactive/m2_ir_reference.py``) and the shipped binary's
``__recognize-program`` subcommand over every fixture, refuses any mismatch or
drift against the checked-in manifest, and writes
``m2-ir-goldens.json`` plus its ``.sha256`` sidecar for gates 1 and 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m2_ir_reference as reference  # noqa: E402

DEFAULT_CRATE = Path(__file__).resolve().parents[2] / "src/openbrowser/native_client/rust"
DEFAULT_ARTIFACT = (
    Path(__file__).resolve().parents[4]
    / "local_docs/benchmark_supervision/native-runtime/m2-ir-goldens.json"
)


def native_recognize(binary: Path, path: Path) -> dict:
    completed = subprocess.run(
        [str(binary), "__recognize-program", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    for line in reversed(completed.stdout.splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"no JSON from {binary} (rc {completed.returncode}): {completed.stderr[-400:]}")


def capture(crate: Path, binary: Path, artifact: Path) -> int:
    fixtures = crate / "tests/native_programs"
    manifest = json.loads((fixtures / "manifest.json").read_text())
    nodes = json.loads((fixtures / "nodes/manifest.json").read_text())
    if len(manifest["entries"]) != 18:
        raise SystemExit(f"expected 18 fixtures, manifest has {len(manifest['entries'])}")
    entries = []
    failures: list[str] = []
    for entry in manifest["entries"]:
        path = fixtures / Path(entry["path"]).name
        source = path.read_text()
        if hashlib.sha256(source.encode()).hexdigest() != entry["source_sha256"]:
            failures.append(f"{entry['path']}: source drift")
            continue
        python_result = reference.recognize(source)
        native = native_recognize(binary, path)
        match = (
            native.get("ok") is True
            and native.get("recognizer_version") == reference.RECOGNIZER_VERSION
            and native.get("program_sha256") == python_result["sha256"]
            and native.get("program_template_sha256") == python_result["template_sha256"]
            and native.get("ir") == python_result["ir"]
            and python_result["sha256"] == entry["raw_sha256"]
            and python_result["template_sha256"] == entry["template_sha256"]
        )
        if not match:
            failures.append(entry["path"])
        entries.append(
            {
                "program": entry["program"],
                "variant": entry["variant"],
                "path": entry["path"],
                "raw_sha256": python_result["sha256"],
                "template_sha256": python_result["template_sha256"],
                "recognizer_version": python_result["recognizer_version"],
                "python_rust_match": match,
            }
        )
    for node in nodes["nodes"]:
        path = fixtures / "nodes" / Path(node["path"]).name
        text = path.read_text()
        parsed = json.loads(text)
        canonical = reference.canonical_json(parsed)
        if canonical != text or hashlib.sha256(canonical.encode()).hexdigest() != node["sha256"]:
            failures.append(node["path"])
    per_program: dict[str, set[str]] = {}
    for entry in entries:
        per_program.setdefault(entry["program"], set()).add(entry["template_sha256"])
    distinct = {entry["template_sha256"] for entry in entries}
    artifact_data = {
        "schema": "openbrowser-native-ir-goldens-v1",
        "recognizer_version": manifest["recognizer_version"],
        "entries": entries,
        "entry_count": len(entries),
        "distinct_template_hashes": len(distinct),
        "per_program_equal": all(len(hashes) == 1 for hashes in per_program.values()),
        "node_fixtures": len(nodes["nodes"]),
        "all_match": not failures,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "failures": failures,
    }
    digest_payload = {
        key: artifact_data[key]
        for key in (
            "schema",
            "recognizer_version",
            "entries",
            "entry_count",
            "distinct_template_hashes",
            "per_program_equal",
            "node_fixtures",
        )
    }
    digest = hashlib.sha256(reference.canonical_json(digest_payload).encode()).hexdigest()
    artifact_data["digest"] = digest
    artifact_data["digest_scope"] = sorted(digest_payload)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(json.dumps(artifact_data, indent=2, sort_keys=True) + "\n")
    artifact.with_name(artifact.name + ".sha256").write_text(digest + "\n")
    print(
        f"entries={len(entries)} distinct={len(distinct)} nodes={len(nodes['nodes'])} "
        f"all_match={not failures} digest={digest[:16]}"
    )
    return 0 if not failures else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crate", type=Path, default=DEFAULT_CRATE)
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    args = parser.parse_args()
    binary = args.binary or args.crate / "target/release/openbrowser-ai"
    if not binary.exists():
        raise SystemExit(f"native binary not found: {binary}")
    return capture(args.crate, binary, args.artifact)


if __name__ == "__main__":
    raise SystemExit(main())
