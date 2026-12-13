"""Typing latency benchmark provenance must follow the tested binary."""

from __future__ import annotations

import hashlib
import stat

from benchmarks.interactive.typing_latency_ab import _provenance


def test_provenance_uses_the_tested_binary_version(tmp_path) -> None:
    binary = tmp_path / "fake-openbrowser-ai"
    binary.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo 9.9.9; fi\n')
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)

    provenance = _provenance(str(binary))

    assert provenance["package_version"] == "9.9.9"
    assert provenance["binary_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
