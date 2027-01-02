"""The benchmark film reads the public number manifest, never a hand-copied number."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILM = ROOT / "local_docs/films/openbrowser-benchmark"
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.268.json"


@pytest.mark.skipif(not FILM.is_dir(), reason="the benchmark film is a local artifact")
def test_film_data_matches_the_public_manifest() -> None:
    module = runpy.run_path(str(FILM / "scripts/sync-benchmark-data.py"))
    benchmark, memory = module["build"](MANIFEST)
    assert json.loads((FILM / "src/benchmark-film/benchmark-data.json").read_text()) == benchmark
    assert (FILM / "src/benchmark-film/benchmark-data.ts").read_text() == module["_ts_text"](benchmark)
    assert json.loads((FILM / "src/benchmark-film/memory.json").read_text()) == memory


@pytest.mark.skipif(not FILM.is_dir(), reason="the benchmark film is a local artifact")
def test_film_cold_memory_matches_the_published_manifest() -> None:
    manifest = json.loads(MANIFEST.read_text())
    memory = json.loads((FILM / "src/benchmark-film/memory.json").read_text())
    excluded = manifest.get("excluded_lanes", {}).get("cold_interactive_resources")
    assert memory["cold_status"] == ("excluded" if excluded else "published")
    assert memory["measured_tasks"] == 14
    assert sum(task.startswith("cold-interactive-") for task in memory["tasks"]) == 5
    assert all(values for values in memory["tasks"].values())
