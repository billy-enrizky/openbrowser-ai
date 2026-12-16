"""Keep the retracted BU Bench post and manifest from republishing interim numbers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-bu-bench-v2.1-codex.json"
POST = ROOT / "docs" / "blog" / "openbrowser-codex-bu-bench.mdx"
DOCS = ROOT / "docs" / "docs.json"


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_is_retracted_and_has_no_interim_scores():
    data = _manifest()
    assert data["status"] == "retracted"
    assert data["publication_gate"]["passed"] is False
    assert data["publication_gate"]["required_score"] == 1.0
    assert data["publication_gate"]["primary_timeout_seconds"] == 3600
    assert "entries" not in data
    assert "score_mean" not in json.dumps(data)


def test_retracted_post_has_no_video_or_interim_claims():
    post = POST.read_text(encoding="utf-8")
    assert post.startswith("---\ntitle: \"Retracted:")
    assert "<video" not in post
    assert "0.1648" not in post
    assert "0.1633" not in post
    assert "The primary 3600-second cohort has not reached" in post


def test_retracted_post_is_not_in_navigation():
    config = json.loads(DOCS.read_text(encoding="utf-8"))
    assert "blog/openbrowser-codex-bu-bench" not in json.dumps(config)
