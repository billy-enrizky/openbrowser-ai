"""Keep the BU Bench post and its public-number manifest from drifting."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-bu-bench-v2.1-codex.json"
POST = ROOT / "docs" / "blog" / "openbrowser-codex-bu-bench.mdx"


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _rows(entry: dict) -> list[str]:
    return [
        f"| Score mean | {entry['score_mean']:.4f} |",
        f"| Harness timeouts | {entry['timeouts']} |",
        f"| Output characters | {entry['output_chars']:,} |",
        f"| Tasks with output | {entry['with_output']} |",
        f"| Median peak RSS | {int(entry['peak_rss_median_mb'] + 0.5):,} MB |",
    ]


def test_post_states_the_manifest_numbers():
    data = _manifest()
    post = POST.read_text(encoding="utf-8")
    for name in ("mcp", "cli"):
        for row in _rows(data["entries"][name]):
            prefix, values = row.rsplit("|", 2)[0] + "|", row.rsplit("|", 2)[1]
            line = [ln for ln in post.splitlines() if ln.startswith(prefix)]
            assert line, f"missing table row for {name}: {row}"
            assert any(values.strip() in ln for ln in line), f"stale value for {name}: {row}"


def test_manifest_matches_the_lane_artifacts_when_present():
    data = _manifest()
    for name in ("mcp", "cli"):
        lane = ROOT / data["artifacts"][f"{name}_lane"]
        results = sorted(lane.glob("*/result.json"))
        if not results:
            continue
        rows = [json.loads(path.read_text()) for path in results]
        scores = [r["score"] for r in rows if r.get("score") is not None]
        timeouts = sum("timed out" in str(r.get("execution_error", "")).lower() for r in rows)
        entry = data["entries"][name]
        assert len(rows) == data["benchmark"]["tasks"]
        assert len(scores) == entry["scored"]
        assert round(statistics.mean(scores), 4) == entry["score_mean"]
        assert round(statistics.median(scores), 4) == entry["score_median"]
        assert timeouts == entry["timeouts"]
        assert sum(int(r.get("output_file_chars") or 0) for r in rows) == entry["output_chars"]


def test_manifest_records_a_separate_fresh_judge():
    data = _manifest()
    judge = data["judge"]
    assert judge["official"] is False
    assert judge["fresh_subagent"] is True
    assert judge["model_label"] == "gpt-6-luna"
    assert judge["model_label"] != data["agent"]["model_label"]
    assert "rits/" not in json.dumps(data)
