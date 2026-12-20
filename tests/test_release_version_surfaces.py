"""Current-behavior public surfaces must report the shipped version.

The public-number manifest describes the measured benchmark cohort and may
legitimately lag the package version. Current-behavior statements may not lag:
a release is not complete until every surface that describes the shipped
product reports the shipped version.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _current_version() -> str:
    manifest = json.loads((ROOT / "src/openbrowser/mcp/manifest.json").read_text(encoding="utf-8"))
    return manifest["version"]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_mcp_search_note_does_not_claim_a_minimum_version() -> None:
    text = _read("docs/customize/integrations/mcp-server.mdx")
    assert "OpenBrowser keeps `web_search` in the modern and legacy MCP catalogs." in text
    assert "Upgrade an older install to" not in text


def test_current_behavior_surfaces_report_the_shipped_version() -> None:
    version = _current_version()
    surfaces = {
        "README.md": [
            f"OpenBrowser {version} platform wheels send eligible",
            f"OpenBrowser `{version}` provides the canonical `web-search` command.",
            f"OpenBrowser {version} compatible wheels provide a native frontend",
        ],
        "plugin/README.md": [
            f"OpenBrowser `{version}` provides `openbrowser-ai web-search`.",
        ],
        "plugin/skills/setup/SKILL.md": [
            f"OpenBrowser `{version}` provides the canonical `web-search` command.",
            f"OpenBrowser `{version}` exposes `web_search` in the modern and legacy catalogs.",
        ],
        "docs/customize/integrations/native-cli.mdx": [
            f"This page describes OpenBrowser {version}.",
        ],
        "docs/customize/integrations/cli-daemon.mdx": [
            f"OpenBrowser {version} compatible wheels use the native frontend",
            f"These are the canonical names in OpenBrowser {version}.",
        ],
        "docs/quickstart.mdx": [
            f"OpenBrowser {version} compatible wheels include the native CLI frontend",
            f"These are the canonical names in OpenBrowser {version}.",
        ],
    }
    missing = []
    for relative, expected in surfaces.items():
        text = _read(relative)
        for statement in expected:
            if statement not in text:
                missing.append(f"{relative}: {statement}")
    assert not missing, "current-behavior surfaces do not report the shipped version:\n" + "\n".join(missing)


def _cohort_version(path: Path) -> tuple[int, ...]:
    stem = path.stem.removeprefix("openbrowser-")
    return tuple(int(part) for part in stem.split("."))


def _version_manifests(root: Path) -> list[Path]:
    """Only release-shaped manifests; auxiliary manifests carry other names."""
    found = []
    for path in (root / "benchmarks/public_numbers").glob("openbrowser-*.json"):
        parts = path.stem.removeprefix("openbrowser-").split(".")
        if len(parts) >= 2 and all(part.isdigit() for part in parts):
            found.append(path)
    return found


def test_benchmark_cohort_statements_keep_their_measured_version() -> None:
    current = _current_version()
    cohort_path = max(_version_manifests(ROOT), key=_cohort_version)
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))["release_version"]
    for relative in ("README.md", "plugin/README.md", "docs/comparison.mdx"):
        text = _read(relative)
        assert f"OpenBrowser `{cohort}`" in text or f"OpenBrowser {cohort}" in text
    if current != cohort:
        for relative in ("README.md", "plugin/README.md"):
            assert f"OpenBrowser `{cohort}`, the cohort release." in _read(relative)
