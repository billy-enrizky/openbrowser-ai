"""Current-evidence checks for the benchmark comparison pages.

These tests keep the pages scoped to the current native lanes, prevent
unrecorded version claims, and verify that local links resolve.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _page(name):
    return (ROOT / "docs" / name).read_text()


def _sections(text):
    return [title for title in re.findall(r"^## (.+)$", text, re.M) if title != "Contents"]


def _clean_cell(cell):
    return re.sub(r"<[^>]+>", "", cell).replace("**", "").replace("__", "").strip()


def _first_number(cell):
    match = re.search(r"-?\d+(?:\.\d+)?", _clean_cell(cell))
    return float(match.group(0)) if match else None


def _matrix_tables(text):
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].startswith("|") and index + 1 < len(lines) and "---" in lines[index + 1]:
            header = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
            rows = []
            cursor = index + 2
            while cursor < len(lines) and lines[cursor].startswith("|"):
                rows.append([cell.strip() for cell in lines[cursor].strip().strip("|").split("|")])
                cursor += 1
            numeric = (
                all(
                    cell.lower() == "n/a"
                    or re.fullmatch(r"-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+(?:\.\d+)?)?", _clean_cell(cell))
                    for row in rows
                    for cell in row[1:]
                )
                if rows
                else False
            )
            if header and header[0].lower() == "task" and len(header) >= 3 and numeric:
                yield header, rows
            index = cursor
            continue
        index += 1


def _local_links(text, base=None):
    pattern = re.compile(r'(?:\]\(([^)]+)\)|<img[^>]+src="([^"]+)")')
    for match in pattern.finditer(text):
        target = next((group for group in match.groups() if group), "")
        target = target.split("#")[0]
        match = re.match(
            r"https://github\.com/billy-enrizky/openbrowser-ai/blob/(?:main|[0-9a-f]{40})/(.+)",
            target,
        )
        if match:
            yield ROOT / match.group(1)
            continue
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        if base is not None and not target.startswith(("/", "benchmarks/")):
            yield base / target
            continue
        if target.startswith("/images/"):
            yield ROOT / "docs" / "images" / target.removeprefix("/images/")
        elif target.startswith("benchmarks/"):
            yield ROOT / target
        elif target.startswith("/"):
            route = target.strip("/")
            candidates = [ROOT / "docs" / f"{route}.mdx", ROOT / "docs" / f"{route}.md"]
            yield next((candidate for candidate in candidates if candidate.exists()), candidates[0])
        else:
            yield ROOT / "docs" / target


def test_comparison_page_has_current_sections_only():
    assert _sections(_page("comparison.mdx")) == [
        "1. Benchmark index",
        "2. How to read this page",
        "3. Configured scraping lanes",
        "4. Current interactive lanes",
        "5. What the measured paths do",
        "6. How to choose a surface",
        "7. What these lanes show",
        "8. Alternatives, open measurements, and risks",
    ]


def test_benchmarks_article_is_a_current_guide():
    article = _page("examples/apps/benchmarks.mdx")
    assert 'title: "Benchmark Guide"' in article
    assert "How to run Agent and CodeAgent benchmarks" in article
    assert _sections(article) == [
        "1. Overview",
        "2. Quick Comparison",
        "3. Running Benchmarks",
        "4. Key Findings",
        "5. Test Tasks",
        "6. Source Code",
    ]


def test_github_main_links_are_checked():
    text = "[source](https://github.com/billy-enrizky/openbrowser-ai/blob/main/benchmarks/interactive/run_benchmark.py)"
    assert list(_local_links(text)) == [ROOT / "benchmarks" / "interactive" / "run_benchmark.py"]


def test_comparison_page_links_resolve():
    for path in _local_links(_page("comparison.mdx")):
        assert path.exists(), path


def test_article_links_resolve():
    for path in _local_links(_page("examples/apps/benchmarks.mdx")):
        assert path.exists(), path


def test_benchmark_readme_links_resolve():
    for name in ("interactive", "scraping"):
        readme = ROOT / "benchmarks" / name / "README.md"
        for path in _local_links(readme.read_text(), base=readme.parent):
            assert path.exists(), path


def test_benchmark_readmes_have_current_sections_only():
    interactive = (ROOT / "benchmarks" / "interactive" / "README.md").read_text()
    scraping = (ROOT / "benchmarks" / "scraping" / "README.md").read_text()
    assert _sections(interactive) == [
        "1. How to read these numbers",
        "2. Current results, rotated, six cold and six warm collected samples",
        "3. Interactive resource lane",
        "4. Arms",
        "5. Tasks",
        "6. Fair-run procedure",
        "7. Metrics",
        "8. OpenBrowser lean profile",
        "9. Limitations",
        "10. Setup",
        "11. Run",
        "12. Files",
        "13. Safety and cleanup",
    ]
    assert _sections(scraping) == [
        "1. How to read these numbers",
        "2. Current results",
        "3. Arms",
        "4. Tasks",
        "5. Run",
        "6. Batch harness",
        "7. Firecrawl lane reference procedure",
        "8. Limits",
    ]


def test_cli_comparison_route_redirects_to_comparison():
    assert not (ROOT / "docs" / "cli-comparison.mdx").exists()
    config = json.loads((ROOT / "docs" / "docs.json").read_text())
    assert {"source": "/cli-comparison", "destination": "/comparison"} in config.get("redirects", [])
    pages = []
    for group in config.get("navigation", {}).get("groups", []):
        pages.extend(page for page in group.get("pages", []) if isinstance(page, str))
    assert "cli-comparison" not in pages


def test_comparison_page_uses_the_interactive_explorer():
    page = _page("comparison.mdx")
    assert 'import { BenchmarkExplorer } from "/snippets/BenchmarkExplorer.jsx"' in page
    assert 'defaultLane="cold"' in page
    assert 'defaultLane="scraping"' in page


def test_comparison_page_does_not_claim_a_universal_winner():
    page = _page("comparison.mdx")
    assert "Every result is scoped to the listed tasks and surfaces" in page


def test_stale_benchmark_sources_are_removed():
    stale = (
        "benchmarks/e2e_4way_cli_benchmark.py",
        "benchmarks/e2e_codeagent_test.py",
        "benchmarks/e2e_llm_benchmark.py",
        "benchmarks/e2e_llm_stats.py",
        "benchmarks/e2e_published_test.py",
        "benchmarks/stats_cdp.json",
        "benchmarks/stats_openbrowser.json",
        "benchmarks/stats_playwright.json",
        "benchmarks/test_e2e_benchmark_verify.py",
        "benchmarks/navigation_compare.py",
        "benchmarks/navigation_compare_README.md",
        "benchmarks/navigation_pins.example.json",
        "benchmarks/navigation_results.json",
        "benchmarks/navigation_results_policy_v2.json",
        "tests/test_navigation_benchmark.py",
    )
    for name in stale:
        assert not (ROOT / name).exists(), name
    for name in ("README.md", "plugin/README.md"):
        assert "e2e_published_test.py" not in (ROOT / name).read_text()
    for name in (".github/ci-baselines/format.json", ".github/ci-baselines/ruff.json"):
        assert "tests/test_navigation_benchmark.py" not in (ROOT / name).read_text()


def test_current_docs_do_not_cite_removed_benchmark_scripts():
    readme = (ROOT / "README.md").read_text()
    plugin = (ROOT / "plugin" / "README.md").read_text()
    for text in (readme, plugin):
        assert "openbrowser_benchmark.py" not in text
        assert "playwright_benchmark.py" not in text
        assert "cdp_benchmark.py" not in text
    assert "## 13. Benchmark: Native Local Lanes" in readme
    assert "## 4. Benchmark: Native Local Lanes" in plugin


def test_scraping_latency_counts_and_strict_ranges_match_the_artifacts():
    root = ROOT / "benchmarks/scraping/results"
    rows = [
        json.loads(line)
        for line in (root / "results-scraping-latency-seven-arm-ob182-2026-12-14.jsonl").read_text().splitlines()
        if line.strip()
    ]
    samples = [row for row in rows if row.get("record_type") == "sample"]
    assert len(samples) == 350
    assert all(row.get("ok") is True for row in samples)
    by = {(row["task"], row["arm"], row["sample_index"]): row["latency_ms"] for row in samples}
    openbrowser = ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render")
    comparators = ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp")
    pairs = wins = 0
    for task in {row["task"] for row in samples}:
        for arm in openbrowser:
            for other in comparators:
                for sample in {row["sample_index"] for row in samples}:
                    left = by.get((task, arm, sample))
                    right = by.get((task, other, sample))
                    if left is None or right is None:
                        continue
                    pairs += 1
                    wins += left < right
    assert pairs == 600
    assert wins == 600
    text = (ROOT / "benchmarks/scraping/README.md").read_text()
    assert "All 350 measured samples" in text
    assert "600 of 600 paired samples" in text
    assert "at least 47 of 50 pairs" in text
    strict_path = root / "results-scraping-resources-lightpanda-strict-ob182-2026-12-14-n5.json"
    strict = json.loads(strict_path.read_text())
    medians = [group["rss_median"] for group in strict["groups"]]
    maxima = [group["rss_max"] for group in strict["groups"]]
    assert min(medians) == 25.312
    assert max(medians) == 27.453
    assert max(maxima) == 27.484
    assert "`25.312` to `27.453 MiB` median RSS" in text
    assert "`27.484 MiB` sample maximum" in text


def test_webmcp_capability_evidence_has_eight_passes():
    path = ROOT / "benchmarks/interactive/results/results-webmcp-capability-2026-12-06.json"
    payload = json.loads(path.read_text())
    assert len(payload["rows"]) == 4
    passes = [passed for row in payload["rows"] for passed in row["tasks"].values()]
    assert len(passes) == 8
    assert all(passed is True for passed in passes)
    assert "results-webmcp-capability-2026-12-06.json" in _page("comparison.mdx")
    assert "results-webmcp-capability-2026-12-06.json" in (ROOT / "benchmarks/interactive/README.md").read_text()


def test_http_memory_artifact_has_five_complete_observations_per_series():
    import hashlib
    import json

    raw = ROOT / "benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.json"
    report = json.loads(raw.read_text())
    proof = json.loads(raw.with_suffix(".provenance.json").read_text())
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == proof["raw_sha256"]
    assert proof["raw_sha256"] == "a65bcbecfb70a0f3cf51f38a1d1aa737b635a60f7060d1cd50de9e5056201d3e"
    assert report["valid"] is True and report["browser_started"] is False
    assert report["samples"] == report["concurrency_samples"] == 5
    assert report["concurrency"] == 25
    for name, calls in [("sequential", 1), ("concurrent", 25)]:
        assert len(report[name]) == 5
        for row in report[name]:
            assert row["ok"] == row["calls"] == calls
            assert row["peak_rss_mib"] > 0
            assert row["browser_processes_observed"] is False
            assert row["children_at_end"] == 0
    assert proof["source_unchanged"] is True and proof["binding_unchanged"] is True
    assert proof["binding"]["verified"] is True
    assert proof["binding"]["expected_app_digest"] == proof["binding"]["actual_app_digest"]


def test_public_benchmark_markdown_uses_the_current_release():
    manifests = sorted(
        (
            p
            for p in (ROOT / "benchmarks/public_numbers").glob("openbrowser-*.json")
            if all(part.isdigit() for part in p.stem.removeprefix("openbrowser-").split("."))
        ),
        key=lambda p: [int(x) for x in p.stem.removeprefix("openbrowser-").split(".")],
    )
    release = json.loads(manifests[-1].read_text())["release_version"]
    for name in ("benchmarks/interactive/README.md", "benchmarks/scraping/README.md", "docs/comparison.mdx"):
        text = (ROOT / name).read_text()
        assert f"OpenBrowser `{release}`" in text, name
        assert "0.1.71.dev1" not in text, name
        assert "OpenBrowser `0.1.71`" not in text, name
    for name in ("benchmarks/scraping/README.md", "docs/comparison.mdx"):
        assert "Lightpanda `1.0.9`" in (ROOT / name).read_text(), name
    public = [
        ROOT / "README.md",
        ROOT / "plugin/README.md",
        ROOT / "benchmarks/interactive/README.md",
        ROOT / "benchmarks/scraping/README.md",
        *sorted((ROOT / "docs").rglob("*.mdx")),
        *sorted((ROOT / "examples").rglob("README.md")),
    ]
    previous = re.compile(r"\b0\.1\.(?:5[0-9]|6[0-3])\b|\bLightpanda\s+1\.0\.5\b")
    stale = []
    for path in public:
        text = path.read_text()
        assert "0.1.71.dev1" not in text, path.relative_to(ROOT)
        assert "unreleased candidate" not in text, path.relative_to(ROOT)
        assert "measured candidate" not in text, path.relative_to(ROOT)
        text = "\n".join(
            line for line in path.read_text().splitlines() if "On 2026-12-03, OpenBrowser `0.1.62`" not in line
        )
        match = previous.search(text)
        if match:
            stale.append(f"{path.relative_to(ROOT)}: {match.group(0)}")
    assert not stale, "\n".join(stale)


def test_benchmark_matrix_tables_drop_empty_columns():
    names = ("benchmarks/interactive/README.md", "benchmarks/scraping/README.md")
    for name in names:
        text = (ROOT / name).read_text()
        tables = list(_matrix_tables(text))
        assert tables, name
        for header, rows in tables:
            for column in range(1, len(header)):
                assert not all(row[column].strip().lower() == "n/a" for row in rows), (name, header[column])


def test_benchmark_matrix_tables_mark_the_best_value_per_row():
    names = ("benchmarks/interactive/README.md", "benchmarks/scraping/README.md")
    for name in names:
        text = (ROOT / name).read_text()
        for header, rows in _matrix_tables(text):
            for row in rows:
                values = [
                    (value, column)
                    for column in range(1, len(header))
                    if (value := _first_number(row[column])) is not None
                ]
                best = min(value for value, _ in values)
                bold_best = [
                    row[column].strip()
                    for value, column in values
                    if value == best and row[column].strip().startswith("**") and row[column].strip().endswith("**")
                ]
                assert bold_best, (name, header, row)


def test_comparison_uses_the_current_interactive_and_scraping_explorers():
    page = _page("comparison.mdx")
    assert 'defaultLane="cold" only="cold,warm"' in page
    assert 'defaultLane="scraping" only="scraping"' in page
    assert 'defaultLane="firecrawl" only="firecrawl"' not in page
    assert 'defaultLane="lightpanda" only="lightpanda"' not in page
    assert "| Task |" not in page
    assert "| Arm |" not in page


def test_github_main_links_are_tracked() -> None:
    import subprocess

    for path in _local_links(_page("comparison.mdx")):
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(path.relative_to(ROOT))],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, path


def test_current_interactive_sample_counts_are_not_stale() -> None:
    manifest = json.loads((ROOT / "benchmarks/public_numbers/openbrowser-0.1.209.json").read_text(encoding="utf-8"))
    cold = manifest["interactive"]["cold"]
    warm = manifest["interactive"]["warm"]
    assert cold["collected_rows"] == 240 and cold["scored_samples"] == 5
    assert warm["collected_rows"] == 192 and warm["scored_samples"] == 5
    for name in ("docs/comparison.mdx", "benchmarks/interactive/README.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for stale in (
            "cold lane uses ten scored samples",
            "cold interactive lane uses ten scored samples",
        ):
            assert stale not in text, name
