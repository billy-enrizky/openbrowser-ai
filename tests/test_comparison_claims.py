"""Current-evidence checks for the benchmark comparison pages.

These tests keep the pages scoped to the current native lanes, prevent
unrecorded version claims, and verify that local links resolve.
"""

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _page(name):
    return (ROOT / "docs" / name).read_text()


def _sections(text):
    return [title for title in re.findall(r"^## (.+)$", text, re.M) if title != "Contents"]


def _clean_cell(cell):
    return re.sub(r"<[^>]+>", "", cell).strip()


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


def _local_links(text):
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
        "3. Current interactive lanes",
        "4. Configured scraping and local reference lanes",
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
        text = (ROOT / "benchmarks" / name / "README.md").read_text()
        for path in _local_links(text):
            assert path.exists(), path


def test_benchmark_readmes_have_current_sections_only():
    interactive = (ROOT / "benchmarks" / "interactive" / "README.md").read_text()
    scraping = (ROOT / "benchmarks" / "scraping" / "README.md").read_text()
    assert _sections(interactive) == [
        "1. How to read these numbers",
        "2. Current results, rotated, five scored samples",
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
        "2. Current results and reference lanes",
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


def test_http_memory_values_match_all_public_copies():
    import json
    from decimal import Decimal
    from statistics import median

    path = ROOT / "benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.json"
    report = json.loads(path.read_text())
    for name in ["README.md", "benchmarks/scraping/README.md"]:
        text = (ROOT / name).read_text()
        for series in ["sequential", "concurrent"]:
            values = [Decimal(str(row["peak_rss_mib"])) for row in report[series]]
            expected = f"{median(values):.3f} MiB median ({min(values):.3f} to {max(values):.3f}, N=5)"
            assert expected in text, (name, expected)
        assert "25 of 25 in 5 of 5 runs" in text


def test_benchmark_matrix_tables_drop_n_a_columns_and_order_by_median():
    names = ("README.md", "benchmarks/interactive/README.md", "benchmarks/scraping/README.md")
    for name in names:
        text = (ROOT / name).read_text()
        tables = list(_matrix_tables(text))
        assert tables, name
        for header, rows in tables:
            for column in range(1, len(header)):
                assert not all(row[column].strip().lower() == "n/a" for row in rows), (name, header[column])
            medians = []
            for column in range(1, len(header)):
                values = [value for row in rows if (value := _first_number(row[column])) is not None]
                medians.append(statistics.median(values))
            assert medians == sorted(medians), (name, header, medians)


def test_benchmark_matrix_tables_mark_the_best_value_per_row_in_green():
    names = ("README.md", "benchmarks/interactive/README.md", "benchmarks/scraping/README.md")
    for name in names:
        text = (ROOT / name).read_text()
        for header, rows in _matrix_tables(text):
            for row in rows:
                values = [
                    (value, column)
                    for column in range(1, len(header))
                    if (value := _first_number(row[column])) is not None
                ]
                best_column = min(values)[1]
                assert 'class="bench-best"' in row[best_column], (name, header, row)
                assert "background-color:#dcfce7" in row[best_column], (name, header, row)
                assert "font-weight:700" in row[best_column], (name, header, row)


def test_firecrawl_batch_best_cell_uses_the_full_green_style():
    text = (ROOT / "benchmarks/scraping/README.md").read_text()
    row = next(line for line in text.splitlines() if line.startswith("| OpenBrowser no-browser batch |"))
    assert 'class="bench-best"' in row
    assert "background-color:#dcfce7" in row
    assert "font-weight:700" in row


def test_comparison_reference_lanes_use_interactive_explorers():
    page = _page("comparison.mdx")
    assert 'defaultLane="cold" only="cold,warm"' in page
    for lane in ("scraping", "firecrawl", "firecrawl-batch", "render-policy", "lightpanda"):
        assert f'defaultLane="{lane}" only="{lane}"' in page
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
