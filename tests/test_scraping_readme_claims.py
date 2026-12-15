"""The scraping README claims match the checked-in raw artifacts."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "benchmarks/scraping/README.md"
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.185.json"
LOAD_EXPOSED = ROOT / "benchmarks/scraping/results/results-scraping-latency-seven-arm-ob185-2026-12-15.jsonl"
RESOURCES = ROOT / "benchmarks/scraping/results/results-scraping-resources-seven-arm-ob185-2026-12-15.json"
STRICT = ROOT / "benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-ob185-2026-12-15-n5.json"
COMPARATORS = ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp")


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    end = text.find("\n### ", start + len(heading))
    return text[start:] if end == -1 else text[start:end]


def _pair_claim(section: str) -> tuple[int, int]:
    match = re.search(r"won(?: all)? (\d+) of (\d+) paired\s+samples", section)
    assert match, section[:400]
    return int(match.group(1)), int(match.group(2))


def _raw_pair_totals(path: Path) -> tuple[int, int]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    samples = [row for row in rows if row.get("record_type") == "sample"]
    by = {(row["task"], row["arm"], row["sample_index"]): float(row["latency_ms"]) for row in samples}
    tasks = sorted({row["task"] for row in samples})
    indices = sorted({row["sample_index"] for row in samples})
    wins = pairs = 0
    for task in tasks:
        for sample in indices:
            left = by.get((task, "openbrowser-full", sample))
            if left is None:
                continue
            for comparator in COMPARATORS:
                right = by.get((task, comparator, sample))
                if right is None:
                    continue
                pairs += 1
                wins += left < right
    return wins, pairs


def test_load_exposed_pair_claim_matches_the_raw_lane() -> None:
    section = _section(README.read_text(), "### 2.11. Published 0.1.185 latency lane, load-exposed")
    assert _pair_claim(section) == _raw_pair_totals(LOAD_EXPOSED)


def test_quiet_pair_claim_matches_the_manifest() -> None:
    section = _section(README.read_text(), "### 2.12. Published 0.1.185 quiet latency lane")
    wins, pairs = _pair_claim(section)
    pair_wins = json.loads(MANIFEST.read_text())["scraping"]["latency"]["pair_wins"]["openbrowser-full"]
    assert wins == sum(item["wins"] for item in pair_wins.values())
    assert pairs == sum(item["pairs"] for item in pair_wins.values())


def test_strict_lightpanda_claim_matches_the_group_medians() -> None:
    section = _section(README.read_text(), "### 2.10. Published 0.1.185 resource lane")
    match = re.search(
        r"measured group medians from `([0-9.]+)` to `([0-9.]+)` MiB with a\s+`([0-9.]+)` MiB median",
        section,
    )
    assert match, section[:600]
    low, high, median = (float(value) for value in match.groups())
    medians = [float(group["rss_median"]) for group in json.loads(STRICT.read_text())["groups"]]
    assert (low, high, median) == (min(medians), max(medians), statistics.median(medians))


def test_openbrowser_full_rss_span_matches_the_resource_lane() -> None:
    section = _section(README.read_text(), "### 2.10. Published 0.1.185 resource lane")
    match = re.search(
        r"OpenBrowser full service-tree\s+RSS task medians span `([0-9.]+)` to `([0-9.]+)` MiB",
        section,
    )
    assert match, section[:600]
    low, high = (float(value) for value in match.groups())
    groups = json.loads(RESOURCES.read_text())["groups"]
    values = [
        group["service_tree_rss_mb_p50"]
        for group in groups
        if group["arm"] == "openbrowser-full" and group.get("service_tree_rss_mb_p50") is not None
    ]
    assert (low, high) == (min(values), max(values))


MANIFEST_189 = ROOT / "benchmarks/public_numbers/openbrowser-0.1.189.json"
RESOURCES_189 = ROOT / "benchmarks/scraping/results/results-scraping-resources-seven-arm-ob189-2026-12-15.json"
STRICT_189 = ROOT / "benchmarks/scraping/results/results-scraping-resources-lightpanda-strict-ob189-2026-12-15-n5.json"
LATENCY_189 = ROOT / "benchmarks/scraping/results/results-scraping-latency-seven-arm-ob189-quiet-2026-12-15.json"


def test_ob189_pair_claim_matches_the_manifest() -> None:
    section = _section(README.read_text(), "### 2.14. Published 0.1.189 quiet latency lane")
    assert re.search(
        r"full and lightweight arms each won 200 of\s+200 paired samples against the four comparators;"
        r" the no-render arm won 195 of\s+200",
        section,
    )
    pair_wins = json.loads(MANIFEST_189.read_text())["scraping"]["latency"]["pair_wins"]
    for arm in ("openbrowser-full", "openbrowser-lightweight"):
        assert sum(item["wins"] for item in pair_wins[arm].values()) == 200
        assert sum(item["pairs"] for item in pair_wins[arm].values()) == 200
    assert sum(item["wins"] for item in pair_wins["openbrowser-no-render"].values()) == 195
    assert sum(item["pairs"] for item in pair_wins["openbrowser-no-render"].values()) == 200


def test_ob189_strict_claim_matches_the_group_medians() -> None:
    section = _section(README.read_text(), "### 2.13. Published 0.1.189 resource lane")
    match = re.search(
        r"measured `([0-9.]+)` to `([0-9.]+)` MiB with a `([0-9.]+)` MiB median",
        section,
    )
    assert match, section[:600]
    low, high, median = (float(value) for value in match.groups())
    medians = [float(group["rss_median"]) for group in json.loads(STRICT_189.read_text())["groups"]]
    assert (low, high, median) == (min(medians), max(medians), statistics.median(medians))


def test_ob189_full_rss_span_matches_the_resource_lane() -> None:
    section = _section(README.read_text(), "### 2.13. Published 0.1.189 resource lane")
    match = re.search(
        r"OpenBrowser full service-tree\s+RSS task medians span `([0-9.]+)` to `([0-9.]+)` MiB",
        section,
    )
    assert match, section[:600]
    low, high = (float(value) for value in match.groups())
    groups = json.loads(RESOURCES_189.read_text())["groups"]
    values = [
        group["service_tree_rss_mb_p50"]
        for group in groups
        if group["arm"] == "openbrowser-full" and group.get("service_tree_rss_mb_p50") is not None
    ]
    assert (low, high) == (min(values), max(values))


def test_ob189_latency_table_matches_the_manifest() -> None:
    section = _section(README.read_text(), "### 2.14. Published 0.1.189 quiet latency lane")
    table_start = section.index("| Task |")
    header_end = section.find("\n", table_start)
    header = [cell.strip() for cell in section[table_start:header_end].strip().strip("|").split("|")]
    labels = {
        "OB full": "openbrowser-full",
        "OB lightweight": "openbrowser-lightweight",
        "OB no-render": "openbrowser-no-render",
        "firecrawl-local": "firecrawl-local",
        "lightpanda": "lightpanda",
        "playwright-cli": "playwright-cli",
        "playwright-mcp": "playwright-mcp",
    }
    assert len(header) == 8
    cursor = section.find("\n", header_end + 1) + 1
    rows = []
    while cursor < len(section):
        line_end = section.find("\n", cursor)
        line = section[cursor:line_end]
        if not line.startswith("| `"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        cursor = line_end + 1
    assert len(rows) == 5
    latency = json.loads(MANIFEST_189.read_text())["scraping"]["latency"]["latency"]
    for row in rows:
        task = row[0].strip("`")
        for label, cell in zip(header[1:], row[1:], strict=True):
            match = re.fullmatch(r"(?:\*\*)?([0-9.]+) / ([0-9.]+)(?:\*\*)?", cell)
            assert match, (task, label, cell)
            expected = latency[task][labels[label]]
            assert abs(float(match.group(1)) - expected["p50_ms"]) <= 0.051, (task, label, cell, expected)
            assert abs(float(match.group(2)) - expected["p95_ms"]) <= 0.051, (task, label, cell, expected)
