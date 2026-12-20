import re
import subprocess
from pathlib import Path

import pytest

from benchmarks.interactive.comparator_pins import Pin, check_pins, default_pins

ROOT = Path(__file__).resolve().parents[1]


def fake_runner(versions, commands=None):
    def run(command, timeout):
        if commands is not None:
            commands.append(tuple(command))
        binary = command[0]
        for suffix, value in versions.items():
            if binary.endswith(suffix):
                if isinstance(value, Exception):
                    raise value
                return value
        raise OSError(f"missing {binary}")

    return run


def pins():
    return {
        "agent-browser": Pin("agent-browser", Path("/bin/agent-browser"), "agent-browser 0.45.1"),
        "chrome-devtools-mcp": Pin("chrome-devtools-mcp", Path("/bin/chrome-devtools-mcp"), "1.17.0"),
        "ego-lite": Pin("ego-lite", Path("/bin/ego-browser"), "ego-browser 0.6.5.39"),
        "browser-use": Pin(
            "browser-use",
            Path("/bin/browser-use"),
            "browser-use 1.0.12 (browser-harness 0.1.16)",
            pattern=r"browser-use 1\.0\.12 \(browser-harness 0\.1\.16\)",
        ),
        "chrome": Pin("chrome", Path("/bin/chrome"), "Google Chrome for Testing 159.0.8154.112"),
    }


def test_all_pins_match():
    report = check_pins(
        pins(),
        runner=fake_runner(
            {
                "/agent-browser": "agent-browser 0.45.1",
                "/chrome-devtools-mcp": "1.17.0",
                "/ego-browser": "ego-browser 0.6.5.39",
                "/browser-use": "browser-use 1.0.12 (browser-harness 0.1.16)",
                "/chrome": "Google Chrome for Testing 159.0.8154.112",
            }
        ),
    )
    assert report["all_ok"] is True
    statuses = {row["arm"]: row["status"] for row in report["rows"]}
    assert statuses == {
        "agent-browser": "match",
        "chrome-devtools-mcp": "match",
        "ego-lite": "match",
        "browser-use": "match",
        "chrome": "match",
    }
    assert next(row for row in report["rows"] if row["arm"] == "ego-lite")["observed"] == "ego-browser 0.6.5.39"


def test_mismatch_fails_closed():
    report = check_pins(
        pins(),
        requested=["chrome-devtools-mcp"],
        runner=fake_runner({"/chrome-devtools-mcp": "1.16.0"}),
    )
    assert report["all_ok"] is False
    assert report["rows"][0]["status"] == "mismatch"
    assert report["rows"][0]["observed"] == "1.16.0"


def test_missing_binary_fails_closed():
    report = check_pins(pins(), requested=["agent-browser"], runner=fake_runner({}))
    assert report["all_ok"] is False
    assert report["rows"][0]["status"] == "missing"


def test_timeout_fails_closed():
    report = check_pins(
        pins(),
        requested=["agent-browser"],
        runner=fake_runner({"/agent-browser": subprocess.TimeoutExpired("agent-browser", 15)}),
    )
    assert report["all_ok"] is False
    assert report["rows"][0]["status"] == "missing"


def test_unpinned_comparator_fails_closed_but_openbrowser_is_ignored():
    report = check_pins(pins(), requested=["openbrowser-fast", "new-comparator"], runner=fake_runner({}))
    assert report["all_ok"] is False
    assert [row["arm"] for row in report["rows"]] == ["new-comparator"]
    assert report["rows"][0]["status"] == "unpinned"


def test_pattern_rejects_a_longer_version():
    report = check_pins(
        pins(),
        requested=["browser-use"],
        runner=fake_runner({"/browser-use": "browser-use 1.0.120 (browser-harness 0.1.16)"}),
    )
    assert report["all_ok"] is False
    assert report["rows"][0]["status"] == "mismatch"


def test_default_pins_match_the_adapter_versions():
    cdt = re.search(
        r"chrome-devtools-mcp (\d+(?:\.\d+)+) adapter",
        (ROOT / "benchmarks/interactive/adapters/chrome_devtools.py").read_text(encoding="utf-8"),
    ).group(1)
    common = (ROOT / "benchmarks/interactive/adapters/playwright_common.py").read_text(encoding="utf-8")
    pwmcp = re.search(r'MCP_VERSION = "([^"]+)"', common).group(1)
    pwcli = re.search(r'CLI_VERSION = "([^"]+)"', common).group(1)
    pins = default_pins()
    assert pins["chrome-devtools-mcp"].expected == cdt
    assert pins["playwright-mcp"].expected == f"Version {pwmcp}"
    assert pins["playwright-cli"].expected == pwcli
    assert pins["ego-lite"].expected == "ego-browser 0.6.5.39"
    assert pins["chrome"].expected == "Google Chrome for Testing 159.0.8154.112"


def test_lightpanda_uses_the_version_subcommand(monkeypatch):
    commands = []
    report = check_pins(
        default_pins(),
        requested=["lightpanda"],
        runner=fake_runner({"/lightpanda": "1.0.10"}, commands),
    )
    assert report["all_ok"] is True
    assert commands == [
        (
            str(Path.home() / ".cache" / "openbrowser-interactive-bench" / "lightpanda-1.0.10" / "lightpanda"),
            "version",
        )
    ]


def test_scraping_pins_are_current():
    pins = default_pins()
    assert pins["firecrawl-local"].expected == "firecrawl-local 0.1.1"
    assert pins["lightpanda"].expected == "1.0.10"
    assert "lightpanda-1.0.10" in str(pins["lightpanda"].binary)
    assert pins["ego-lite"].expected == "ego-browser 0.6.5.39"


def test_record_only_pin_still_records_a_version():
    record_only = {"ego-lite": Pin("ego-lite", Path("/bin/ego-browser"), None)}
    report = check_pins(
        record_only,
        runner=fake_runner({"/ego-browser": "ego-browser 0.6.5.39"}),
    )
    assert report["all_ok"] is True
    assert report["rows"][0]["status"] == "recorded"
    assert report["rows"][0]["observed"] == "ego-browser 0.6.5.39"


def test_chrome_pin_uses_the_adapter_resolver(monkeypatch):
    monkeypatch.setenv("CHROME_BIN", "/tmp/pinned-chrome")
    assert default_pins()["chrome"].binary == Path("/tmp/pinned-chrome")

    monkeypatch.delenv("CHROME_BIN")
    assert default_pins()["chrome"].binary == Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def test_ego_pin_uses_the_adapter_override(monkeypatch):
    monkeypatch.setenv("EGO_BROWSER_BIN", "/tmp/pinned-ego")
    assert default_pins()["ego-lite"].binary == Path("/tmp/pinned-ego")

    monkeypatch.delenv("EGO_BROWSER_BIN")
    assert default_pins()["ego-lite"].binary == Path.home() / ".local" / "bin" / "ego-browser"


def test_ego_blank_override_is_rejected(monkeypatch):
    monkeypatch.setenv("EGO_BROWSER_BIN", " ")
    with pytest.raises(ValueError, match="EGO_BROWSER_BIN"):
        default_pins()


def test_blank_chrome_override_reports_a_missing_pin(monkeypatch):
    monkeypatch.setenv("CHROME_BIN", " ")
    pins = default_pins()
    assert pins["chrome"].binary == Path("/nonexistent/CHROME_BIN")
