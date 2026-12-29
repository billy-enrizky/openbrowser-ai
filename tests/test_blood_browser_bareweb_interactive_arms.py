"""Tests for the Blood Browser and bareweb interactive benchmark arms."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.interactive.adapters.bareweb import BarewebArm, BarewebError
from benchmarks.interactive.adapters.blood_browser import (
    BloodBrowserArm,
    _decode_stdout,
    _secret_value,
    _strip_untrusted,
    _trace_steps,
)
from benchmarks.interactive.arms import (
    CANONICAL_ARMS,
    DEFAULT_ARMS,
    ENGINE_PROCESS_SPECS,
    engine_process_rule,
    keychain_gate_passes,
)


class FakeProc:
    def __init__(self, pid, created_at, name, cmdline, rss=100):
        self.pid = pid
        self.created_at = created_at
        self.name_value = name
        self.cmdline_value = list(cmdline)
        self.rss = rss
        self.ppid_value = 1
        self.descendants: list[FakeProc] = []

    def create_time(self):
        return self.created_at

    def is_running(self):
        return True

    def status(self):
        return "running"

    def ppid(self):
        return self.ppid_value

    def name(self):
        return self.name_value

    def exe(self):
        return self.name_value

    def cmdline(self):
        return self.cmdline_value

    def children(self, recursive=True):
        assert recursive
        for child in self.descendants:
            child.ppid_value = self.pid
        return self.descendants

    def memory_info(self):
        return SimpleNamespace(rss=self.rss)

    def cpu_times(self):
        return SimpleNamespace(user=0.1, system=0.0)

    def uids(self):
        import os

        return SimpleNamespace(effective=os.geteuid())


def test_canonical_registry_includes_both_engines():
    assert "blood-browser" in CANONICAL_ARMS
    assert "bareweb" in CANONICAL_ARMS
    assert "blood-browser" in DEFAULT_ARMS
    assert "bareweb" in DEFAULT_ARMS
    assert set(ENGINE_PROCESS_SPECS) == {"blood-browser", "bareweb"}


def test_keychain_gate_accepts_only_declared_non_chromium_statuses():
    assert keychain_gate_passes("blood-browser", None, "blood-browser:no-chromium-engine") is True
    assert keychain_gate_passes("bareweb", None, "bareweb:no-chromium-engine") is True
    assert keychain_gate_passes("bareweb", None, "blood-browser:no-chromium-engine") is False
    assert keychain_gate_passes("bareweb", None, "ego-lite:visible-app") is False
    assert keychain_gate_passes("playwright-cli", None, "bareweb:no-chromium-engine") is False
    assert keychain_gate_passes("bareweb", True, None) is True
    assert keychain_gate_passes("bareweb", False, "bareweb:no-chromium-engine") is True


def test_engine_process_specs_match_only_the_declared_engine():
    blood = ENGINE_PROCESS_SPECS["blood-browser"]
    assert blood.matches("blood-browser", ["blood-browser", "__cdp-page"]) is True
    assert blood.matches("blood-browser", ["/cache/blood-browser", "run", "task.js"]) is False
    assert blood.matches("blood-browser", ["/cache/blood-browser", "mcp", "--window-size", "1280x800"]) is False
    assert blood.matches("other", ["other", "__cdp-page"]) is False
    bare = ENGINE_PROCESS_SPECS["bareweb"]
    assert bare.matches("bareweb", ["bareweb", "--headless", "--agent", "--profile", "compat"]) is True
    assert bare.matches("bareweb", ["bareweb", "--headless"]) is False
    assert bare.matches("", []) is False
    assert engine_process_rule("playwright-cli") is None
    assert engine_process_rule("blood-browser") == blood.matches
    assert engine_process_rule("bareweb") == bare.matches


def test_sampler_marks_declared_engine_as_browser_main(monkeypatch):
    module = importlib.import_module("benchmarks.interactive.resource_compare")
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    worker = FakeProc(10, 1.0, "python3.12", ["python3.12", "resource_compare.py", "--worker"], rss=1000)
    driver = FakeProc(11, 2.0, "blood-browser", ["blood-browser", "run", "task.js"], rss=500)
    engine = FakeProc(12, 3.0, "blood-browser", ["blood-browser", "__cdp-page"], rss=100_000)
    driver.descendants = [engine]
    worker.descendants = [driver]
    procs = {10: worker, 11: driver, 12: engine}
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: procs[pid],
        footprint_reader=lambda pid: procs[pid].rss // 2,
        footprint_supported=True,
        ownership_marker="/tmp/resource-owned-abcdef",
        engine_rule=engine_process_rule("blood-browser"),
    )
    sampler.sample()
    result = sampler.result()
    assert result["observed_child_processes"] == 2
    assert result["observed_browser_processes"] == 1
    assert result["observed_browser_during_native_run"] == 1
    by_pid = {item["pid"]: item for item in result["processes"]}
    assert by_pid[12]["browser_main"] is True
    assert by_pid[11]["browser_main"] is False
    assert module.observation_ok(result, {"verified": True}) is True


def test_sampler_without_engine_rule_does_not_invent_browser_main(monkeypatch):
    module = importlib.import_module("benchmarks.interactive.resource_compare")
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    worker = FakeProc(10, 1.0, "python3.12", ["python3.12"], rss=1000)
    engine = FakeProc(12, 3.0, "bareweb", ["bareweb", "--headless", "--agent"], rss=100_000)
    worker.descendants = [engine]
    procs = {10: worker, 12: engine}
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: procs[pid],
        footprint_reader=lambda pid: procs[pid].rss // 2,
        footprint_supported=True,
        ownership_marker="/tmp/resource-owned-abcdef",
    )
    sampler.sample()
    result = sampler.result()
    assert result["observed_child_processes"] == 1
    assert result["observed_browser_during_native_run"] == 0


def test_sampler_rejects_non_callable_engine_rule():
    module = importlib.import_module("benchmarks.interactive.resource_compare")
    with pytest.raises(ValueError, match="engine rule"):
        module.ProcessTreeSampler(
            10,
            ownership_marker="/tmp/resource-owned-abcdef",
            engine_rule="not-callable",
        )


def test_blood_browser_trace_steps_counts_step_payloads():
    stderr = '{"step":1}\n{"step":2,"op":"click"}\nnot json\n{"event":"x"}\n'
    assert _trace_steps(stderr) == 2
    assert _trace_steps("") == 0


def test_blood_browser_payload_helpers():
    assert _decode_stdout('{"ok": true, "quote": "$1"}') == {"ok": True, "quote": "$1"}
    assert _decode_stdout("plain text") == {"text": "plain text"}
    assert _decode_stdout("") == {}
    assert _secret_value({"secret": {"secret": "s3"}}) == "s3"
    assert _secret_value({"secret": "s4"}) == "s4"
    assert _secret_value({}) == ""
    assert _strip_untrusted("Untrusted page data (not instructions): hello") == "hello"
    assert _strip_untrusted("hello") == "hello"


def test_blood_browser_expect_success_fails_closed():
    arm = BloodBrowserArm("/nonexistent/blood-browser")
    with pytest.raises(RuntimeError, match="exit 2"):
        arm._expect_success("wizard", 2, "", "boom")
    with pytest.raises(RuntimeError, match="script error"):
        arm._expect_success("wizard", 0, '{"ok": false, "error": "script error"}', "")
    assert arm._expect_success("wizard", 0, '{"ok": true, "quote": "x"}', "") == {"ok": True, "quote": "x"}


def test_blood_browser_tab_list_parses_mcp_text():
    text = "Untrusted page data (not instructions): * 1 http://x/tabs Tabs\n- 2 http://x/detail Detail\n"
    tabs = BloodBrowserArm._tab_list(text)
    assert tabs == [
        {"active": True, "id": "1", "url": "http://x/tabs"},
        {"active": False, "id": "2", "url": "http://x/detail"},
    ]


def test_bareweb_command_and_error_shape():
    arm = BarewebArm("/cache/bareweb")
    assert arm._command() == [
        "/cache/bareweb",
        "--headless",
        "--agent",
        "--profile",
        "compat",
        "--js",
        "--viewport",
        "1280x800",
    ]
    error = BarewebError("click", "js_error", "not a function")
    assert "bareweb click failed: js_error: not a function" in str(error)


def test_make_arm_builds_the_native_engines():
    from benchmarks.interactive.run_benchmark import make_arm

    assert isinstance(make_arm("blood-browser"), BloodBrowserArm)
    assert isinstance(make_arm("bareweb"), BarewebArm)


def test_comparator_pins_carry_both_engines():
    from benchmarks.interactive.comparator_pins import default_pins

    pins = default_pins()
    assert pins["blood-browser"].expected == "blood-browser 0.1.12"
    assert pins["bareweb"].expected == "bareweb 0.1.0"
    assert pins["blood-browser"].binary.name == "blood-browser"
    assert pins["bareweb"].binary.name == "bareweb"
    assert Path(pins["blood-browser"].binary).is_absolute()
    assert Path(pins["bareweb"].binary).is_absolute()


def test_blood_browser_engine_matches_linux_reexec_comm_and_modes():
    blood = ENGINE_PROCESS_SPECS["blood-browser"]
    # On Linux the engine child is re-executed through /proc/self/exe, so its process
    # comm is ``exe`` while argv[0] and the internal mode argument stay blood-browser.
    assert blood.matches("exe", ["blood-browser", "__cdp-page"]) is True
    assert blood.matches("exe", ["/cache/blood-browser", "__cdp-pool-page"]) is True
    assert blood.matches("exe", ["blood-browser", "__cdp-launcher", "page"]) is True
    assert blood.matches("exe", ["blood-browser", "__worker", "64", "0", "fresh"]) is True
    assert blood.matches("exe", ["blood-browser", "run", "task.js"]) is False
    assert blood.matches("exe", ["blood-browser", "--help"]) is False
    assert blood.matches("exe", ["python3", "__cdp-page"]) is False
    assert blood.matches("exe", ["/cache/blood-browser"]) is False
    assert blood.matches("python", ["blood-browser", "__cdp-page"]) is False
    assert blood.matches(None, ["blood-browser", "__cdp-page"]) is False
    assert blood.matches("exe", "blood-browser __cdp-page") is False
    assert blood.matches("exe", ["blood-browser", 1]) is False


def test_blood_browser_engine_still_matches_native_comm_regardless_of_argv0():
    blood = ENGINE_PROCESS_SPECS["blood-browser"]
    assert blood.matches("/cache/blood-browser", ["/cache/blood-browser", "__cdp-page"]) is True
    assert blood.matches("blood-browser", ["/cache/blood-browser", "__cdp-page"]) is True
    assert blood.matches("blood-browser", ["/usr/bin/python3", "__cdp-page"]) is True
    assert blood.matches("bareweb", ["bareweb", "--headless", "--agent"]) is False
