"""Browser-free accounting tests for the interactive resource lane."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def resource_module():
    try:
        return importlib.import_module("benchmarks.interactive.resource_compare")
    except ModuleNotFoundError as error:
        if error.name == "benchmarks.interactive.resource_compare":
            pytest.fail("The standalone interactive resource lane has not been implemented")
        raise


@pytest.fixture(autouse=True)
def _no_native_io(monkeypatch):
    import socket

    module = resource_module()

    def forbidden(*args, **kwargs):
        pytest.fail("fake test attempted native I/O")

    monkeypatch.setattr(module.psutil, "Process", forbidden)
    monkeypatch.setattr(module.psutil, "process_iter", forbidden)
    monkeypatch.setattr(module.subprocess, "Popen", forbidden)
    monkeypatch.setattr(module.subprocess, "run", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(module, "_original_clock_reading", module._clock_reading, raising=False)
    monkeypatch.setattr(module, "_clock_reading", lambda: (1000.0, 500.0, 400.0))
    original_raw_proc_exit_state = module._raw_proc_exit_state

    def isolated_raw_proc_exit_state(pid, *, procfs_path=None):
        if procfs_path is None:
            return None
        return original_raw_proc_exit_state(pid, procfs_path=procfs_path)

    monkeypatch.setattr(module, "_raw_proc_exit_state", isolated_raw_proc_exit_state)


def test_native_io_guard_is_not_swallowed_by_identity_probe():
    module = resource_module()
    sampler = object.__new__(module.ProcessTreeSampler)
    sampler._process = module.psutil.Process

    with pytest.raises(pytest.fail.Exception):
        sampler._probe_identity(90)


def test_accounting_keeps_simultaneous_peaks_and_exited_child_cpu():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=True)
    ledger.observe(
        [
            module.ProcessReading(10, 1.0, 100, 0.1, 90),
            module.ProcessReading(20, 2.0, 50, 0.4, 30),
        ]
    )
    ledger.observe([module.ProcessReading(10, 1.0, 120, 0.3, 95)])

    result = ledger.result()

    assert result["peak_tree_rss_bytes"] == 150
    assert result["peak_worker_rss_bytes"] == 120
    assert result["peak_child_tree_rss_bytes"] == 50
    assert result["peak_child_footprint_bytes"] == 30
    assert result["observed_tree_cpu_seconds"] == pytest.approx(0.7)
    assert result["observed_child_cpu_seconds"] == pytest.approx(0.4)
    assert result["observed_processes"] == 2
    assert result["cpu_accounting"] == "sampled_lower_bound"


def test_unknown_footprint_is_not_zero_or_a_complete_peak():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=True)
    ledger.observe(
        [
            module.ProcessReading(10, 1.0, 100, 0.1, 90),
            module.ProcessReading(20, 2.0, 50, 0.4, None),
        ]
    )

    result = ledger.result()

    assert result["peak_child_footprint_bytes"] is None
    assert result["footprint_status"] == "unavailable"
    assert result["peak_child_tree_rss_bytes"] == 50


def test_empty_sampling_does_not_report_a_zero_cost_win():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=False)
    ledger.observe([])

    result = ledger.result()

    assert result["peak_tree_rss_bytes"] is None
    assert result["peak_child_tree_rss_bytes"] is None
    assert result["observed_tree_cpu_seconds"] is None
    assert result["peak_child_footprint_bytes"] is None
    assert result["footprint_status"] == "unsupported"


def test_duplicate_process_readings_are_not_double_counted():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=True)
    reading = module.ProcessReading(10, 1.0, 100, 0.1, 90)
    ledger.observe([reading, reading])

    assert ledger.result()["peak_tree_rss_bytes"] == 100
    assert ledger.result()["observed_processes"] == 1


class FakeProcess:
    def __init__(self, pid, created_at, rss=100, cpu=0.1):
        self.pid = pid
        self._ppid = 1
        self.created_at = created_at
        self.rss = rss
        self.cpu = cpu
        self.descendants = []
        self.state = "running"
        self.executable = "python"
        self.name_value: str | None = None
        self.terminate: Callable[[], object] = lambda: pytest.fail("Unexpected fake terminate")
        self.kill: Callable[[], object] = lambda: pytest.fail("Unexpected fake kill")

    def create_time(self):
        return self.created_at

    def is_running(self) -> Any:
        return True

    def status(self):
        return self.state

    def ppid(self):
        return self._ppid

    def name(self):
        return self.name_value or self.executable

    def exe(self):
        return self.executable

    def cmdline(self):
        return [self.executable]

    def children(self, recursive=True):
        assert recursive
        for child in self.descendants:
            if hasattr(child, "_ppid"):
                child._ppid = self.pid
        return self.descendants

    def memory_info(self):
        return SimpleNamespace(rss=self.rss)

    def cpu_times(self):
        return SimpleNamespace(user=self.cpu, system=0.0)

    def uids(self):
        return SimpleNamespace(effective=getattr(os, "geteuid", lambda: 0)())


class DiscoveryProcess:
    def __init__(
        self,
        pid,
        command,
        created_at: Any = 1.0,
        uids_value: Any = None,
        ppid_value: Any = 1,
        *,
        status_value: Any = "running",
        running_value: Any = True,
    ):
        self.pid = pid
        self._command = command
        self._created_at = created_at
        self._uids_value = uids_value
        self._ppid_value = ppid_value
        self._status_value = status_value
        self._running_value = running_value
        self.cmdline_calls = 0

    def cmdline(self):
        self.cmdline_calls += 1
        if callable(self._command):
            return self._command()
        return list(self._command)

    def create_time(self):
        if callable(self._created_at):
            return self._created_at()
        return self._created_at

    def ppid(self):
        if callable(self._ppid_value):
            return self._ppid_value()
        return self._ppid_value

    def uids(self):
        value = self._uids_value
        if value is None:
            return SimpleNamespace(effective=getattr(os, "geteuid", lambda: 0)())
        if callable(value):
            return value()
        if isinstance(value, int):
            return SimpleNamespace(effective=value)
        return value

    def status(self):
        if callable(self._status_value):
            return self._status_value()
        return self._status_value

    def is_running(self):
        if callable(self._running_value):
            return self._running_value()
        return self._running_value


def valid_resource_observation(module, **overrides):
    values = {
        "peak_tree_rss_bytes": 100,
        "fatal_read_errors": 0,
        "unverified_processes": 0,
        "cleanup_unverified_processes": 0,
        "sampler_method_version": module.SAMPLER_METHOD_VERSION,
        "children_exit_races": 0,
        "children_exit_reconciled": 0,
        "children_exit_unreconciled": 0,
        "observed_child_processes": 1,
        "observed_browser_during_native_run": 1,
    }
    values.update(overrides)
    return values


def fake_sampler(module, processes, root=10, marker=None):
    def lookup(pid):
        if pid not in processes:
            raise module.psutil.NoSuchProcess(pid)
        return processes[pid]

    return module.ProcessTreeSampler(
        root,
        process_factory=lookup,
        footprint_reader=lambda pid: processes[pid].rss // 2,
        footprint_supported=True,
        ownership_marker=marker,
    )


def test_sampler_keeps_reparented_children_and_discovers_their_new_children():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=50, cpu=0.2)
    processes = {10: root, 20: child}
    root.descendants = [child]
    sampler = fake_sampler(module, processes)
    sampler.sample()

    grandchild = FakeProcess(30, 3.0, rss=80, cpu=0.3)
    processes.pop(10)
    processes[30] = grandchild
    child.cpu = 0.4
    child.descendants = [grandchild]
    sampler.sample()

    result = sampler.result()
    assert result["peak_tree_rss_bytes"] == 150
    assert result["peak_child_tree_rss_bytes"] == 130
    assert result["observed_tree_cpu_seconds"] == pytest.approx(0.8)
    assert result["observed_processes"] == 3


def test_sampler_does_not_attribute_an_unrelated_reused_pid():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=50, cpu=0.2)
    processes = {10: root, 20: child}
    root.descendants = [child]
    sampler = fake_sampler(module, processes)
    sampler.sample()

    root.descendants = []
    processes[20] = FakeProcess(20, 99.0, rss=999999, cpu=99.0)
    sampler.sample()

    result = sampler.result()
    assert result["peak_tree_rss_bytes"] == 150
    assert result["observed_tree_cpu_seconds"] == pytest.approx(0.3)
    assert result["observed_processes"] == 2


def test_sampler_reports_access_denied_instead_of_zero_memory():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    processes = {10: root}
    sampler = fake_sampler(module, processes)

    def denied():
        raise module.psutil.AccessDenied(10)

    root.memory_info = denied
    sampler.sample()

    result = sampler.result()
    assert result["peak_tree_rss_bytes"] is None
    assert result["read_errors"] > 0
    assert result["fatal_read_errors"] > 0
    assert result["read_error_types"]["AccessDenied"] > 0


def test_footprint_reader_is_explicitly_unsupported_off_macos():
    module = resource_module()
    assert module.make_footprint_reader(platform_name="linux") is None


def test_macos_footprint_uses_the_documented_v0_structure(monkeypatch):
    module = resource_module()
    calls = []

    def pid_rusage(pid, flavor, buffer):
        calls.append((pid, flavor))
        view = module.ctypes.cast(buffer, module.ctypes.POINTER(module.RUsageInfoV0)).contents
        view.ri_phys_footprint = 4096
        return 0

    monkeypatch.setattr(module.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(proc_pid_rusage=pid_rusage))
    reader = module.make_footprint_reader(platform_name="darwin")

    assert module.ctypes.sizeof(module.RUsageInfoV0) == 96
    assert reader(42) == 4096
    assert calls == [(42, 0)]


def test_plan_rotates_every_arm_through_each_position():
    module = resource_module()
    plan = list(module.sample_plan(["a", "b", "c"], ["tabs"], 3))

    assert [(item[0], item[2]) for item in plan] == [
        (0, "a"),
        (0, "b"),
        (0, "c"),
        (1, "b"),
        (1, "c"),
        (1, "a"),
        (2, "c"),
        (2, "a"),
        (2, "b"),
    ]
    assert [item[3] for item in plan] == [0, 1, 2] * 3


def test_summary_keeps_failures_and_unavailable_resource_metrics():
    module = resource_module()
    records = [
        {
            "task": "tabs",
            "arm": "a",
            "ok": True,
            "resources": {
                "peak_tree_rss_bytes": 100,
                "observed_tree_cpu_seconds": 0.1,
                "peak_child_footprint_bytes": None,
            },
        },
        {
            "task": "tabs",
            "arm": "a",
            "ok": False,
            "error": "oracle failed",
            "resources": {
                "peak_tree_rss_bytes": 900,
                "observed_tree_cpu_seconds": 0.9,
                "peak_child_footprint_bytes": None,
            },
        },
    ]

    result = module.summarize_resources(records, provenance_verified=True)[0]

    assert result["runs"] == 2
    assert result["successes"] == 1
    assert result["failures"] == 1
    assert result["all_correct"] is False
    assert result["metrics"]["peak_tree_rss_bytes"]["median"] == 100
    assert result["metrics"]["peak_child_footprint_bytes"] == {"count": 0, "median": None, "max": None}


def test_worker_uses_the_existing_native_runner_without_changing_its_result(monkeypatch, tmp_path):
    module = resource_module()
    from benchmarks.interactive import run_benchmark

    calls = []
    native = {"task": "tabs", "arm": "browser-use", "ok": False, "oracle_ok": False, "error": "wrong title"}

    def run_one(*args, **kwargs):
        calls.append((args, kwargs))
        return native

    monkeypatch.setattr(run_benchmark, "run_one", run_one)
    destination = tmp_path / "worker.json"

    module.run_worker("tabs", "browser-use", 2, tmp_path / "runs", destination)

    assert json.loads(destination.read_text()) == native
    assert calls == [(("tabs", "browser-use", 2, tmp_path / "runs", False), {"record_binary_version": False})]


def test_lane_writes_every_attempt_and_never_overwrites_evidence(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "results.jsonl"
    calls = []

    def run_sample(task, arm, sample, **kwargs):
        calls.append((task, arm, sample))
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": arm == "a",
            "resources": {},
            "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
            "worker_timed_out": False,
        }

    metadata = {"source_commit": "abc", "source_digest": "def"}
    monkeypatch.setattr(module, "source_manifest", lambda: metadata)
    monkeypatch.setattr(module, "run_sample", run_sample)
    module.run_lane(["a", "b"], ["tabs"], 2, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=10)
    records = [json.loads(line) for line in output.read_text().splitlines()]

    assert records[0]["record_type"] == "run"
    assert records[0]["source_digest"] == "def"
    assert records[-1]["record_type"] == "end"
    assert records[-1]["observations"] == 4
    assert records[-1]["failures"] == 2
    assert records[-1]["provenance_verified"] is True
    assert calls == [("tabs", "a", 0), ("tabs", "b", 0), ("tabs", "b", 1), ("tabs", "a", 1)]
    assert len([item for item in records if item.get("record_type") == "sample"]) == 4

    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=10)
    assert output.read_bytes() == before


@pytest.mark.parametrize("native_ok, child_count, browser_count", [(False, 1, 1), (True, 0, 0), (True, 1, 0)])
def test_parent_preserves_oracles_and_rejects_unobserved_product_work(
    monkeypatch, tmp_path, native_ok, child_count, browser_count
):
    module = resource_module()

    class Worker:
        pid = 123
        returncode = 0

        def __init__(self, command, **kwargs):
            destination = Path(command[command.index("--worker-output") + 1])
            destination.write_text(
                json.dumps(
                    {
                        "task": "tabs",
                        "arm": "a",
                        "ok": native_ok,
                        "oracle_ok": native_ok,
                        "error": "wrong title" if not native_ok else "",
                    }
                )
            )

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    class Sampler:
        def __init__(self, pid, *, ownership_marker=None):
            assert pid == 123

        def sample(self, *, phase="native_run"):
            return None

        def live_processes(self, *, phase="native_run"):
            return {}

        def discover_orphans(self):
            return None

        def result(self):
            return {
                "peak_tree_rss_bytes": 100,
                "observed_processes": 1 + child_count,
                "observed_child_processes": child_count,
                "observed_browser_processes": browser_count,
                "observed_browser_during_native_run": browser_count,
                "read_errors": 0,
                "fatal_read_errors": 0,
                "unverified_processes": 0,
                "cleanup_unverified_processes": 0,
                "sampler_method_version": module.SAMPLER_METHOD_VERSION,
                "children_exit_races": 0,
                "children_exit_reconciled": 0,
                "children_exit_unreconciled": 0,
            }

    monkeypatch.setattr(module.subprocess, "Popen", Worker)
    monkeypatch.setattr(module, "ProcessTreeSampler", Sampler)

    result = module.run_sample("tabs", "a", 0, workdir=tmp_path, interval=0.02, worker_timeout=10)

    assert result["ok"] is native_ok
    assert result["oracle_ok"] is native_ok
    assert result["resource_ok"] is bool(browser_count)
    assert result["resources"]["peak_tree_rss_bytes"] == 100


def test_zombie_is_not_a_live_product_or_a_cleanup_leak():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=999)
    child.state = module.psutil.STATUS_ZOMBIE
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    assert sampler.result()["peak_tree_rss_bytes"] == 100
    assert sampler.result()["observed_child_processes"] == 0


@pytest.mark.parametrize("interval, timeout", [(0.02, 0.1), (10.0, 1.0)])
def test_worker_deadline_is_a_failed_observation_and_kills_only_its_worker(monkeypatch, tmp_path, interval, timeout):
    module = resource_module()
    workers = []

    class Worker:
        pid = 123
        returncode = None

        def __init__(self, *args, **kwargs):
            self.killed = False
            workers.append(self)

        def poll(self):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9

        def wait(self, timeout=None):
            assert timeout == 5
            return self.returncode

    class Sampler:
        def __init__(self, pid, *, ownership_marker=None):
            assert pid == 123

        def sample(self, *, phase="native_run"):
            return None

        def live_processes(self, *, phase="native_run"):
            return {}

        def discover_orphans(self):
            return None

        def result(self):
            return {
                "peak_tree_rss_bytes": None,
                "read_errors": 0,
                "fatal_read_errors": 0,
                "observed_child_processes": 0,
            }

    clock = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", sleep)
    monkeypatch.setattr(module.subprocess, "Popen", Worker)
    monkeypatch.setattr(module, "ProcessTreeSampler", Sampler)

    record = module.run_sample("tabs", "a", 0, workdir=tmp_path, interval=interval, worker_timeout=timeout)

    assert record["ok"] is False
    assert record["worker_timed_out"] is True
    assert record["resource_ok"] is False
    assert record["error"] == "Worker exceeded its deadline"
    assert workers[0].killed is True
    assert sum(sleeps) == pytest.approx(timeout)


def test_identity_evidence_distinguishes_browser_work_from_an_incidental_helper():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=True)
    ledger.observe(
        [
            module.ProcessReading(10, 1.0, 100, 0.1, 90, name="python"),
            module.ProcessReading(20, 2.0, 50, 0.4, 30, name="ps"),
        ]
    )

    result = ledger.result()

    assert result["observed_browser_processes"] == 0
    assert result["processes"][1]["pid"] == 20
    assert result["processes"][1]["created_at"] == 2.0
    assert result["processes"][1]["name"] == "ps"
    assert result["processes"][1]["observed_cpu_seconds"] == 0.4


def test_sampler_records_a_main_browser_but_does_not_mislabel_crashpad():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"
    crashpad = FakeProcess(30, 3.0)
    crashpad.executable = "chrome_crashpad_handler"
    root.descendants = [browser, crashpad]
    sampler = fake_sampler(module, {10: root, 20: browser, 30: crashpad})

    sampler.sample()

    assert sampler.result()["observed_browser_processes"] == 1


def test_sampler_treats_a_chrome_version_probe_as_a_non_browser_child():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    probe = FakeProcess(20, 2.0)
    probe.executable = "/opt/chrome/chrome"
    probe.cmdline = lambda: ["/opt/chrome/chrome", "--version"]
    root.descendants = [probe]
    sampler = fake_sampler(module, {10: root, 20: probe})

    sampler.sample()

    result = sampler.result()
    assert result["observed_child_processes"] == 1
    assert result["observed_browser_processes"] == 0
    assert result["observed_browser_during_native_run"] == 0
    assert module.observation_ok(result, {"verified": True}, require_browser=False) is True
    assert module.observation_ok(result, {"verified": True}) is False


def test_sampler_keeps_a_launched_chrome_main_as_the_browser():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.executable = "/opt/chrome/chrome"
    browser.cmdline = lambda: ["/opt/chrome/chrome", "--headless=new", "--remote-debugging-pipe", "about:blank"]
    root.descendants = [browser]
    sampler = fake_sampler(module, {10: root, 20: browser})

    sampler.sample()

    result = sampler.result()
    assert result["observed_browser_during_native_run"] == 1
    assert module.observation_ok(result, {"verified": True}, require_browser=False) is False
    assert module.observation_ok(result, {"verified": True}) is True


@pytest.mark.parametrize(
    "command,expected",
    [
        (["chrome", "--version"], False),
        (["chrome", "-version"], False),
        (["chrome", "--version", "--no-sandbox"], True),
        (["chrome", "about:blank"], True),
        (["chrome"], True),
    ],
)
def test_classify_browser_main_excludes_only_a_bare_version_probe(command, expected):
    module = resource_module()
    process = FakeProcess(20, 2.0)
    process.cmdline = lambda: command

    browser_main, cacheable = module._classify_browser_main("chrome", process, None)

    assert browser_main is expected
    assert cacheable is True


@pytest.mark.parametrize("option,value", [("--interval", "nan"), ("--worker-timeout", "inf"), ("--interval", "-inf")])
def test_cli_rejects_nonfinite_limits_before_starting_any_worker(monkeypatch, tmp_path, capsys, option, value):
    module = resource_module()
    monkeypatch.setattr(
        module.sys,
        "argv",
        ["resources", "--arms", "browser-use", "--output", str(tmp_path / "raw.jsonl"), option + "=" + value],
    )
    monkeypatch.setattr(
        module, "run_lane", lambda *args, **kwargs: pytest.fail("Invalid limits reached the worker lane")
    )

    with pytest.raises(SystemExit) as error:
        module.main()

    assert error.value.code == 2
    assert "finite" in capsys.readouterr().err


def fake_clock(monkeypatch, module):
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    return clock


def test_cleanup_reports_a_child_that_survives_term_and_kill(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler.sample()
    processes.pop(10)
    signals = []
    child.terminate = lambda: signals.append("term")
    child.kill = lambda: signals.append("kill")
    fake_clock(monkeypatch, module)

    result = module.cleanup_owned(sampler, interval=0.1, timeout=1.0)

    assert result["verified"] is False
    assert result["remaining"] == [{"pid": 20, "created_at": 2.0}]
    assert signals == ["term", "kill"]


def test_cleanup_samples_termination_work_and_new_descendants(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=50, cpu=0.1)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler.sample()
    processes.pop(10)
    grandchild = FakeProcess(30, 3.0, rss=200, cpu=0.2)

    def terminate():
        child.rss = 300
        child.cpu = 0.9
        child.descendants = [grandchild]
        processes[30] = grandchild

    child.terminate = terminate
    child.kill = lambda: processes.pop(20, None)
    grandchild.terminate = lambda: None
    grandchild.kill = lambda: processes.pop(30, None)
    fake_clock(monkeypatch, module)

    result = module.cleanup_owned(sampler, interval=0.1, timeout=1.0)

    assert result["verified"] is True
    assert result["remaining"] == []
    assert sampler.result()["peak_child_tree_rss_bytes"] == 500
    assert sampler.result()["observed_child_cpu_seconds"] == pytest.approx(1.1)
    assert all(
        item["observed_during_native_run"] is False for item in sampler.result()["processes"] if item["pid"] == 30
    )


def test_cleanup_does_not_signal_a_reused_identity(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler.sample()
    processes.pop(10)

    replacement = FakeProcess(20, 99.0)
    replacement.terminate = lambda: pytest.fail("reused identity must not be terminated")
    replacement.kill = lambda: pytest.fail("reused identity must not be killed")
    original_live = sampler.live_processes
    calls = 0

    def racing_live(*, phase="native_run"):
        nonlocal calls
        calls += 1
        live = original_live(phase=phase)
        if calls == 1:
            processes[20] = replacement
            return {(20, 2.0): child}
        return live

    sampler.live_processes = racing_live
    fake_clock(monkeypatch, module)

    result = module.cleanup_owned(sampler, interval=0.1, timeout=0.2)

    assert result["verified"] is False
    assert any(
        item["pid"] == 20 and item["reason"] == "pid_reused"
        for item in sampler.result()["cleanup_uncertain_identities"]
    )
    assert result["remaining"] == []
    assert result["unverified_processes"] == 1
    assert sampler.result()["cleanup_uncertain_identities"] == [{"pid": 20, "created_at": 2.0, "reason": "pid_reused"}]


def test_cleanup_revalidates_identity_before_the_kill_signal(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler.sample()
    processes.pop(10)
    child.terminate = lambda: None
    child.kill = lambda: pytest.fail("kill must not run after identity is reused")

    revalidations = []

    def revalidate(identity):
        revalidations.append(identity)
        if len(revalidations) == 1:
            return child, "match"
        return None, "reused"

    sampler.revalidate_identity = revalidate
    original_live = sampler.live_processes
    live_calls = 0

    def stale_live(*, phase="native_run"):
        nonlocal live_calls
        live_calls += 1
        if live_calls <= 2:
            return {(20, 2.0): child}
        return original_live(phase=phase)

    sampler.live_processes = stale_live
    fake_clock(monkeypatch, module)

    result = module.cleanup_owned(sampler, interval=0.1, timeout=0.2)

    assert revalidations == [(20, 2.0), (20, 2.0)]
    assert result["verified"] is False
    assert result["errors"] == ["reused"]
    assert sampler.result()["cleanup_uncertain_identities"] == [{"pid": 20, "created_at": 2.0, "reason": "reused"}]


def test_lane_persists_a_parent_failure_and_stops_if_cleanup_is_unverified(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "failed.jsonl"
    calls = []

    def crash(task, arm, sample, **kwargs):
        calls.append(arm)
        raise RuntimeError("supervision failed")

    monkeypatch.setattr(module, "source_manifest", lambda: {})
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})
    monkeypatch.setattr(module, "run_sample", crash)

    records = module.run_lane(
        ["a", "b"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1
    )
    raw = [json.loads(line) for line in output.read_text().splitlines()]

    assert calls == ["a"]
    assert records[0]["ok"] is False
    assert records[0]["cleanup"]["verified"] is False
    assert "RuntimeError" in records[0]["error"]
    assert raw[-1]["record_type"] == "end"
    assert raw[-1]["aborted"] is True
    assert raw[-1]["abort_reason"] == "cleanup_unverified"
    assert raw[0]["expected_observations"] == 2
    assert raw[-1]["expected_observations"] == 2
    assert raw[-1]["valid"] is False
    assert raw[-1]["terminal"] is True
    assert raw[-1]["cleanup_verified"] is False
    assert raw[-1]["fixture_errors"] == []


def test_spawn_failure_is_a_durable_failed_attempt_without_live_measurements(monkeypatch, tmp_path):
    module = resource_module()

    def cannot_spawn(*args, **kwargs):
        raise FileNotFoundError("worker interpreter missing")

    monkeypatch.setattr(module.subprocess, "Popen", cannot_spawn)

    record = module.run_sample("tabs", "a", 0, workdir=tmp_path, interval=0.02, worker_timeout=1)

    assert record["ok"] is False
    assert record["cleanup"]["verified"] is False
    assert record["cleanup"]["unverified_processes"] == 0
    assert record["cleanup"]["errors"] == ["worker_unavailable"]
    assert record["resource_ok"] is False
    assert "FileNotFoundError" in record["error"]


def test_unverified_provenance_cannot_produce_a_comparative_summary():
    module = resource_module()
    records = [{"task": "tabs", "arm": "a", "ok": True, "resource_ok": True, "resources": {"peak_tree_rss_bytes": 100}}]

    result = module.summarize_resources(records)[0]

    assert result["successes"] == 1
    assert result["resource_eligible"] == 0
    assert result["provenance_verified"] is False
    assert result["metrics"]["peak_tree_rss_bytes"]["count"] == 0


def test_lane_rechecks_actual_binary_binding_and_excludes_changed_source(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "changed.jsonl"
    bindings = iter(
        [
            {"verified": True, "entry_sha256": "entry", "actual_app_digest": "before"},
            {"verified": True, "entry_sha256": "entry", "actual_app_digest": "after"},
        ]
    )
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(module, "binding_snapshot", lambda arms: next(bindings))
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})
    monkeypatch.setattr(
        module,
        "run_sample",
        lambda task, arm, sample, **kw: {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
            "worker_timed_out": False,
            "resources": {"peak_tree_rss_bytes": 100},
        },
    )

    records = module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1)
    raw = [json.loads(line) for line in output.read_text().splitlines()]

    assert records[0]["ok"] is True
    assert records[0]["provenance_verified"] is False
    assert raw[1]["provisional"] is True
    assert raw[-1]["provenance_verified"] is False
    assert raw[-1]["binding_unchanged"] is False


def test_binding_uses_the_adapter_environment_without_starting_application(monkeypatch, tmp_path):
    module = resource_module()
    from benchmarks.interactive import resource_provenance

    observed = []

    def bind(binary, expected_package, *, env, cwd):
        observed.append((binary, expected_package, env, cwd))
        return {"verified": True}

    monkeypatch.setenv("OPENBROWSER_BIN", "/fake/openbrowser-ai")
    monkeypatch.setenv("PYTHONPATH", "/unrelated/source")
    monkeypatch.setattr(resource_provenance, "bind_console_entry", bind)

    def legacy_must_not_run(*args, **kwargs):
        raise AssertionError("Resource binding must dispatch through the native-aware facade")

    monkeypatch.setattr(resource_provenance, "bind_openbrowser", legacy_must_not_run)

    assert module.binding_snapshot(["openbrowser-fast"])["verified"] is True
    assert observed[0][0] == "/fake/openbrowser-ai"
    assert observed[0][1] == module.ROOT / "src" / "openbrowser"
    assert "PYTHONPATH" not in observed[0][2]
    assert observed[0][2]["HOME"] != str(Path.home())


def test_source_manifest_separates_harness_and_application_content(monkeypatch, tmp_path):
    module = resource_module()
    package = tmp_path / "src" / "openbrowser"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("value = 1\n")
    harness = tmp_path / "benchmarks" / "interactive"
    harness.mkdir(parents=True)
    (harness / "runner.py").write_text("oracle = 1\n")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module.platform, "platform", lambda: "test-platform")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="commit"))
    first = module.source_manifest()
    (package / "__init__.py").write_text("value = 2\n")
    second = module.source_manifest()

    assert first["harness_digest"] == second["harness_digest"]
    assert first["expected_app_digest"] != second["expected_app_digest"]
    assert first["source_digest"] != second["source_digest"]
    assert first["sampler_method_version"] == module.SAMPLER_METHOD_VERSION == 23
    assert first["configuration_digest"] == second["configuration_digest"]
    assert any("effective UID" in item and "Known ancestry" in item for item in first["limitations"])


def test_cleanup_finds_a_marked_orphan_created_as_its_parent_exits(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    orphan = FakeProcess(30, 3.0)
    orphan.executable = "Google Chrome"
    unrelated = FakeProcess(40, 4.0)
    root.descendants = [child]
    processes = {10: root, 20: child, 40: unrelated}
    sampler = fake_sampler(module, processes, marker=marker)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    processes.pop(10)

    def terminate():
        processes.pop(20)
        processes[30] = orphan

    child.terminate = terminate
    orphan.terminate = lambda: None
    orphan.kill = lambda: processes.pop(30, None)

    def process_iter(attrs):
        assert attrs == ["pid"]
        return [
            DiscoveryProcess(
                pid,
                [process.executable, "--user-data-dir=" + (marker if pid == 30 else "/other")],
                process.created_at,
            )
            for pid, process in processes.items()
        ]

    monkeypatch.setattr(module.psutil, "process_iter", process_iter)
    fake_clock(monkeypatch, module)

    result = module.cleanup_owned(sampler, interval=0.1, timeout=1.0)

    assert result["verified"] is True
    assert set(processes) == {40}
    evidence = next(item for item in sampler.result()["processes"] if item["pid"] == 30)
    assert evidence["observed_during_native_run"] is False


def test_discover_orphans_latches_iterator_oserror_as_unknown(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)

    def fail_iter(attrs):
        assert attrs == ["pid"]
        if False:
            yield None
        raise OSError(0, "Undefined error: 0 (originated from sysctl(KERN_PROCARGS2))")

    monkeypatch.setattr(module.psutil, "process_iter", fail_iter)
    sampler.discover_orphans()
    first = sampler.result()

    assert first["fatal_read_errors"] == 1
    assert first["unverified_processes"] == 1
    assert first["cleanup_unverified_processes"] == 1
    assert first["fatal_read_identities"] == [{"pid": None, "created_at": None}]
    detail = first["read_error_details"][0]
    assert detail["pid"] is None
    assert detail["created_at"] is None
    assert detail["operation"] == "process_iter"
    assert detail["phase"] == "orphan_discovery"
    assert detail["error_type"] == "OSError"
    assert detail["errno"] == 0
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "discovery_scan"
    assert "error" not in detail

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.discover_orphans()
    second = sampler.result()
    assert second["fatal_read_errors"] == 1
    assert second["unverified_processes"] == 1
    assert second["cleanup_unverified_processes"] == 1

    sampler.discover_orphans()
    third = sampler.result()
    assert third["fatal_read_errors"] == 1
    assert third["cleanup_unverified_processes"] == 1


def test_discover_orphans_records_cmdline_oserror_with_known_pid(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)

    def fail_cmdline():
        raise OSError(0, "Undefined error: 0 (originated from sysctl(KERN_PROCARGS2))")

    process = DiscoveryProcess(20, fail_cmdline, lambda: pytest.fail("create_time must not run"))
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])
    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["cleanup_unverified_processes"] == 1
    assert result["fatal_read_identities"] == [{"pid": 20, "created_at": None}]
    assert 20 in sampler._marker_unverified
    assert all(pid != 20 for pid, _ in sampler._known)
    detail = result["read_error_details"][0]
    assert detail["pid"] == 20
    assert detail["created_at"] is None
    assert detail["operation"] == "cmdline"
    assert detail["effective_uid"] == os.geteuid()
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "discovery_scan"


def test_discover_orphans_records_owned_create_time_failure(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)

    def fail_time():
        raise OSError(0, "create time unavailable")

    process = DiscoveryProcess(30, ["Chrome", f"--user-data-dir={marker}"], fail_time)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])
    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["cleanup_unverified_processes"] == 1
    assert 30 in sampler._marker_unverified
    assert all(pid != 30 for pid, _ in sampler._known)
    detail = result["read_error_details"][0]
    assert detail["pid"] == 30
    assert detail["created_at"] is None
    assert detail["operation"] == "create_time"
    assert detail["effective_uid"] == os.geteuid()
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "discovery_scan"


def test_discover_orphans_accepts_only_marker_matches(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    matched = DiscoveryProcess(40, ["Chrome", f"--user-data-dir={marker}"], 4.5)
    unrelated = DiscoveryProcess(41, ["Chrome", "--user-data-dir=/other"], 5.0)
    sampler = fake_sampler(module, {40: matched, 41: unrelated}, root=10, marker=marker)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [matched, unrelated])

    sampler.discover_orphans()

    result = sampler.result()
    assert (40, 4.5) in sampler._known
    assert (41, 5.0) not in sampler._known
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    assert result["cleanup_unverified_processes"] == 0
    assert result["discovery_uid_stats"]["same_uid"] == 2


def test_discover_orphans_rejects_a_longer_marker_prefix(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)
    prefixed = DiscoveryProcess(42, ["Chrome", f"--user-data-dir={marker}-other"], 5.0)
    nested_prefix = DiscoveryProcess(43, ["Chrome", f"--user-data-dir=/prefix/{marker}"], 6.0)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [prefixed, nested_prefix])

    sampler.discover_orphans()

    result = sampler.result()
    assert (42, 5.0) not in sampler._known
    assert (43, 6.0) not in sampler._known
    assert prefixed.cmdline_calls == 1
    assert nested_prefix.cmdline_calls == 1
    assert result["fatal_read_errors"] == 0


def test_command_line_marker_requires_a_bounded_path_token():
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"

    assert module._command_line_has_marker(["Chrome", f"--user-data-dir={marker}"], marker) is True
    assert module._command_line_has_marker(["Chrome", marker], marker) is True
    assert module._command_line_has_marker(["Chrome", f"--user-data-dir={marker}/profile"], marker) is True
    assert module._command_line_has_marker(["Chrome", f"--user-data-dir={marker}-other"], marker) is False
    assert module._command_line_has_marker(["Chrome", f"--user-data-dir=/prefix/{marker}"], marker) is False


def test_discover_orphans_skips_exact_integer_pid_zero(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)
    process = DiscoveryProcess(
        0,
        lambda: pytest.fail("pid zero must not read cmdline"),
        lambda: pytest.fail("pid zero must not read create_time"),
        lambda: pytest.fail("pid zero must not read uids"),
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["discovery_uid_stats"]["pid_zero_skipped"] == 1
    assert all(pid != 0 for pid, _ in sampler._known)


@pytest.mark.parametrize("pid", [False, -1, None, 0.0])
def test_discover_orphans_rejects_malformed_pid(monkeypatch, pid):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)
    process = DiscoveryProcess(
        pid,
        lambda: pytest.fail("malformed pid must not read cmdline"),
        lambda: pytest.fail("malformed pid must not read create_time"),
        lambda: pytest.fail("malformed pid must not read uids"),
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["discovery_uid_stats"]["invalid_pid"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "pid"
    assert detail["pid"] is None
    assert detail["created_at"] is None
    assert detail["effective_uid"] is None


def test_discover_orphans_skips_foreign_uid_before_cmdline(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)
    process = DiscoveryProcess(
        60,
        lambda: pytest.fail("foreign uid must not read cmdline"),
        lambda: pytest.fail("foreign uid must not read create_time"),
        os.geteuid() + 1,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["discovery_uid_stats"]["foreign_uid"] == 1
    assert all(pid != 60 for pid, _ in sampler._known)


@pytest.mark.parametrize(
    ("uids_value", "error_type"),
    [
        (lambda: (_ for _ in ()).throw(OSError(0, "uid unavailable")), "OSError"),
        (SimpleNamespace(effective=None), "ValueError"),
        (SimpleNamespace(effective="501"), "ValueError"),
    ],
)
def test_discover_orphans_unknown_uid_is_fatal(monkeypatch, uids_value, error_type):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)
    process = DiscoveryProcess(
        70,
        lambda: pytest.fail("unknown uid must not read cmdline"),
        lambda: pytest.fail("unknown uid must not read create_time"),
        uids_value,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_uid_stats"]["unknown_uid"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "uids"
    assert detail["pid"] == 70
    assert detail["created_at"] is None
    assert detail["effective_uid"] is None
    assert detail["error_type"] == error_type


def test_discover_orphans_keeps_conservative_policy_off_posix(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    process = DiscoveryProcess(
        80,
        ["Chrome", f"--user-data-dir={marker}"],
        8.5,
        lambda: pytest.fail("non-POSIX discovery must not read uids"),
    )
    sampler = fake_sampler(module, {80: process}, root=10, marker=marker)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])
    monkeypatch.setattr(module.os, "name", "nt")

    sampler.discover_orphans()

    result = sampler.result()
    assert (80, 8.5) in sampler._known
    assert result["read_errors"] == 0
    assert result["discovery_uid_stats"]["unfiltered"] == 1


def test_foreign_uid_does_not_remove_known_descendant():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=50, cpu=0.2)
    child.uids = lambda: SimpleNamespace(effective=os.geteuid() + 1)
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["peak_tree_rss_bytes"] == 150
    assert result["observed_child_processes"] == 1
    assert result["fatal_read_errors"] == 0


def test_discover_orphans_same_uid_cmdline_denied_is_fatal(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)

    def fail_cmdline():
        raise module.psutil.AccessDenied(50)

    process = DiscoveryProcess(50, fail_cmdline, lambda: pytest.fail("create_time must not run"))
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])
    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["cleanup_unverified_processes"] == 1
    assert result["discovery_uid_stats"]["same_uid"] == 1
    assert 50 in sampler._marker_unverified
    detail = result["read_error_details"][0]
    assert detail["operation"] == "cmdline"
    assert detail["error_type"] == "AccessDenied"
    assert detail["effective_uid"] == os.geteuid()
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "discovery_scan"


def test_discover_orphans_skips_proven_precohort_unreadable_process(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 40.0)
    candidate_identity.state = "idle"
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)

    def fail_cmdline():
        raise module.psutil.AccessDenied(50)

    process = DiscoveryProcess(50, fail_cmdline, 40.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    assert result["cleanup_unverified_processes"] == 0
    assert result["read_error_details"] == []
    assert result["discovery_root_created_at"] == 100.0
    assert result["discovery_ownership_stats"]["root_boundary_available"] == 1
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 1
    assert result["discovery_ownership_stats"]["cohort_or_newer"] == 0
    assert 50 not in sampler._marker_unverified


@pytest.mark.parametrize("candidate_created_at", [100.0, 100.001])
def test_discover_orphans_keeps_equal_or_postcohort_unreadable_process_fatal(monkeypatch, candidate_created_at):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, candidate_created_at)
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)

    def fail_cmdline():
        raise module.psutil.AccessDenied(50)

    process = DiscoveryProcess(50, fail_cmdline, candidate_created_at, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["discovery_ownership_stats"]["cohort_or_newer"] == 1
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 0


@pytest.mark.parametrize("identity_fault", ["invalid_time", "denied_status"])
def test_discover_orphans_keeps_incomplete_identity_unreadable_process_fatal(monkeypatch, identity_fault):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 40.0)
    if identity_fault == "invalid_time":
        candidate_identity.created_at = None
    else:
        candidate_identity.status = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(50))
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)

    def fail_cmdline():
        raise module.psutil.AccessDenied(50)

    process = DiscoveryProcess(50, fail_cmdline, 40.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["discovery_ownership_stats"]["identity_unknown"] == 1
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 0


def test_discover_orphans_does_not_precohort_skip_known_parent_contradiction(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 40.0)
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)

    def fail_cmdline():
        raise module.psutil.AccessDenied(50)

    process = DiscoveryProcess(50, fail_cmdline, 40.0, ppid_value=10)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [root, process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert process.cmdline_calls == 1
    assert result["discovery_ownership_stats"]["known_parent_precohort"] == 1
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 0


def test_clock_boundary_rejects_wall_drift_boot_change_and_monotonic_regression():
    module = resource_module()
    anchor = (1000.0, 500.0, 400.0)

    assert module._CLOCK_BOUNDARY_TOLERANCE_SECONDS == 0.05
    assert module._clock_boundary_stable(anchor, (1000.01, 500.01, 400.0)) is True
    assert module._clock_boundary_stable(anchor, (1000.049999, 500.0, 400.0)) is True
    assert module._clock_boundary_stable(anchor, (1000.05, 500.0, 400.0)) is True
    assert module._clock_boundary_stable(anchor, (1000.050001, 500.0, 400.0)) is False
    assert module._clock_boundary_stable(anchor, (999.95, 500.0, 400.0)) is True
    assert module._clock_boundary_stable(anchor, (999.949999, 500.0, 400.0)) is False
    assert module._clock_boundary_stable(anchor, (999.0, 500.1, 400.0)) is False
    assert module._clock_boundary_stable(anchor, (1000.1, 500.1, 399.0)) is False
    assert module._clock_boundary_stable(anchor, (999.9, 499.9, 400.0)) is False
    assert module._clock_boundary_stable(anchor, None) is False


@pytest.mark.parametrize(
    "clock_after",
    [
        (990.0, 510.0, 400.0),
        (1000.0, 500.0, 399.0),
        None,
    ],
)
def test_discover_orphans_does_not_precohort_skip_when_clock_boundary_changes(monkeypatch, clock_after):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 40.0)
    candidate_identity.state = "idle"
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)
    monkeypatch.setattr(module, "_clock_reading", lambda: clock_after)

    def fail_cmdline():
        raise module.psutil.AccessDenied(50)

    process = DiscoveryProcess(50, fail_cmdline, 40.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 2
    assert result["discovery_clock_boundary_stable"] is False
    assert result["discovery_ownership_stats"]["root_boundary_available"] == 0
    assert result["discovery_ownership_stats"]["clock_boundary_unavailable"] >= 1
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 0


def test_discover_orphans_marks_lane_unverified_when_clock_changes_with_readable_process(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 40.0)
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)
    monkeypatch.setattr(module, "_clock_reading", lambda: (999.0, 500.1, 400.0))

    cmdline_calls = []
    process = DiscoveryProcess(
        50,
        lambda: cmdline_calls.append(1) or ["python", "--unrelated"],
        40.0,
        ppid_value=1,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert len(cmdline_calls) == 1
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 1
    assert result["cleanup_unverified_processes"] == 1
    assert result["discovery_clock_boundary_stable"] is False
    assert result["discovery_ownership_stats"]["clock_boundary_unavailable"] >= 1
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 0


def test_clock_fault_latches_across_discovery_and_cleanup(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 100.5)
    processes = {10: root, 50: candidate_identity}
    sampler = fake_sampler(module, processes, root=10, marker=marker)
    stable = (1000.0, 500.0, 400.0)
    drifted = (990.0, 500.1, 400.0)
    readings = iter([stable, drifted])

    def next_reading():
        return next(readings, drifted)

    monkeypatch.setattr(module, "_clock_reading", next_reading)
    process = DiscoveryProcess(50, ["python", "--unrelated"], 100.5, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])
    sampler.discover_orphans()
    first = sampler.result()
    assert first["clock_boundary_fault_latched"] is True
    assert first["unverified_processes"] == 1
    assert first["cleanup_unverified_processes"] == 1

    monkeypatch.setattr(module, "_clock_reading", lambda: stable)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.discover_orphans()
    second = sampler.result()
    assert second["clock_boundary_fault_latched"] is True
    assert second["discovery_clock_boundary_stable"] is False
    assert second["unverified_processes"] == 1
    assert second["cleanup_unverified_processes"] == 1

    processes.clear()
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False
    assert cleanup["unverified_processes"] == 1


def test_discover_orphans_detects_clock_drift_only_at_endpoint(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 40.0)
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)
    stable = (1000.0, 500.0, 400.0)
    drifted = (990.0, 500.1, 400.0)
    readings = iter([stable, stable, stable, drifted])
    monkeypatch.setattr(module, "_clock_reading", lambda: next(readings, drifted))
    process = DiscoveryProcess(50, ["python", "--unrelated"], 40.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert process.cmdline_calls == 0
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 1
    assert result["discovery_ownership_stats"]["clock_boundary_unavailable"] == 1
    assert result["discovery_clock_boundary_stable"] is False
    assert result["clock_boundary_fault_latched"] is True
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 1


def test_discover_orphans_still_discovers_postcohort_marked_orphan(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 100.001)
    sampler = fake_sampler(module, {10: root, 50: candidate_identity}, root=10, marker=marker)
    process = DiscoveryProcess(50, ["Chrome", f"--user-data-dir={marker}"], 100.001, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert (50, 100.001) in sampler._known
    assert result["fatal_read_errors"] == 0
    assert result["discovery_ownership_stats"]["cohort_or_newer"] == 1
    assert result["discovery_ownership_stats"]["precohort_skipped"] == 0


def test_discover_orphans_skips_child_of_live_non_run_parent_before_cmdline(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)
    parent = DiscoveryProcess(60, ["Google Chrome"], 1.0)
    child = DiscoveryProcess(
        50,
        lambda: pytest.fail("live unrelated child cmdline must not be read"),
        lambda: pytest.fail("live unrelated child create_time must not be read"),
        ppid_value=60,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [parent, child])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    assert result["cleanup_unverified_processes"] == 0
    assert 50 not in sampler._marker_unverified


@pytest.mark.parametrize(
    ("parent_options", "expected_cmdline_calls"),
    [
        ({"uids_value": None, "status_value": "running", "running_value": True}, 0),
        ({"uids_value": os.geteuid() + 1, "status_value": "running", "running_value": True}, 1),
        ({"uids_value": None, "status_value": "zombie", "running_value": True}, 1),
        ({"uids_value": None, "status_value": "running", "running_value": False}, 1),
    ],
)
def test_live_parent_guard_requires_a_live_same_uid_non_zombie_parent(
    monkeypatch, parent_options, expected_cmdline_calls
):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)
    parent = DiscoveryProcess(60, ["Google Chrome"], 0.5, **parent_options)
    child = DiscoveryProcess(50, ["Chrome", "--user-data-dir=/other"], 2.0, ppid_value=60)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [parent, child])

    sampler.discover_orphans()

    result = sampler.result()
    assert child.cmdline_calls == expected_cmdline_calls
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    assert result["cleanup_unverified_processes"] == 0


def test_discover_orphans_scans_when_the_parent_is_absent_from_the_snapshot(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)

    def fail_cmdline():
        raise module.psutil.AccessDenied(50)

    orphan = DiscoveryProcess(50, fail_cmdline, lambda: pytest.fail("create_time must not run"), ppid_value=60)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [orphan])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["read_error_details"][0]["operation"] == "cmdline"


def test_discover_orphans_skips_known_processes_before_cmdline(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child}, root=10, marker=marker)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    assert (20, 2.0) in sampler._known

    known = DiscoveryProcess(
        20,
        lambda: pytest.fail("known process cmdline must not be read"),
        2.0,
        ppid_value=lambda: pytest.fail("known process ppid must not be read"),
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [known])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0


def test_discover_orphans_does_not_skip_reused_known_pid_before_marker_read(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    old_child = FakeProcess(20, 2.0)
    root.descendants = [old_child]
    processes = {10: root, 20: old_child}
    sampler = fake_sampler(module, processes, root=10, marker=marker)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    assert (20, 2.0) in sampler._known

    replacement = FakeProcess(20, 99.0)
    processes[20] = replacement
    candidate = DiscoveryProcess(20, ["Chrome", f"--user-data-dir={marker}"], 99.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])

    sampler.discover_orphans()

    result = sampler.result()
    assert candidate.cmdline_calls == 1
    assert (20, 2.0) not in sampler._known
    assert (20, 99.0) in sampler._known
    assert result["fatal_read_errors"] == 0
    assert result["pruned_known_identities"] == [{"pid": 20, "created_at": 2.0, "reason": "pid_reused"}]


def test_discover_orphans_ppid_denial_is_fatal(monkeypatch):
    module = resource_module()
    sampler = fake_sampler(module, {}, root=10, marker="/tmp/resource-owned-abcdef/runs")

    def fail_ppid():
        raise module.psutil.AccessDenied(50)

    process = DiscoveryProcess(50, ["Chrome"], 1.0, ppid_value=fail_ppid)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["read_error_details"][0]["operation"] == "ppid"


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_discover_orphans_preserves_authoritative_exit_policy(monkeypatch, exception_name):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)

    def fail_cmdline():
        raise getattr(module.psutil, exception_name)(50)

    process = DiscoveryProcess(50, fail_cmdline, lambda: pytest.fail("create_time must not run"))
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])
    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert 50 not in sampler._marker_unverified
    assert result["cleanup_unverified_processes"] == 0


def discovery_probe_sampler(module, monkeypatch, fresh_sequence, *, pids=(90,), cmdline_error=None):
    marker = "/tmp/resource-owned-abcdef/runs"
    processes = []
    for pid in pids:

        def fail_cmdline(pid=pid):
            if cmdline_error is not None:
                raise cmdline_error
            raise module.psutil.AccessDenied(pid)

        processes.append(
            DiscoveryProcess(
                pid,
                fail_cmdline,
                lambda: pytest.fail("iterator create_time must not run"),
                os.geteuid(),
            )
        )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: list(processes))
    factory_calls = []

    def process_factory(pid):
        if pid == 10:
            return FakeProcess(10, 1.0)
        factory_calls.append(pid)
        if fresh_sequence:
            value = fresh_sequence.pop(0)
            if isinstance(value, BaseException):
                raise value
            return value
        return FakeProcess(pid, 2.0)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=process_factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=marker,
    )
    return sampler, factory_calls


def test_discovery_probe_uses_fresh_identity_and_keeps_fatal(monkeypatch):
    module = resource_module()
    sampler, calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0)],
    )
    sampler.set_capture_phase("baseline")

    sampler.discover_orphans()

    result = sampler.result()
    assert calls == [90, 90]
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["cleanup_unverified_processes"] == 1
    detail = result["read_error_details"][0]
    assert detail["created_at"] is None
    probe = detail["discovery_probe"]
    assert probe["cause_tag"] == "access_denied_underlying_cause_unavailable"
    assert probe["capture_phase"] == "baseline"
    assert probe["before"]["ctime"] == 2.0
    assert probe["before"]["status"] == "running"
    assert probe["immediate"]["ctime"] == 2.0
    assert probe["immediate"]["same_identity"] is True
    assert probe["immediate"]["state"] == "same_alive"
    payload = json.dumps(result)
    assert "EINVAL" not in payload
    assert "EIO" not in payload
    assert "force permission denied" not in payload
    with pytest.raises(ValueError):
        sampler.set_capture_phase("bogus")


@pytest.mark.parametrize(
    ("after_value", "expected_state", "expected_same_identity"),
    [
        ("gone", "gone", None),
        ("reused", "reused", False),
        ("malformed", "unknown", None),
    ],
)
def test_discovery_immediate_fence_distinguishes_identity_states(
    monkeypatch, after_value, expected_state, expected_same_identity
):
    module = resource_module()
    if after_value == "gone":
        after = module.psutil.NoSuchProcess(90)
    elif after_value == "reused":
        after = FakeProcess(90, 99.0)
    else:
        after = FakeProcess(90, None)
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), after],
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    immediate = result["read_error_details"][0]["discovery_probe"]["immediate"]
    assert immediate["state"] == expected_state
    assert immediate["same_identity"] is expected_same_identity
    if after_value == "gone":
        assert immediate["ctime"] is None
        assert immediate["status"] is None
        assert immediate["running"] is False
    if after_value == "malformed":
        assert immediate["ctime"] is None
        assert immediate["error_type"] == "ValueError"


def test_discovery_malformed_running_is_unknown(monkeypatch):
    module = resource_module()
    after = FakeProcess(90, 2.0)
    after.is_running = lambda: 1
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), after],
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    immediate = result["read_error_details"][0]["discovery_probe"]["immediate"]
    assert immediate["running"] is None
    assert immediate["error_type"] == "ValueError"
    assert immediate["same_identity"] is True
    assert immediate["state"] == "unknown"


def test_discovery_wrong_factory_pid_is_unknown(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(91, 2.0), FakeProcess(90, 2.0)],
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    probe = result["read_error_details"][0]["discovery_probe"]
    assert probe["before"]["ctime"] is None
    assert probe["before"]["status"] is None
    assert probe["before"]["error_type"] == "ValueError"
    assert probe["immediate"]["same_identity"] is None
    assert probe["immediate"]["state"] == "unknown"


def test_discovery_mismatched_exit_pid_is_not_authoritative(monkeypatch):
    module = resource_module()
    after = FakeProcess(90, 2.0)

    def wrong_pid():
        raise module.psutil.NoSuchProcess(91)

    after.create_time = wrong_pid
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), after],
    )

    sampler.discover_orphans()

    result = sampler.result()
    immediate = result["read_error_details"][0]["discovery_probe"]["immediate"]
    assert immediate["ctime"] is None
    assert immediate["error_type"] == "NoSuchProcess"
    assert immediate["running"] is None
    assert immediate["same_identity"] is None
    assert immediate["state"] == "unknown"
    assert result["fatal_read_errors"] == 1


def test_discovery_authoritative_exit_stops_later_reads(monkeypatch):
    module = resource_module()
    after = FakeProcess(90, 2.0)
    after.create_time = lambda: (_ for _ in ()).throw(module.psutil.NoSuchProcess(90))
    after.status = lambda: pytest.fail("status must not run after authoritative exit")
    after.is_running = lambda: pytest.fail("running must not run after authoritative exit")
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), after],
    )

    sampler.discover_orphans()

    result = sampler.result()
    immediate = result["read_error_details"][0]["discovery_probe"]["immediate"]
    assert immediate["ctime"] is None
    assert immediate["status"] is None
    assert immediate["running"] is False
    assert immediate["error_type"] == "NoSuchProcess"
    assert immediate["state"] == "gone"
    assert result["fatal_read_errors"] == 1


@pytest.mark.parametrize(
    ("after_ctime", "expected_state", "expected_same_identity"),
    [(2.0, "unknown", True), (99.0, "reused", False)],
)
def test_discovery_status_denied_uses_only_complete_identity_proof(
    monkeypatch, after_ctime, expected_state, expected_same_identity
):
    module = resource_module()
    after = FakeProcess(90, after_ctime)

    def denied_status():
        raise module.psutil.AccessDenied(90)

    after.status = denied_status
    after.is_running = lambda: True
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), after],
    )

    sampler.discover_orphans()

    result = sampler.result()
    immediate = result["read_error_details"][0]["discovery_probe"]["immediate"]
    assert immediate["running"] is None
    assert immediate["status"] is None
    assert immediate["error_type"] == "AccessDenied"
    assert immediate["same_identity"] is expected_same_identity
    assert immediate["state"] == expected_state
    assert result["fatal_read_errors"] == 1


@pytest.mark.parametrize("invalid_status", ["", "garbage"])
def test_discovery_unsupported_status_string_is_unknown(monkeypatch, invalid_status):
    module = resource_module()
    after = FakeProcess(90, 2.0)
    after.status = lambda: invalid_status
    after.is_running = lambda: True
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), after],
    )

    sampler.discover_orphans()

    result = sampler.result()
    immediate = result["read_error_details"][0]["discovery_probe"]["immediate"]
    assert immediate["status"] is None
    assert immediate["running"] is None
    assert immediate["error_type"] == "ValueError"
    assert immediate["same_identity"] is True
    assert immediate["state"] == "unknown"
    assert result["fatal_read_errors"] == 1


def test_discovery_before_identity_denied_keeps_primary_fatal(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [module.psutil.AccessDenied(90), FakeProcess(90, 2.0)],
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    probe = result["read_error_details"][0]["discovery_probe"]
    assert probe["before"]["ctime"] is None
    assert probe["before"]["status"] is None
    assert probe["before"]["error_type"] == "AccessDenied"
    assert probe["immediate"]["same_identity"] is None
    assert probe["immediate"]["state"] == "unknown"


def test_discovery_oserror_cause_tag_and_errno_are_preserved(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0)],
        cmdline_error=OSError(0, "sysctl(KERN_PROCARGS2)"),
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["errno"] == 0
    assert detail["discovery_probe"]["cause_tag"] == "oserror"
    payload = json.dumps(result)
    assert "EINVAL" not in payload
    assert "EIO" not in payload


def test_diagnostic_probe_denied_fails_closed_under_identity_fence(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    iterator_process = DiscoveryProcess(
        90,
        ["Chrome", f"--user-data-dir={marker}"],
        3.0,
        os.geteuid(),
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [iterator_process])

    def process_factory(pid):
        if pid == 10:
            return FakeProcess(10, 1.0)
        raise module.psutil.AccessDenied(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=process_factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=marker,
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert (90, 3.0) not in sampler._known
    assert result["read_errors"] == 1
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["cleanup_unverified_processes"] == 1
    assert result["discovery_end_fences"] == []


def test_discovery_end_fence_is_linked_and_can_show_gone(monkeypatch):
    module = resource_module()
    sampler, calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
    )
    sampler.set_capture_phase("final")
    clock = iter([99.0, 100.123456789, 100.987654321])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(clock))
    sampler.discover_orphans()
    probe = sampler.result()["read_error_details"][0]["discovery_probe"]
    baseline_probe = json.loads(json.dumps(probe))

    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert calls == [90, 90, 90]
    assert len(result["discovery_end_fences"]) == 1
    fence = result["discovery_end_fences"][0]
    assert fence["probe_id"] == probe["probe_id"]
    assert fence["pid"] == 90
    assert fence["capture_phase"] == "final"
    assert fence["barrier_phase"] == "final"
    assert isinstance(fence["barrier_sample_index"], int)
    assert fence["barrier_epoch"] >= 1
    assert fence["validated_exit"] is True
    assert fence["error_pid"] == 90
    assert fence["error_pid_match"] is True
    assert fence["state"] == "gone"
    assert fence["same_identity"] is None
    assert fence["fence"]["ctime"] is None
    assert fence["fence"]["status"] is None
    assert fence["fence"]["running"] is False
    assert fence["fence"]["error_type"] == "NoSuchProcess"
    expected_elapsed = 100.987654321 - 100.123456789
    assert fence["elapsed_s"] == pytest.approx(expected_elapsed, abs=1e-12)
    assert fence["elapsed_s"] != round(expected_elapsed, 6)
    assert result["raw_fatal_read_errors"] == 1
    assert result["fatal_read_errors"] == 0
    assert len(result["discovery_lifecycle_resolutions"]) == 1
    assert result["raw_fatal_read_errors"] == result["fatal_read_errors"] + len(
        result["discovery_lifecycle_resolutions"]
    )
    assert result["discovery_end_fences_dropped"] == 0
    assert result["read_error_details"][0]["discovery_probe"] == baseline_probe
    assert result["read_error_details"][0]["resolution"] == "unknown"
    detail = result["read_error_details"][0]
    assert detail["error_pid"] == 90
    assert detail["error_pid_match"] is True
    assert detail["effective_uid"] == os.geteuid()
    disposition = result["discovery_lifecycle_resolutions"][0]
    assert disposition["effective_uid"] == os.geteuid()
    assert detail["current_effective_uid"] == os.geteuid()
    assert disposition["effective_uid"] == os.geteuid()
    assert disposition["current_effective_uid"] == os.geteuid()
    assert fence["effective_uid"] == os.geteuid()
    assert fence["current_effective_uid"] == os.geteuid()
    before = detail["discovery_probe"]["before"]
    assert before["factory_pid"] == 90
    assert before["error_pid"] is None

    sampler.record_discovery_end_fences()
    assert len(sampler.result()["discovery_end_fences"]) == 1
    assert len(sampler.result()["discovery_lifecycle_resolutions"]) == 1


def test_discovery_end_fences_are_bounded_and_results_are_immutable(monkeypatch):
    module = resource_module()
    monkeypatch.setattr(module, "MAX_DISCOVERY_END_FENCES", 2)
    sampler, _calls = discovery_probe_sampler(module, monkeypatch, [], pids=(90, 91, 92))

    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()
    first = sampler.result()

    assert len(first["discovery_end_fences"]) == 2
    assert first["discovery_end_fences_dropped"] == 1
    assert first["raw_fatal_read_errors"] == 3
    assert first["fatal_read_errors"] == 3
    assert first["discovery_lifecycle_resolutions"] == []
    detail_probe = first["read_error_details"][0]["discovery_probe"]
    end_state = first["discovery_end_fences"][0]["state"]
    assert detail_probe["immediate"]["same_identity"] is True
    assert end_state == "same_alive"
    first["read_error_details"][0]["discovery_probe"]["immediate"]["ctime"] = 999.0
    first["discovery_end_fences"][0]["state"] = "tampered"
    second = sampler.result()
    assert second["read_error_details"][0]["discovery_probe"]["immediate"]["ctime"] == 2.0
    assert second["discovery_end_fences"][0]["state"] == end_state


def test_cleanup_reports_discovery_oserror_without_escaping(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {}, root=10, marker=marker)

    def fail_iter(attrs):
        assert attrs == ["pid"]
        if False:
            yield None
        raise OSError(0, "Undefined error: 0 (originated from sysctl(KERN_PROCARGS2))")

    monkeypatch.setattr(module.psutil, "process_iter", fail_iter)
    fake_clock(monkeypatch, module)

    result = module.cleanup_owned(sampler, interval=0.05, timeout=0.1)

    assert result["verified"] is False
    assert result["unverified_processes"] == 1
    assert sampler.result()["fatal_read_errors"] >= 1


@pytest.mark.parametrize(
    ("exception_name", "expected_resolution"),
    [("NoSuchProcess", "gone"), ("ZombieProcess", "zombie")],
)
def test_authoritative_process_exit_is_expected(exception_name, expected_resolution):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=200, cpu=0.2)
    child.executable = "Google Chrome"
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})
    sampler.sample()

    def exited():
        raise getattr(module.psutil, exception_name)(20)

    child.memory_info = exited
    sampler.sample()
    result = sampler.result()

    assert result["read_errors"] == 1
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    assert result["read_error_types"] == {exception_name: 1}
    detail = result["read_error_details"][0]
    assert detail["resolution"] == expected_resolution
    assert detail["resolution_source"] == "read_exception"
    assert detail["resolution_error_type"] == exception_name
    assert result["peak_tree_rss_bytes"] == 300
    assert result["observed_browser_during_native_run"] == 1
    assert result["cpu_accounting"] == "sampled_lower_bound"


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_access_denied_after_process_exit_is_expected_by_identity_fence(exception_name):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.executable = "Google Chrome"
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler.sample()

    def denied():
        if exception_name == "NoSuchProcess":
            processes.pop(20)
        else:
            child.state = module.psutil.STATUS_ZOMBIE
        raise module.psutil.AccessDenied(20)

    child.memory_info = denied
    sampler.sample()
    result = sampler.result()

    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    detail = result["read_error_details"][0]
    assert detail["error_type"] == "AccessDenied"
    assert detail["resolution"] in {"gone", "zombie"}
    assert detail["resolution_source"] == "identity_fence"


def test_no_such_process_from_cmdline_is_authoritative_exit():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"

    def missing():
        raise module.psutil.NoSuchProcess(20)

    browser.cmdline = missing
    root.descendants = [browser]
    sampler = fake_sampler(module, {10: root, 20: browser})
    sampler.sample()

    result = sampler.result()
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "cmdline"
    assert detail["resolution"] == "gone"
    assert detail["resolution_source"] == "read_exception"


def test_authoritative_exit_with_malformed_identity_stays_fatal():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})

    sampler._note_read_error(
        module.psutil.NoSuchProcess(20),
        identity=(20, math.nan),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "identity_fence"


@pytest.mark.parametrize("error_name", ["NoSuchProcess", "ZombieProcess"])
def test_authoritative_exit_does_not_call_identity_fence(error_name):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})

    def fail(_identity, **_kwargs):
        pytest.fail("authoritative exit must not call the identity fence")

    sampler._identity_resolution = fail  # type: ignore[method-assign]
    sampler._note_read_error(
        getattr(module.psutil, error_name)(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    assert result["read_error_details"][0]["resolution_source"] == "read_exception"


@pytest.mark.parametrize(
    ("error_name", "operation"),
    [("AccessDenied", "cmdline"), ("OSError", "memory_info")],
)
def test_ambiguous_read_error_uses_identity_fence(error_name, operation):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})
    calls = []

    def fence(identity, **_kwargs):
        calls.append(identity)
        return "alive", None

    sampler._identity_resolution = fence  # type: ignore[method-assign]
    error = module.psutil.AccessDenied(20) if error_name == "AccessDenied" else OSError(0, "ambiguous")
    sampler._note_read_error(
        error,
        identity=(20, 2.0),
        operation=operation,
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    assert calls == [(20, 2.0)]
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "not_run"


def memory_task_sampler(module, second):
    root = FakeProcess(10, 1.0, rss=100)
    child = FakeProcess(20, 2.0, rss=200)
    root.descendants = [child]
    calls = []

    def memory_info():
        calls.append(None)
        if len(calls) == 1:
            raise module.psutil.AccessDenied(20)
        return second()

    child.memory_info = memory_info
    sampler = fake_sampler(module, {10: root, 20: child})
    return sampler, calls


def raise_error(error):
    def second():
        raise error

    return second


@pytest.mark.parametrize(
    ("error_name", "resolution", "verification"),
    [("NoSuchProcess", "gone", "no_such_process"), ("ZombieProcess", "zombie", "zombie_process")],
)
def test_memory_task_proof_accepts_authoritative_exit(error_name, resolution, verification):
    module = resource_module()
    sampler, calls = memory_task_sampler(module, raise_error(getattr(module.psutil, error_name)(20)))
    sampler.sample()

    result = sampler.result()
    assert len(calls) == 2
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    assert result["peak_tree_rss_bytes"] == 100
    detail = result["read_error_details"][0]
    assert detail["error_type"] == "AccessDenied"
    assert detail["resolution"] == resolution
    assert detail["resolution_source"] == "memory_task_fence"
    assert detail["memory_task_verification"] == verification


def test_memory_task_proof_success_stays_fatal():
    module = resource_module()
    sampler, calls = memory_task_sampler(module, lambda: SimpleNamespace(rss=999))
    sampler.sample()

    result = sampler.result()
    assert len(calls) == 2
    assert result["expected_exit_races"] == 0
    assert result["fatal_read_errors"] == 1
    assert result["peak_tree_rss_bytes"] == 100
    detail = result["read_error_details"][0]
    assert detail["error_type"] == "AccessDenied"
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "memory_task_fence"
    assert detail["memory_task_verification"] == "success"


def test_memory_task_proof_access_denied_then_exit_resolves_as_gone(monkeypatch):
    module = resource_module()
    calls = []

    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

    def sequence():
        calls.append(len(calls))
        if len(calls) <= 1:
            raise module.psutil.AccessDenied(20)
        raise module.psutil.NoSuchProcess(20)

    sampler, memory_calls = memory_task_sampler(module, sequence)
    monkeypatch.setattr(module, "time", Clock())
    sampler.sample()

    result = sampler.result()
    assert len(memory_calls) >= 3
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    detail = result["read_error_details"][0]
    assert detail["error_type"] == "AccessDenied"
    assert detail["resolution"] == "gone"
    assert detail["memory_task_verification"] == "no_such_process"


def test_memory_task_proof_access_denied_stays_fatal():
    module = resource_module()
    sampler, calls = memory_task_sampler(module, raise_error(module.psutil.AccessDenied(20)))
    sampler.sample()

    result = sampler.result()
    assert len(calls) >= 2
    assert result["expected_exit_races"] == 0
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "memory_task_fence"
    assert detail["memory_task_verification"] == "access_denied"


def test_memory_task_proof_oserror_stays_fatal():
    module = resource_module()
    sampler, calls = memory_task_sampler(module, raise_error(OSError(0, "ambiguous")))
    sampler.sample()

    result = sampler.result()
    assert len(calls) == 2
    assert result["expected_exit_races"] == 0
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "memory_task_fence"
    assert detail["memory_task_verification"] == "oserror"


def test_memory_task_proof_unknown_error_stays_fatal():
    module = resource_module()
    sampler, calls = memory_task_sampler(module, raise_error(RuntimeError("ambiguous")))
    sampler.sample()

    result = sampler.result()
    assert len(calls) == 2
    assert result["expected_exit_races"] == 0
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "memory_task_fence"
    assert detail["memory_task_verification"] == "unknown"


@pytest.mark.parametrize("error_name", ["NoSuchProcess", "ZombieProcess"])
def test_memory_task_proof_mismatched_pid_stays_fatal(error_name):
    module = resource_module()
    sampler, calls = memory_task_sampler(module, raise_error(getattr(module.psutil, error_name)(21)))
    sampler.sample()

    result = sampler.result()
    assert len(calls) == 2
    assert result["expected_exit_races"] == 0
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "memory_task_fence"
    assert detail["memory_task_verification"] == "pid_mismatch"


def test_memory_task_proof_pid_reuse_is_replaced():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    replacement = FakeProcess(20, 99.0)
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler._identity_resolution = lambda identity, **_kwargs: ("alive", None)  # type: ignore[method-assign]
    processes[20] = replacement

    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "replaced"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "pid_reused"


def test_memory_task_proof_malformed_time_is_fatal():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    replacement = FakeProcess(20, 2.0)
    replacement.create_time = lambda: math.nan
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler._identity_resolution = lambda identity, **_kwargs: ("alive", None)  # type: ignore[method-assign]
    processes[20] = replacement

    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "malformed_identity"


def test_memory_task_proof_skips_other_operations():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler._identity_resolution = lambda identity, **_kwargs: ("alive", None)  # type: ignore[method-assign]
    child.memory_info = lambda: pytest.fail("memory_info verification must not run for cmdline")
    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="cmdline",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "not_run"


def test_memory_task_proof_initial_pid_mismatch_skips_verification():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler._identity_resolution = lambda identity, **_kwargs: ("alive", None)  # type: ignore[method-assign]
    child.memory_info = lambda: pytest.fail("memory_info verification must not run for a mismatched PID")
    sampler._note_read_error(
        module.psutil.AccessDenied(21),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "not_run"


@pytest.mark.parametrize("error_name", ["NoSuchProcess", "ZombieProcess"])
@pytest.mark.parametrize("bad_pid", [21, None])
def test_authoritative_exit_requires_matching_pid(error_name, bad_pid):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})
    sampler.sample()

    error = getattr(module.psutil, error_name)(bad_pid)
    child.memory_info = raise_error(error)
    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "not_run"


def test_authoritative_exit_does_not_retry_memory_info():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    calls = []

    def memory_info():
        calls.append(None)
        raise module.psutil.NoSuchProcess(20)

    child.memory_info = memory_info
    sampler = fake_sampler(module, {10: root, 20: child})
    sampler.sample()

    result = sampler.result()
    assert len(calls) == 1
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution_source"] == "read_exception"
    assert detail["memory_task_verification"] == "not_run"


@pytest.mark.parametrize("kwargs", [{"resolution_source": "bad"}, {"memory_task_verification": "bad"}])
def test_note_read_error_rejects_unknown_provenance(kwargs):
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=False)

    with pytest.raises(ValueError):
        ledger.note_read_error(
            module.psutil.AccessDenied(10),
            identity=(10, 1.0),
            operation="cmdline",
            phase="native_run",
            sample_index=0,
            **kwargs,
        )


def test_short_worker_layout_stays_inside_macos_socket_budget_for_all_pilot_tasks():
    module = resource_module()
    assert (Path("/tmp") if module.os.name != "nt" else Path(module.tempfile.gettempdir())) == module.DEFAULT_WORKDIR
    root = Path("/private/tmp") / (module.SAMPLE_PREFIX + "abcdefgh")
    for task in ("wizard", "modal", "download", "tabs", "auth"):
        for arm in ("openbrowser-fast", "browser-use"):
            command = module.worker_command(root, task, arm, 0)
            workdir = Path(command[command.index("--workdir") + 1])
            assert workdir == root
            context_root = workdir / "20261125T055841Z" / f"{task}-{arm}-s0"
            socket = (
                context_root / "bu-runtime" / "bu-default.sock"
                if arm == "browser-use"
                else (context_root / "home" / ".openbrowser" / "daemon.sock")
            )
            assert len(str(socket).encode()) <= 103, (task, arm, socket)


@pytest.mark.parametrize("layout", ["direct", "nested"])
def test_service_pid_file_is_observed_in_short_run_home(layout, monkeypatch):
    module = resource_module()
    from benchmarks.interactive.adapters.base import openbrowser_pid_path, openbrowser_socket_path

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    with tempfile.TemporaryDirectory(prefix="obc-", dir="/tmp") as directory:
        marker = Path(directory).resolve() / "r-short"
        home = marker / "home" if layout == "direct" else marker / "c-abc" / "home"
        home.mkdir(parents=True)
        assert openbrowser_socket_path(home) == home / ".openbrowser" / "daemon.sock"
        pid_path = openbrowser_pid_path(home)
        pid_path.parent.mkdir()
        pid_path.write_text("73")
        worker = FakeProcess(10, 1.0)
        service = FakeProcess(73, 2.0, rss=250)
        service.environ = lambda: {"HOME": str(home)}
        processes = {10: worker, 73: service}
        sampler = module.ProcessTreeSampler(
            10,
            process_factory=lambda pid: processes[pid],
            footprint_reader=lambda pid: processes[pid].rss // 2,
            footprint_supported=True,
            ownership_marker=str(marker),
        )

        sampler.sample()

        result = sampler.result()
        assert result["service_identities"] == [{"pid": 73, "created_at": 2.0}]
        assert result["service_identity_observed"] is True
        assert result["peak_child_tree_rss_bytes"] == 250


def test_service_pid_file_uses_the_private_fallback_socket_for_long_homes(monkeypatch):
    module = resource_module()
    from benchmarks.interactive.adapters import base

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    with (
        tempfile.TemporaryDirectory(prefix="obf-", dir="/tmp") as short_root,
        tempfile.TemporaryDirectory(prefix="obl-", dir="/tmp") as long_root,
    ):
        monkeypatch.setattr(base.tempfile, "gettempdir", lambda: short_root)
        marker = Path(long_root).resolve() / ("x" * 120) / "r-long"
        home = marker / "c-abc" / "home"
        home.mkdir(parents=True)
        pid_path = base.openbrowser_pid_path(home)
        assert pid_path != home / ".openbrowser" / "daemon.pid"
        assert pid_path.parent.name == f"openbrowser-{os.geteuid()}"
        pid_path.parent.mkdir(mode=0o700)
        pid_path.write_text("73")
        worker = FakeProcess(10, 1.0)
        service = FakeProcess(73, 2.0, rss=250)
        service.environ = lambda: {"HOME": str(home)}
        processes = {10: worker, 73: service}
        sampler = module.ProcessTreeSampler(
            10,
            process_factory=lambda pid: processes[pid],
            footprint_supported=True,
            ownership_marker=str(marker),
        )

        sampler.sample()

        result = sampler.result()
        assert result["service_identities"] == [{"pid": 73, "created_at": 2.0}]
        assert result["service_identity_observed"] is True


def test_service_pid_file_rejects_untrusted_fallback_directory(monkeypatch):
    module = resource_module()
    from benchmarks.interactive.adapters import base

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    with (
        tempfile.TemporaryDirectory(prefix="obf-", dir="/tmp") as short_root,
        tempfile.TemporaryDirectory(prefix="obl-", dir="/tmp") as long_root,
    ):
        monkeypatch.setattr(base.tempfile, "gettempdir", lambda: short_root)
        marker = Path(long_root).resolve() / ("x" * 120) / "r-long"
        home = marker / "home"
        home.mkdir(parents=True)
        pid_path = base.openbrowser_pid_path(home)
        pid_path.parent.mkdir(mode=0o755)
        pid_path.write_text("73")
        processes = {10: FakeProcess(10, 1.0), 73: FakeProcess(73, 2.0)}
        sampler = module.ProcessTreeSampler(
            10,
            process_factory=lambda pid: processes[pid],
            footprint_supported=True,
            ownership_marker=str(marker),
        )

        sampler.sample()

        result = sampler.result()
        assert result["service_identity_observed"] is False
        assert result["fatal_read_errors"] == 1
        assert result["read_error_details"][0]["operation"] == "service_pid_file"
        assert result["cleanup_unverified_processes"] >= 1


def test_service_pid_file_does_not_follow_symlinks_or_escape_the_marker(monkeypatch):
    module = resource_module()
    from benchmarks.interactive.adapters.base import openbrowser_pid_path

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    with tempfile.TemporaryDirectory(prefix="obc-", dir="/tmp") as directory:
        base_root = Path(directory).resolve()
        marker = base_root / "r-short"
        home = marker / "home"
        home.mkdir(parents=True)
        pid_path = openbrowser_pid_path(home)
        pid_path.parent.mkdir()
        target = base_root / "outside.pid"
        target.write_text("73")
        pid_path.symlink_to(target)
        processes = {10: FakeProcess(10, 1.0), 73: FakeProcess(73, 2.0)}
        sampler = module.ProcessTreeSampler(
            10,
            process_factory=lambda pid: processes[pid],
            footprint_supported=True,
            ownership_marker=str(marker),
        )

        sampler.sample()
        first = sampler.result()
        assert first["service_identity_observed"] is False
        assert first["fatal_read_errors"] == 1
        assert first["read_error_details"][0]["operation"] == "service_pid_file"

        pid_path.unlink()
        outside_home = base_root / "outside-home"
        (outside_home / ".openbrowser").mkdir(parents=True)
        (outside_home / ".openbrowser" / "daemon.pid").write_text("73")
        (marker / "escaped").symlink_to(outside_home, target_is_directory=True)
        sampler.sample()
        assert sampler.result()["service_identity_observed"] is False


@pytest.mark.parametrize("payload", [b"", b"0", b"-1", b"73x", b"999999999999999999999999", b"\xd9\xa3"])
def test_service_pid_file_rejects_malformed_records(payload, monkeypatch):
    module = resource_module()
    from benchmarks.interactive.adapters.base import openbrowser_pid_path

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    with tempfile.TemporaryDirectory(prefix="obc-", dir="/tmp") as directory:
        marker = Path(directory).resolve() / "r-short"
        home = marker / "home"
        home.mkdir(parents=True)
        pid_path = openbrowser_pid_path(home)
        pid_path.parent.mkdir()
        pid_path.write_bytes(payload)
        processes = {10: FakeProcess(10, 1.0), 73: FakeProcess(73, 2.0)}
        sampler = module.ProcessTreeSampler(
            10,
            process_factory=lambda pid: processes[pid],
            footprint_supported=True,
            ownership_marker=str(marker),
        )

        sampler.sample()

        assert sampler.result()["service_identity_observed"] is False


def test_sampler_skips_cmdline_for_non_browser_processes():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"
    calls = []

    def denied():
        calls.append(True)
        raise module.psutil.AccessDenied(10)

    root.cmdline = denied
    sampler = fake_sampler(module, {10: root})

    sampler.sample()

    result = sampler.result()
    assert calls == []
    assert result["fatal_read_errors"] == 0
    assert result["sampler_method_version"] == module.SAMPLER_METHOD_VERSION == 23


def test_sampler_skips_cmdline_for_helper_and_crashpad():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"
    helper = FakeProcess(20, 2.0)
    helper.executable = "Google Chrome Helper (Aperitif)"
    crashpad = FakeProcess(30, 3.0)
    crashpad.executable = "chrome_crashpad_handler"
    helper.cmdline = lambda: pytest.fail("helper cmdline must not be read")
    crashpad.cmdline = lambda: pytest.fail("crashpad cmdline must not be read")
    root.descendants = [helper, crashpad]
    sampler = fake_sampler(module, {10: root, 20: helper, 30: crashpad})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["observed_browser_processes"] == 0


def test_sampler_caches_helper_role_across_transient_name_flip():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    helper = FakeProcess(20, 2.0)
    helper.name_value = "Google Chrome Helper (Aperitif)"
    helper.cmdline = lambda: pytest.fail("cached helper cmdline must not be read")
    root.descendants = [helper]
    sampler = fake_sampler(module, {10: root, 20: helper})

    sampler.sample()
    helper.name_value = "Google Chrome"
    sampler.sample()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["observed_browser_processes"] == 0


def test_sampler_caches_main_role_across_transient_cmdline_denial():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"
    browser.cmdline = lambda: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    root.descendants = [browser]
    sampler = fake_sampler(module, {10: root, 20: browser})

    sampler.sample()
    browser.cmdline = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20))
    sampler.sample()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["observed_browser_during_native_run"] == 1


def test_sampler_classifies_truncated_helper_with_exe_before_cmdline():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    helper = FakeProcess(20, 2.0)
    helper.name_value = "Google Chrome He"
    helper.executable = "/Applications/Google Chrome Helper.app/Contents/MacOS/Google Chrome Helper"
    helper.cmdline = lambda: pytest.fail("truncated helper cmdline must not be read")
    root.descendants = [helper]
    sampler = fake_sampler(module, {10: root, 20: helper})

    sampler.sample()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["observed_browser_processes"] == 0


def test_sampler_classifies_truncated_main_with_exe_then_cmdline():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.name_value = "Google Chrome Be"
    browser.executable = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    browser.cmdline = lambda: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    root.descendants = [browser]
    sampler = fake_sampler(module, {10: root, 20: browser})

    sampler.sample()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["observed_browser_during_native_run"] == 1


def test_sampler_exe_access_denied_on_live_identity_is_fatal():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    helper = FakeProcess(20, 2.0)
    helper.name_value = "Google Chrome He"
    helper.executable = "/Applications/Google Chrome Helper.app/Contents/MacOS/Google Chrome Helper"
    helper.exe = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20))
    helper.cmdline = lambda: pytest.fail("cmdline must not run after exe denial")
    root.descendants = [helper]
    sampler = fake_sampler(module, {10: root, 20: helper})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "exe"
    assert detail["error_type"] == "AccessDenied"
    assert detail["resolution"] == "alive"


def test_sampler_does_not_reuse_role_after_pid_reuse():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"
    browser.cmdline = lambda: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    processes = {10: root, 20: browser}
    root.descendants = [browser]
    sampler = fake_sampler(module, processes)
    sampler.sample()

    replacement = FakeProcess(20, 99.0)
    replacement.executable = "Google Chrome"
    replacement.cmdline = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20))
    processes[20] = replacement
    root.descendants = [replacement]
    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["pid"] == 20
    assert detail["created_at"] == 99.0
    assert detail["resolution"] == "alive"


def test_sampler_does_not_cache_generic_non_browser_name():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"
    root.cmdline = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(10))
    sampler = fake_sampler(module, {10: root})
    sampler.sample()

    root.name_value = "Google Chrome"
    root.executable = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["resolution"] == "alive"


def test_sampler_replaced_pid_after_access_denied_is_expected():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"
    processes = {10: root, 20: browser}
    root.descendants = [browser]
    sampler = fake_sampler(module, processes)

    replacement = FakeProcess(20, 99.0)
    replacement.executable = "Google Chrome"

    def denied():
        processes[20] = replacement
        raise module.psutil.AccessDenied(20)

    browser.cmdline = denied
    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    detail = result["read_error_details"][0]
    assert detail["error_type"] == "AccessDenied"
    assert detail["resolution"] == "replaced"
    assert detail["resolution_source"] == "identity_fence"


def test_sampler_unknown_fence_resolution_is_fatal():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"

    def denied_cmdline():
        browser.create_time = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20))
        raise module.psutil.AccessDenied(20)

    browser.cmdline = denied_cmdline
    root.descendants = [browser]
    sampler = fake_sampler(module, {10: root, 20: browser})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "cmdline"
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "identity_fence"


@pytest.mark.parametrize("pid", [True, False, 0, -1, 20.5, "20", None])
def test_identity_resolution_rejects_malformed_pid(pid: Any):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})

    resolution, error = sampler._identity_resolution((pid, 2.0))  # type: ignore[arg-type]

    assert resolution == "unknown"
    assert isinstance(error, ValueError)


@pytest.mark.parametrize(
    "created",
    [0.0, 0, -1.0, math.nan, math.inf, -math.inf, True, False, "2.0", None],
)
def test_identity_resolution_rejects_malformed_expected_create_time(created: Any):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    sampler = fake_sampler(module, {10: root, 20: child})

    resolution, error = sampler._identity_resolution((20, created))  # type: ignore[arg-type]

    assert resolution == "unknown"
    assert isinstance(error, ValueError)


@pytest.mark.parametrize(
    "created",
    [0.0, 0, -1.0, math.nan, math.inf, -math.inf, True, False, "2.0", None],
)
def test_identity_resolution_rejects_malformed_current_create_time(created: Any):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.create_time = lambda: created
    sampler = fake_sampler(module, {10: root, 20: child})

    resolution, error = sampler._identity_resolution((20, 2.0))

    assert resolution == "unknown"
    assert isinstance(error, ValueError)


@pytest.mark.parametrize(
    "created",
    [0.0, 0, -1.0, math.nan, math.inf, -math.inf, True, False, "2.0", None],
)
def test_sampler_malformed_current_create_time_is_fatal(created: Any):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]

    def denied():
        child.create_time = lambda: created
        raise module.psutil.AccessDenied(20)

    child.memory_info = denied
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["resolution_error_type"] == "ValueError"


def test_sampler_child_identity_failure_keeps_sentinel_unknown():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.create_time = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20))
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["resolution_error_type"] == "ValueError"


def test_child_identity_value_error_with_gone_child_is_an_expected_exit_race():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    processes = {10: root, 20: child}

    def vanished():
        processes.pop(20, None)
        raise ValueError("could not convert string to float: b''")

    child.create_time = vanished
    sampler = fake_sampler(module, processes)

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert result["unverified_processes"] == 0
    assert result["cleanup_unverified_processes"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["pid"] == 20
    assert detail["resolution"] == "gone"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["resolution_probe"]["stage"] == "identity"
    assert detail["resolution_probe"]["running"] is False
    assert (20, -1.0) not in sampler._child_identity_unverified
    assert (20, 2.0) not in sampler._known


def test_child_identity_value_error_with_zombie_child_resolves_zombie():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.state = "zombie"
    root.descendants = [child]
    calls = {"count": 0}

    def first_read_fails():
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("partial /proc stat read")
        return 2.0

    child.create_time = first_read_fails
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["resolution"] == "zombie"
    assert (20, -1.0) not in sampler._child_identity_unverified


def test_child_identity_value_error_with_live_child_probe_latches():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    calls = {"count": 0}

    def first_read_fails():
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("partial /proc stat read")
        return 2.0

    child.create_time = first_read_fails
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["resolution"] == "unknown"
    assert (20, -1.0) in sampler._child_identity_unverified


def test_child_identity_value_error_with_inconclusive_probe_latches():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    child.create_time = lambda: (_ for _ in ()).throw(ValueError("partial /proc stat read"))
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["resolution"] == "unknown"
    assert (20, -1.0) in sampler._child_identity_unverified


def _write_proc_stat(root: Path, pid: int, state: bytes, *, comm: bytes = b"chrome") -> None:
    directory = root / str(pid)
    directory.mkdir(parents=True, exist_ok=True)
    remainder = b"1 " * 30
    (directory / "stat").write_bytes(str(pid).encode() + b" (" + comm + b") " + state + b" " + remainder + b"\n")


def _proc_value_error_factory(module, root):
    def factory(pid):
        if pid == 10:
            return root
        if pid == 20:
            raise ValueError("could not convert string to float: b''")
        raise module.psutil.NoSuchProcess(pid)

    return factory


def _proc_value_error_sampler(module, monkeypatch, procfs_root: Path, child_state: bytes | None):
    delegate = module._raw_proc_exit_state
    monkeypatch.setattr(
        module,
        "_raw_proc_exit_state",
        lambda pid, **kwargs: delegate(pid, procfs_path=str(procfs_root)),
    )
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.create_time = lambda: (_ for _ in ()).throw(ValueError("could not convert string to float: b''"))
    root.descendants = [child]
    if child_state is not None:
        _write_proc_stat(procfs_root, 20, child_state)
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=_proc_value_error_factory(module, root),
        footprint_reader=None,
        footprint_supported=False,
    )
    return sampler


@pytest.mark.parametrize(
    ("state", "expected"),
    [(b"Z", "zombie"), (b"X", "gone"), (b"x", "gone"), (b"R", "alive"), (b"S", "alive")],
)
def test_raw_proc_exit_state_only_proves_exit_states(tmp_path, state, expected):
    module = resource_module()
    _write_proc_stat(tmp_path, 20, state, comm=b"chrome ) helper")

    assert module._raw_proc_exit_state(20, procfs_path=str(tmp_path)) == expected


def test_raw_proc_exit_state_fails_closed_on_missing_procfs_malformed_and_oversized(tmp_path):
    module = resource_module()
    missing = tmp_path / "missing"
    malformed = tmp_path / "malformed"
    (malformed / "20").mkdir(parents=True)
    (malformed / "20" / "stat").write_bytes(b"20 (chrome) S")
    wrong_pid = tmp_path / "wrong"
    (wrong_pid / "20").mkdir(parents=True)
    (wrong_pid / "20" / "stat").write_bytes(b"21 (chrome) Z " + b"1 " * 30)
    oversized = tmp_path / "oversized"
    (oversized / "20").mkdir(parents=True)
    (oversized / "20" / "stat").write_bytes(b"20 (chrome) Z " + b"1 " * 5000)

    assert module._raw_proc_exit_state(20, procfs_path=str(missing)) is None
    assert module._raw_proc_exit_state(20, procfs_path=str(malformed)) is None
    assert module._raw_proc_exit_state(20, procfs_path=str(wrong_pid)) is None
    assert module._raw_proc_exit_state(20, procfs_path=str(oversized)) is None


def test_child_identity_factory_value_error_with_raw_proc_gone_reconciles(monkeypatch, tmp_path):
    module = resource_module()
    sampler = _proc_value_error_sampler(module, monkeypatch, tmp_path, None)

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert result["unverified_processes"] == 0
    assert result["cleanup_unverified_processes"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["resolution"] == "gone"
    assert detail["resolution_probe"]["running"] is False
    assert detail["resolution_probe"]["error_type"] == "ValueError"
    assert (20, -1.0) not in sampler._child_identity_unverified


def test_child_identity_factory_value_error_with_raw_proc_zombie_reconciles(monkeypatch, tmp_path):
    module = resource_module()
    sampler = _proc_value_error_sampler(module, monkeypatch, tmp_path, b"Z")

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["resolution"] == "zombie"
    assert detail["resolution_probe"]["status"] == "zombie"
    assert detail["resolution_probe"]["running"] is False
    assert (20, -1.0) not in sampler._child_identity_unverified


def test_child_identity_factory_value_error_with_live_raw_proc_latches(monkeypatch, tmp_path):
    module = resource_module()
    sampler = _proc_value_error_sampler(module, monkeypatch, tmp_path, b"S")

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "unknown"
    assert (20, -1.0) in sampler._child_identity_unverified


def test_identity_resolution_factory_value_error_uses_raw_proc_exit(monkeypatch, tmp_path):
    module = resource_module()
    sampler = _proc_value_error_sampler(module, monkeypatch, tmp_path, b"Z")

    resolution, error = sampler._identity_resolution((20, 2.0))

    assert resolution == "zombie"
    assert error is not None
    assert isinstance(error, ValueError)


def test_browser_cmdline_failure_is_fatal_and_unverified():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"

    def denied():
        raise module.psutil.AccessDenied(20)

    browser.cmdline = denied
    root.descendants = [browser]
    sampler = fake_sampler(module, {10: root, 20: browser})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    assert result["unverified_processes"] == 1
    detail = result["read_error_details"][0]
    assert detail["pid"] == 20
    assert detail["created_at"] == 2.0
    assert detail["operation"] == "cmdline"
    assert detail["phase"] == "native_run"
    assert detail["error_type"] == "AccessDenied"
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "identity_fence"
    assert "error" not in detail
    assert detail["errno"] is None
    assert result["cleanup_unverified_processes"] == 0


def test_required_read_failure_records_operation_and_unverified():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"

    def denied():
        raise module.psutil.AccessDenied(10)

    root.memory_info = denied
    sampler = fake_sampler(module, {10: root})

    sampler.sample()

    result = sampler.result()
    assert result["peak_tree_rss_bytes"] is None
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "memory_info"
    assert detail["pid"] == 10
    assert detail["created_at"] == 1.0
    assert detail["resolution"] == "alive"
    assert detail["resolution_source"] == "memory_task_fence"
    assert detail["memory_task_verification"] == "access_denied"


def test_live_process_lookup_failure_records_operation():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"

    def denied():
        raise module.psutil.AccessDenied(10)

    root.is_running = denied
    sampler = fake_sampler(module, {10: root})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "is_running"
    assert detail["pid"] == 10
    assert detail["created_at"] == 1.0
    assert detail["resolution"] == "unknown"
    assert detail["resolution_source"] == "identity_fence"


def test_read_error_details_are_bounded():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=False)

    for index in range(module.MAX_READ_ERROR_DETAILS + 5):
        ledger.note_read_error(
            module.psutil.AccessDenied(10),
            identity=(10, 1.0),
            operation="cmdline",
            phase="native_run",
            sample_index=index,
        )

    result = ledger.result()
    assert result["read_error_details"][0]["resolution_source"] == "identity_fence"
    assert len(result["read_error_details"]) == module.MAX_READ_ERROR_DETAILS
    assert result["read_error_details_truncated"] == 5
    assert result["fatal_read_errors"] == module.MAX_READ_ERROR_DETAILS + 5


def test_fatal_access_denied_is_not_reclassified_after_exit():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"

    def denied():
        raise module.psutil.AccessDenied(20)

    browser.cmdline = denied
    root.descendants = [browser]
    processes = {10: root, 20: browser}
    sampler = fake_sampler(module, processes)

    sampler.sample()
    first = sampler.result()
    processes.pop(10)
    processes.pop(20)
    second = sampler.result()

    assert first["fatal_read_errors"] == second["fatal_read_errors"] == 1
    assert second["cleanup_unverified_processes"] == 0
    assert second["expected_exit_races"] == 0
    assert second["unverified_processes"] == 1
    assert second["read_error_details"][0]["operation"] == "cmdline"
    assert second["read_error_details"][0]["resolution"] == "alive"
    assert second["read_error_details"][0]["resolution_source"] == "identity_fence"


def test_lane_writes_strict_terminal_metadata(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "results.jsonl"

    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {
            "verified": True,
            "entry_sha256": "entry",
            "actual_app_digest": "app",
            "expected_app_digest": "app",
            "dist_version": "v",
        },
    )

    def run_sample(task, arm, sample, **kwargs):
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": {
                "verified": True,
                "remaining": [],
                "unverified_processes": 0,
                "errors": [],
            },
            "worker_timed_out": False,
        }

    monkeypatch.setattr(module, "run_sample", run_sample)

    module.run_lane(["a", "b"], ["tabs"], 2, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=10)
    raw = [json.loads(line) for line in output.read_text().splitlines()]

    assert raw[0]["expected_observations"] == 4
    assert raw[-1]["sampler_method_version"] == 23
    assert raw[-1]["expected_observations"] == 4
    assert raw[-1]["observations"] == 4
    assert raw[-1]["valid"] is True
    assert raw[-1]["terminal"] is True
    assert raw[-1]["cleanup_verified"] is True
    assert raw[-1]["fixture_errors"] == []
    assert raw[-1]["failures"] == 0


def test_oserror_errno_is_closed_and_recorded():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"

    def denied():
        raise OSError(0, "Undefined error: 0 (originated from sysctl(KERN_PROCARGS2))")

    root.memory_info = denied
    sampler = fake_sampler(module, {10: root})

    sampler.sample()

    detail = sampler.result()["read_error_details"][0]
    assert detail["error_type"] == "OSError"
    assert detail["errno"] == 0
    assert "error" not in detail


def test_cleanup_verifies_after_fatal_read_identity_is_gone():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.executable = "python3.12"
    browser = FakeProcess(20, 2.0)
    browser.executable = "Google Chrome"

    def denied():
        raise module.psutil.AccessDenied(20)

    browser.cmdline = denied
    root.descendants = [browser]
    processes = {10: root, 20: browser}
    sampler = fake_sampler(module, processes)

    sampler.sample()
    processes.pop(10)
    processes.pop(20)
    cleanup = module.cleanup_owned(sampler, interval=0.1, timeout=1.0)
    resources = sampler.result()

    assert resources["fatal_read_errors"] == 1
    assert resources["unverified_processes"] == 1
    assert resources["cleanup_unverified_processes"] == 0
    assert cleanup["verified"] is True
    assert cleanup["unverified_processes"] == 0
    assert module.observation_ok(resources, cleanup) is False


def test_observation_ok_rejects_fatal_read_even_with_verified_cleanup():
    module = resource_module()
    resources = valid_resource_observation(module, fatal_read_errors=1)

    assert module.observation_ok(resources, {"verified": True}) is False
    assert module.observation_ok({**resources, "fatal_read_errors": 0}, {"verified": True}) is True


def test_observation_ok_requires_browser_by_default_and_accepts_zero_only_when_exempt():
    module = resource_module()
    no_browser = valid_resource_observation(module, observed_browser_during_native_run=0)
    with_browser = valid_resource_observation(module, observed_browser_during_native_run=1)

    assert module.observation_ok(no_browser, {"verified": True}) is False
    assert module.observation_ok(no_browser, {"verified": True}, require_browser=False) is True
    assert module.observation_ok(with_browser, {"verified": True}, require_browser=False) is False


def test_observation_ok_rejects_unreconciled_children_exit_with_verified_cleanup():
    module = resource_module()
    resources = valid_resource_observation(module, children_exit_races=1, children_exit_unreconciled=1)

    assert module.observation_ok(resources, {"verified": True}) is False
    assert (
        module.observation_ok(
            {**resources, "children_exit_reconciled": 1, "children_exit_unreconciled": 0},
            {"verified": True},
        )
        is True
    )


def test_children_value_error_with_gone_parent_is_an_expected_exit_race():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    processes = {10: root}

    def children(recursive=True):
        processes.pop(10)
        raise ValueError("children result is malformed")

    root.children = children
    sampler = fake_sampler(module, processes)

    live = sampler.live_processes()

    assert live == {}
    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert result["read_error_details"][0]["operation"] == "children"
    assert result["read_error_details"][0]["resolution"] == "gone"
    assert result["children_exit_races"] == 1
    assert result["children_exit_unreconciled"] == 1
    assert (10, 1.0) not in sampler._child_identity_unverified


def test_children_value_error_with_live_parent_latches():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    processes = {10: root}
    root.children = lambda recursive=True: (_ for _ in ()).throw(ValueError("children result is malformed"))
    sampler = fake_sampler(module, processes)

    sampler.live_processes()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["children_exit_races"] == 0
    assert result["children_exit_unreconciled"] == 0
    assert (10, 1.0) in sampler._child_identity_unverified


def test_sample_defers_children_exit_race_reconciliation_until_measured(tmp_path, monkeypatch):
    module = resource_module()
    marker = str(tmp_path / "owned-run")
    root = FakeProcess(10, 1.0)
    orphan = FakeProcess(60, 10.0, rss=1_000_000)
    orphan.executable = "Google Chrome"
    unrelated = FakeProcess(61, 2.0)
    processes = {10: root, 60: orphan, 61: unrelated}
    visible = {"items": []}

    def children(recursive=True):
        processes.pop(10, None)
        visible["items"] = [
            DiscoveryProcess(60, ["Chrome", f"--user-data-dir={marker}"], created_at=10.0, ppid_value=1),
            DiscoveryProcess(61, ["python", "--unrelated"], created_at=2.0, ppid_value=1),
        ]
        raise module.psutil.NoSuchProcess(10)

    root.children = children
    sampler = fake_sampler(module, processes, marker=marker)
    fake_clock(monkeypatch, module)
    calls = {"count": 0}
    original = module.ProcessTreeSampler.discover_orphans

    def spy(self):
        calls["count"] += 1
        return original(self)

    monkeypatch.setattr(module.ProcessTreeSampler, "discover_orphans", spy)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: list(visible["items"]))

    sampler.sample()

    first = sampler.result()
    assert calls["count"] == 1
    assert (60, 10.0) not in sampler._known
    assert first["children_exit_races"] == 1
    assert first["children_exit_reconciled"] == 0
    assert first["children_exit_unreconciled"] == 1
    assert first["cleanup_unverified_processes"] == 1
    assert module.observation_ok(first, {"verified": True}) is False

    sampler.sample()

    second = sampler.result()
    assert calls["count"] == 2
    assert (60, 10.0) in sampler._known
    assert second["children_exit_races"] == 1
    assert second["children_exit_reconciled"] == 1
    assert second["children_exit_unreconciled"] == 0
    assert second["cleanup_unverified_processes"] == 0
    assert second["observed_child_processes"] == 1
    assert second["peak_tree_rss_bytes"] == 1_000_000
    assert module.observation_ok(second, {"verified": True}) is True


def test_sample_discovers_and_measures_mid_run_marked_orphan(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0, rss=100)
    orphan = FakeProcess(30, 3.0, rss=1_000_000)
    orphan.executable = "Google Chrome"
    processes = {10: root}
    visible = {"items": []}
    sampler = fake_sampler(module, processes, root=10, marker=marker)
    clock = fake_clock(monkeypatch, module)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: list(visible["items"]))

    sampler.sample()
    assert sampler.result()["peak_tree_rss_bytes"] == 100

    processes[30] = orphan
    visible["items"] = [DiscoveryProcess(30, ["Chrome", f"--user-data-dir={marker}"], created_at=3.0, ppid_value=1)]
    clock[0] += module._DISCOVERY_CADENCE_SECONDS
    sampler.sample()

    result = sampler.result()
    assert (30, 3.0) in sampler._known
    assert result["peak_tree_rss_bytes"] == 1_000_100
    assert result["observed_browser_during_native_run"] == 1
    assert result["children_exit_unreconciled"] == 0
    assert result["fatal_read_errors"] == 0
    orphan_reading = next(item for item in result["processes"] if item["pid"] == 30)
    assert orphan_reading["observed_during_native_run"] is True
    assert module.observation_ok(result, {"verified": True}) is True


def test_final_sample_discovers_and_measures_marked_orphan_before_ledger(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0, rss=100)
    orphan = FakeProcess(30, 3.0, rss=2_000_000)
    orphan.executable = "Google Chrome"
    processes = {10: root}
    visible = {"items": []}
    sampler = fake_sampler(module, processes, root=10, marker=marker)
    fake_clock(monkeypatch, module)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: list(visible["items"]))

    sampler.sample()
    processes[30] = orphan
    visible["items"] = [DiscoveryProcess(30, ["Chrome", f"--user-data-dir={marker}"], created_at=3.0, ppid_value=1)]
    sampler.sample(phase="final")

    result = sampler.result()
    assert result["samples"] == 2
    assert (30, 3.0) in sampler._known
    assert result["peak_tree_rss_bytes"] == 2_000_100
    orphan_reading = next(item for item in result["processes"] if item["pid"] == 30)
    assert orphan_reading["observed_during_native_run"] is False
    assert result["fatal_read_errors"] == 0


def test_sample_discovery_cadence_and_phase_overrides(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root}, root=10, marker=marker)
    clock = fake_clock(monkeypatch, module)
    calls = {"count": 0}

    def process_iter(attrs):
        calls["count"] += 1
        return []

    monkeypatch.setattr(module.psutil, "process_iter", process_iter)

    assert sampler._sample_discovery_due(phase="native_run") is True
    sampler.sample(phase="native_run")
    assert calls["count"] == 1
    clock[0] += module._DISCOVERY_CADENCE_SECONDS / 2
    sampler.sample(phase="native_run")
    assert calls["count"] == 1
    clock[0] += module._DISCOVERY_CADENCE_SECONDS / 2
    sampler.sample(phase="native_run")
    assert calls["count"] == 2
    sampler.sample(phase="final")
    assert calls["count"] == 3
    sampler.sample(phase="cleanup")
    assert calls["count"] == 4
    sampler._children_exit_races = 1
    clock[0] += 0.000001
    sampler.sample(phase="native_run")
    assert calls["count"] == 5


@pytest.mark.parametrize("changed_key", ["backend_entry_sha", "native_manifest_sha", "native_source_digest", "target"])
def test_lane_rejects_any_native_binding_change(monkeypatch, tmp_path, changed_key):
    module = resource_module()
    before = {
        "verified": True,
        "entry_sha256": "entry",
        "actual_app_digest": "app",
        "expected_app_digest": "app",
        "dist_version": "v",
        changed_key: "before",
    }
    after = {**before, changed_key: "after"}
    bindings = iter([before, after])
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(module, "binding_snapshot", lambda arms: next(bindings))
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})
    monkeypatch.setattr(
        module,
        "run_sample",
        lambda task, arm, sample, **kw: {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
            "worker_timed_out": False,
            "resources": {"peak_tree_rss_bytes": 100},
        },
    )
    output = tmp_path / "native-drift.jsonl"
    rows = module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1)
    end = json.loads(output.read_text().splitlines()[-1])
    assert end["binding_unchanged"] is False
    assert end["provenance_verified"] is False
    assert rows[0]["provenance_verified"] is False


# ---------------------------------------------------------------------------
# Warmup observation retention and fail-closed cleanup gate
# ---------------------------------------------------------------------------


def test_warmup_cleanup_failure_aborts_lane_and_appears_in_terminal_metadata(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "warmup-failure.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        calls.append(sample)
        if sample < 1000:
            pytest.fail("scored sample must not run after a warmup cleanup failure")
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": {
                "verified": False,
                "remaining": [{"pid": 1, "created_at": 1.0}],
                "unverified_processes": 0,
                "errors": ["leftover"],
            },
            "worker_timed_out": False,
        }

    monkeypatch.setattr(module, "run_sample", run_sample)
    records = module.run_lane(
        ["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1
    )
    raw = [json.loads(line) for line in output.read_text().splitlines()]
    terminal = raw[-1]

    assert records == []
    assert calls == [1000]
    assert any(row.get("record_type") == "warmup" and row.get("sample") == 1000 for row in raw)
    assert terminal["aborted"] is True
    assert terminal["abort_reason"] == "cleanup_unverified"
    assert terminal["cleanup_verified"] is False
    assert terminal["valid"] is False
    assert terminal["warmup_observations"] == 1
    assert terminal["expected_warmup_observations"] == 1
    assert terminal["warmup_cleanup_verified"] is False
    assert len(terminal["warmup_failures"]) == 1
    assert terminal["warmup_failures"][0]["cleanup_verified"] is False
    assert terminal["warmup_failures"][0]["cleanup_errors"] == ["leftover"]


def test_warmup_success_is_kept_and_allows_a_valid_lane(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "warmup-success.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        calls.append(sample)
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
            "worker_timed_out": False,
        }

    monkeypatch.setattr(module, "run_sample", run_sample)
    records = module.run_lane(
        ["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1
    )
    raw = [json.loads(line) for line in output.read_text().splitlines()]
    terminal = raw[-1]

    assert calls == [1000, 0]
    assert len(records) == 1
    assert terminal["valid"] is True
    assert terminal["cleanup_verified"] is True
    assert terminal["warmup_observations"] == 1
    assert terminal["warmup_cleanup_verified"] is True
    assert terminal["warmup_failures"] == []
    warmup_rows = [row for row in raw if row.get("record_type") == "warmup"]
    assert len(warmup_rows) == 1
    assert warmup_rows[0]["sample"] == 1000
    assert warmup_rows[0]["provenance_verified"] is True


def test_warmup_missing_cleanup_is_treated_as_failure_and_aborts(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "warmup-missing-cleanup.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        calls.append(sample)
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "resources": {"peak_tree_rss_bytes": 100},
        }

    monkeypatch.setattr(module, "run_sample", run_sample)
    module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1)
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert calls == [1000]
    assert terminal["aborted"] is True
    assert terminal["abort_reason"] == "cleanup_unverified"
    assert terminal["valid"] is False
    assert terminal["warmup_cleanup_verified"] is False
    assert terminal["warmup_failures"][0]["cleanup_verified"] is False


def test_warmup_exception_is_recorded_and_aborts(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "warmup-exception.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        calls.append(sample)
        raise RuntimeError("warmup supervision failed")

    monkeypatch.setattr(module, "run_sample", run_sample)
    module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1)
    terminal = json.loads(output.read_text().splitlines()[-1])
    assert calls == [1000]
    assert terminal["aborted"] is True
    assert terminal["valid"] is False
    assert terminal["warmup_cleanup_verified"] is False
    assert terminal["warmup_failures"][0]["error"] == "Warmup observation failed: RuntimeError"


def test_warmup_spawn_failure_aborts_lane_before_scored_samples(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "warmup-spawn.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})
    monkeypatch.setattr(
        module.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("worker interpreter missing")),
    )
    original_run_sample = module.run_sample

    def tracked_run_sample(task, arm, sample, **kwargs):
        calls.append(sample)
        return original_run_sample(task, arm, sample, **kwargs)

    monkeypatch.setattr(module, "run_sample", tracked_run_sample)

    module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1)
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert calls == [1000]
    assert terminal["aborted"] is True
    assert terminal["abort_reason"] == "cleanup_unverified"
    assert terminal["valid"] is False
    assert terminal["warmup_observations"] == 1
    assert terminal["observations"] == 0


def test_run_lane_rejects_negative_warmups_before_writing_output(tmp_path):
    module = resource_module()
    output = tmp_path / "negative-warmups.jsonl"
    with pytest.raises(ValueError, match="warmups"):
        module.run_lane(
            ["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=-1
        )
    assert not output.exists()


@pytest.mark.parametrize("option,value", [("--warmups", "-1")])
def test_cli_rejects_negative_warmups_before_starting_any_worker(monkeypatch, tmp_path, capsys, option, value):
    module = resource_module()
    monkeypatch.setattr(
        module.sys,
        "argv",
        ["resources", "--arms", "browser-use", "--output", str(tmp_path / "raw.jsonl"), option + "=" + value],
    )
    monkeypatch.setattr(
        module, "run_lane", lambda *args, **kwargs: pytest.fail("Invalid warmups reached the worker lane")
    )

    with pytest.raises(SystemExit) as error:
        module.main()

    assert error.value.code == 2
    assert "nonnegative warmups" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["unverified", "remaining", "errors", "timeout"])
def test_warmup_terminal_failure_uses_full_cleanup_gate(monkeypatch, tmp_path, mode):
    module = resource_module()
    output = tmp_path / f"warmup-terminal-{mode}.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        calls.append(sample)
        cleanup = {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []}
        record = {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": cleanup,
            "worker_timed_out": False,
        }
        if mode == "unverified":
            cleanup["unverified_processes"] = 1
        elif mode == "remaining":
            cleanup["remaining"] = [{"pid": 1, "created_at": 1.0}]
        elif mode == "errors":
            cleanup["errors"] = ["leftover"]
        else:
            record["worker_timed_out"] = True
        return record

    monkeypatch.setattr(module, "run_sample", run_sample)
    module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1)
    raw = [json.loads(line) for line in output.read_text().splitlines()]
    terminal = raw[-1]

    assert calls == [1000]
    assert terminal["aborted"] is True
    assert terminal["valid"] is False
    assert terminal["warmup_cleanup_verified"] is False
    assert terminal["warmup_failures"][0]["cleanup_verified"] is False


def test_warmup_records_cover_every_arm_task_cell_before_scored_samples(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "warmup-grid.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {arm: {"version": f"v-{arm}"} for arm in arms})

    def run_sample(task, arm, sample, **kwargs):
        calls.append((task, arm, sample))
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
            "worker_timed_out": False,
        }

    monkeypatch.setattr(module, "run_sample", run_sample)
    module.run_lane(
        ["a", "b"], ["tabs", "modal"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1
    )
    raw = [json.loads(line) for line in output.read_text().splitlines()]
    warmups = [row for row in raw if row.get("record_type") == "warmup"]
    samples = [row for row in raw if row.get("record_type") == "sample"]
    terminal = raw[-1]

    assert len(warmups) == 4
    assert len(samples) == 4
    assert {(row["task"], row["arm"]) for row in warmups} == {
        ("tabs", "a"),
        ("tabs", "b"),
        ("modal", "a"),
        ("modal", "b"),
    }
    assert all(row["sample"] == 1000 and row["warmup"] == 1 for row in warmups)
    assert all(row["binary_version"] == f"v-{row['arm']}" for row in warmups)
    assert terminal["warmup_observations"] == 4
    assert terminal["expected_warmup_observations"] == 4
    assert terminal["valid"] is True
    assert calls[:4] == [(row["task"], row["arm"], 1000) for row in warmups]
    assert all(sample == 0 for _task, _arm, sample in calls[4:])


# ---------------------------------------------------------------------------
# Sampler 7: end-fenced discovery dispositions
# ---------------------------------------------------------------------------


def test_sampler7_end_gone_records_effective_disposition(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert module.SAMPLER_METHOD_VERSION == 23
    assert result["sampler_method_version"] == 23
    assert result["raw_fatal_read_errors"] == 1
    assert result["fatal_read_errors"] == 0
    assert result["fatal_read_identities"] == []
    assert result["raw_fatal_read_identities"] == [{"pid": 90, "created_at": None}]
    assert len(result["discovery_lifecycle_resolutions"]) == 1
    disposition = result["discovery_lifecycle_resolutions"][0]
    assert disposition["probe_id"] == 1
    assert disposition["barrier_phase"] == "final"
    assert disposition["failure_phase"] == "final"
    assert disposition["validated_exit"] is True
    assert disposition["error_pid"] == 90
    assert disposition["error_pid_match"] is True
    fence = result["discovery_end_fences"][0]
    assert fence["barrier_phase"] == "final"
    assert isinstance(fence["barrier_sample_index"], int)
    assert fence["barrier_epoch"] >= 1
    assert fence["validated_exit"] is True
    assert fence["error_pid"] == 90
    assert fence["error_pid_match"] is True
    assert disposition["effective_uid"] == os.geteuid()
    assert disposition["current_effective_uid"] == os.geteuid()
    assert fence["effective_uid"] == os.geteuid()
    assert fence["current_effective_uid"] == os.geteuid()
    detail = result["read_error_details"][0]
    assert detail["effective_uid"] == os.geteuid()
    assert detail["current_effective_uid"] == os.geteuid()
    assert result["unverified_processes"] == 0
    assert detail["resolution"] == "unknown"


def test_sampler7_resolves_oserror_without_error_pid(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
        cmdline_error=OSError(0, "sysctl(KERN_PROCARGS2)"),
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["raw_fatal_read_errors"] == 1
    assert result["fatal_read_errors"] == 0
    disposition = result["discovery_lifecycle_resolutions"][0]
    assert disposition["error_type"] == "OSError"
    assert disposition["error_pid"] is None
    assert disposition["error_pid_match"] is None
    assert result["read_error_details"][0]["error_pid"] is None
    assert result["read_error_details"][0]["error_pid_match"] is None


def test_sampler7_keeps_access_denied_without_pid_fatal(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
        cmdline_error=module.psutil.AccessDenied(),
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["raw_fatal_read_errors"] == 1
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []


def test_sampler7_keeps_unsupported_exception_fatal(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
        cmdline_error=TypeError("malformed command"),
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []


def test_sampler7_keeps_mismatched_exception_pid_fatal(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
        cmdline_error=module.psutil.AccessDenied(91),
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []
    assert result["read_error_details"][0]["error_pid"] == 91
    assert result["read_error_details"][0]["error_pid_match"] is False
    assert result["read_error_details"][0]["discovery_probe"]["cause_tag"].startswith("access_denied")


def test_sampler7_resolves_reused_identity(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), FakeProcess(90, 99.0)],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    disposition = result["discovery_lifecycle_resolutions"][0]
    assert disposition["resolved_state"] == "reused"
    assert disposition["validated_exit"] is True


def test_sampler7_keeps_end_alive_fatal(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), FakeProcess(90, 2.0)],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []
    assert result["discovery_end_fences"][0]["state"] == "same_alive"


def test_sampler7_keeps_end_denied_or_unknown_fatal(monkeypatch):
    module = resource_module()
    for end in (module.psutil.AccessDenied(90), FakeProcess(90, 2.0)):
        if isinstance(end, FakeProcess):
            end.status = lambda: "bogus"
        sampler, _calls = discovery_probe_sampler(
            module,
            monkeypatch,
            [FakeProcess(90, 2.0), FakeProcess(90, 2.0), end],
        )
        sampler.set_capture_phase("final")
        sampler.discover_orphans()
        sampler.record_discovery_end_fences()
        result = sampler.result()
        assert result["fatal_read_errors"] == 1
        assert result["discovery_lifecycle_resolutions"] == []


def test_sampler7_keeps_malformed_before_identity_fatal(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, None), FakeProcess(90, None), module.psutil.NoSuchProcess(90)],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []


@pytest.mark.parametrize("mutate", ["not_running", "bad_status"])
def test_sampler7_requires_live_known_before_status(monkeypatch, mutate):
    module = resource_module()
    before = FakeProcess(90, 2.0)
    immediate = FakeProcess(90, 2.0)
    if mutate == "not_running":
        before.is_running = lambda: False
        immediate.is_running = lambda: False
    else:
        before.status = lambda: "bogus"
        immediate.status = lambda: "bogus"
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [before, immediate, module.psutil.NoSuchProcess(90)],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []


def test_sampler7_requires_final_barrier(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0)],
    )
    sampler.discover_orphans()
    with pytest.raises(ValueError, match="final capture phase"):
        sampler.record_discovery_end_fences()
    assert sampler.result()["fatal_read_errors"] == 1


def test_sampler7_repeated_same_pid_events_resolve_independently(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [
            FakeProcess(90, 2.0),
            FakeProcess(90, 2.0),
            FakeProcess(90, 2.0),
            FakeProcess(90, 2.0),
            module.psutil.NoSuchProcess(90),
            module.psutil.NoSuchProcess(90),
        ],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["raw_fatal_read_errors"] == 2
    assert result["fatal_read_errors"] == 0
    assert len(result["discovery_lifecycle_resolutions"]) == 2
    assert result["fatal_read_identities"] == []
    assert result["unverified_processes"] == 0


def test_sampler7_truncated_detail_stays_unresolved(monkeypatch):
    module = resource_module()
    monkeypatch.setattr(module, "MAX_READ_ERROR_DETAILS", 1)
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [
            FakeProcess(90, 2.0),
            FakeProcess(90, 2.0),
            FakeProcess(91, 2.0),
            FakeProcess(91, 2.0),
            module.psutil.NoSuchProcess(90),
            module.psutil.NoSuchProcess(91),
        ],
        pids=(90, 91),
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["raw_fatal_read_errors"] == 2
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details_truncated"] == 1
    assert len(result["discovery_lifecycle_resolutions"]) == 1


def test_sampler7_bounded_fences_stay_unresolved(monkeypatch):
    module = resource_module()
    monkeypatch.setattr(module, "MAX_DISCOVERY_END_FENCES", 1)
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [
            FakeProcess(90, 2.0),
            FakeProcess(90, 2.0),
            FakeProcess(91, 2.0),
            FakeProcess(91, 2.0),
            module.psutil.NoSuchProcess(90),
        ],
        pids=(90, 91),
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["raw_fatal_read_errors"] == 2
    assert result["fatal_read_errors"] == 1
    assert result["discovery_end_fences_dropped"] >= 1
    assert len(result["discovery_lifecycle_resolutions"]) == 1


def test_sampler7_resolution_is_idempotent(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()
    first = sampler.result()
    sampler.record_discovery_end_fences()
    second = sampler.result()
    assert len(first["discovery_lifecycle_resolutions"]) == 1
    assert second["discovery_lifecycle_resolutions"] == first["discovery_lifecycle_resolutions"]


def test_sampler7_metric_failure_same_pid_stays_fatal():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=True)
    ledger.note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=1,
    )
    before = module._IdentityProbe(2.0, "running", True, None, None, pid=20, factory_pid=20)
    probe = {
        "probe_id": 1,
        "capture_phase": "final",
        "cause_tag": "access_denied_underlying_cause_unavailable",
        "before": before.as_dict(),
        "immediate": {**before.as_dict(), "same_identity": True, "state": "same_alive"},
    }
    ledger.note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, None),
        operation="cmdline",
        phase="orphan_discovery",
        sample_index=2,
        effective_uid=os.geteuid(),
        discovery_probe_id=1,
        discovery_probe=probe,
        resolution="unknown",
        resolution_source="discovery_scan",
    )
    proof = {"validated_exit": True}
    assert ledger.resolve_discovery_event(1, detail_index=1, proof=proof) is True
    result = ledger.result()
    assert result["raw_fatal_read_errors"] == 2
    assert result["fatal_read_errors"] == 1
    assert result["fatal_read_identities"] == [{"pid": 20, "created_at": 2.0}]


def test_sampler7_cold_finalizer_orders_phase_sample_end():
    module = resource_module()

    class Recorder:
        def __init__(self):
            self.calls = []

        def set_capture_phase(self, phase):
            self.calls.append(("phase", phase))

        def sample(self, *, phase="native_run"):
            self.calls.append(("sample", phase))

        def record_discovery_end_fences(self):
            self.calls.append(("end", None))

    sampler = Recorder()
    module.finalize_resource_capture(sampler)
    assert sampler.calls == [("phase", "final"), ("sample", "final"), ("end", None)]


def test_sampler7_observation_ok_uses_effective_count():
    module = resource_module()
    resources = valid_resource_observation(module, raw_fatal_read_errors=1)
    assert module.observation_ok(resources, {"verified": True})
    resources["fatal_read_errors"] = 1
    assert not module.observation_ok(resources, {"verified": True})


def test_sampler7_discovery_resolution_does_not_clear_same_identity_noncmdline_fatal():
    module = resource_module()
    ledger = module.ResourceLedger((10, 1.0), footprint_supported=True)
    ledger.note_read_error(
        ValueError("bad uid"),
        identity=(20, None),
        operation="uids",
        phase="orphan_discovery",
        sample_index=0,
        resolution="unknown",
        resolution_source="discovery_scan",
    )
    probe = {
        "probe_id": 1,
        "capture_phase": "final",
        "before": {"ctime": 2.0},
        "immediate": {"ctime": 2.0},
    }
    ledger.note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, None),
        operation="cmdline",
        phase="orphan_discovery",
        sample_index=1,
        effective_uid=os.geteuid(),
        discovery_probe_id=1,
        discovery_probe=probe,
        resolution="unknown",
        resolution_source="discovery_scan",
    )
    assert ledger.resolve_discovery_event(1, detail_index=1, proof={}) is True
    result = ledger.result()
    assert result["raw_fatal_read_errors"] == 2
    assert result["fatal_read_errors"] == 1
    assert result["fatal_read_identities"] == [{"pid": 20, "created_at": None}]


def test_sampler7_run_sample_calls_final_barrier_before_cleanup(monkeypatch, tmp_path):
    module = resource_module()
    events: list[tuple[str, str | None]] = []

    class Worker:
        pid = 123
        returncode = 0

        def __init__(self, command, **kwargs):
            destination = Path(command[command.index("--worker-output") + 1])
            destination.write_text(json.dumps({"task": "tabs", "arm": "a", "ok": True, "oracle_ok": True, "error": ""}))

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    class Sampler:
        def __init__(self, pid, *, ownership_marker=None):
            assert pid == 123

        def set_capture_phase(self, phase):
            events.append(("phase", phase))

        def sample(self, *, phase="native_run"):
            events.append(("sample", phase))

        def record_discovery_end_fences(self):
            events.append(("end", None))

        def discover_orphans(self):
            events.append(("discover", None))

        def live_processes(self, *, phase="native_run"):
            events.append(("live", phase))
            return {}

        def result(self):
            return {
                "peak_tree_rss_bytes": 100,
                "observed_child_processes": 1,
                "observed_browser_during_native_run": 1,
                "read_errors": 0,
                "fatal_read_errors": 0,
                "unverified_processes": 0,
                "cleanup_unverified_processes": 0,
                "sampler_method_version": module.SAMPLER_METHOD_VERSION,
                "children_exit_races": 0,
                "children_exit_reconciled": 0,
                "children_exit_unreconciled": 0,
            }

    monkeypatch.setattr(module.subprocess, "Popen", Worker)
    monkeypatch.setattr(module, "ProcessTreeSampler", Sampler)

    record = module.run_sample("tabs", "a", 0, workdir=tmp_path, interval=0.02, worker_timeout=10)

    assert record["resource_ok"] is True
    assert ("phase", "final") in events
    assert ("sample", "final") in events
    end_index = events.index(("end", None))
    cleanup_index = events.index(("live", "cleanup"))
    assert end_index < cleanup_index


def _raise_from(error):
    def raiser():
        raise error

    return raiser


@pytest.mark.parametrize("pid_value", ["90", None, True])
def test_sampler7_rejects_oserror_malformed_pid(monkeypatch, pid_value):
    module = resource_module()
    error = OSError(0, "sysctl(KERN_PROCARGS2)")
    vars(error)["pid"] = pid_value
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
        cmdline_error=error,
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []
    detail = result["read_error_details"][0]
    assert detail["error_pid_present"] is True
    assert detail["error_pid_valid"] is False
    assert detail["error_pid_match"] is False


@pytest.mark.parametrize("pid_value", ["90", None, True])
def test_sampler7_rejects_access_denied_malformed_pid(monkeypatch, pid_value):
    module = resource_module()
    error = module.psutil.AccessDenied(90)
    error.pid = pid_value
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
        cmdline_error=error,
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []
    detail = result["read_error_details"][0]
    assert detail["error_pid_present"] is True
    assert detail["error_pid_valid"] is False
    assert detail["error_pid_match"] is False


def test_sampler7_short_circuits_closing_after_first_status_error(monkeypatch):
    module = resource_module()
    calls: list[str] = []
    end = FakeProcess(90, 3.0)
    end.status = _raise_from(OSError(0, "status read failed"))

    def bad_running():
        calls.append("is_running")
        raise module.psutil.NoSuchProcess(91)

    end.is_running = bad_running
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), end],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert calls == []
    fence = result["discovery_end_fences"][0]
    assert fence["fence"]["error_type"] == "OSError"
    assert fence["fence"]["error_pid_present"] is False
    assert fence["state"] == "reused"
    assert fence["validated_exit"] is True
    assert result["fatal_read_errors"] == 0


def test_sampler7_short_circuits_after_matching_status_exception(monkeypatch):
    module = resource_module()
    calls: list[str] = []
    end = FakeProcess(90, 3.0)
    end.status = _raise_from(module.psutil.AccessDenied(90))

    def bad_running():
        calls.append("is_running")
        raise OSError(0, "later malformed read")

    bad_running.pid = "90"
    end.is_running = bad_running
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), end],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert calls == []
    fence = result["discovery_end_fences"][0]
    assert fence["fence"]["error_type"] == "AccessDenied"
    assert fence["fence"]["error_pid"] == 90
    assert fence["fence"]["error_pid_present"] is True
    assert fence["fence"]["error_pid_valid"] is True
    assert fence["fence"]["error_pid_match"] is True
    assert fence["state"] == "reused"
    assert fence["validated_exit"] is True
    assert result["fatal_read_errors"] == 0


def test_sampler7_short_circuits_after_mismatched_status_exception(monkeypatch):
    module = resource_module()
    calls: list[str] = []
    end = FakeProcess(90, 3.0)
    end.status = _raise_from(module.psutil.AccessDenied(91))

    def later_read():
        calls.append("is_running")
        return True

    end.is_running = later_read
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), end],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert calls == []
    fence = result["discovery_end_fences"][0]
    assert fence["fence"]["error_pid"] == 91
    assert fence["fence"]["error_pid_present"] is True
    assert fence["fence"]["error_pid_valid"] is True
    assert fence["fence"]["error_pid_match"] is False
    assert fence["validated_exit"] is False
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []


def test_sampler7_short_circuits_after_authoritative_status_exit(monkeypatch):
    module = resource_module()
    calls: list[str] = []
    end = FakeProcess(90, 2.0)
    end.status = _raise_from(module.psutil.NoSuchProcess(90))

    def later_read():
        calls.append("is_running")
        return True

    end.is_running = later_read
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), end],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert calls == []
    fence = result["discovery_end_fences"][0]
    assert fence["exit_signal"] == "exit_exception"
    assert fence["validated_exit"] is True
    assert fence["error_pid"] == 90
    assert result["fatal_read_errors"] == 0


@pytest.mark.parametrize(
    ("closing_pid", "new_ctime", "status"),
    [
        (91, 2.0, "zombie"),
        ("90", 2.0, "zombie"),
        (91, 99.0, "running"),
        ("90", 99.0, "running"),
    ],
)
def test_sampler7_rejects_wrong_or_malformed_closing_pid(monkeypatch, closing_pid, new_ctime, status):
    module = resource_module()
    end = FakeProcess(90, new_ctime)
    end.status = lambda: status
    if isinstance(closing_pid, str):
        error = module.psutil.AccessDenied(90)
        error.pid = closing_pid
    else:
        error = module.psutil.AccessDenied(closing_pid)
    end.is_running = _raise_from(error)
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), end],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["discovery_lifecycle_resolutions"] == []
    fence = result["discovery_end_fences"][0]
    assert fence["validated_exit"] is False
    assert fence["fence"]["error_pid_present"] is True


PROBE_KEYS = {
    "stage",
    "operation",
    "expected_pid",
    "expected_pid_present",
    "expected_pid_valid",
    "expected_ctime",
    "expected_ctime_present",
    "expected_ctime_valid",
    "factory_pid",
    "factory_pid_present",
    "factory_pid_valid",
    "factory_pid_match",
    "ctime",
    "status",
    "running",
    "error_type",
    "errno",
    "error_pid",
    "error_pid_present",
    "error_pid_valid",
    "error_pid_match",
    "resolution",
    "verification",
}


@pytest.mark.parametrize(
    ("exception_name", "resolution"),
    [("NoSuchProcess", "gone"), ("ZombieProcess", "zombie")],
)
def test_read_exception_serializes_original_error_pid_facts(exception_name, resolution):
    module = resource_module()
    sampler = fake_sampler(module, {10: FakeProcess(10, 1.0)})

    sampler._note_read_error(
        getattr(module.psutil, exception_name)(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    detail = sampler.result()["read_error_details"][0]
    assert detail["resolution"] == resolution
    assert detail["resolution_source"] == "read_exception"
    assert detail["resolution_error_type"] == exception_name
    assert detail["error_pid"] == 20
    assert detail["error_pid_present"] is True
    assert detail["error_pid_valid"] is True
    assert detail["error_pid_match"] is True
    assert detail["resolution_probe"] is None
    assert detail["memory_probe"] is None


def native_enrollment_setup(tmp_path, *, worker_created=1.0, service_created=7.3, controller_created=9.0):
    from benchmarks.interactive.adapters.native_service_readers import (
        HostReaders,
        NativeArm,
        NativeRunScope,
        NativeServiceRequest,
        capture_native_service,
    )
    from benchmarks.interactive.adapters.service_roots import ServiceIdentity

    module = resource_module()
    scope = NativeRunScope(tmp_path, tmp_path / "home", tmp_path / "config", tmp_path / "profile", "b123456789")

    class Daemon(FakeProcess):
        def environ(self):
            return {"BH_RUNTIME_DIR": str(tmp_path / "bu-runtime"), "BH_TMP_DIR": str(tmp_path / "bu-tmp")}

        def cmdline(self):
            return [self.executable, "-m", "browser_harness.daemon"]

    worker = FakeProcess(10, worker_created, rss=100, cpu=0.1)
    daemon = Daemon(73, service_created, rss=300, cpu=0.5)
    daemon.executable = "/usr/bin/python3"
    controller = FakeProcess(90, controller_created, rss=9999, cpu=90.0)
    processes = {10: worker, 73: daemon, 90: controller}

    def factory(pid):
        return processes[pid]

    controller_identity = ServiceIdentity(90, controller_created)
    request = NativeServiceRequest(NativeArm.BROWSER_USE, scope, daemon.executable)
    service = capture_native_service(
        request,
        HostReaders(read_bytes=lambda path, limit: b"73", process_factory=factory),
        controller=controller_identity,
        worker=ServiceIdentity(10, 1.0),
    )
    assert service.eligible
    return module, processes, factory, controller_identity, service


def enrolled_sampler(tmp_path, *, worker_created=1.0, service_created=7.3, controller_created=9.0):
    module, processes, factory, controller, service = native_enrollment_setup(
        tmp_path, worker_created=worker_created, service_created=service_created, controller_created=controller_created
    )
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=lambda pid: processes[pid].rss - 1,
        ownership_marker=str(tmp_path),
        controller_identity=controller,
    )
    return sampler, processes, controller, service


def test_explicit_reparented_service_contributes_native_child_cost(tmp_path, monkeypatch):
    module = resource_module()
    sampler, _, controller, service = enrolled_sampler(tmp_path)
    sampler.enroll_native_service(service, controller=controller)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    result = sampler.result()
    assert result["peak_child_tree_rss_bytes"] == 300
    assert result["observed_child_cpu_seconds"] == pytest.approx(0.5)
    assert result["peak_worker_rss_bytes"] == 100
    assert result["native_service_method_version"] == 1
    assert result["native_service_roots_observed"] is True
    assert result["native_service_roots"][0]["pid"] == 73
    assert result["native_service_roots"][0]["observed"] is True


def test_service_seen_through_ancestry_and_enrollment_counts_once(tmp_path, monkeypatch):
    module = resource_module()
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    processes[10].descendants = [processes[73]]
    sampler.enroll_native_service(service, controller=controller)
    sampler.enroll_native_service(service, controller=controller)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    result = sampler.result()
    assert result["peak_tree_rss_bytes"] == 400
    assert result["observed_processes"] == 2
    assert len(result["native_service_roots"]) == 1


def test_controller_cannot_enter_traversal_accounting_or_cleanup(tmp_path, monkeypatch):
    module = resource_module()
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    processes[10].descendants = [processes[90]]
    processes[73].descendants = [processes[90]]
    sampler.enroll_native_service(service, controller=controller)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    result = sampler.result()
    assert result["peak_tree_rss_bytes"] == 400
    assert all(item["pid"] != 90 for item in result["processes"])
    assert all(identity[0] != 90 for identity in sampler.live_processes(phase="cleanup"))
    assert result["native_controller_excluded"] is True


def test_unenrolled_sampler_never_claims_complete_native_roots(tmp_path, monkeypatch):
    module = resource_module()
    sampler, _, _, _ = enrolled_sampler(tmp_path)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    assert sampler.result()["native_service_roots_observed"] is False
    assert sampler.result()["native_service_roots"] == []


@pytest.mark.parametrize("field,value", [("created_at", 8.0), ("executable", "/other/python"), ("state", "zombie")])
def test_stale_or_changed_root_is_rejected_before_enrollment(tmp_path, field, value):
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    setattr(processes[73], field, value)
    with pytest.raises(ValueError, match="native_service"):
        sampler.enroll_native_service(service, controller=controller)
    assert sampler.result()["native_service_roots"] == []


def test_ineligible_host_proof_never_seeds_the_sampler(tmp_path):
    from dataclasses import replace

    from benchmarks.interactive.adapters.native_service_readers import ReadFailure

    sampler, _, controller, service = enrolled_sampler(tmp_path)
    invalid = replace(service, failure=ReadFailure.UNKNOWN)
    with pytest.raises(ValueError, match="native_service"):
        sampler.enroll_native_service(invalid, controller=controller)
    assert (73, 7.3) not in sampler._known


def test_invalid_worker_identity_blocks_native_enrollment(tmp_path):
    sampler, _, controller, service = enrolled_sampler(tmp_path, worker_created=0.0)
    with pytest.raises(ValueError, match="worker"):
        sampler.enroll_native_service(service, controller=controller)


def test_enrollment_public_metadata_has_no_executable_or_scope_paths(tmp_path, monkeypatch):
    module = resource_module()
    sampler, _, controller, service = enrolled_sampler(tmp_path)
    sampler.enroll_native_service(service, controller=controller)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    public = json.dumps(sampler.result()["native_service_roots"])
    assert str(tmp_path) not in public
    assert "/usr/bin" not in public
    assert "scope_digest" in public


def test_enrollment_closing_fence_uses_fresh_process_identity(tmp_path):
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    changed = []

    def factory(pid):
        process = processes[pid]
        cached_time = process.create_time()

        def executable():
            value = process.exe()
            if pid == 73 and not changed:
                changed.append(pid)
                process.created_at = 8.0
            return value

        return SimpleNamespace(
            pid=pid,
            create_time=lambda: cached_time,
            is_running=process.is_running,
            status=process.status,
            exe=executable,
        )

    sampler._process = factory
    with pytest.raises(ValueError, match="native_service"):
        sampler.enroll_native_service(service, controller=controller)
    assert sampler.result()["native_service_roots"] == []


def test_controller_marker_discovery_does_not_enroll_controller(tmp_path, monkeypatch):
    module = resource_module()
    sampler, _processes, _, _ = enrolled_sampler(tmp_path)
    candidate = DiscoveryProcess(90, ["python", str(tmp_path)], created_at=9.0)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler.discover_orphans()
    assert (90, 9.0) not in sampler._known
    assert all(identity[0] != 90 for identity in sampler.live_processes())


def test_marker_discovery_keeps_raw_large_integer_create_time(tmp_path, monkeypatch):
    module = resource_module()
    sampler, processes, _, _ = enrolled_sampler(tmp_path)
    created = 2**54 + 1
    processes[73].created_at = created
    candidate = DiscoveryProcess(73, ["python", str(tmp_path)], created_at=created)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler.discover_orphans()
    assert (73, created) in sampler._known
    assert any(pid == 73 and type(value) is int and value == created for pid, value in sampler._known)


def test_cleanup_never_signals_excluded_controller(tmp_path, monkeypatch):
    module = resource_module()
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    processes[10].descendants = [processes[73], processes[90]]
    sampler.enroll_native_service(service, controller=controller)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.sample()
    for pid in (10, 73):
        processes[pid].terminate = lambda pid=pid: setattr(processes[pid], "state", module.psutil.STATUS_ZOMBIE)
    processes[90].terminate = lambda: pytest.fail("Controller was signaled")
    result = module.cleanup_owned(sampler, interval=0.0, timeout=1.0)
    assert result["verified"] is True
    assert processes[90].state == "running"


def test_verified_controller_is_excluded_before_command_reads(tmp_path, monkeypatch):
    module = resource_module()
    sampler, _processes, _, _ = enrolled_sampler(tmp_path)

    def forbidden():
        pytest.fail("Controller command line was inspected")

    candidate = DiscoveryProcess(90, forbidden, created_at=9.0)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler.discover_orphans()
    assert sampler.result()["read_errors"] == 0
    assert (90, 9.0) not in sampler._known


@pytest.mark.parametrize("pid", [10, 73, 90])
@pytest.mark.parametrize("value", [True, None, "1.0", float("nan"), float("inf"), [], {}])
def test_native_enrollment_rejects_malformed_live_create_times(tmp_path, pid, value):
    sampler, processes, controller, service = enrolled_sampler(tmp_path, service_created=1.0, controller_created=1.0)
    processes[pid].created_at = value
    with pytest.raises(ValueError, match="native_service"):
        sampler.enroll_native_service(service, controller=controller)


@pytest.mark.parametrize("value", [None, True, 12, [], {}, "", "relative", Path("/usr/bin/python3"), "/bad\x00exe"])
def test_native_enrollment_rejects_malformed_live_executable(tmp_path, value):
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    processes[73].executable = value
    with pytest.raises(ValueError, match="native_service_executable"):
        sampler.enroll_native_service(service, controller=controller)


@pytest.mark.parametrize("value", [False, 1, None])
def test_native_enrollment_rejects_malformed_is_running(tmp_path, value):
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    processes[73].is_running = lambda: value
    with pytest.raises(ValueError, match="native_service_identity"):
        sampler.enroll_native_service(service, controller=controller)
    assert sampler.result()["native_service_roots"] == []


def test_native_enrollment_rejects_is_running_exception(tmp_path):
    module = resource_module()
    sampler, processes, controller, service = enrolled_sampler(tmp_path)

    def fail():
        raise module.psutil.AccessDenied(73)

    processes[73].is_running = fail
    with pytest.raises(ValueError, match="native_service_unavailable"):
        sampler.enroll_native_service(service, controller=controller)
    assert sampler.result()["native_service_roots"] == []


@pytest.mark.parametrize("value", [None, True, [], {}, "garbage", "stopped", "zombie", "dead"])
def test_native_enrollment_requires_a_known_live_status(tmp_path, value):
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    processes[73].state = value
    with pytest.raises(ValueError, match="native_service"):
        sampler.enroll_native_service(service, controller=controller)


@pytest.mark.parametrize(
    ("present", "expected_operation", "expected_resolution"),
    [(False, "factory", "gone"), (True, "status", "zombie")],
)
def test_identity_fence_serializes_existing_probe_without_extra_query(present, expected_operation, expected_resolution):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.state = module.psutil.STATUS_ZOMBIE if present else "running"
    calls = []

    def factory(pid):
        if pid == 10:
            return root
        calls.append(pid)
        if not present:
            raise module.psutil.NoSuchProcess(20)
        return child

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    calls.clear()

    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    detail = result["read_error_details"][0]
    probe = detail["resolution_probe"]
    assert calls == [20]
    assert result["expected_exit_races"] == 1
    assert result["fatal_read_errors"] == 0
    assert detail["resolution"] == expected_resolution
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "not_run"
    assert detail["error_pid"] == 20
    assert detail["error_pid_present"] is True
    assert detail["error_pid_valid"] is True
    assert detail["error_pid_match"] is True
    assert set(probe) == PROBE_KEYS
    assert probe["stage"] == "identity"
    assert probe["operation"] == expected_operation
    assert probe["resolution"] == expected_resolution
    assert probe["expected_pid"] == 20
    assert probe["expected_pid_valid"] is True
    assert probe["expected_ctime"] == 2.0
    assert detail["memory_probe"] is None


@pytest.mark.parametrize(
    ("second_error", "verification", "resolution"),
    [
        (None, "success", "alive"),
        ("NoSuchProcess", "no_such_process", "gone"),
        ("ZombieProcess", "zombie_process", "zombie"),
        ("AccessDenied", "access_denied", "alive"),
        ("OSError", "oserror", "alive"),
        ("RuntimeError", "unknown", "unknown"),
        ("pid_mismatch", "pid_mismatch", "alive"),
    ],
)
def test_memory_task_probes_serialize_all_existing_branches(second_error, verification, resolution):
    module = resource_module()

    def second():
        if second_error is None:
            return SimpleNamespace(rss=999)
        if second_error == "pid_mismatch":
            raise module.psutil.NoSuchProcess(21)
        error = {
            "NoSuchProcess": module.psutil.NoSuchProcess(20),
            "ZombieProcess": module.psutil.ZombieProcess(20),
            "AccessDenied": module.psutil.AccessDenied(20),
            "OSError": OSError(0, "ambiguous"),
            "RuntimeError": RuntimeError("ambiguous"),
        }[second_error]
        raise error

    sampler, calls = memory_task_sampler(module, second)
    sampler.sample()

    result = sampler.result()
    detail = result["read_error_details"][0]
    identity_probe = detail["resolution_probe"]
    memory_probe = detail["memory_probe"]
    assert len(calls) >= 2
    assert detail["error_pid"] == 20
    assert detail["error_pid_present"] is True
    assert detail["error_pid_valid"] is True
    assert detail["error_pid_match"] is True
    assert set(identity_probe) == PROBE_KEYS
    assert identity_probe["stage"] == "identity"
    assert identity_probe["resolution"] == "alive"
    assert identity_probe["factory_pid"] == 20
    assert set(memory_probe) == PROBE_KEYS
    assert memory_probe["stage"] == "memory"
    assert memory_probe["operation"] == "memory_info"
    assert memory_probe["verification"] == verification
    assert memory_probe["resolution"] == resolution
    assert memory_probe["factory_pid"] == 20
    assert detail["memory_task_verification"] == verification


@pytest.mark.parametrize(
    ("exception_name", "resolution"),
    [("NoSuchProcess", "gone"), ("ZombieProcess", "zombie")],
)
def test_memory_task_second_factory_failure_serializes_memory_probe(exception_name, resolution):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    calls = []

    def factory(pid):
        if pid == 10:
            return root
        calls.append(pid)
        if len(calls) == 1:
            return child
        raise getattr(module.psutil, exception_name)(20)

    child.memory_info = lambda: pytest.fail("memory_info must not be called after the second factory failure")
    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    calls.clear()

    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    detail = result["read_error_details"][0]
    identity_probe = detail["resolution_probe"]
    memory_probe = detail["memory_probe"]
    assert calls == [20, 20]
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert detail["resolution"] == resolution
    assert detail["resolution_source"] == "identity_fence"
    expected_verification = "no_such_process" if exception_name == "NoSuchProcess" else "zombie_process"
    assert detail["memory_task_verification"] == expected_verification
    assert identity_probe["stage"] == "identity"
    assert identity_probe["resolution"] == "alive"
    assert memory_probe["stage"] == "memory"
    assert memory_probe["operation"] == "factory"
    assert memory_probe["resolution"] == resolution
    assert memory_probe["factory_pid_present"] is False
    assert memory_probe["error_type"] == exception_name
    assert memory_probe["error_pid"] == 20
    assert memory_probe["error_pid_present"] is True
    assert memory_probe["error_pid_valid"] is True
    assert memory_probe["error_pid_match"] is True


def test_factory_pid_mismatch_is_recorded_without_extra_query():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    wrong = FakeProcess(21, 2.0)
    calls = []

    def factory(pid):
        if pid == 10:
            return root
        calls.append(pid)
        return wrong

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    calls.clear()

    sampler._note_read_error(
        OSError(0, "ambiguous"),
        identity=(20, 2.0),
        operation="cmdline",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    detail = result["read_error_details"][0]
    probe = detail["resolution_probe"]
    assert calls == [20]
    assert result["fatal_read_errors"] == 1
    assert detail["resolution_source"] == "identity_fence"
    assert probe["factory_pid"] == 21
    assert probe["factory_pid_present"] is True
    assert probe["factory_pid_valid"] is True
    assert probe["factory_pid_match"] is False
    assert probe["expected_pid"] == 20
    assert probe["resolution"] == "unknown"
    assert detail["memory_probe"] is None


def test_malformed_identity_probe_is_explicit_and_has_no_factory_call():
    module = resource_module()
    sampler = fake_sampler(module, {10: FakeProcess(10, 1.0)})

    sampler._note_read_error(
        module.psutil.NoSuchProcess(20),
        identity=(20, math.nan),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    detail = result["read_error_details"][0]
    probe = detail["resolution_probe"]
    assert result["fatal_read_errors"] == 1
    assert probe["stage"] == "identity"
    assert probe["operation"] == "expected_ctime"
    assert probe["expected_pid"] == 20
    assert probe["expected_pid_present"] is True
    assert probe["expected_pid_valid"] is True
    assert probe["expected_ctime"] is None
    assert probe["expected_ctime_present"] is True
    assert probe["expected_ctime_valid"] is False
    assert probe["factory_pid_present"] is False
    assert probe["error_type"] == "ValueError"
    assert probe["resolution"] == "unknown"
    assert detail["memory_probe"] is None


def test_resolution_probe_snapshot_is_immutable():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: root if pid == 10 else child,
        footprint_supported=False,
    )
    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    first = sampler.result()
    first["read_error_details"][0]["resolution_probe"]["factory_pid"] = 999
    second = sampler.result()
    assert second["read_error_details"][0]["resolution_probe"]["factory_pid"] == 20


@pytest.mark.parametrize(
    ("exception_name", "resolution"),
    [("NoSuchProcess", "gone"), ("ZombieProcess", "zombie")],
)
def test_memory_task_second_create_time_failure_serializes_memory_probe(exception_name, resolution):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    second = FakeProcess(20, 2.0)
    second.create_time = _raise_from(getattr(module.psutil, exception_name)(20))
    calls = []

    def factory(pid):
        if pid == 10:
            return root
        calls.append(pid)
        return child if len(calls) == 1 else second

    child.memory_info = lambda: pytest.fail("memory_info must not be called after create_time fails")
    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    calls.clear()

    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    detail = result["read_error_details"][0]
    identity_probe = detail["resolution_probe"]
    memory_probe = detail["memory_probe"]
    assert calls == [20, 20]
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert detail["resolution"] == resolution
    assert detail["resolution_source"] == "identity_fence"
    expected_verification = "no_such_process" if exception_name == "NoSuchProcess" else "zombie_process"
    assert detail["memory_task_verification"] == expected_verification
    assert identity_probe["stage"] == "identity"
    assert identity_probe["resolution"] == "alive"
    assert memory_probe["stage"] == "memory"
    assert memory_probe["operation"] == "create_time"
    assert memory_probe["resolution"] == resolution
    assert memory_probe["factory_pid"] == 20
    assert memory_probe["factory_pid_match"] is True
    assert memory_probe["ctime"] is None
    assert memory_probe["error_type"] == exception_name
    assert memory_probe["error_pid"] == 20
    assert memory_probe["error_pid_match"] is True


def test_identity_resolution_preserves_raw_large_ctime_equality():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    large = 2**54 + 1
    child = FakeProcess(20, large)
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: root if pid == 10 else child,
        footprint_supported=False,
    )

    sampler._note_read_error(
        OSError(0, "ambiguous"),
        identity=(20, large),
        operation="cmdline",
        phase="native_run",
        sample_index=0,
    )

    detail = sampler.result()["read_error_details"][0]
    probe = detail["resolution_probe"]
    assert detail["resolution"] == "alive"
    assert sampler.result()["fatal_read_errors"] == 1
    assert probe["expected_ctime"] == large
    assert probe["ctime"] == large
    assert probe["resolution"] == "alive"


def test_memory_task_proof_preserves_raw_large_ctime_equality():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    large = 2**54 + 1
    child = FakeProcess(20, large)
    calls = []

    def memory_info():
        calls.append(None)
        if len(calls) == 1:
            raise module.psutil.AccessDenied(20)
        return SimpleNamespace(rss=999)

    child.memory_info = memory_info
    with pytest.raises(module.psutil.AccessDenied):
        child.memory_info()
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: root if pid == 10 else child,
        footprint_supported=False,
    )
    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, large),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    detail = sampler.result()["read_error_details"][0]
    identity_probe = detail["resolution_probe"]
    memory_probe = detail["memory_probe"]
    assert len(calls) == 2
    assert detail["resolution"] == "alive"
    assert detail["memory_task_verification"] == "success"
    assert identity_probe["ctime"] == large
    assert memory_probe["ctime"] == large
    assert memory_probe["verification"] == "success"


def test_identity_resolution_fails_closed_when_factory_pid_metadata_fails():
    module = resource_module()
    root = FakeProcess(10, 1.0)

    class BrokenPid:
        def __init__(self):
            self.calls = []

        def create_time(self):
            self.calls.append("create_time")
            return 2.0

        def is_running(self):
            self.calls.append("is_running")
            return True

        def status(self):
            self.calls.append("status")
            return "running"

        @property
        def pid(self):
            raise RuntimeError("pid metadata unavailable")

    broken = BrokenPid()
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: root if pid == 10 else broken,
        footprint_supported=False,
    )

    sampler._note_read_error(
        OSError(0, "ambiguous"),
        identity=(20, 2.0),
        operation="cmdline",
        phase="native_run",
        sample_index=0,
    )

    detail = sampler.result()["read_error_details"][0]
    probe = detail["resolution_probe"]
    assert detail["resolution"] == "unknown"
    assert probe["factory_pid"] is None
    assert probe["factory_pid_present"] is False
    assert probe["factory_pid_valid"] is False
    assert probe["factory_pid_match"] is None
    assert probe["resolution"] == "unknown"
    assert broken.calls == []


def test_memory_task_proof_fails_closed_when_second_factory_pid_metadata_fails():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    calls = []

    class BrokenPid:
        def __init__(self):
            self.calls = []

        def create_time(self):
            self.calls.append("create_time")
            return 2.0

        def memory_info(self):
            calls.append(None)
            return SimpleNamespace(rss=999)

        @property
        def pid(self):
            raise RuntimeError("pid metadata unavailable")

    broken = BrokenPid()
    child.memory_info = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20))

    def factory(pid):
        if pid == 10:
            return root
        calls.append(pid)
        return child if len(calls) == 1 else broken

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    calls.clear()

    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    detail = sampler.result()["read_error_details"][0]
    memory_probe = detail["memory_probe"]
    assert detail["resolution"] == "unknown"
    assert detail["memory_task_verification"] == "malformed_identity"
    assert memory_probe["factory_pid_present"] is False
    assert memory_probe["operation"] == "factory_pid"
    assert memory_probe["verification"] == "malformed_identity"
    assert broken.calls == []


class DeadStatusProcess:
    def __init__(self):
        self.pid = 20
        self.calls = []

    def create_time(self):
        self.calls.append("create_time")
        return 2.0

    def is_running(self):
        self.calls.append("is_running")
        return True

    def status(self):
        self.calls.append("status")
        return "dead"

    def memory_info(self):
        pytest.fail("memory_info must not run for a dead first identity")


def test_identity_dead_status_after_matching_fence_is_gone():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    dead = DeadStatusProcess()
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: root if pid == 10 else dead,
        footprint_supported=False,
    )

    sampler._note_read_error(
        OSError(0, "ambiguous"),
        identity=(20, 2.0),
        operation="cmdline",
        phase="native_run",
        sample_index=0,
    )

    detail = sampler.result()["read_error_details"][0]
    probe = detail["resolution_probe"]
    assert dead.calls == ["is_running", "create_time", "status"]
    assert detail["resolution"] == "gone"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "not_run"
    assert detail["memory_probe"] is None
    assert probe["operation"] == "status"
    assert probe["status"] == "dead"
    assert probe["resolution"] == "gone"


def test_memory_task_does_not_run_second_phase_for_dead_first_identity():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    dead = DeadStatusProcess()
    factory_calls = []

    def factory(pid):
        if pid == 10:
            return root
        factory_calls.append(pid)
        return dead

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    factory_calls.clear()

    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    detail = sampler.result()["read_error_details"][0]
    assert factory_calls == [20]
    assert dead.calls == ["is_running", "create_time", "status"]
    assert detail["resolution"] == "gone"
    assert detail["resolution_source"] == "identity_fence"
    assert detail["memory_task_verification"] == "not_run"
    assert detail["memory_probe"] is None


def test_cleanup_nonmatch_states_are_never_signaled_and_record_uncertainty(monkeypatch):
    module = resource_module()
    states = (
        "invalid_identity",
        "unverified:pid_mismatch",
        "unverified:invalid_running",
        "unverified:invalid_create_time",
        "unverified:invalid_status",
        "reused",
        "unverified:OSError",
    )
    for state in states:
        root = FakeProcess(10, 1.0)
        child = FakeProcess(20, 2.0)
        root.descendants = [child]
        processes = {10: root, 20: child}
        sampler = fake_sampler(module, processes)
        sampler.sample()
        processes.pop(10)
        child.terminate = lambda state=state: pytest.fail(f"{state} must not terminate")
        child.kill = lambda state=state: pytest.fail(f"{state} must not kill")
        sampler.revalidate_identity = lambda identity, value=state: (None, value)
        fake_clock(monkeypatch, module)

        cleanup = module.cleanup_owned(sampler, interval=0.05, timeout=0.2)
        result = sampler.result()

        assert cleanup["verified"] is False
        assert cleanup["errors"] == [state]
        assert result["cleanup_uncertain_identities"] == [{"pid": 20, "created_at": 2.0, "reason": state}]


def test_revalidate_identity_covers_every_predicate_and_exception_path():
    module = resource_module()
    cases = (
        ("valid_running", (20, 2.0), None, None, "match", None),
        ("valid_idle", (20, 2.0), lambda process: setattr(process, "state", "idle"), None, "match", None),
        ("invalid_pid", (True, 2.0), None, None, "invalid_identity", None),
        ("invalid_expected_ctime", (20, None), None, None, "invalid_identity", None),
        ("pid_mismatch", (20, 2.0), lambda process: setattr(process, "pid", 21), None, "unverified:pid_mismatch", None),
        (
            "running_malformed",
            (20, 2.0),
            lambda process: setattr(process, "is_running", lambda: 1),
            None,
            "unverified:invalid_running",
            None,
        ),
        (
            "running_false",
            (20, 2.0),
            lambda process: setattr(process, "is_running", lambda: False),
            None,
            "unverified:ValueError",
            None,
        ),
        (
            "invalid_create_none",
            (20, 2.0),
            lambda process: setattr(process, "create_time", lambda: None),
            None,
            "unverified:invalid_create_time",
            None,
        ),
        (
            "invalid_create_nan",
            (20, 2.0),
            lambda process: setattr(process, "create_time", lambda: math.nan),
            None,
            "unverified:invalid_create_time",
            None,
        ),
        (
            "reused_create_time",
            (20, 2.0),
            lambda process: setattr(process, "create_time", lambda: 99.0),
            None,
            "reused",
            "pid_reused",
        ),
        (
            "invalid_status",
            (20, 2.0),
            lambda process: setattr(process, "status", lambda: "not-a-status"),
            None,
            "unverified:invalid_status",
            None,
        ),
        (
            "zombie",
            (20, 2.0),
            lambda process: setattr(process, "status", lambda: "zombie"),
            None,
            "gone",
            "gone",
        ),
        (
            "dead",
            (20, 2.0),
            lambda process: setattr(process, "status", lambda: "dead"),
            None,
            "gone",
            "gone",
        ),
        (
            "running_error",
            (20, 2.0),
            lambda process: setattr(
                process,
                "is_running",
                lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20)),
            ),
            None,
            "unverified:AccessDenied",
            None,
        ),
        (
            "create_error",
            (20, 2.0),
            lambda process: setattr(
                process,
                "create_time",
                lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20)),
            ),
            None,
            "unverified:AccessDenied",
            None,
        ),
        (
            "status_error",
            (20, 2.0),
            lambda process: setattr(
                process,
                "status",
                lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20)),
            ),
            None,
            "unverified:AccessDenied",
            None,
        ),
        ("factory_no_such", (20, 2.0), None, "NoSuchProcess", "gone", "gone"),
        ("factory_zombie", (20, 2.0), None, "ZombieProcess", "gone", "gone"),
        ("factory_oserror", (20, 2.0), None, "OSError", "unverified:OSError", None),
    )
    for name, identity, mutate, factory_error, expected_state, expected_prune in cases:
        root = FakeProcess(10, 1.0)
        process = FakeProcess(20, 2.0)
        if mutate is not None:
            mutate(process)

        def factory(pid: int, root=root, factory_error=factory_error, process=process):
            if pid == 10:
                return root
            if pid == 20:
                if factory_error == "NoSuchProcess":
                    raise module.psutil.NoSuchProcess(20)
                if factory_error == "ZombieProcess":
                    raise module.psutil.ZombieProcess(20)
                if factory_error == "OSError":
                    raise OSError(0, "probe unavailable")
                return process
            raise module.psutil.NoSuchProcess(pid)

        sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
        sampler._known.add((20, 2.0))
        returned, state = sampler.revalidate_identity(identity)
        if expected_state == "match":
            assert returned is process, name
        else:
            assert returned is None, name
        assert state == expected_state, name
        if expected_prune is None:
            assert (20, 2.0) in sampler._known, name
            assert (20, 2.0) not in sampler._pruned_known, name
        else:
            assert (20, 2.0) not in sampler._known, name
            assert sampler._pruned_known[(20, 2.0)] == expected_prune, name


def test_live_parent_guard_handles_introspection_errors_and_malformed_state(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    bad_cases = (
        ("uid_error", lambda: (_ for _ in ()).throw(OSError(0, "uid unavailable")), None, None),
        ("uid_invalid", lambda: SimpleNamespace(effective=None), None, None),
        ("status_error", None, lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(60)), None),
        ("status_invalid", None, "not-a-status", None),
        ("status_dead", None, "dead", None),
        ("running_error", None, None, lambda: (_ for _ in ()).throw(OSError(0, "running unavailable"))),
        ("running_malformed", None, None, 1),
        ("running_false", None, None, False),
    )
    for name, bad_uid, bad_status, bad_running in bad_cases:
        seen = {"uid": True, "status": True, "running": True}

        def uid_value(seen=seen, bad_uid=bad_uid):
            if seen["uid"] and bad_uid is not None:
                seen["uid"] = False
                return bad_uid()
            return SimpleNamespace(effective=os.geteuid())

        def status_value(seen=seen, bad_status=bad_status):
            if seen["status"] and bad_status is not None:
                seen["status"] = False
                if callable(bad_status):
                    return bad_status()
                return bad_status
            return "running"

        def running_value(seen=seen, bad_running=bad_running):
            if seen["running"] and bad_running is not None:
                seen["running"] = False
                if callable(bad_running):
                    return bad_running()
                return bad_running
            return True

        sampler = fake_sampler(module, {}, root=10, marker=marker)
        parent = DiscoveryProcess(
            60,
            ["Google Chrome"],
            0.5,
            uids_value=uid_value,
            status_value=status_value,
            running_value=running_value,
        )
        child = DiscoveryProcess(50, ["Chrome", "--user-data-dir=/other"], 2.0, ppid_value=60)
        monkeypatch.setattr(module.psutil, "process_iter", lambda attrs, child=child, parent=parent: [child, parent])

        sampler.discover_orphans()

        assert child.cmdline_calls == 1, name


def test_discovery_fatal_latch_survives_readable_rescan_and_same_alive_fence(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-latch"
    root = FakeProcess(10, 1.0)

    def build(final: bool = False):
        candidate_identity = FakeProcess(50, 2.0)

        def factory(pid: int):
            if pid == 10:
                return root
            if pid == 50:
                return candidate_identity
            raise module.psutil.NoSuchProcess(pid)

        sampler = module.ProcessTreeSampler(
            10,
            process_factory=factory,
            footprint_supported=False,
            ownership_marker=marker,
        )
        if final:
            sampler.set_capture_phase("final")
        return sampler

    def denied():
        raise module.psutil.AccessDenied(50)

    for final in (False, True):
        sampler = build(final=final)
        process = DiscoveryProcess(50, denied, 2.0, ppid_value=1)
        monkeypatch.setattr(module.psutil, "process_iter", lambda attrs, process=process: [process])
        sampler.discover_orphans()
        if final:
            sampler.record_discovery_end_fences()
        process._command = ["Chrome", "--user-data-dir=/other"]
        sampler.discover_orphans()
        result = sampler.result()
        assert result["fatal_read_errors"] == 1
        assert result["cleanup_unverified_processes"] >= 1
        assert 50 in sampler._marker_unverified


def test_validated_final_exit_fence_resolves_discovery_fatal(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-latch"
    root = FakeProcess(10, 1.0)
    alive = {"value": True}

    def factory(pid: int):
        if pid == 10:
            return root
        if pid == 50:
            if alive["value"]:
                return FakeProcess(50, 2.0)
            raise module.psutil.NoSuchProcess(50)
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_supported=False,
        ownership_marker=marker,
    )
    sampler.set_capture_phase("final")
    process = DiscoveryProcess(
        50,
        lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(50)),
        2.0,
        ppid_value=1,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [process])

    sampler.discover_orphans()
    assert sampler.result()["fatal_read_errors"] == 1
    alive["value"] = False
    sampler.record_discovery_end_fences()
    result = sampler.result()

    assert result["raw_fatal_read_errors"] == 1
    assert result["fatal_read_errors"] == 0
    assert len(result["discovery_lifecycle_resolutions"]) == 1
    assert result["cleanup_unverified_processes"] == 0
    assert 50 not in sampler._marker_unverified


def test_marker_delimiter_matrix_and_repeated_occurrences():
    module = resource_module()
    marker = "/tmp/resource-owned-delimiter"
    before_allowed = ("", "=", ":", "'", '"')
    after_allowed = ("", "/", ":", "'", '"')
    for before in before_allowed:
        for after in after_allowed:
            left = "" if before == "" else f"--flag{before}"
            right = "" if after == "" else f"{after}tail"
            assert module._command_line_has_marker(["python", f"{left}{marker}{right}"], marker) is True
    for before in ("/", "x", "-", "_"):
        assert module._command_line_has_marker(["python", f"--flag{before}{marker}"], marker) is False
    for after in ("-", "x", "_"):
        assert module._command_line_has_marker(["python", f"{marker}{after}tail"], marker) is False
    assert module._command_line_has_marker(["python", f"{marker}-bad:{marker}"], marker) is True
    assert module._command_line_has_marker(["python", f"{marker}-bad{marker}-bad"], marker) is False


def test_pruned_known_registry_is_bounded_and_counts_evictions():
    module = resource_module()
    sampler = fake_sampler(module, {}, root=10, marker="/tmp/resource-owned-pruned")
    for index in range(64):
        identity = (1000 + index, 10.0 + index)
        sampler._known.add(identity)
        sampler._prune_known(identity, "pid_reused")
    assert len(sampler._pruned_known) == 64
    assert sampler._pruned_known_dropped == 0

    extra = (2000, 20.0)
    sampler._known.add(extra)
    sampler._prune_known(extra, "pid_reused")
    result = sampler.result()

    assert len(sampler._pruned_known) == 64
    assert sampler._pruned_known_dropped == 1
    assert (1000, 10.0) not in sampler._pruned_known
    assert extra in sampler._pruned_known
    assert len(result["pruned_known_identities"]) == 64
    assert result["pruned_known_identities_dropped"] == 1


def test_marker_replacement_between_probe_and_create_time_never_signals_replacement(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    old = FakeProcess(50, 2.0)
    candidate = DiscoveryProcess(50, ["Chrome", f"--user-data-dir={marker}"], 99.0, ppid_value=1)
    replacement = DiscoveryProcess(50, ["Chrome", "--user-data-dir=/other"], 99.0, ppid_value=1)
    replacement.terminate = lambda: pytest.fail("replacement must not be terminated")
    replacement.kill = lambda: pytest.fail("replacement must not be killed")
    root_live = [True]
    switched = [False]

    def factory(pid):
        if pid == 10:
            if root_live[0]:
                return root
            raise module.psutil.NoSuchProcess(10)
        if pid == 50:
            return replacement if switched[0] else old
        raise module.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(
        module.psutil,
        "process_iter",
        lambda attrs: [replacement if switched[0] else candidate],
    )
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=marker,
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert (50, 99.0) not in sampler._known
    assert (50, 2.0) not in sampler._known
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "create_time"
    assert 50 in sampler._marker_unverified

    root_live[0] = False
    switched[0] = True
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False
    assert replacement.terminate is not None


def _assert_child_change_not_adopted(module, old_ppid, old_create_time):
    root = FakeProcess(10, 1.0)
    old = FakeProcess(20, 2.0)
    replacement = FakeProcess(20, 99.0)
    root.descendants = [old]
    processes = {10: root, 20: old}
    sampler = fake_sampler(module, processes)
    old.ppid = old_ppid
    old.create_time = old_create_time

    sampler.sample()

    assert (20, 2.0) not in sampler._known
    assert (20, 99.0) not in sampler._known
    processes.pop(10)
    processes[20] = replacement
    replacement.terminate = lambda: pytest.fail("replacement must not be terminated")
    replacement.kill = lambda: pytest.fail("replacement must not be killed")
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False
    assert (20, -1.0) in sampler._child_identity_unverified
    assert sampler.result()["fatal_read_errors"] >= 1
    assert (20, 2.0) not in sampler._known
    assert (20, 99.0) not in sampler._known


@pytest.mark.parametrize("initial_ppid", [None, "10", True, -1, 10.0])
def test_child_initial_ppid_malformed_latches(initial_ppid):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.ppid = lambda: initial_ppid
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "child_identity"
    assert (20, -1.0) in sampler._child_identity_unverified
    assert (20, 2.0) not in sampler._known


def test_child_reparent_with_unchanged_identity_is_adopted():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    ppid_values = iter([10, 1])
    child.ppid = lambda: next(ppid_values, 1)
    child.create_time = lambda: 2.0

    sampler.sample()

    result = sampler.result()
    assert (20, 2.0) in sampler._known
    assert (20, -1.0) not in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 0
    assert result["cleanup_unverified_processes"] == 0


def test_known_child_reparented_before_ppid_read_does_not_latch():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)

    sampler.sample()
    assert (20, 2.0) in sampler._known

    # The intermediate parent exits; the already-admitted child is reparented
    # to pid 1 before its ppid is read during the next enumeration. The child
    # is still the identity we already track, so the sample must not latch.
    child.ppid = lambda: 1
    sampler.sample()

    result = sampler.result()
    assert (20, 2.0) in sampler._known
    assert (20, -1.0) not in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    assert result["cleanup_unverified_processes"] == 0


def test_excluded_child_reparented_before_ppid_read_does_not_latch():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(50, 2.0)
    root.descendants = [child]
    processes = {10: root, 50: child}
    sampler = fake_sampler(module, processes)
    sampler._excluded_identities.add((50, 2.0))
    child.ppid = lambda: 1

    sampler.sample()

    result = sampler.result()
    assert (50, 2.0) not in sampler._known
    assert (50, -1.0) not in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 0
    assert result["cleanup_unverified_processes"] == 0


def test_child_ppid_change_with_changed_create_time_latches():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    old = FakeProcess(20, 2.0)
    replacement = FakeProcess(20, 99.0)
    root.descendants = [old]
    processes = {10: root, 20: old}
    sampler = fake_sampler(module, processes)
    ppid_values = iter([10, 1])
    ctime_values = iter([2.0, 99.0])
    old.ppid = lambda: next(ppid_values, 1)
    old.create_time = lambda: next(ctime_values, 99.0)

    sampler.sample()

    assert (20, 2.0) not in sampler._known
    assert (20, 99.0) not in sampler._known
    processes.pop(10)
    processes[20] = replacement
    replacement.terminate = lambda: pytest.fail("replacement must not be terminated")
    replacement.kill = lambda: pytest.fail("replacement must not be killed")
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    result = sampler.result()
    assert cleanup["verified"] is False
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] >= 1
    assert result["read_error_details"][0]["error_stage"] in {
        "child_recheck_create_time_changed",
        "child_recheck_create_time_invalid",
    }


def test_child_create_time_change_alone_is_not_adopted_or_signaled():
    module = resource_module()
    ctime_values = iter([2.0, 99.0])
    _assert_child_change_not_adopted(module, lambda: 10, lambda: next(ctime_values, 99.0))


@pytest.mark.parametrize("exception_type", [TypeError, ValueError], ids=["type_error", "value_error"])
def test_child_ppid_error_latches_and_blocks_cleanup(exception_type):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.ppid = lambda: (_ for _ in ()).throw(exception_type("ppid unavailable"))
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)

    sampler.sample()
    first = sampler.result()
    assert first["fatal_read_errors"] == 1
    assert first["read_error_details"][0]["operation"] == "child_identity"
    assert (20, -1.0) in sampler._child_identity_unverified

    processes.pop(10)
    processes.pop(20)
    sampler.sample()
    second = sampler.result()
    assert second["cleanup_unverified_processes"] >= 1
    assert (20, -1.0) in sampler._child_identity_unverified

    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_live_processes_child_mismatched_exit_exception_pid_latches(exception_name):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)

    def fail_ppid():
        raise getattr(module.psutil, exception_name)(99)

    child.ppid = fail_ppid
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.live_processes()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "child_identity"
    assert (20, -1.0) in sampler._child_identity_unverified


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_discover_orphans_mismatched_exit_exception_pid_is_fatal(monkeypatch, exception_name):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    live = FakeProcess(50, 2.0)

    def fail_cmdline():
        raise getattr(module.psutil, exception_name)(51)

    candidate = DiscoveryProcess(50, fail_cmdline, 2.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler = fake_sampler(module, {10: root, 50: live}, root=10, marker=marker)

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "cmdline"
    assert detail["error_type"] == exception_name
    assert detail["error_pid"] == 51
    assert detail["error_pid_match"] is False
    assert detail["resolution"] == "unknown"


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_discover_orphans_uids_mismatched_exit_exception_pid_is_fatal(monkeypatch, exception_name):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    live = FakeProcess(50, 2.0)

    def fail_uids():
        raise getattr(module.psutil, exception_name)(51)

    candidate = DiscoveryProcess(
        50,
        lambda: pytest.fail("mismatched UID exit must not reach cmdline"),
        2.0,
        uids_value=fail_uids,
        ppid_value=1,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler = fake_sampler(module, {10: root, 50: live}, root=10, marker=marker)

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "uids"
    assert detail["error_type"] == exception_name
    assert detail["error_pid"] == 51
    assert detail["error_pid_match"] is False
    assert detail["resolution"] == "unknown"


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_discover_orphans_ppid_mismatched_exit_exception_pid_is_fatal(monkeypatch, exception_name):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    live = FakeProcess(50, 2.0)

    def fail_ppid():
        raise getattr(module.psutil, exception_name)(51)

    candidate = DiscoveryProcess(50, ["Chrome"], 2.0, ppid_value=fail_ppid)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler = fake_sampler(module, {10: root, 50: live}, root=10, marker=marker)

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "ppid"
    assert detail["error_type"] == exception_name
    assert detail["error_pid"] == 51
    assert detail["error_pid_match"] is False
    assert detail["resolution"] == "unknown"


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_revalidate_identity_mismatched_exit_exception_pid_is_unverified(exception_name):
    module = resource_module()
    root = FakeProcess(10, 1.0)

    def factory(pid):
        if pid == 10:
            return root
        raise getattr(module.psutil, exception_name)(21)

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    sampler._known.add((20, 2.0))

    returned, state = sampler.revalidate_identity((20, 2.0))

    assert returned is None
    assert state == f"unverified:{exception_name}"
    assert (20, 2.0) in sampler._known
    assert (20, 2.0) not in sampler._pruned_known


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_memory_task_proof_mismatched_factory_exit_pid_stays_fatal(exception_name):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    calls = []

    def factory(pid):
        if pid == 10:
            return root
        calls.append(pid)
        if len(calls) == 1:
            return child
        raise getattr(module.psutil, exception_name)(21)

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_supported=False)
    calls.clear()
    sampler._note_read_error(
        module.psutil.AccessDenied(20),
        identity=(20, 2.0),
        operation="memory_info",
        phase="native_run",
        sample_index=0,
    )

    result = sampler.result()
    detail = result["read_error_details"][0]
    assert calls == [20, 20]
    assert result["fatal_read_errors"] == 1
    assert result["expected_exit_races"] == 0
    assert detail["resolution"] == "unknown"
    assert detail["memory_task_verification"] == "pid_mismatch"
    assert detail["memory_probe"]["operation"] == "factory"
    assert detail["memory_probe"]["error_pid"] == 21
    assert detail["memory_probe"]["error_pid_match"] is False


def test_factory_wrong_pid_fails_before_create_time_classification():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    wrong = FakeProcess(21, 99.0)
    wrong.create_time = lambda: pytest.fail("wrong factory pid must not reach create_time classification")
    sampler = fake_sampler(module, {10: root, 20: wrong})

    resolution, error = sampler._identity_resolution((20, 2.0))

    assert resolution == "unknown"
    assert isinstance(error, ValueError)
    assert str(error) == "factory pid mismatch"


def test_record_discovery_end_fences_latches_clock_discontinuity(monkeypatch):
    module = resource_module()
    sampler, _calls = discovery_probe_sampler(
        module,
        monkeypatch,
        [FakeProcess(90, 2.0), FakeProcess(90, 2.0), module.psutil.NoSuchProcess(90)],
    )
    sampler.set_capture_phase("final")
    sampler.discover_orphans()
    anchor = sampler._clock_anchor
    assert anchor is not None
    drifted = (anchor[0] - 100.0, anchor[1], anchor[2])
    readings = iter([anchor, drifted, anchor, anchor])
    monkeypatch.setattr(module, "_clock_reading", lambda: next(readings, anchor))

    sampler.record_discovery_end_fences()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["clock_boundary_fault_latched"] is True
    assert result["discovery_clock_boundary_stable"] is False
    assert result["cleanup_unverified_processes"] >= 1
    assert result["discovery_lifecycle_resolutions"][0]["validated_exit"] is True


@pytest.mark.parametrize("exception_name", ["NoSuchProcess", "ZombieProcess"])
def test_discover_orphans_matching_cmdline_exit_is_nonfatal_with_live_identity(monkeypatch, exception_name):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    live = FakeProcess(50, 2.0)

    def fail_cmdline():
        raise getattr(module.psutil, exception_name)(50)

    candidate = DiscoveryProcess(50, fail_cmdline, 2.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler = fake_sampler(module, {10: root, 50: live}, root=10, marker=marker)

    sampler.discover_orphans()

    result = sampler.result()
    assert result["read_errors"] == 0
    assert result["fatal_read_errors"] == 0
    assert 50 not in sampler._marker_unverified
    assert (50, 2.0) not in sampler._known


def test_live_processes_returns_newly_adopted_children_in_same_call():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    live = sampler.live_processes()

    assert live == {(10, 1.0): root, (20, 2.0): child}
    assert (20, 2.0) in sampler._known
    assert sampler.result()["children_exit_races"] == 0


def test_live_processes_discards_children_when_parent_closing_fence_is_replaced():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    replacement = FakeProcess(10, 99.0)
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)

    def children(recursive=True):
        assert recursive
        processes[10] = replacement
        return [child]

    root.children = children

    live = sampler.live_processes()

    assert live == {}
    assert (10, 1.0) not in sampler._known
    assert sampler._pruned_known[(10, 1.0)] == "pid_reused"
    assert (20, 2.0) not in sampler._known
    result = sampler.result()
    assert result["children_exit_races"] == 1
    assert result["children_exit_unreconciled"] == 1


@pytest.mark.parametrize(
    ("case_name", "expected_fatal", "expected_service_identities"),
    [
        ("wrong_factory_pid", 1, []),
        ("mismatched_exit_pid", 1, []),
        ("invalid_create_time", 1, []),
        ("matching_exit", 0, []),
        ("matching_live", 0, [{"pid": 50, "created_at": 2.0}]),
    ],
)
def test_observe_service_pid_file_fails_closed_on_mismatched_identity(
    tmp_path, case_name, expected_fatal, expected_service_identities
):
    module = resource_module()
    marker = tmp_path / "owned-run"
    _write_service_pid(marker / "home", "50")
    root = FakeProcess(10, 1.0)

    def factory(pid):
        if pid == 10:
            return root
        if pid != 50:
            raise module.psutil.NoSuchProcess(pid)
        if case_name == "wrong_factory_pid":
            return FakeProcess(51, 2.0)
        if case_name == "mismatched_exit_pid":
            raise module.psutil.NoSuchProcess(51)
        if case_name == "invalid_create_time":
            return FakeProcess(50, None)
        if case_name == "matching_exit":
            raise module.psutil.NoSuchProcess(50)
        service = FakeProcess(50, 2.0)
        service.environ = lambda: {"HOME": str(marker / "home")}
        return service

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == expected_fatal
    assert result["service_identities"] == expected_service_identities
    if expected_fatal:
        assert result["read_error_details"][0]["operation"] == "service_pid_file"


@pytest.mark.parametrize(
    ("root_created", "service_created", "expected_fatal", "expected_services"),
    [
        (100.0, 2.0, 1, []),
        (100.0, 100.5, 0, [{"pid": 50, "created_at": 100.5}]),
    ],
    ids=["precohort", "current"],
)
def test_observe_service_pid_file_first_observation_respects_cohort_root(
    tmp_path, monkeypatch, root_created, service_created, expected_fatal, expected_services
):
    module = resource_module()
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    marker = tmp_path / "owned-run"
    _write_service_pid(marker / "home", "50")
    root = FakeProcess(10, root_created)
    service = FakeProcess(50, service_created)
    service.environ = lambda: {"HOME": str(marker / "home")}
    service.terminate = lambda: pytest.fail("pre-cohort service must not be terminated")
    service.kill = lambda: pytest.fail("pre-cohort service must not be killed")
    state = {"root_alive": True}

    def factory(pid):
        if pid == 10:
            if state["root_alive"]:
                return root
            raise module.psutil.NoSuchProcess(10)
        if pid == 50:
            return service
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    sampler._observe_service_pid_file()
    result = sampler.result()
    assert result["fatal_read_errors"] == expected_fatal
    assert result["service_identities"] == expected_services
    assert ((50, service_created) in sampler._known) == (expected_fatal == 0)
    if expected_fatal:
        assert result["read_error_details"][0]["operation"] == "service_pid_file"
        assert any(
            item["pid"] == 50 and item["reason"] == "service_identity_conflict"
            for item in result["cleanup_uncertain_identities"]
        )
        state["root_alive"] = False
        cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
        assert cleanup["verified"] is False


def test_child_identity_failure_latches_across_rescan_and_blocks_cleanup():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.create_time = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20))
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)

    sampler.sample()
    first = sampler.result()
    assert first["fatal_read_errors"] == 1
    assert first["read_error_details"][0]["operation"] == "child_identity"

    processes.pop(10)
    processes.pop(20)
    sampler.sample()
    second = sampler.result()
    assert second["cleanup_unverified_processes"] >= 1
    assert (20, -1.0) in sampler._child_identity_unverified

    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


def test_service_pid_reuse_between_samples_fails_closed_and_never_signals_replacement(tmp_path, monkeypatch):
    module = resource_module()
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    marker = tmp_path / "owned-run"
    _write_service_pid(marker / "home", "50")
    root = FakeProcess(10, 1.0)
    first = FakeProcess(50, 2.0)
    first.environ = lambda: {"HOME": str(marker / "home")}
    replacement = FakeProcess(50, 99.0)
    replacement.environ = lambda: {"HOME": str(marker / "home")}
    replacement.terminate = lambda: pytest.fail("replacement service must not be terminated")
    replacement.kill = lambda: pytest.fail("replacement service must not be killed")
    state = {"service": first, "root_alive": True}

    def factory(pid):
        if pid == 10:
            if state["root_alive"]:
                return root
            raise module.psutil.NoSuchProcess(10)
        if pid == 50:
            return state["service"]
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    sampler.sample()
    assert sampler.result()["service_identities"] == [{"pid": 50, "created_at": 2.0}]

    state["service"] = replacement
    sampler.sample()
    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert (50, 99.0) not in sampler._known
    assert any(
        item["pid"] == 50 and item["reason"] == "service_identity_conflict"
        for item in result["cleanup_uncertain_identities"]
    )

    state["root_alive"] = False
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


@pytest.mark.parametrize("value", [None, 0, 1, "yes", []])
def test_identity_resolution_malformed_running_is_unknown_not_gone(value):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child.is_running = lambda: value
    sampler = fake_sampler(module, {10: root, 20: child})

    resolution, error = sampler._identity_resolution((20, 2.0))

    assert resolution == "unknown"
    assert isinstance(error, ValueError)


@pytest.mark.parametrize("value", [None, 0, 1])
def test_live_processes_malformed_running_is_unverified_not_pruned(value):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    root.is_running = lambda: value
    sampler = fake_sampler(module, {10: root})

    live = sampler.live_processes()

    assert live == {}
    assert (10, 1.0) in sampler._known
    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "is_running"
    assert result["unverified_processes"] == 1
    assert result["cleanup_unverified_processes"] == 1


def test_sample_malformed_running_on_recheck_records_read_error():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    calls = {"count": 0}

    def running():
        calls["count"] += 1
        if calls["count"] <= 2:
            return True
        return None

    root.is_running = running
    sampler = fake_sampler(module, {10: root})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    detail = result["read_error_details"][0]
    assert detail["operation"] == "identity_recheck"
    assert detail["error_type"] == "ValueError"


def test_marker_closing_identity_recheck_mismatch_is_fatal_and_not_adopted(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    candidate = DiscoveryProcess(50, ["Chrome", f"--user-data-dir={marker}"], 2.0, ppid_value=1)
    probes = [FakeProcess(50, 2.0), FakeProcess(50, 123.0)]
    state = {"root_alive": True, "probe": 0}

    def factory(pid):
        if pid == 10:
            if state["root_alive"]:
                return root
            raise module.psutil.NoSuchProcess(10)
        if pid == 50:
            index = min(state["probe"], len(probes) - 1)
            state["probe"] += 1
            return probes[index]
        raise module.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=marker,
    )

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "identity_recheck"
    assert (50, 2.0) not in sampler._known
    assert (50, 123.0) not in sampler._known
    assert 50 in sampler._marker_unverified
    assert result["cleanup_unverified_processes"] >= 1

    state["root_alive"] = False
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


def test_reused_identity_pruned_before_cleanup_blocks_verification():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    sampler.sample()
    assert (20, 2.0) in sampler._known

    replacement = FakeProcess(20, 99.0)
    replacement.terminate = lambda: pytest.fail("replacement must not be terminated")
    replacement.kill = lambda: pytest.fail("replacement must not be killed")
    processes[20] = replacement
    root.descendants = []

    live = sampler.live_processes()

    assert (20, 99.0) not in live
    assert (20, 2.0) not in sampler._known
    result = sampler.result()
    assert {"pid": 20, "created_at": 2.0, "reason": "pid_reused"} in result["cleanup_uncertain_identities"]
    assert result["cleanup_unverified_processes"] >= 1

    processes.pop(10)
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


def test_ownership_counters_are_cumulative_across_scans_and_cleanup(monkeypatch):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 100.0)
    candidate_identity = FakeProcess(50, 40.0)
    state = {"root_alive": True}

    def factory(pid):
        if pid == 10:
            if state["root_alive"]:
                return root
            raise module.psutil.NoSuchProcess(10)
        if pid == 50:
            return candidate_identity
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=marker,
    )
    candidate = DiscoveryProcess(
        50,
        lambda: pytest.fail("pre-cohort candidate must not be read"),
        40.0,
        ppid_value=1,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])

    sampler.discover_orphans()
    sampler.discover_orphans()
    two = sampler.result()
    assert two["discovery_ownership_stats"]["precohort_skipped"] == 2
    assert two["discovery_ownership_stats"]["root_boundary_available"] == 2
    assert two["discovery_uid_stats"]["same_uid"] == 2

    state["root_alive"] = False
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is True
    after = sampler.result()
    assert after["discovery_ownership_stats"]["precohort_skipped"] >= 2
    assert after["discovery_uid_stats"]["same_uid"] >= 2


@pytest.mark.parametrize("exception_type", [TypeError, ValueError], ids=["type_error", "value_error"])
def test_discover_orphans_ppid_error_is_fatal_and_scan_continues(monkeypatch, exception_type):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    sampler = fake_sampler(module, {10: FakeProcess(10, 1.0), 51: FakeProcess(51, 3.0)}, root=10, marker=marker)

    def fail_ppid():
        raise exception_type("ppid unavailable")

    bad = DiscoveryProcess(50, ["Chrome"], 2.0, ppid_value=fail_ppid)
    good = DiscoveryProcess(51, ["Chrome", f"--user-data-dir={marker}"], 3.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [bad, good])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "ppid"
    assert (51, 3.0) in sampler._known


@pytest.mark.parametrize("status_value", ["stopped", "tracing-stop", "wake-kill", "suspended"])
def test_excluded_native_service_identity_skips_before_cmdline_for_every_live_status(monkeypatch, status_value):
    module = resource_module()
    marker = "/tmp/resource-owned-abcdef/runs"
    root = FakeProcess(10, 1.0)
    excluded = FakeProcess(50, 2.0)
    excluded.state = status_value
    sampler = fake_sampler(module, {10: root, 50: excluded}, root=10, marker=marker)
    sampler._excluded_identities.add((50, 2.0))
    candidate = DiscoveryProcess(
        50,
        lambda: pytest.fail("excluded native-service identity must skip before cmdline"),
        2.0,
        ppid_value=1,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])

    sampler.discover_orphans()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert (50, 2.0) not in sampler._known


# ---------------------------------------------------------------------------
# Round 7: service PID file, lifetime uncertainty, marker paths, warmups
# ---------------------------------------------------------------------------


_CREATED_SERVICE_PID_FILES: list[Path] = []


@pytest.fixture(autouse=True)
def _cleanup_service_pid_files():
    yield
    while _CREATED_SERVICE_PID_FILES:
        path = _CREATED_SERVICE_PID_FILES.pop()
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _service_pid_path_for(home: Path) -> Path:
    from benchmarks.interactive.adapters.base import openbrowser_pid_path

    home.mkdir(parents=True, exist_ok=True)
    path = openbrowser_pid_path(home)
    if path.parent.name == f"openbrowser-{os.geteuid()}":
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
    if path not in _CREATED_SERVICE_PID_FILES:
        _CREATED_SERVICE_PID_FILES.append(path)
    return path


def _write_service_pid(home: Path, text: str) -> Path:
    pid_path = _service_pid_path_for(home)
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(text)
    return pid_path


def _service_pid_marker(tmp_path: Path) -> Path:
    marker = tmp_path / "owned-run"
    _write_service_pid(marker / "home", "50")
    return marker


def _service_sampler(module, marker: Path, processes: dict):
    def lookup(pid):
        if pid not in processes:
            raise module.psutil.NoSuchProcess(pid)
        return processes[pid]

    return module.ProcessTreeSampler(
        10,
        process_factory=lookup,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )


@pytest.mark.parametrize(
    "raw_text",
    [
        "",
        "   \n",
        "abc",
        "\u0665\u0660",
        "\u00b2",
        "0",
        "-5",
        "+50",
        "50_0",
        "5 0",
        "12.5",
        str(2**31),
        str(2**63),
        "9" * 100,
        "9" * 5000,
        None,
    ],
    ids=[
        "empty",
        "whitespace",
        "nonnumeric",
        "arabic_indic_digits",
        "superscript_digit",
        "zero",
        "negative",
        "leading_plus",
        "underscore",
        "embedded_space",
        "decimal",
        "int32_overflow",
        "int63_overflow",
        "hundred_digit_pid",
        "over_int_digit_limit",
        "none_content",
    ],
)
def test_service_pid_file_malformed_values_fail_closed(tmp_path, monkeypatch, raw_text):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    pid_path = _service_pid_path_for(marker / "home")
    if raw_text is None:
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text("placeholder")
        original = module.read_bounded_pid_file

        def fake_read_bounded(path, limit):
            if path == pid_path:
                return None
            return original(path, limit)

        monkeypatch.setattr(module, "read_bounded_pid_file", fake_read_bounded)
    else:
        _write_service_pid(marker / "home", raw_text)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    sampler = _service_sampler(module, marker, {10: root, 50: service})

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"]
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known
    assert result["cleanup_unverified_processes"] >= 1
    assert result["cleanup_uncertain_identities"]


@pytest.mark.parametrize("mode", ["directory", "permission_error"])
def test_service_pid_file_read_error_fails_closed(tmp_path, monkeypatch, mode):
    module = resource_module()
    marker = tmp_path / "owned-run"
    pid_path = _service_pid_path_for(marker / "home")
    if mode == "directory":
        pid_path.mkdir(parents=True)
    else:
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text("50")
        original = module.read_bounded_pid_file

        def fake_read_bounded(path, limit):
            if path == pid_path:
                raise PermissionError("denied")
            return original(path, limit)

        monkeypatch.setattr(module, "read_bounded_pid_file", fake_read_bounded)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    sampler = _service_sampler(module, marker, {10: root, 50: service})

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known
    assert result["cleanup_unverified_processes"] >= 1


@pytest.mark.parametrize(
    "conflict_case",
    [
        "known",
        "service",
        "pruned",
        "cleanup_uncertain",
        "excluded",
        "marker_unverified",
        "child_unverified",
        "ledger_details",
        "browser_roles",
        "pruned_dropped",
    ],
)
def test_service_pid_file_reuse_evidence_conflicts_fail_closed(tmp_path, monkeypatch, conflict_case):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.terminate = lambda: pytest.fail("conflicting service must not be terminated")
    service.kill = lambda: pytest.fail("conflicting service must not be killed")
    processes = {10: root, 50: service}
    sampler = _service_sampler(module, marker, processes)
    if conflict_case == "known":
        sampler._known.add((50, 199.0))
    elif conflict_case == "service":
        sampler._service_identities.add((50, 199.0))
    elif conflict_case == "pruned":
        sampler._pruned_known[(50, 199.0)] = "pid_reused"
    elif conflict_case == "cleanup_uncertain":
        sampler._cleanup_uncertain[(50, 199.0)] = "pid_reused"
    elif conflict_case == "excluded":
        sampler._excluded_identities.add((50, 199.0))
    elif conflict_case == "marker_unverified":
        sampler._marker_unverified.add(50)
    elif conflict_case == "child_unverified":
        sampler._child_identity_unverified.add((50, -1.0))
    elif conflict_case == "ledger_details":
        sampler._ledger.observe([module.ProcessReading(50, 199.0, 100, 0.1, None)])
    elif conflict_case == "browser_roles":
        sampler._browser_roles[(50, 199.0)] = True
    elif conflict_case == "pruned_dropped":
        sampler._pruned_known_dropped = 1
    else:
        raise AssertionError(conflict_case)

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert {"pid": 50, "created_at": 200.0} not in result["service_identities"]
    assert (50, 200.0) not in sampler._known
    assert (50, 200.0) not in sampler._service_identities
    assert any(item["reason"] == "service_identity_conflict" for item in result["cleanup_uncertain_identities"])
    processes.pop(10)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


def test_service_pid_file_malformed_value_does_not_escape_sample(tmp_path, monkeypatch):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    _write_service_pid(marker / "home", "\u00b2")
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    sampler = _service_sampler(module, marker, {10: root, 50: service})
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known


def test_service_pid_file_observed_after_parent_exit_is_registered(tmp_path, monkeypatch):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.environ = lambda: {"HOME": str(marker / "home")}
    processes = {10: root, 50: service}
    sampler = _service_sampler(module, marker, processes)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    processes.pop(10)
    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["service_identities"] == [{"pid": 50, "created_at": 200.0}]
    assert (50, 200.0) in sampler._known
    assert sampler._pruned_known.get((10, 100.0)) == "gone"


def test_service_pid_file_exact_known_and_service_identities_are_idempotent(tmp_path):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.environ = lambda: {"HOME": str(marker / "home")}
    sampler = _service_sampler(module, marker, {10: root, 50: service})
    sampler._known.add((50, 200.0))
    sampler._service_identities.add((50, 200.0))

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["service_identities"] == [{"pid": 50, "created_at": 200.0}]
    assert result["cleanup_unverified_processes"] == 0


def test_service_pid_file_rejects_root_and_controller_pids(tmp_path, monkeypatch):
    module = resource_module()
    from benchmarks.interactive.adapters.service_roots import ServiceIdentity

    marker = _service_pid_marker(tmp_path)
    _write_service_pid(marker / "home", "10")
    root = FakeProcess(10, 100.0)
    sampler = _service_sampler(module, marker, {10: root})
    sampler._observe_service_pid_file()
    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["service_identities"] == []
    assert (10, 100.0) not in sampler._service_identities

    _write_service_pid(marker / "home", "50")
    service = FakeProcess(50, 200.0)
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: {10: root, 50: service}[pid],
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
        controller_identity=ServiceIdentity(50, 200.0),
    )
    sampler._observe_service_pid_file()
    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known


@pytest.mark.parametrize(
    ("root_created", "service_created", "accepted"),
    [
        (100.0, 100.0, True),
        (100.0, 100.5, True),
        (100.0, 99.999, False),
        (None, 100.0, False),
        (0.0, 100.0, False),
        (-1.0, 100.0, False),
        (math.nan, 100.0, False),
        (math.inf, 100.0, False),
    ],
)
def test_service_pid_file_strict_cohort_root_boundary(tmp_path, root_created, service_created, accepted):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, root_created)
    service = FakeProcess(50, service_created)
    service.environ = lambda: {"HOME": str(marker / "home")}
    sampler = _service_sampler(module, marker, {10: root, 50: service})

    sampler._observe_service_pid_file()

    result = sampler.result()
    if accepted:
        assert result["fatal_read_errors"] == 0
        assert result["service_identities"] == [{"pid": 50, "created_at": service_created}]
        assert (50, service_created) in sampler._known
    else:
        assert result["fatal_read_errors"] == 1
        assert result["service_identities"] == []
        assert (50, service_created) not in sampler._known
        assert any(item["reason"] == "service_identity_conflict" for item in result["cleanup_uncertain_identities"])


@pytest.mark.parametrize(
    ("case_name", "expected_fatal", "expected_registered"),
    [
        ("matching_exit_nosuch", 0, False),
        ("matching_exit_zombie", 0, False),
        ("mismatched_exit_nosuch", 1, False),
        ("mismatched_exit_zombie", 1, False),
        ("wrong_factory_pid", 1, False),
        ("invalid_create_time", 1, False),
        ("not_running", 1, False),
        ("zombie_status", 0, False),
        ("dead_status", 0, False),
        ("malformed_running", 1, False),
        ("malformed_status", 1, False),
        ("running_error", 1, False),
        ("status_error", 1, False),
        ("create_time_error", 1, False),
    ],
)
def test_service_pid_file_live_and_identity_guards(tmp_path, case_name, expected_fatal, expected_registered):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    if case_name == "not_running":
        service.is_running = lambda: False
    elif case_name == "zombie_status":
        service.state = "zombie"
    elif case_name == "dead_status":
        service.state = "dead"
    elif case_name == "malformed_running":
        service.is_running = lambda: 1
    elif case_name == "malformed_status":
        service.state = "bogus"
    elif case_name == "running_error":
        service.is_running = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(50))
    elif case_name == "status_error":
        service.status = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(50))
    elif case_name == "create_time_error":
        service.create_time = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(50))
    elif case_name == "invalid_create_time":
        service.created_at = None

    def factory(pid):
        if pid == 10:
            return root
        if pid == 50:
            if case_name == "matching_exit_nosuch":
                raise module.psutil.NoSuchProcess(50)
            if case_name == "matching_exit_zombie":
                raise module.psutil.ZombieProcess(50)
            if case_name == "mismatched_exit_nosuch":
                raise module.psutil.NoSuchProcess(51)
            if case_name == "mismatched_exit_zombie":
                raise module.psutil.ZombieProcess(51)
            if case_name == "wrong_factory_pid":
                return FakeProcess(51, 200.0)
            return service
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == expected_fatal
    assert result["service_identities"] == []
    assert ((50, 200.0) in sampler._known) is expected_registered
    if expected_fatal:
        assert result["read_error_details"][0]["operation"] == "service_pid_file"
        assert result["cleanup_unverified_processes"] >= 1
        assert result["cleanup_uncertain_identities"]
    else:
        assert result["cleanup_unverified_processes"] == 0


@pytest.mark.parametrize(
    "failure_mode",
    [
        "access_denied",
        "type_error",
        "children_none",
        "children_scalar",
        "children_bad_item",
        "children_raising_iter",
    ],
)
def test_live_processes_children_failure_latches_after_parent_exit(monkeypatch, failure_mode):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    if failure_mode == "access_denied":
        root.children = lambda recursive=True: (_ for _ in ()).throw(module.psutil.AccessDenied(10))
    elif failure_mode == "type_error":
        root.children = lambda recursive=True: (_ for _ in ()).throw(TypeError("children unavailable"))
    elif failure_mode == "children_none":
        root.children = lambda recursive=True: None
    elif failure_mode == "children_scalar":
        root.children = lambda recursive=True: "not-children"
    elif failure_mode == "children_bad_item":
        root.children = lambda recursive=True: [None]
    elif failure_mode == "children_raising_iter":

        class RaisingIter:
            def __iter__(self):
                raise RuntimeError("iterator failed")

        root.children = lambda recursive=True: RaisingIter()
    else:
        raise AssertionError(failure_mode)
    processes = {10: root}
    sampler = fake_sampler(module, processes)

    first_live = sampler.live_processes()
    first = sampler.result()
    assert first["fatal_read_errors"] >= 1
    assert first["read_error_details"][0]["operation"] in {"children", "child_identity"}
    assert sampler._child_identity_unverified
    if failure_mode in {"access_denied", "type_error", "children_none", "children_scalar", "children_raising_iter"}:
        assert first_live == {}

    processes.pop(10)
    second_live = sampler.live_processes()
    second = sampler.result()
    assert second_live == {}
    assert second["cleanup_unverified_processes"] >= 1
    assert sampler._child_identity_unverified
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


def test_live_processes_parent_recheck_and_exit_failures_latch(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    closing = FakeProcess(10, 1.0)
    closing.state = "bogus"
    calls = {"count": 0}

    def factory(pid):
        if pid == 10:
            calls["count"] += 1
            return root if calls["count"] == 1 else closing
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_reader=None, footprint_supported=False)
    live = sampler.live_processes()

    assert live == {}
    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert (10, 1.0) in sampler._child_identity_unverified
    assert result["cleanup_unverified_processes"] >= 1

    module.psutil.process_iter = lambda attrs: []
    sampler._known.clear()
    sampler.live_processes()
    result = sampler.result()
    assert result["cleanup_unverified_processes"] >= 1
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


@pytest.mark.parametrize("mode", ["mismatched_nosuch", "mismatched_zombie", "generic_error"])
def test_live_processes_parent_lookup_exit_failures_latch(monkeypatch, mode):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    if mode == "mismatched_nosuch":
        root.is_running = lambda: (_ for _ in ()).throw(module.psutil.NoSuchProcess(99))
    elif mode == "mismatched_zombie":
        root.is_running = lambda: (_ for _ in ()).throw(module.psutil.ZombieProcess(99))
    else:
        root.is_running = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(10))
    processes = {10: root}
    sampler = fake_sampler(module, processes)

    sampler.live_processes()
    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert (10, 1.0) in sampler._child_identity_unverified

    processes.pop(10)
    sampler.live_processes()
    result = sampler.result()
    assert result["cleanup_unverified_processes"] >= 1
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


@pytest.mark.parametrize("clock_mode", ["none", "drifted", "raises"])
def test_constructor_clock_fault_latches_cleanup_uncertainty(monkeypatch, clock_mode):
    module = resource_module()
    stable = (1000.0, 500.0, 400.0)
    drifted = (990.0, 500.0, 400.0)
    if clock_mode == "none":
        monkeypatch.setattr(module, "_clock_reading", lambda: None)
    elif clock_mode == "drifted":
        readings = iter([stable, drifted])
        monkeypatch.setattr(module, "_clock_reading", lambda: next(readings, drifted))
    else:
        monkeypatch.setattr(module, "_clock_reading", lambda: (_ for _ in ()).throw(OSError("clock unavailable")))

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=lambda pid: FakeProcess(10, 1.0),
        footprint_reader=None,
        footprint_supported=False,
    )

    result = sampler.result()
    assert result["clock_boundary_fault_latched"] is True
    assert result["discovery_clock_boundary_stable"] is False
    assert result["cleanup_unverified_processes"] >= 1
    assert result["unverified_processes"] >= 1


def test_clock_reading_returns_none_on_introspection_failure(monkeypatch):
    module = resource_module()
    original = module._original_clock_reading
    monkeypatch.setattr(module.time, "time", lambda: (_ for _ in ()).throw(OSError("clock unavailable")))
    assert original() is None


def test_revalidate_identity_clock_note_and_strict_types(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    process = FakeProcess(20, 2.0)
    sampler = fake_sampler(module, {10: root, 20: process})
    anchor = sampler._clock_anchor
    assert anchor is not None
    monkeypatch.setattr(module, "_clock_reading", lambda: (anchor[0] - 100.0, anchor[1], anchor[2]))

    returned, state = sampler.revalidate_identity((20, 2.0))
    assert returned is process
    assert state == "match"
    assert sampler._clock_fault_latched is True
    assert sampler.result()["cleanup_unverified_processes"] >= 1

    class IntPid(int):
        pass

    class StrStatus(str):
        pass

    sampler2 = fake_sampler(module, {10: root, 20: process})
    returned, state = sampler2.revalidate_identity((IntPid(20), 2.0))
    assert returned is None
    assert state == "invalid_identity"

    process.state = StrStatus("running")
    sampler3 = fake_sampler(module, {10: root, 20: process})
    returned, state = sampler3.revalidate_identity((20, 2.0))
    assert returned is None
    assert state == "unverified:invalid_status"


@pytest.mark.parametrize("value", [True, False, 0, -1, 2**31, 2**63, "20", 20.0])
def test_valid_pid_rejects_malformed_and_oversized_values(value):
    module = resource_module()
    assert module._valid_pid(value) is False


def test_marker_matcher_handles_tmp_aliases_symlinks_and_malformed_paths(monkeypatch):
    module = resource_module()
    root = Path(tempfile.mkdtemp(prefix="ob-r7-marker-", dir="/tmp"))
    try:
        deep = root / "a" / "b" / "c" / "owned-run"
        deep.mkdir(parents=True)
        real_deep = Path(module.os.path.realpath(deep))
        alias = root / "alias"
        alias.symlink_to(deep, target_is_directory=True)

        assert module._command_line_has_marker(["python", f"--user-data-dir={deep}"], str(deep)) is True
        assert module._command_line_has_marker(["python", f"--user-data-dir={deep}"], str(real_deep)) is True
        assert module._command_line_has_marker(["python", f"--user-data-dir={real_deep}"], str(deep)) is True
        assert module._command_line_has_marker(["python", f"--user-data-dir={alias}"], str(deep)) is True
        assert module._command_line_has_marker(["python", f"--user-data-dir={deep}"], str(alias)) is True
        assert module._command_line_has_marker(["python", f"--user-data-dir={alias}/profile"], str(deep)) is True
        assert module._command_line_has_marker(["python", f"--flag=/prefix{deep}"], str(deep)) is False
        assert module._command_line_has_marker(["python", f"--flag={deep}-other"], str(deep)) is False
        assert module._command_line_has_marker(["python", f"--flag={deep}\x00bad"], str(deep)) is False
        assert module._command_line_has_marker(["python", 123], str(deep)) is False

        calls = []
        original_realpath = module.os.path.realpath

        def spy(value):
            calls.append(value)
            return original_realpath(value)

        monkeypatch.setattr(module.os.path, "realpath", spy)
        assert (
            module._command_line_has_marker(
                ["python", "--ratio=1/2", "https://example.com/a/b", "relative/path"], str(deep)
            )
            is False
        )
        assert "--ratio=1/2" not in calls
        assert "https://example.com/a/b" not in calls
        assert "relative/path" not in calls
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Round 8: exact native-service identity, parent/child races, service proof
# ---------------------------------------------------------------------------


def _discovery_fence(module, pid: int, created: float, *, probe_pid: int | None = None):
    return module._DiscoveryEndFence(
        probe_id=1,
        pid=pid,
        capture_phase="final",
        sample_index=0,
        elapsed_s=0.0,
        same_identity=True,
        state="alive",
        fence=module._IdentityProbe(
            ctime=created,
            status="running",
            running=True,
            error_type=None,
            errno=None,
            pid=pid if probe_pid is None else probe_pid,
        ),
        barrier_phase="final",
        barrier_sample_index=0,
        barrier_epoch=0,
        validated_exit=False,
        exit_signal="none",
        error_type="AccessDenied",
        error_pid=None,
        error_pid_present=False,
        error_pid_valid=False,
        error_pid_match=None,
        effective_uid=None,
        current_effective_uid=None,
    )


def test_enrolled_native_service_exact_identity_is_not_a_conflict(tmp_path, monkeypatch):
    module = resource_module()
    sampler, _processes, controller, service = enrolled_sampler(tmp_path)
    sampler.enroll_native_service(service, controller=controller)
    _write_service_pid(tmp_path / "home", "73")
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert {"pid": 73, "created_at": 7.3} in result["service_identities"]
    assert result["native_service_roots_observed"] is True


def test_enrolled_native_service_same_pid_replacement_conflicts(tmp_path):
    sampler, processes, controller, service = enrolled_sampler(tmp_path)
    sampler.enroll_native_service(service, controller=controller)
    _write_service_pid(tmp_path / "home", "73")
    replacement = FakeProcess(73, 8.0)
    replacement.environ = lambda: {"HOME": str(tmp_path / "home")}
    replacement.terminate = lambda: pytest.fail("replacement must not be terminated")
    replacement.kill = lambda: pytest.fail("replacement must not be killed")
    processes[73] = replacement

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert (73, 8.0) not in sampler._known
    assert {"pid": 73, "created_at": 8.0} not in result["service_identities"]
    assert any(
        item["pid"] == 73 and item["reason"] == "service_identity_conflict"
        for item in result["cleanup_uncertain_identities"]
    )


@pytest.mark.parametrize(
    ("failure_mode", "prune_reason"),
    [
        ("children_nosuch_gone", "gone"),
        ("children_nosuch_replaced", "pid_reused"),
        ("children_zombie", "gone"),
        ("children_value_error_gone", "gone"),
        ("children_malformed_none_gone", "gone"),
        ("closing_gone", "gone"),
        ("closing_gone_reparented", "gone"),
        ("closing_reused", "pid_reused"),
        ("closing_reused_error", "pid_reused"),
    ],
)
def test_parent_children_enumeration_exit_race_reconciles(failure_mode, prune_reason, tmp_path, monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes, marker=str(tmp_path / "owned-run"))

    if failure_mode == "children_nosuch_gone":

        def children(recursive=True):
            processes.pop(10, None)
            raise module.psutil.NoSuchProcess(10)

        root.children = children
    elif failure_mode == "children_nosuch_replaced":

        def children(recursive=True):
            processes[10] = FakeProcess(10, 99.0)
            raise module.psutil.NoSuchProcess(10)

        root.children = children
    elif failure_mode == "children_zombie":

        def children(recursive=True):
            root.state = module.psutil.STATUS_ZOMBIE
            raise module.psutil.ZombieProcess(10)

        root.children = children
    elif failure_mode == "children_value_error_gone":

        def children(recursive=True):
            processes.pop(10, None)
            raise ValueError("children result is malformed")

        root.children = children
    elif failure_mode == "children_malformed_none_gone":

        def children(recursive=True):
            processes.pop(10, None)
            return None

        root.children = children
    elif failure_mode in {"closing_gone", "closing_gone_reparented"}:

        def children(recursive=True):
            processes.pop(10, None)
            if failure_mode == "closing_gone_reparented":
                child._ppid = 1
            return [child]

        root.children = children
    elif failure_mode == "closing_reused":

        def children(recursive=True):
            processes[10] = FakeProcess(10, 99.0)
            return [child]

        root.children = children
    else:

        def children(recursive=True):
            replacement = FakeProcess(10, 99.0)
            replacement.status = lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(10))
            processes[10] = replacement
            return [child]

        root.children = children

    live = sampler.live_processes()

    assert live == {}
    assert (20, 2.0) not in sampler._known
    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] >= 1
    assert result["read_error_details"][0]["operation"] == "children"
    assert result["read_error_details"][0]["resolution"] in {"gone", "zombie", "replaced"}
    assert (10, 1.0) not in sampler._child_identity_unverified
    assert sampler._pruned_known[(10, 1.0)] == prune_reason
    assert result["children_exit_races"] == 1
    assert result["children_exit_reconciled"] == 0
    assert result["children_exit_unreconciled"] == 1
    if prune_reason == "pid_reused":
        assert (10, 1.0) in sampler._cleanup_uncertain

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    sampler.discover_orphans()
    assert sampler.result()["children_exit_unreconciled"] == 1

    benign = DiscoveryProcess(60, ["python", "--unrelated"], created_at=2.0, ppid_value=1)
    processes[60] = FakeProcess(60, 2.0)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [benign])
    sampler.discover_orphans()
    reconciled = sampler.result()
    assert reconciled["children_exit_reconciled"] == 1
    assert reconciled["children_exit_unreconciled"] == 0


@pytest.mark.parametrize(
    "failure_mode",
    [
        "children_nosuch_live",
        "children_value_error_live",
        "children_malformed_none_live",
        "closing_invalid",
    ],
)
def test_parent_children_race_with_live_or_ambiguous_parent_latches(failure_mode):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)
    if failure_mode == "children_nosuch_live":
        root.children = lambda recursive=True: (_ for _ in ()).throw(module.psutil.NoSuchProcess(10))
    elif failure_mode == "children_value_error_live":
        root.children = lambda recursive=True: (_ for _ in ()).throw(ValueError("malformed children"))
    elif failure_mode == "children_malformed_none_live":
        root.children = lambda recursive=True: None
    else:

        def children(recursive=True):
            root.state = "bogus"
            return [child]

        root.children = children

    sampler.live_processes()

    result = sampler.result()
    assert result["fatal_read_errors"] >= 1
    assert result["children_exit_races"] == 0
    assert (20, 2.0) not in sampler._known
    assert (10, 1.0) in sampler._child_identity_unverified


def test_parent_children_two_exit_races_reconcile_together(tmp_path, monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    second = FakeProcess(30, 3.0)
    processes = {10: root, 30: second}

    def gone_root(recursive=True):
        processes.pop(10, None)
        raise module.psutil.NoSuchProcess(10)

    def gone_second(recursive=True):
        processes.pop(30, None)
        raise module.psutil.NoSuchProcess(30)

    root.children = gone_root
    second.children = gone_second
    sampler = fake_sampler(module, processes, marker=str(tmp_path / "owned-run"))
    sampler._known.add((30, 3.0))
    sampler.live_processes()
    assert sampler.result()["children_exit_races"] == 2
    assert sampler.result()["children_exit_unreconciled"] == 2

    benign = DiscoveryProcess(60, ["python", "--unrelated"], created_at=2.0, ppid_value=1)
    processes[60] = FakeProcess(60, 2.0)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [benign])
    sampler.discover_orphans()
    result = sampler.result()
    assert result["children_exit_reconciled"] == 2
    assert result["children_exit_unreconciled"] == 0


def test_discovery_scan_with_read_error_does_not_reconcile_children_exit_races(tmp_path, monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    processes = {10: root}

    def children(recursive=True):
        processes.pop(10, None)
        raise module.psutil.NoSuchProcess(10)

    root.children = children
    sampler = fake_sampler(module, processes, marker=str(tmp_path / "owned-run"))
    sampler.live_processes()
    assert sampler.result()["children_exit_unreconciled"] == 1

    processes[60] = FakeProcess(60, 10.0)
    candidate = DiscoveryProcess(
        60,
        lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(60)),
        created_at=10.0,
        ppid_value=1,
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [candidate])
    sampler.discover_orphans()
    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["children_exit_reconciled"] == 0
    assert result["children_exit_unreconciled"] == 1


def test_observation_ok_requires_current_typed_method_and_reconciliation():
    module = resource_module()
    valid = valid_resource_observation(module)
    assert module.observation_ok(valid, {"verified": True}) is True
    missing_version = dict(valid)
    missing_version.pop("sampler_method_version")
    assert module.observation_ok(missing_version, {"verified": True}) is False
    assert module.observation_ok({**valid, "sampler_method_version": 10}, {"verified": True}) is False
    missing_counter = dict(valid)
    missing_counter.pop("children_exit_unreconciled")
    assert module.observation_ok(missing_counter, {"verified": True}) is False
    assert module.observation_ok({**valid, "children_exit_unreconciled": False}, {"verified": True}) is False
    assert (
        module.observation_ok(
            {**valid, "children_exit_races": 2, "children_exit_reconciled": 1, "children_exit_unreconciled": 0},
            {"verified": True},
        )
        is False
    )


def test_child_identity_exit_fence_retries_ambiguous_probe_until_gone(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    child.create_time = lambda: (_ for _ in ()).throw(ValueError("partial /proc stat read"))
    root.children = lambda recursive=True: [child]
    calls = {"n": 0}

    def factory(pid):
        if pid == 10:
            return root
        if pid == 20:
            calls["n"] += 1
            if calls["n"] <= 3:
                return child
            raise module.psutil.NoSuchProcess(20)
        raise module.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(module, "_raw_proc_exit_state", lambda pid: None)
    monkeypatch.setattr(module, "_CHILD_IDENTITY_EXIT_PROBE_DELAY_SECONDS", 0.0001)
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
    )

    live = sampler.live_processes()
    result = sampler.result()

    assert set(live) == {(10, 1.0)}
    assert calls["n"] == 4
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert (20, -1.0) not in sampler._child_identity_unverified
    detail = result["read_error_details"][0]
    assert detail["resolution"] == "gone"
    assert detail["resolution_probe"]["running"] is False


@pytest.mark.parametrize("closing_ppid", [None, "1", True, -1])
def test_child_closing_ppid_malformed_latches(closing_ppid):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    values = iter([10, closing_ppid])
    child.ppid = lambda: next(values, closing_ppid)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] >= 1
    assert result["read_error_details"][0]["operation"] == "child_identity"
    assert result["read_error_details"][0]["error_stage"] == "child_recheck_ppid_invalid"
    assert (20, -1.0) in sampler._child_identity_unverified
    assert (20, 2.0) not in sampler._known
    processes.clear()
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


def test_child_closing_ppid_reparent_with_same_identity_adopts():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    values = iter([10, 99])
    child.ppid = lambda: next(values, 99)
    root.descendants = [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert (20, 2.0) in sampler._known
    assert (20, -1.0) not in sampler._child_identity_unverified


@pytest.mark.parametrize("closing_ctime", [None, math.inf, math.nan, True, -1, 99.0])
def test_child_closing_create_time_mismatch_or_malformed_latches(closing_ctime):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    values = iter([2.0, closing_ctime])
    child.create_time = lambda: next(values, closing_ctime)
    root.descendants = [child]
    processes = {10: root, 20: child}
    sampler = fake_sampler(module, processes)

    sampler.sample()

    result = sampler.result()
    assert result["fatal_read_errors"] >= 1
    assert result["read_error_details"][0]["operation"] == "child_identity"
    assert (20, -1.0) in sampler._child_identity_unverified
    assert (20, 2.0) not in sampler._known
    processes.clear()
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


@pytest.mark.parametrize(
    "environment",
    [
        None,
        {},
        {"HOME": "/outside"},
        {"HOME": "relative/path"},
        {"HOME": "\x00"},
        {"HOME": 123},
        ["HOME"],
    ],
)
def test_first_service_observation_requires_run_scoped_environment(tmp_path, environment):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)

    def environ():
        if environment is None:
            raise module.psutil.AccessDenied(50)
        return environment

    service.environ = environ
    sampler = _service_sampler(module, marker, {10: root, 50: service})

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known
    assert any(
        item["pid"] == 50 and item["reason"] == "service_identity_conflict"
        for item in result["cleanup_uncertain_identities"]
    )


def test_first_service_observation_accepts_run_scoped_config_dir(tmp_path):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.environ = lambda: {"OPENBROWSER_CONFIG_DIR": str(marker / "config")}
    sampler = _service_sampler(module, marker, {10: root, 50: service})

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["service_identities"] == [{"pid": 50, "created_at": 200.0}]


def test_first_service_observation_rejected_after_latched_clock_fault(tmp_path, monkeypatch):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    stable = (1000.0, 500.0, 400.0)
    drifted = (990.0, 500.0, 400.0)
    readings = iter([stable, drifted])
    monkeypatch.setattr(module, "_clock_reading", lambda: next(readings, drifted))
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.environ = lambda: {"HOME": str(marker / "home")}
    sampler = _service_sampler(module, marker, {10: root, 50: service})
    assert sampler._clock_fault_latched is True

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known


@pytest.mark.parametrize(
    "conflict_case",
    [
        "native_service",
        "fatal_identity",
        "raw_fatal_identity",
        "discovery_fence_pid",
        "discovery_fence_probe_pid",
        "discovery_unresolved",
        "unverified",
        "service_unavailable",
    ],
)
def test_service_pid_file_round8_reuse_evidence_conflicts_fail_closed(tmp_path, monkeypatch, conflict_case):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.environ = lambda: {"HOME": str(marker / "home")}
    service.terminate = lambda: pytest.fail("conflicting service must not be terminated")
    service.kill = lambda: pytest.fail("conflicting service must not be killed")
    sampler = _service_sampler(module, marker, {10: root, 50: service})
    if conflict_case == "native_service":
        from benchmarks.interactive.adapters.service_roots import NativeServiceProof, ServiceIdentity, ServiceSource

        sampler._native_services[(50, 199.0)] = NativeServiceProof(
            ServiceIdentity(50, 199.0), "/usr/bin/python3", str(marker), ServiceSource.PID_FILE
        )
    elif conflict_case == "fatal_identity":
        sampler._ledger.fatal_read_identities.add((50, 199.0))
    elif conflict_case == "raw_fatal_identity":
        sampler._ledger.raw_fatal_read_identities.add((50, 199.0))
    elif conflict_case == "discovery_fence_pid":
        sampler._discovery_end_fences.append(_discovery_fence(module, 50, 199.0, probe_pid=999))
    elif conflict_case == "discovery_fence_probe_pid":
        sampler._discovery_end_fences.append(_discovery_fence(module, 999, 199.0, probe_pid=50))
    elif conflict_case == "discovery_unresolved":
        sampler._discovery_pid_unresolved_counts[50] = 1
    elif conflict_case == "unverified":
        sampler._unverified.add((50, 199.0))
    elif conflict_case == "service_unavailable":
        sampler._service_pid_unavailable.add(50)
    else:
        raise AssertionError(conflict_case)

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 1
    assert result["read_error_details"][0]["operation"] == "service_pid_file"
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known
    assert any(item["reason"] == "service_identity_conflict" for item in result["cleanup_uncertain_identities"])


def test_scored_cleanup_with_remaining_processes_aborts_lane(monkeypatch, tmp_path):
    module = resource_module()
    output = tmp_path / "scored-leftover.jsonl"
    calls = []
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        calls.append(sample)
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": {
                "verified": True,
                "remaining": [{"pid": 1, "created_at": 1.0}],
                "unverified_processes": 0,
                "errors": [],
            },
            "worker_timed_out": False,
        }

    monkeypatch.setattr(module, "run_sample", run_sample)

    module.run_lane(["a"], ["tabs"], 2, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1)
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert calls == [0]
    assert terminal["aborted"] is True
    assert terminal["cleanup_verified"] is False
    assert terminal["valid"] is False


def test_service_pid_file_nested_context_layout_is_observed(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    home = marker / "20261225T055841Z" / "tabs-openbrowser-fast-s0" / "home"
    _write_service_pid(home, "50")
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.environ = lambda: {"HOME": str(home)}
    sampler = _service_sampler(module, marker, {10: root, 50: service})

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["service_identities"] == [{"pid": 50, "created_at": 200.0}]
    assert (50, 200.0) in sampler._known


def test_service_pid_file_one_star_context_layout_is_observed(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    home = marker / "ch-20261225T055841Z" / "home"
    _write_service_pid(home, "50")
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, 200.0)
    service.environ = lambda: {"HOME": str(home)}
    sampler = _service_sampler(module, marker, {10: root, 50: service})

    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["service_identities"] == [{"pid": 50, "created_at": 200.0}]
    assert (50, 200.0) in sampler._known


@pytest.mark.parametrize(
    "mode",
    ["not_running", "zombie", "dead", "matching_nosuch", "matching_zombie"],
)
def test_service_pid_file_unavailable_target_latches_against_later_reuse(tmp_path, monkeypatch, mode):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    root = FakeProcess(10, 100.0)
    first = FakeProcess(50, 200.0)
    first.environ = lambda: {"HOME": str(marker / "home")}
    if mode == "not_running":
        first.is_running = lambda: False
    elif mode == "zombie":
        first.state = "zombie"
    elif mode == "dead":
        first.state = "dead"
    replacement = FakeProcess(50, 300.0)
    replacement.environ = lambda: {"HOME": str(marker / "home")}
    replacement.terminate = lambda: pytest.fail("replacement must not be terminated")
    replacement.kill = lambda: pytest.fail("replacement must not be killed")
    phase = {"value": 1, "root_alive": True}
    service_probes = {"n": 0}

    def factory(pid):
        if pid == 10:
            if phase["root_alive"]:
                return root
            raise module.psutil.NoSuchProcess(10)
        if pid != 50:
            raise module.psutil.NoSuchProcess(pid)
        if phase["value"] == 1:
            service_probes["n"] += 1
            if mode == "matching_nosuch":
                raise module.psutil.NoSuchProcess(50)
            if mode == "matching_zombie":
                raise module.psutil.ZombieProcess(50)
            if mode == "not_running" and service_probes["n"] > 1:
                raise module.psutil.NoSuchProcess(50)
            return first
        return replacement

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    sampler._observe_service_pid_file()
    first_result = sampler.result()
    assert first_result["fatal_read_errors"] == 0
    assert first_result["service_identities"] == []
    assert first_result["service_pid_unavailable"] == [50]

    phase["value"] = 2
    sampler._observe_service_pid_file()
    second_result = sampler.result()
    assert second_result["fatal_read_errors"] == 1
    assert second_result["read_error_details"][0]["operation"] == "service_pid_file"
    assert second_result["service_identities"] == []
    assert (50, 300.0) not in sampler._known
    assert any(
        item["pid"] == 50 and item["reason"] == "service_identity_conflict"
        for item in second_result["cleanup_uncertain_identities"]
    )
    phase["root_alive"] = False
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert cleanup["verified"] is False


def test_service_pid_file_latched_unavailable_pid_does_not_block_new_pid(tmp_path):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    pid_path = _service_pid_path_for(marker / "home")
    root = FakeProcess(10, 100.0)
    gone = FakeProcess(50, 200.0)
    gone.environ = lambda: {"HOME": str(marker / "home")}
    gone.state = "zombie"
    fresh = FakeProcess(60, 300.0)
    fresh.environ = lambda: {"HOME": str(marker / "home")}
    processes = {10: root, 50: gone}
    sampler = _service_sampler(module, marker, processes)
    sampler._observe_service_pid_file()
    assert sampler.result()["service_pid_unavailable"] == [50]

    pid_path.write_text("60")
    processes[60] = fresh
    sampler._observe_service_pid_file()

    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["service_identities"] == [{"pid": 60, "created_at": 300.0}]
    assert result["service_pid_unavailable"] == [50]


def test_recursive_descendants_are_adopted_from_the_enumerated_tree():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    grandchild = FakeProcess(30, 3.0)
    child._ppid = 10
    grandchild._ppid = 20
    root.children = lambda recursive=True: [child, grandchild]
    sampler = fake_sampler(module, {10: root, 20: child, 30: grandchild})

    sampler.sample()
    live = sampler.live_processes()

    assert set(live) == {(10, 1.0), (20, 2.0), (30, 3.0)}
    assert (20, 2.0) in sampler._known and (30, 3.0) in sampler._known
    result = sampler.result()
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    assert result["observed_child_processes"] == 2


def test_reparented_grandchild_latches_when_intermediate_exits_during_identity_read():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    grandchild = FakeProcess(30, 3.0)
    child._ppid = 10
    grandchild._ppid = 20
    child.create_time = lambda: (_ for _ in ()).throw(module.psutil.NoSuchProcess(20))
    root.children = lambda recursive=True: [child, grandchild]
    sampler = fake_sampler(module, {10: root, 20: child, 30: grandchild})

    live = sampler.live_processes()

    assert (10, 1.0) in live
    assert (30, 3.0) not in live
    assert (30, 3.0) not in sampler._known
    assert (30, -1.0) in sampler._child_identity_unverified
    result = sampler.result()
    assert result["fatal_read_errors"] >= 1
    assert result["unverified_processes"] >= 1
    assert result["cleanup_unverified_processes"] >= 1
    assert module.observation_ok(result, {"verified": True}) is False


def test_out_of_tree_child_parent_latches_instead_of_silent_skip():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 1
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    live = sampler.live_processes()

    assert set(live) == {(10, 1.0)}
    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    result = sampler.result()
    assert result["fatal_read_errors"] >= 1
    detail = result["read_error_details"][0]
    assert detail["error_stage"] == "child_lineage_out_of_tree"
    assert detail["resolution"] == "unknown"
    probe = detail["resolution_probe"]
    assert probe["operation"] == "create_time"
    assert probe["expected_ctime"] == 2.0
    assert probe["expected_ctime_present"] is True
    assert probe["expected_ctime_valid"] is True
    assert probe["factory_pid"] == 20
    assert probe["ctime"] == 2.0
    assert probe["status"] == "running"
    assert probe["running"] is True
    assert probe["error_type"] == "ValueError"


def test_out_of_tree_child_exit_mid_read_reconciles(monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 1
    root.children = lambda recursive=True: [child]
    calls = {"n": 0}

    def factory(pid):
        if pid == 10:
            return root
        if pid == 20:
            calls["n"] += 1
            if calls["n"] == 1:
                return child
            raise module.psutil.NoSuchProcess(20)
        raise module.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(module, "_CHILD_IDENTITY_EXIT_PROBE_DELAY_SECONDS", 0.0001)
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
    )

    sampler.sample()

    result = sampler.result()
    assert calls["n"] == 2
    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) not in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert result["unverified_processes"] == 0
    detail = result["read_error_details"][0]
    assert detail["operation"] == "child_identity"
    assert detail["error_stage"] == "child_lineage_out_of_tree"
    assert detail["resolution"] == "gone"
    probe = detail["resolution_probe"]
    assert probe["operation"] == "create_time"
    assert probe["expected_ctime"] == 2.0
    assert probe["expected_ctime_present"] is True
    assert probe["expected_ctime_valid"] is True
    assert probe["factory_pid"] is None
    assert probe["ctime"] is None
    assert probe["status"] is None
    assert probe["running"] is False
    assert probe["error_type"] == "ValueError"


def _marker_child(module, marker, *, environ=None, cmdline=None, pid=20, created_at=2.0):
    child = FakeProcess(pid, created_at)
    child._ppid = 1
    child.environ = environ if callable(environ) else (lambda: environ)
    child.cmdline = cmdline if callable(cmdline) else (lambda: cmdline if cmdline is not None else ["python"])
    return child


def test_out_of_tree_live_child_marker_environment_adopts(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(module, marker, environ={"HOME": str(marker / "home")})
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child}, marker=str(marker))

    live = sampler.live_processes()
    result = sampler.result()

    assert set(sampler._known) == {(10, 1.0), (20, 2.0)}
    assert (20, 2.0) not in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    assert (20, 2.0) in live
    assert result["child_lineage_adoptions_dropped"] == 0
    adoptions = result["child_lineage_adoptions"]
    assert len(adoptions) == 1
    assert adoptions[0]["pid"] == 20
    assert adoptions[0]["created_at"] == 2.0
    assert adoptions[0]["reason"] == "child_lineage_out_of_tree"
    assert adoptions[0]["proof"] == "environment"
    assert adoptions[0]["marker_sha256"] == hashlib.sha256(str(marker).encode()).hexdigest()
    assert adoptions[0]["probe"]["ctime"] == 2.0
    assert adoptions[0]["probe"]["running"] is True


def test_out_of_tree_live_child_marker_command_line_adopts(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(
        module,
        marker,
        environ=lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20)),
        cmdline=["Google Chrome", f"--user-data-dir={marker / 'profile'}"],
    )
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child}, marker=str(marker))

    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) in sampler._known
    assert result["fatal_read_errors"] == 0
    assert result["unverified_processes"] == 0
    adoptions = result["child_lineage_adoptions"]
    assert len(adoptions) == 1
    assert adoptions[0]["proof"] == "command_line"


def test_out_of_tree_live_child_without_marker_still_latches(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(module, marker, environ={"HOME": str(marker)}, cmdline=["python", "unrelated"])
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child}, marker=str(marker))

    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 1
    assert result["unverified_processes"] == 1
    assert result["child_lineage_adoptions"] == []
    detail = result["read_error_details"][0]
    assert detail["error_stage"] == "child_lineage_out_of_tree"
    probe = detail["resolution_probe"]
    assert probe["expected_ctime"] == 2.0
    assert probe["expected_ctime_present"] is True
    assert probe["expected_ctime_valid"] is True


def test_out_of_tree_live_child_marker_prefix_collision_fails_closed(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    collision = f"{marker}-other"
    child = _marker_child(
        module,
        marker,
        environ={"HOME": f"{collision}/home"},
        cmdline=["Google Chrome", f"--user-data-dir={collision}/profile"],
    )
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child}, marker=str(marker))

    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 1
    assert result["child_lineage_adoptions"] == []


def test_out_of_tree_live_child_marker_proof_exit_reconciles(tmp_path, monkeypatch):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(module, marker, environ={"HOME": str(marker / "home")})
    root.children = lambda recursive=True: [child]
    calls = {"n": 0}

    def factory(pid):
        if pid == 10:
            return root
        if pid == 20:
            calls["n"] += 1
            if calls["n"] <= 3:
                return child
            raise module.psutil.NoSuchProcess(20)
        raise module.psutil.NoSuchProcess(pid)

    monkeypatch.setattr(module, "_CHILD_IDENTITY_EXIT_PROBE_DELAY_SECONDS", 0.0001)
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) not in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 0
    assert result["expected_exit_races"] == 1
    assert result["child_lineage_adoptions"] == []
    assert result["read_error_details"][0]["resolution"] == "gone"
    assert result["read_error_details"][0]["resolution_probe"]["expected_ctime"] == 2.0


def test_out_of_tree_live_child_marker_proof_identity_change_latches(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(module, marker, environ={"HOME": str(marker / "home")})
    replacement = _marker_child(module, marker, environ={"HOME": str(marker / "home")})
    replacement.created_at = 99.0
    root.children = lambda recursive=True: [child]
    calls = {"n": 0}

    def factory(pid):
        if pid == 10:
            return root
        if pid == 20:
            calls["n"] += 1
            return replacement if calls["n"] >= 4 else child
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 1
    assert result["child_lineage_adoptions"] == []
    probe = result["read_error_details"][0]["resolution_probe"]
    assert probe["expected_ctime"] == 2.0
    assert probe["ctime"] == 99.0
    assert probe["running"] is True


def test_out_of_tree_live_child_conflicting_environment_uses_command_line(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(
        module,
        marker,
        environ={"HOME": str(marker / "home"), "OPENBROWSER_CONFIG_DIR": f"{marker}-other/config"},
        cmdline=["Google Chrome", f"--user-data-dir={marker / 'profile'}"],
    )
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child}, marker=str(marker))

    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) in sampler._known
    assert result["fatal_read_errors"] == 0
    assert result["child_lineage_adoptions"][0]["proof"] == "command_line"


def test_out_of_tree_live_child_marker_read_denied_latches(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(
        module,
        marker,
        environ=lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20)),
        cmdline=lambda: (_ for _ in ()).throw(module.psutil.AccessDenied(20)),
    )
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child}, marker=str(marker))

    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 1
    assert result["child_lineage_adoptions"] == []


def test_out_of_tree_live_child_marker_proof_opening_identity_change_latches(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(module, marker, environ={"HOME": str(marker / "home")})
    replacement = _marker_child(module, marker, environ={"HOME": str(marker / "home")})
    replacement.created_at = 99.0
    root.children = lambda recursive=True: [child]
    calls = {"n": 0}

    def factory(pid):
        if pid == 10:
            return root
        if pid == 20:
            calls["n"] += 1
            return replacement if calls["n"] == 3 else child
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 1
    assert result["child_lineage_adoptions"] == []
    probe = result["read_error_details"][0]["resolution_probe"]
    assert probe["expected_ctime"] == 2.0
    assert probe["ctime"] == 2.0
    assert probe["running"] is True


def test_out_of_tree_live_child_marker_proof_requires_absolute_marker(tmp_path):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    child = _marker_child(module, marker, environ={"HOME": str(marker / "home")})
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 1
    assert result["child_lineage_adoptions"] == []


def test_out_of_tree_marker_adoption_records_are_bounded(tmp_path, monkeypatch):
    module = resource_module()
    marker = tmp_path / "owned-run"
    (marker / "home").mkdir(parents=True)
    root = FakeProcess(10, 1.0)
    first = _marker_child(module, marker, environ={"HOME": str(marker / "home")}, pid=20, created_at=2.0)
    second = _marker_child(module, marker, environ={"HOME": str(marker / "home")}, pid=21, created_at=2.1)
    root.children = lambda recursive=True: [first, second]
    monkeypatch.setattr(module, "MAX_CHILD_LINEAGE_ADOPTION_RECORDS", 1)
    sampler = fake_sampler(module, {10: root, 20: first, 21: second}, marker=str(marker))

    sampler.live_processes()
    result = sampler.result()

    assert (20, 2.0) in sampler._known and (21, 2.1) in sampler._known
    assert result["fatal_read_errors"] == 0
    assert len(result["child_lineage_adoptions"]) == 1
    assert result["child_lineage_adoptions_dropped"] == 1


def test_cleanup_verification_blocked_by_reconciliation_debt_until_clean_scan(tmp_path, monkeypatch):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    processes = {10: root}

    def children(recursive=True):
        processes.pop(10)
        raise module.psutil.NoSuchProcess(10)

    root.children = children
    marker = tmp_path / "owned-run"
    sampler = fake_sampler(module, processes, marker=str(marker))
    sampler.live_processes()
    assert sampler.result()["children_exit_unreconciled"] == 1

    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [])
    first_cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert first_cleanup["verified"] is False
    assert first_cleanup["unverified_processes"] >= 1

    benign = DiscoveryProcess(60, ["python", "--unrelated"], created_at=2.0, ppid_value=1)
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: [benign])
    sampler.discover_orphans()
    reconciled = sampler.result()
    assert reconciled["children_exit_reconciled"] == 1
    assert reconciled["children_exit_unreconciled"] == 0
    assert reconciled["cleanup_unverified_processes"] == 0

    second_cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    assert second_cleanup["verified"] is True
    assert second_cleanup["unverified_processes"] == 0


def test_observation_ok_requires_strict_evidence_types_and_zero_unverified():
    module = resource_module()
    valid = valid_resource_observation(module)
    assert module.observation_ok(valid, {"verified": True}) is True

    bad_resources = [
        {**valid, "fatal_read_errors": False},
        {**valid, "fatal_read_errors": 0.0},
        {**valid, "peak_tree_rss_bytes": float("nan")},
        {**valid, "peak_tree_rss_bytes": True},
        {**valid, "peak_tree_rss_bytes": "100"},
        {**valid, "peak_tree_rss_bytes": -1},
        {**valid, "observed_child_processes": 0},
        {**valid, "observed_browser_during_native_run": 0},
        {**valid, "unverified_processes": 1},
        {**valid, "unverified_processes": False},
        {**valid, "cleanup_unverified_processes": 1},
        {**valid, "cleanup_unverified_processes": False},
        {**valid, "observed_child_processes": True},
        {**valid, "observed_browser_during_native_run": True},
        {**valid, "sampler_method_version": float(module.SAMPLER_METHOD_VERSION)},
        {**valid, "children_exit_reconciled": False},
        {k: v for k, v in valid.items() if k != "children_exit_reconciled"},
        {k: v for k, v in valid.items() if k != "unverified_processes"},
        {k: v for k, v in valid.items() if k != "cleanup_unverified_processes"},
    ]
    for resources in bad_resources:
        assert module.observation_ok(resources, {"verified": True}) is False

    for cleanup in ({"verified": 1}, {"verified": "yes"}, {}, None):
        assert module.observation_ok(valid, cleanup) is False


def test_reused_identity_with_is_running_false_is_pid_reused_everywhere():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})
    root.created_at = 99.0
    root.is_running = lambda: False

    live = sampler.live_processes()
    assert live == {}
    assert sampler._pruned_known[(10, 1.0)] == "pid_reused"
    assert (10, 1.0) in sampler._cleanup_uncertain

    resolution, _error = sampler._identity_resolution((10, 1.0))
    assert resolution == "replaced"

    root2 = FakeProcess(20, 2.0)
    sampler2 = fake_sampler(module, {20: root2}, root=20)
    root2.created_at = 88.0
    root2.is_running = lambda: False
    process, state = sampler2.revalidate_identity((20, 2.0))
    assert process is None
    assert state == "reused"
    assert sampler2._pruned_known[(20, 2.0)] == "pid_reused"
    assert (20, 2.0) in sampler2._cleanup_uncertain


def test_sample_recheck_uses_fresh_probe_for_reused_identity():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    cached = FakeProcess(10, 1.0)
    cached.is_running = lambda: False
    replacement = FakeProcess(10, 99.0)
    calls = {"n": 0}

    def factory(pid):
        if pid != 10:
            raise module.psutil.NoSuchProcess(pid)
        calls["n"] += 1
        if calls["n"] <= 3:
            return root
        if calls["n"] == 4:
            return cached
        return replacement

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_reader=None, footprint_supported=False)
    sampler.sample()
    result = sampler.result()

    assert calls["n"] == 5
    assert sampler._pruned_known[(10, 1.0)] == "pid_reused"
    assert (10, 1.0) in sampler._cleanup_uncertain
    assert result["samples"] == 1
    assert result["observed_processes"] == 0
    assert result["fatal_read_errors"] == 0
    assert result["children_exit_races"] == 0
    assert result["cleanup_unverified_processes"] >= 1


class _CachedCreateTimeProcess(FakeProcess):
    """Mimic psutil.Process.create_time caching the first observed value."""

    def create_time(self):
        if not hasattr(self, "_cached_create_time"):
            self._cached_create_time = super().create_time()
        return self._cached_create_time


def test_sample_recheck_fresh_probe_sees_reuse_when_cached_object_cannot():
    module = resource_module()
    cached = _CachedCreateTimeProcess(10, 1.0)
    assert cached.create_time() == 1.0
    cached.created_at = 99.0
    assert cached.create_time() == 1.0
    fresh = FakeProcess(10, 99.0)
    calls = {"n": 0}

    def factory(pid):
        if pid != 10:
            raise module.psutil.NoSuchProcess(pid)
        calls["n"] += 1
        return cached if calls["n"] <= 3 else fresh

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_reader=None, footprint_supported=False)
    sampler.sample()
    result = sampler.result()

    assert calls["n"] == 4
    assert sampler._pruned_known[(10, 1.0)] == "pid_reused"
    assert (10, 1.0) in sampler._cleanup_uncertain
    assert result["samples"] == 1
    assert result["observed_processes"] == 0


def test_sample_recheck_unchanged_false_running_is_gone():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    calls = {"n": 0}

    def running():
        calls["n"] += 1
        return calls["n"] <= 2

    def status():
        return "zombie" if calls["n"] >= 3 else "running"

    root.is_running = running
    root.status = status
    sampler = fake_sampler(module, {10: root})
    sampler.sample()
    result = sampler.result()

    assert sampler._pruned_known[(10, 1.0)] == "gone"
    assert (10, 1.0) not in sampler._cleanup_uncertain
    assert result["samples"] == 1
    assert result["observed_processes"] == 0
    assert result["fatal_read_errors"] == 0


def test_child_adoption_fresh_probe_detects_reused_create_time():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    fresh = FakeProcess(20, 99.0)
    fresh._ppid = 10
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: fresh})

    live = sampler.live_processes()
    result = sampler.result()

    assert set(live) == {(10, 1.0)}
    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] >= 1


def test_child_adoption_fresh_probe_reparent_with_same_identity_adopts():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    fresh = FakeProcess(20, 2.0)
    fresh._ppid = 1
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: fresh})

    live = sampler.live_processes()
    result = sampler.result()

    assert set(live) == {(10, 1.0), (20, 2.0)}
    assert (20, 2.0) in sampler._known
    assert (20, -1.0) not in sampler._child_identity_unverified
    assert result["fatal_read_errors"] == 0


def test_child_adoption_fresh_probe_changed_parent_and_create_time_latches():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    fresh = FakeProcess(20, 99.0)
    fresh._ppid = 1
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: fresh})

    live = sampler.live_processes()
    result = sampler.result()

    assert set(live) == {(10, 1.0)}
    assert (20, 2.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] >= 1
    assert result["read_error_details"][0]["error_stage"] in {
        "child_recheck_create_time_changed",
        "child_recheck_create_time_invalid",
    }


def test_child_adoption_fresh_probe_unchanged_identity_adopts():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    root.children = lambda recursive=True: [child]
    sampler = fake_sampler(module, {10: root, 20: child})

    live = sampler.live_processes()
    result = sampler.result()

    assert set(live) == {(10, 1.0), (20, 2.0)}
    assert (20, 2.0) in sampler._known
    assert result["fatal_read_errors"] == 0


def test_live_processes_closing_probe_running_false_prunes_parent():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    child._ppid = 10
    zombie = FakeProcess(10, 1.0)
    zombie.state = "zombie"
    state = {"closing": False, "calls": 0}

    def children(recursive=True):
        state["closing"] = True
        root.is_running = lambda: False
        return [child]

    root.children = children

    def factory(pid):
        if pid == 10:
            if state["closing"]:
                state["calls"] += 1
                return root if state["calls"] == 1 else zombie
            return root
        if pid == 20:
            return child
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(10, process_factory=factory, footprint_reader=None, footprint_supported=False)

    live = sampler.live_processes()
    result = sampler.result()

    assert live == {}
    assert (20, 2.0) not in sampler._known
    assert result["children_exit_races"] == 1
    assert result["children_exit_unreconciled"] == 1
    assert sampler._pruned_known[(10, 1.0)] == "gone"
    assert (20, -1.0) not in sampler._child_identity_unverified
    assert (10, 1.0) not in sampler._child_identity_unverified


def test_lineage_cycle_guard_latches_and_terminates():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    first = FakeProcess(20, 2.0)
    second = FakeProcess(30, 3.0)
    first._ppid = 30
    second._ppid = 20
    root.children = lambda recursive=True: [first, second]
    sampler = fake_sampler(module, {10: root, 20: first, 30: second})

    live = sampler.live_processes()
    result = sampler.result()

    assert set(live) == {(10, 1.0)}
    assert (20, 2.0) not in sampler._known
    assert (30, 3.0) not in sampler._known
    assert (20, -1.0) in sampler._child_identity_unverified
    assert (30, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] >= 1


class _CachedFalseRunningReuseProcess:
    """Model psutil's cached create_time followed by false is_running on PID reuse."""

    def __init__(self, pid: int, cached_ctime: float):
        self.pid = pid
        self._cached_ctime = cached_ctime
        self.state = "running"

    def create_time(self):
        return self._cached_ctime

    def status(self):
        return self.state

    def is_running(self):
        return False


def test_probe_identity_reclassifies_false_running_pid_reuse_as_reused():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})
    cached = _CachedFalseRunningReuseProcess(10, 1.0)
    fresh = FakeProcess(10, 99.0)
    calls = {"n": 0}

    def factory(pid):
        assert pid == 10
        calls["n"] += 1
        return cached if calls["n"] == 1 else fresh

    sampler._process = factory
    probe = sampler._probe_identity(10)

    assert calls["n"] == 2
    assert probe.ctime == 99.0
    assert probe.running is False
    assert probe.error_type is None
    assert module._identity_state(module._IdentityProbe(1.0, "running", True, None, None), probe) == (False, "reused")
    assert module._validated_discovery_close(module._IdentityProbe(1.0, "running", True, None, None), probe) == (
        True,
        "replaced",
    )


def test_false_running_pid_reuse_is_not_gone_in_sampler_paths():
    module = resource_module()
    root = FakeProcess(10, 1.0)

    def make_sampler(sequence):
        calls = {"n": 0}

        def factory(pid):
            assert pid == 10
            calls["n"] += 1
            return sequence[min(calls["n"] - 1, len(sequence) - 1)]

        sampler = module.ProcessTreeSampler(
            10,
            process_factory=lambda pid: root,
            footprint_reader=None,
            footprint_supported=False,
        )
        sampler._process = factory
        return sampler, calls

    cached = _CachedFalseRunningReuseProcess(10, 1.0)
    fresh = FakeProcess(10, 99.0)

    live_sampler, live_calls = make_sampler([cached, fresh])
    assert live_sampler.live_processes() == {}
    assert live_calls["n"] == 2
    assert live_sampler._pruned_known[(10, 1.0)] == "pid_reused"
    assert (10, 1.0) in live_sampler._cleanup_uncertain

    resolution_sampler, resolution_calls = make_sampler([cached, fresh])
    resolution, _error = resolution_sampler._identity_resolution((10, 1.0))
    assert resolution == "replaced"
    assert resolution_calls["n"] == 2

    revalidate_sampler, revalidate_calls = make_sampler([cached, fresh])
    process, state = revalidate_sampler.revalidate_identity((10, 1.0))
    assert process is None
    assert state == "reused"
    assert revalidate_calls["n"] == 2
    assert revalidate_sampler._pruned_known[(10, 1.0)] == "pid_reused"
    assert (10, 1.0) in revalidate_sampler._cleanup_uncertain


def test_service_pid_file_false_running_pid_reuse_is_conflict(tmp_path):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    _write_service_pid(marker / "home", "50")
    root = FakeProcess(10, 100.0)
    cached = _CachedFalseRunningReuseProcess(50, 200.0)
    fresh = FakeProcess(50, 300.0)
    calls = {"n": 0}

    def factory(pid):
        if pid == 10:
            return root
        if pid == 50:
            calls["n"] += 1
            return cached if calls["n"] == 1 else fresh
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )

    sampler._observe_service_pid_file()
    result = sampler.result()

    assert calls["n"] == 2
    assert result["fatal_read_errors"] == 1
    assert result["service_identities"] == []
    assert (50, 200.0) not in sampler._known
    assert any(
        item["pid"] == 50 and item["reason"] == "service_identity_conflict"
        for item in result["cleanup_uncertain_identities"]
    )


def test_mixed_child_adoption_adopts_valid_sibling_and_latches_invalid(tmp_path):
    module = resource_module()
    root = FakeProcess(10, 1.0)
    valid = FakeProcess(20, 2.0)
    invalid = FakeProcess(21, 3.0)
    valid._ppid = 10
    invalid._ppid = 1
    root.children = lambda recursive=True: [valid, invalid]
    sampler = fake_sampler(
        module,
        {10: root, 20: valid, 21: invalid},
        marker=str(tmp_path / "owned-run"),
    )

    live = sampler.live_processes()
    result = sampler.result()

    assert set(live) == {(10, 1.0), (20, 2.0)}
    assert (20, 2.0) in sampler._known
    assert (21, 3.0) not in sampler._known
    assert (21, -1.0) in sampler._child_identity_unverified
    assert result["fatal_read_errors"] >= 1
    assert result["cleanup_unverified_processes"] >= 1
    assert module.observation_ok(result, {"verified": True}) is False


def test_cleanup_measures_orphan_recovered_by_final_sample_children_race(tmp_path, monkeypatch):
    module = resource_module()
    marker = tmp_path / "owned-run"
    root = FakeProcess(10, 1.0, rss=100)
    baseline_browser = FakeProcess(20, 2.0, rss=200)
    baseline_browser._ppid = 10
    baseline_browser.name_value = "Google Chrome"
    baseline_browser.cmdline = lambda: ["Google Chrome", f"--user-data-dir={marker}"]
    root.descendants = [baseline_browser]

    orphan = FakeProcess(60, 3.0, rss=1_000_000)
    orphan.name_value = "Google Chrome"
    orphan.cmdline = lambda: ["Google Chrome", f"--user-data-dir={marker}"]
    processes = {10: root, 20: baseline_browser}
    visible = {"items": []}

    def factory(pid):
        if pid in processes:
            return processes[pid]
        raise module.psutil.NoSuchProcess(pid)

    def terminate_orphan():
        processes.pop(60, None)
        visible["items"] = []

    orphan.terminate = terminate_orphan
    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: list(visible["items"]))

    sampler.sample()
    processes.pop(20)
    root.descendants = []

    def children(recursive=True):
        processes.pop(10, None)
        processes[60] = orphan
        visible["items"] = [
            DiscoveryProcess(
                60,
                ["Google Chrome", f"--user-data-dir={marker}"],
                created_at=3.0,
                ppid_value=1,
            )
        ]
        raise module.psutil.NoSuchProcess(10)

    root.children = children
    module.finalize_resource_capture(sampler)
    after_final = sampler.result()
    assert after_final["children_exit_unreconciled"] == 1
    assert after_final["peak_tree_rss_bytes"] == 300

    cleanup = module.cleanup_owned(sampler, interval=0.01, timeout=0.0)
    result = sampler.result()

    assert cleanup["verified"] is True
    assert result["children_exit_unreconciled"] == 0
    assert result["peak_tree_rss_bytes"] == 1_000_000
    assert any(item["pid"] == 60 and item["peak_rss_bytes"] == 1_000_000 for item in result["processes"])
    assert module.observation_ok(result, cleanup) is True


def test_confirm_not_running_fails_closed_on_invalid_or_inconsistent_probe():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})

    def check(fresh_factory, expected_state, expect_error):
        sampler._process = fresh_factory
        state, _ctime, error = sampler._confirm_not_running(10, 1.0)
        assert state == expected_state
        assert (error is not None) is expect_error

    invalid_status = FakeProcess(10, 1.0)
    invalid_status.status = lambda: []
    invalid_status.is_running = lambda: False
    check(lambda pid: invalid_status, "unknown", True)

    live_false_running = FakeProcess(10, 1.0)
    live_false_running.is_running = lambda: False
    check(lambda pid: live_false_running, "unknown", True)

    invalid_create_time = FakeProcess(10, 1.0)
    invalid_create_time.create_time = lambda: float("nan")
    check(lambda pid: invalid_create_time, "unknown", True)

    wrong_pid = FakeProcess(10, 1.0)
    wrong_pid.pid = 11
    check(lambda pid: wrong_pid, "unknown", True)

    nonboolean_running = FakeProcess(10, 1.0)
    nonboolean_running.is_running = lambda: 1
    check(lambda pid: nonboolean_running, "unknown", True)

    zombie = FakeProcess(10, 1.0)
    zombie.state = "zombie"
    zombie.is_running = lambda: False
    check(lambda pid: zombie, "gone", False)

    def denied(pid):
        raise module.psutil.AccessDenied(pid)

    check(denied, "unknown", True)

    def gone(pid):
        raise module.psutil.NoSuchProcess(pid)

    check(gone, "gone", False)


def test_discover_orphans_prunes_incomplete_false_running_reuse(tmp_path, monkeypatch):
    module = resource_module()
    marker = tmp_path / "owned-run"
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root}, marker=str(marker))
    sampler._known.add((20, 2.0))
    cached = _CachedFalseRunningReuseProcess(20, 2.0)
    fresh = FakeProcess(20, 99.0)
    calls = {"n": 0}

    def factory(pid):
        if pid == 10:
            return root
        if pid == 20:
            calls["n"] += 1
            return cached if calls["n"] == 1 else fresh
        raise module.psutil.NoSuchProcess(pid)

    sampler._process = factory
    visible = [DiscoveryProcess(20, ["python", "--other"], created_at=99.0)]
    monkeypatch.setattr(module.psutil, "process_iter", lambda attrs: list(visible))

    sampler.discover_orphans()
    result = sampler.result()

    assert calls["n"] == 2
    assert sampler._pruned_known[(20, 2.0)] == "pid_reused"
    assert (20, 2.0) in sampler._cleanup_uncertain
    assert result["fatal_read_errors"] == 0
    assert result["cleanup_unverified_processes"] >= 1


def test_cleanup_owned_never_scans_outside_a_measured_sample():
    module = resource_module()
    events = []

    class ProcessHandle:
        def __init__(self, pid):
            self.pid = pid

        def terminate(self):
            events.append(("terminate", self.pid))

        def kill(self):
            events.append(("kill", self.pid))

    class FakeSampler:
        def __init__(self):
            self.sample_calls = 0
            self.live = {(10, 1.0): ProcessHandle(10)}

        def sample(self, *, phase="native_run"):
            self.sample_calls += 1
            if self.sample_calls == 2:
                events.append(("measured", 60))
                self.live = {(60, 3.0): ProcessHandle(60)}
            elif self.sample_calls >= 3:
                self.live = {}

        def live_processes(self, *, phase="native_run"):
            return dict(self.live)

        def discover_orphans(self):
            raise AssertionError("cleanup must not scan outside sample")

        def revalidate_identity(self, identity):
            return ProcessHandle(identity[0]), "match"

        def mark_cleanup_uncertain(self, identity, reason):
            raise AssertionError(f"unexpected uncertainty {identity} {reason}")

        def result(self):
            return {"cleanup_unverified_processes": 0}

    cleanup = module.cleanup_owned(FakeSampler(), interval=0.0, timeout=2.0)

    assert cleanup["verified"] is True
    assert events == [("terminate", 10), ("measured", 60), ("terminate", 60)]


def test_service_invalid_create_time_with_false_running_is_conflict(tmp_path):
    module = resource_module()
    marker = _service_pid_marker(tmp_path)
    _write_service_pid(marker / "home", "50")
    root = FakeProcess(10, 100.0)
    service = FakeProcess(50, None)
    service.environ = lambda: {"HOME": str(marker / "home")}
    service.is_running = lambda: False

    def factory(pid):
        if pid == 10:
            return root
        if pid == 50:
            return service
        raise module.psutil.NoSuchProcess(pid)

    sampler = module.ProcessTreeSampler(
        10,
        process_factory=factory,
        footprint_reader=None,
        footprint_supported=False,
        ownership_marker=str(marker),
    )
    sampler._observe_service_pid_file()
    result = sampler.result()

    assert result["fatal_read_errors"] == 1
    assert result["service_pid_unavailable"] == []
    assert result["service_identities"] == []
    assert any(
        item["pid"] == 50 and item["reason"] == "service_identity_conflict"
        for item in result["cleanup_uncertain_identities"]
    )


def test_observation_integrity_ok_accepts_task_failure_without_browser():
    module = resource_module()
    resources = valid_resource_observation(module, observed_child_processes=0, observed_browser_during_native_run=0)
    cleanup = {"verified": True}

    assert module.observation_integrity_ok(resources, cleanup) is True
    assert module.observation_ok(resources, cleanup) is False
    assert module.observation_integrity_ok({**resources, "fatal_read_errors": 1}, cleanup) is False
    assert module.observation_integrity_ok({**resources, "unverified_processes": 1}, cleanup) is False
    assert module.observation_integrity_ok(resources, {"verified": False}) is False


def test_observation_valid_separates_task_failure_from_supervision_failure():
    module = resource_module()
    resources = valid_resource_observation(module, observed_child_processes=0, observed_browser_during_native_run=0)
    cleanup = {"verified": True}
    record = {"ok": False, "error": "comparator has no tab control"}
    kwargs = {"worker_record_read": True, "supervision_failed": False, "resources": resources, "cleanup": cleanup}

    assert module.observation_valid(record, **kwargs) is True
    assert module.observation_valid(record, **{**kwargs, "worker_record_read": False}) is False
    assert module.observation_valid(record, **{**kwargs, "supervision_failed": True}) is False
    assert module.observation_valid({**record, "unavailable": True}, **kwargs) is False
    assert module.observation_valid({**record, "error": "adapter crashed: boom"}, **kwargs) is False
    assert module.observation_valid(record, **{**kwargs, "resources": {**resources, "fatal_read_errors": 1}}) is False
    assert module.observation_valid(record, **{**kwargs, "cleanup": {"verified": False}}) is False
    assert module.observation_valid({"ok": True, "error": None}, **kwargs) is True


def _lane_records(monkeypatch, module, tmp_path, record):
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
            "worker_timed_out": False,
            **record,
        }

    monkeypatch.setattr(module, "run_sample", run_sample)
    output = tmp_path / "lane.jsonl"
    records = module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1)
    raw = [json.loads(line) for line in output.read_text().splitlines()]
    return records, raw[-1]


def test_lane_accepts_an_observed_task_failure_without_invalidating(monkeypatch, tmp_path):
    module = resource_module()
    records, terminal = _lane_records(
        monkeypatch,
        module,
        tmp_path,
        {"ok": False, "resource_ok": False, "observation_valid": True, "error": "comparator has no tab control"},
    )

    assert terminal["valid"] is True
    assert terminal["failures"] == 0
    assert terminal["observation_failures"] == 0
    assert terminal["task_failures"] == 1
    assert terminal["ok_implies_comparable"] is True
    assert terminal["cleanup_verified"] is True
    assert records[0]["observation_valid"] is True


def test_lane_rejects_an_observation_invalid_task_failure(monkeypatch, tmp_path):
    module = resource_module()
    _records, terminal = _lane_records(
        monkeypatch,
        module,
        tmp_path,
        {"ok": False, "resource_ok": False, "observation_valid": False, "error": "adapter crashed: boom"},
    )

    assert terminal["valid"] is False
    assert terminal["failures"] == 1
    assert terminal["observation_failures"] == 1
    assert terminal["task_failures"] == 0


def test_lane_rejects_a_success_without_comparable_resources(monkeypatch, tmp_path):
    module = resource_module()
    _records, terminal = _lane_records(
        monkeypatch,
        module,
        tmp_path,
        {"ok": True, "resource_ok": False, "observation_valid": True, "error": None},
    )

    assert terminal["valid"] is False
    assert terminal["failures"] == 0
    assert terminal["task_failures"] == 0
    assert terminal["ok_implies_comparable"] is False


def test_lane_rejects_a_record_without_the_observation_flag_or_success(monkeypatch, tmp_path):
    module = resource_module()
    _records, terminal = _lane_records(monkeypatch, module, tmp_path, {"ok": True, "resource_ok": True, "error": None})
    assert terminal["valid"] is True
    assert terminal["task_failures"] == 0

    _records, failed = _lane_records(
        monkeypatch,
        module,
        tmp_path / "no-flag",
        {"ok": False, "resource_ok": False, "error": "legacy failure"},
    )
    assert failed["valid"] is False
    assert failed["failures"] == 1


def test_lane_warmup_task_failure_is_a_result_not_an_observation_failure(monkeypatch, tmp_path):
    module = resource_module()
    monkeypatch.setattr(module, "source_manifest", lambda: {"source_digest": "stable"})
    monkeypatch.setattr(
        module,
        "binding_snapshot",
        lambda arms: {"verified": True, "entry_sha256": "entry", "actual_app_digest": "a", "expected_app_digest": "a"},
    )
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def run_sample(task, arm, sample, **kwargs):
        if sample >= 1000:
            return {
                "task": task,
                "arm": arm,
                "sample": sample,
                "ok": False,
                "resource_ok": False,
                "observation_valid": True,
                "error": "comparator has no tab control",
                "resources": {"peak_tree_rss_bytes": 100},
                "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
                "worker_timed_out": False,
            }
        return {
            "task": task,
            "arm": arm,
            "sample": sample,
            "ok": True,
            "resource_ok": True,
            "observation_valid": True,
            "resources": {"peak_tree_rss_bytes": 100},
            "cleanup": {"verified": True, "remaining": [], "unverified_processes": 0, "errors": []},
            "worker_timed_out": False,
        }

    monkeypatch.setattr(module, "run_sample", run_sample)
    output = tmp_path / "warmup-task-failure.jsonl"
    module.run_lane(["a"], ["tabs"], 1, output, workdir=tmp_path / "runs", interval=0.02, worker_timeout=1, warmups=1)
    terminal = json.loads(output.read_text().splitlines()[-1])

    assert terminal["valid"] is True
    assert terminal["failures"] == 0
    assert terminal["task_failures"] == 0
    assert terminal["warmup_failures"] == []
    assert terminal["warmup_observations_valid"] is True
    assert len(terminal["warmup_task_failures"]) == 1
    assert terminal["warmup_task_failures"][0]["error"] == "comparator has no tab control"


def test_main_exit_code_ignores_task_failures_but_not_observation_failures(monkeypatch, tmp_path):
    module = resource_module()
    monkeypatch.delenv("CHROME_BIN", raising=False)
    monkeypatch.setenv("OPENBROWSER_BIN", "/fake/openbrowser")
    monkeypatch.setattr(module, "arm_versions", lambda arms: {})

    def write_lane(task_failures: int, observation_failures: int):
        def fake_run_lane(arms, tasks, samples, output, **kwargs):
            complete = not observation_failures
            record = {
                "task": tasks[0],
                "arm": arms[0],
                "sample": 0,
                "ok": task_failures == 0,
                "resource_ok": task_failures == 0,
                "observation_valid": complete,
                "provenance_verified": True,
            }
            terminal = {
                "record_type": "end",
                "terminal": True,
                "valid": complete,
                "failures": observation_failures,
                "observation_failures": observation_failures,
                "task_failures": task_failures,
            }
            with output.open("x") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.write(json.dumps(terminal) + "\n")
            return [record]

        return fake_run_lane

    for name, task_failures, observation_failures, expected in (
        ("task-failure", 1, 0, 0),
        ("observation-failure", 1, 1, 1),
        ("success", 0, 0, 0),
    ):
        output = tmp_path / f"{name}.jsonl"
        monkeypatch.setattr(module, "run_lane", write_lane(task_failures, observation_failures))
        monkeypatch.setattr(
            module.sys,
            "argv",
            [
                "resources",
                "--arms",
                "openbrowser-fast",
                "--tasks",
                "tabs",
                "--samples",
                "1",
                "--output",
                str(output),
            ],
        )
        assert module.main() == expected


# ---------------------------------------------------------------------------
# Direct-child watcher for short-lived engine CLIs
# ---------------------------------------------------------------------------


def test_direct_child_pids_parses_linux_children_listing(tmp_path):
    module = resource_module()
    task_dir = tmp_path / "123" / "task" / "123"
    task_dir.mkdir(parents=True)
    (task_dir / "children").write_text("456 789\n", encoding="ascii")

    assert module._direct_child_pids(123, procfs_path=str(tmp_path)) == [456, 789]

    (task_dir / "children").unlink()
    assert module._direct_child_pids(123, procfs_path=str(tmp_path)) is None
    assert module._direct_child_pids(999, procfs_path=str(tmp_path)) == []


def test_direct_child_watcher_reads_child_with_sampler_classification():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=900, cpu=0.25)
    child._ppid = 10
    child.name_value = "Google Chrome"
    child.executable = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    processes = {10: root, 20: child}
    watcher = module.DirectChildWatcher(
        10,
        process_factory=lambda pid: processes[pid],
        footprint_reader=lambda pid: 400,
        child_pids=lambda pid: [20],
    )

    readings = watcher.poll_once()

    assert len(readings) == 1
    reading = readings[0]
    assert reading.identity == (20, 2.0)
    assert reading.rss_bytes == 900
    assert reading.cpu_seconds == pytest.approx(0.25)
    assert reading.footprint_bytes == 400
    assert reading.name == "Google Chrome"
    assert reading.browser_main is True

    child.name_value = "Google Chrome Helper"
    assert watcher.poll_once()[0].browser_main is False


def test_direct_child_watcher_rejects_non_child_zombie_and_changed_identity():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0)
    processes = {10: root, 20: child}

    def lookup(pid):
        if pid not in processes:
            raise module.psutil.NoSuchProcess(pid)
        return processes[pid]

    watcher = module.DirectChildWatcher(
        10,
        process_factory=lookup,
        footprint_reader=lambda pid: None,
        child_pids=lambda pid: [20],
    )

    child._ppid = 999
    assert watcher.poll_once() == []
    child._ppid = 10
    child.state = module.psutil.STATUS_ZOMBIE
    assert watcher.poll_once() == []
    child.state = "running"

    original_create_time = child.create_time
    calls = {"count": 0}

    def changing_create_time():
        calls["count"] += 1
        return 2.0 if calls["count"] == 1 else 3.0

    child.create_time = changing_create_time
    assert watcher.poll_once() == []
    child.create_time = original_create_time

    del processes[20]
    assert watcher.poll_once() == []


def test_sampler_observe_direct_children_turns_an_unobserved_lightweight_row_into_a_valid_observation():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})
    sampler.sample()

    before = sampler.result()
    assert before["observed_child_processes"] == 0
    assert module.observation_ok(before, {"verified": True}, require_browser=False) is False

    accepted = sampler.observe_direct_children(
        [
            module.ProcessReading(20, 2.0, 5_000_000, 0.2, None, "openbrowser-ai", False),
            module.ProcessReading(10, 1.0, 9_999, 0.0, None, "python", False),
            module.ProcessReading(21, 3.0, 1_000, 0.1, None, "openbrowser-ai", False),
        ]
    )

    after = sampler.result()
    assert accepted == 2
    assert after["observed_child_processes"] == 2
    assert after["observed_browser_during_native_run"] == 0
    assert after["peak_child_tree_rss_bytes"] == 5_001_000
    assert module.observation_ok(after, {"verified": True}, require_browser=False) is True
    assert module.observation_ok(after, {"verified": True}) is False


def test_sampler_observe_direct_children_skips_unverified_identities():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    sampler = fake_sampler(module, {10: root})
    sampler._unverified.add((20, 2.0))

    accepted = sampler.observe_direct_children(
        [module.ProcessReading(20, 2.0, 5_000_000, 0.2, None, "openbrowser-ai", False)]
    )

    assert accepted == 0
    assert sampler.result()["observed_child_processes"] == 0


def test_direct_child_watcher_thread_buffers_and_drains_readings():
    module = resource_module()
    root = FakeProcess(10, 1.0)
    child = FakeProcess(20, 2.0, rss=1234)
    child._ppid = 10
    processes = {10: root, 20: child}
    watcher = module.DirectChildWatcher(
        10,
        process_factory=lambda pid: processes[pid],
        footprint_reader=lambda pid: None,
        child_pids=lambda pid: [20],
        interval=0.001,
    )
    watcher.start()
    readings = []
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not readings:
        time.sleep(0.005)
        readings = watcher.drain()
    watcher.stop()

    assert readings
    assert readings[0].identity == (20, 2.0)
    assert watcher.drain() == []
