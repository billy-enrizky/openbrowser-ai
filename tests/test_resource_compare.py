"""Tests for the scraping resource lane."""

from __future__ import annotations

import time

from benchmarks.scraping.resource_compare import OpenBrowserWorkerArm, ResourceSampler, _group


def test_resource_sampler_reports_peak_rss_and_cpu():
    sampler = ResourceSampler(interval=0.01)
    sampler.start()
    block = bytearray(8 * 1024 * 1024)
    time.sleep(0.05)
    metrics = sampler.stop()

    assert block
    assert metrics["peak_rss_mb"] > 0
    assert metrics["live_tree_cpu_ms"] >= 0
    assert metrics["reaped_child_cpu_ms"] >= 0
    assert metrics["child_maxrss_mb"] >= 0


def test_resource_group_summarizes_peak_and_cpu():
    records = [
        {
            "task": "table",
            "arm": "http",
            "ok": True,
            "latency_ms": 1.0,
            "peak_rss_mb": 10.0,
            "live_tree_cpu_ms": 2.0,
            "reaped_child_cpu_ms": 1.0,
            "child_maxrss_mb": 4.0,
            "requests": 1,
            "response_bytes": 100,
            "detail": "",
        },
        {
            "task": "table",
            "arm": "http",
            "ok": True,
            "latency_ms": 3.0,
            "peak_rss_mb": 20.0,
            "live_tree_cpu_ms": 4.0,
            "reaped_child_cpu_ms": 3.0,
            "child_maxrss_mb": 6.0,
            "requests": 1,
            "response_bytes": 100,
            "detail": "",
        },
    ]

    groups = _group(records)

    assert groups[0]["ok"] is True
    assert groups[0]["peak_rss_mb_max"] == 20.0
    assert groups[0]["peak_rss_mb_p50"] == 15.0
    assert groups[0]["live_tree_cpu_ms_p50"] == 3.0
    assert groups[0]["child_maxrss_mb_max"] == 6.0


def test_resource_sampler_service_tree_includes_declared_root():
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.0)"])
    try:
        sampler = ResourceSampler(interval=0.01, roots=[child.pid])
        sampler.start()
        time.sleep(0.1)
        metrics = sampler.stop()
    finally:
        child.terminate()
        child.wait(timeout=5)

    assert metrics["service_root_count"] == 1
    assert metrics["service_tree_rss_mb"] is not None
    assert metrics["service_tree_rss_mb"] > 0
    assert metrics["service_tree_cpu_ms"] is not None
    assert metrics["service_tree_cpu_ms"] >= 0


def test_resource_group_falls_back_to_child_maxrss_without_service_roots():
    record = {
        "task": "static_article",
        "arm": "lightpanda",
        "ok": True,
        "latency_ms": 1.0,
        "peak_rss_mb": 10.0,
        "live_tree_cpu_ms": 2.0,
        "service_tree_rss_mb": None,
        "service_tree_cpu_ms": None,
        "reaped_child_cpu_ms": 7.0,
        "child_maxrss_mb": 42.0,
        "requests": 1,
        "response_bytes": 100,
        "detail": "",
    }

    group = _group([record])[0]

    assert group["service_tree_rss_mb_p50"] is None
    assert group["primary_rss_mb_p50"] == 42.0
    assert group["primary_cpu_ms_p50"] == 7.0


def test_cpu_map_skips_children_that_exit_during_the_read():
    from types import SimpleNamespace

    import psutil

    sampler = ResourceSampler(interval=0.01)

    def gone():
        raise psutil.NoSuchProcess(2)

    alive = SimpleNamespace(pid=1, cpu_times=lambda: SimpleNamespace(user=0.5, system=0.25))
    exited = SimpleNamespace(pid=2, cpu_times=gone)
    assert sampler._cpu_map([alive, exited]) == {1: 0.75}


def test_schedstat_parser_reads_the_first_field_and_rejects_bad_input(tmp_path):
    from benchmarks.scraping.resource_compare import _read_schedstat_nanoseconds

    good = tmp_path / "good"
    good.write_text("123456789 4321 7\n", encoding="utf-8")
    assert _read_schedstat_nanoseconds(str(good)) == 123456789

    zeros = tmp_path / "zeros"
    zeros.write_text("0 0 1\n", encoding="utf-8")
    assert _read_schedstat_nanoseconds(str(zeros)) == 0

    negative = tmp_path / "negative"
    negative.write_text("-5 0 1\n", encoding="utf-8")
    assert _read_schedstat_nanoseconds(str(negative)) is None

    malformed = tmp_path / "malformed"
    malformed.write_text("nan 0 1\n", encoding="utf-8")
    assert _read_schedstat_nanoseconds(str(malformed)) is None

    empty = tmp_path / "empty"
    empty.write_text("\n", encoding="utf-8")
    assert _read_schedstat_nanoseconds(str(empty)) is None

    assert _read_schedstat_nanoseconds(str(tmp_path / "missing")) is None


def test_linux_schedstat_sums_every_thread_in_the_task_group(monkeypatch):
    from benchmarks.scraping import resource_compare

    reads = {
        "/proc/4242/task/4242/schedstat": 2_000_000_000,
        "/proc/4242/task/4243/schedstat": 1_500_000_000,
        "/proc/4242/schedstat": 99_000_000_000,
    }
    monkeypatch.setattr(resource_compare.os, "listdir", lambda _path: ["4242", "4243", "4244"])
    monkeypatch.setattr(
        resource_compare,
        "_read_schedstat_nanoseconds",
        lambda path: reads.get(path),
    )
    assert resource_compare._linux_schedstat_cpu_seconds(4242) == 3.5


def test_linux_schedstat_falls_back_to_the_leader_and_then_psutil(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.scraping import resource_compare

    reads = {"/proc/77/schedstat": 12_500_000}
    monkeypatch.setattr(resource_compare.os, "listdir", lambda _path: ["88"])
    monkeypatch.setattr(resource_compare, "_read_schedstat_nanoseconds", lambda path: reads.get(path))
    assert resource_compare._linux_schedstat_cpu_seconds(77) == 0.0125

    monkeypatch.setattr(resource_compare, "_read_schedstat_nanoseconds", lambda _path: None)
    assert resource_compare._linux_schedstat_cpu_seconds(77) is None

    monkeypatch.setattr(resource_compare.sys, "platform", "linux")
    monkeypatch.setattr(resource_compare, "_linux_schedstat_cpu_seconds", lambda _pid: None)
    fake = SimpleNamespace(pid=77, cpu_times=lambda: SimpleNamespace(user=0.5, system=0.25))
    assert ResourceSampler._cpu_seconds(fake) == 0.75

    monkeypatch.setattr(resource_compare, "_linux_schedstat_cpu_seconds", lambda _pid: 0.0125)

    def forbidden():
        raise AssertionError("psutil fallback must not run when schedstat is readable")

    fake_ns = SimpleNamespace(pid=77, cpu_times=forbidden)
    assert ResourceSampler._cpu_seconds(fake_ns) == 0.0125


def test_native_worker_args_keep_one_shell_process_tree():
    args = OpenBrowserWorkerArm.NATIVE_BROWSER_ARGS
    assert "--single-process" in args
    assert "--no-zygote" in args
    assert "--use-mock-keychain" in args
    assert "--max-connections-per-host=1" in args


async def test_native_prepare_lets_auto_lane_choose_the_lightweight_dom():
    arm = OpenBrowserWorkerArm("openbrowser-full", "full", native_binary="native")
    seen = []

    async def fake_request(payload):
        seen.append(payload)
        return {"ok": True}

    arm._request = fake_request  # type: ignore[method-assign]
    await arm.prepare("static_article")
    await arm.prepare("js_list")
    assert seen == [
        {"op": "prepare", "task": "static_article", "needs_browser": False},
        {"op": "prepare", "task": "js_list", "needs_browser": False},
    ]


async def test_native_prepare_keeps_explicit_browser_engine_warm():
    arm = OpenBrowserWorkerArm("openbrowser-full", "full", engine="browser", native_binary="native")
    seen = []

    async def fake_request(payload):
        seen.append(payload)
        return {"ok": True}

    arm._request = fake_request  # type: ignore[method-assign]
    await arm.prepare("js_list")
    assert seen == [{"op": "prepare", "task": "js_list", "needs_browser": True}]
