"""Tests for the external OpenBrowser scraping worker arm (method v4)."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import psutil

from benchmarks.scraping.resource_compare import OpenBrowserWorkerArm, _build_arm, _chrome_version
from benchmarks.scraping.scrape_compare import (
    STATIC_ROWS,
    assets_outcome,
    js_list_outcome,
    pagination_outcome,
    static_outcome,
    table_outcome,
)


def _static_content() -> str:
    fields = []
    for index in range(STATIC_ROWS):
        fields.append(f"Item {index}")
        fields.append(f"Value {index * 7}")
    return " ".join(fields)


def test_outcome_helpers_extract_the_same_shapes():
    ok, content, detail = static_outcome({"content": _static_content()})
    assert ok and detail == "" and "Item 0" in content

    result = {
        "content": [
            {"attributes": {"data-sku": "SKU-1"}, "html": "<td>a</td>"},
            {"attributes": {"data-sku": "SKU-2"}, "html": "<td>b</td>"},
        ]
    }
    ok, output, _ = js_list_outcome(result)
    assert not ok  # the fixture expects 30 SKUs, so two must not pass
    assert json.loads(output) == ["SKU-1", "SKU-2"]

    ok, output, _ = table_outcome({"content": []})
    assert not ok and output == "[]"

    ok, output, _ = assets_outcome({"content": "Headline 0"})
    assert not ok and output == "Headline 0"

    ok, output, _ = pagination_outcome(
        [
            {"content": [{"attributes": {"data-id": "row-1"}}]},
            {"content": [{"attributes": {"data-id": "row-2"}}]},
        ]
    )
    assert not ok and json.loads(output) == ["row-1", "row-2"]


def test_worker_arm_uses_child_process_as_root(tmp_path, monkeypatch):
    worker = tmp_path / "fake_worker.py"
    worker.write_text(
        "import json\n"
        "import sys\n"
        "CONTENT = " + json.dumps(_static_content()) + "\n"
        "first = True\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        '    op = request.get("op")\n'
        '    if op == "scrape":\n'
        '        response = {"ok": True, "result": {"content": CONTENT}}\n'
        "    else:\n"
        '        response = {"ok": True}\n'
        "    if first:\n"
        '        print("noise on stdout")\n'
        "        first = False\n"
        "    print(json.dumps(response), flush=True)\n"
        '    if op == "stop":\n'
        "        break\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    arm = OpenBrowserWorkerArm(
        "openbrowser-full",
        "full",
        root=tmp_path,
        request_timeout=30.0,
        worker_module="fake_worker",
    )
    asyncio.run(_exercise(arm))
    assert arm._process is None


async def _exercise(arm: OpenBrowserWorkerArm) -> None:
    await arm.start()
    pid = arm.resource_root_pids()
    assert len(pid) == 1 and pid[0] != os.getpid()
    assert psutil.Process(pid[0]).is_running()
    assert arm.stdout_skipped == 1  # noise before the init response
    await arm.prepare("static_article")
    ok, content, detail = await arm.run_static("http://127.0.0.1:9")
    assert ok and detail == ""
    assert "Item 0" in content
    held = pid[0]
    assert arm.stdout_skipped == 1
    await arm.stop()
    assert not psutil.pid_exists(held)


def test_chrome_version_reads_the_binary(tmp_path):
    exe = tmp_path / "chrome"
    exe.write_text("#!/bin/sh\necho 'Google Chrome for Testing 159.0.8154.6'\n")
    exe.chmod(0o755)
    assert _chrome_version(str(exe)) == "159.0.8154.6"
    assert _chrome_version(None) == ""
    assert _chrome_version(str(tmp_path / "missing")) == ""


def test_build_arm_selects_worker_surface_unless_in_process_requested():
    args = SimpleNamespace(chrome=None, ob_in_process=False)
    arm = _build_arm("openbrowser-lightweight", args, None)
    assert isinstance(arm, OpenBrowserWorkerArm)
    assert arm.render_mode == "lightweight"

    args = SimpleNamespace(chrome=None, ob_in_process=True)
    arm = _build_arm("openbrowser-lightweight", args, None)
    assert type(arm).__name__ == "BrowserArm"
