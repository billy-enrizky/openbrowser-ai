"""Unit contracts for the ego lite benchmark arm. No app launch."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.interactive.adapters.base import RunContext, openbrowser_socket_path


def _context(tmp_path: Path, task: str = "wizard") -> RunContext:
    for name in ("downloads", "profile", "home", "tmp", "config"):
        (tmp_path / name).mkdir(exist_ok=True)
    return RunContext(
        task=task,
        arm="ego-lite",
        sample=0,
        base_url="http://127.0.0.1:9999",
        root=tmp_path,
        downloads=tmp_path / "downloads",
        profile=tmp_path / "profile",
        home=tmp_path / "home",
        tmp=tmp_path / "tmp",
        config=tmp_path / "config",
        session="ego-test",
    )


def test_ego_lite_is_a_canonical_arm():
    from benchmarks.interactive.arms import ARM_SPECS, CANONICAL_ARMS

    assert "ego-lite" in CANONICAL_ARMS
    assert ARM_SPECS["ego-lite"].label == "ego lite"
    assert ARM_SPECS["ego-lite"].family == "ego-lite"


def test_factory_returns_the_ego_lite_adapter():
    from benchmarks.interactive.adapters.ego_lite import EgoLiteArm
    from benchmarks.interactive.run_benchmark import make_arm

    assert isinstance(make_arm("ego-lite"), EgoLiteArm)


def test_run_records_the_receipt_and_reported_memory(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import ego_lite as module

    def fake_main(argv):
        out = Path(argv[argv.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "result": "PASS",
                    "failures": [],
                    "reported": {"quote": "Q-1"},
                    "memory": {"peak_mb": 1978.0},
                }
            )
        )
        return 0

    monkeypatch.setattr(module.ego_lite_tasks, "main", fake_main)
    arm = module.EgoLiteArm(auto_start=False)
    result = arm.run(_context(tmp_path), cleanup=False)
    assert result.ok is True
    assert result.reported["quote"] == "Q-1"
    assert result.reported["memory"]["peak_mb"] == 1978.0
    assert result.browser_version.startswith("ego lite")


def test_auth_passes_restart_app(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import ego_lite as module

    seen: list[list[str]] = []

    def fake_main(argv):
        seen.append(list(argv))
        out = Path(argv[argv.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"result": "PASS", "failures": [], "reported": {"secret": "s"}}))
        return 0

    monkeypatch.setattr(module.ego_lite_tasks, "main", fake_main)
    arm = module.EgoLiteArm(auto_start=False)
    result = arm.run(_context(tmp_path, "auth"), cleanup=False)
    assert result.ok is True
    assert "--restart-app" in seen[0]


def test_scraping_factory_returns_the_ego_lite_arm():
    from benchmarks.scraping.scrape_compare import EgoLiteArm, make_scrape_arm

    arm = make_scrape_arm("ego-lite")
    assert isinstance(arm, EgoLiteArm)
    assert arm.name == "ego-lite"
    assert arm.last_engine == "ego lite"


def test_ego_lite_launch_suppresses_the_onboarding_gate(monkeypatch):
    from benchmarks import ego_lite_app

    seen = {}

    class _Process:
        pid = 1

    def fake_popen(argv, **_kwargs):
        seen["argv"] = list(argv)
        return _Process()

    monkeypatch.setenv("EGO_BROWSER_SKIP_ONBOARDING", "1")
    monkeypatch.setattr(ego_lite_app, "LAUNCH_ARGS", ("--skip-onboarding",))
    monkeypatch.setattr(ego_lite_app.Path, "is_file", lambda _path: True)
    monkeypatch.setattr(ego_lite_app, "terminate_existing", lambda timeout=30.0: None)
    monkeypatch.setattr(ego_lite_app.subprocess, "Popen", fake_popen)

    ego_lite_app.launch()

    assert "--skip-onboarding" in seen["argv"]


def test_ego_lite_launch_uses_the_onboarded_app_by_default(monkeypatch):
    from benchmarks import ego_lite_app

    seen = {}

    class _Process:
        pid = 1

    def fake_popen(argv, **_kwargs):
        seen["argv"] = list(argv)
        return _Process()

    monkeypatch.delenv("EGO_BROWSER_SKIP_ONBOARDING", raising=False)
    monkeypatch.setattr(ego_lite_app, "LAUNCH_ARGS", ())
    monkeypatch.setattr(ego_lite_app.Path, "is_file", lambda _path: True)
    monkeypatch.setattr(ego_lite_app, "terminate_existing", lambda timeout=30.0: None)
    monkeypatch.setattr(ego_lite_app.subprocess, "Popen", fake_popen)

    ego_lite_app.launch()

    assert "--skip-onboarding" not in seen["argv"]


def test_run_context_sets_a_short_daemon_socket(tmp_path):
    ctx = _context(tmp_path)
    socket_path = ctx.env["OPENBROWSER_SOCKET"]
    assert socket_path == str(openbrowser_socket_path(ctx.home))
    assert len(socket_path.encode()) <= 100
    assert socket_path.endswith(".sock")
