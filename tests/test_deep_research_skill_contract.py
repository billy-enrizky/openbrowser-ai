"""Executable contracts for the bundled deep-research skill."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "plugin" / "skills" / "deep-research" / "SKILL.md"


def _text() -> str:
    return SKILL.read_text(encoding="utf-8")


def _verifier_code() -> str:
    text = _text()
    section = text.index("### 2.9. Step 8:")
    start = text.index('. "<RUN_ENV_FILE>"', section)
    start = text.index('python3 - "$DEEP_RESEARCH_PROJECT_ROOT"', start)
    block = text[start : text.index("```\n", start)]
    return block.split("<<'EOF'\n", 1)[1].rsplit("\nEOF", 1)[0]


def _lib_code() -> str:
    text = _text()
    marker = "cat > \"$RUN_DIR/deep_research_lib.py\" <<'PY'\n"
    start = text.index(marker) + len(marker)
    return text[start : text.index("\nPY\n", start)]


def _ensure_daemon_code() -> str:
    text = _text()
    marker = "cat > \"$RUN_DIR/ensure-daemon.sh\" <<'SH'\n"
    start = text.index(marker) + len(marker)
    return text[start : text.index("\nSH\n", start)]


def _daemon_env(run_dir: Path, bin_dir: Path, socket_path: Path | None = None) -> dict[str, str]:
    short_id = f"test{run_dir.name[-6:]}"
    socket_path = socket_path or (Path("/tmp") / f"obdr-{short_id}.sock")
    profile = Path("/tmp") / f"obdr-profile-{short_id}"
    stamp = "test-stamp"
    (run_dir / "storage-state.json").write_text('{"cookies":[],"origins":[]}\n', encoding="utf-8")
    (run_dir / "run-identity.json").write_text(
        json.dumps(
            {
                "socket": str(socket_path),
                "profile": str(profile),
                "stamp": stamp,
                "short_id": short_id,
                "tmp_base": "/tmp",
                "storage_state": str(run_dir / "storage-state.json"),
            }
        ),
        encoding="utf-8",
    )
    return {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "DEEP_RESEARCH_RUN_DIR": str(run_dir),
        "DEEP_RESEARCH_RUN_STAMP": stamp,
        "DEEP_RESEARCH_SHORT_ID": short_id,
        "DEEP_RESEARCH_TMP_BASE": "/tmp",
        "OPENBROWSER_SOCKET": str(socket_path),
        "DEEP_RESEARCH_SOCKET": str(socket_path),
        "OPENBROWSER_DAEMON_PROFILE_DIR": str(profile),
        "DEEP_RESEARCH_PROFILE_DIR": str(profile),
        "OPENBROWSER_STORAGE_STATE": str(run_dir / "storage-state.json"),
        "OPENBROWSER_USER_DATA_DIR": "",
        "OPENBROWSER_DAEMON_PROFILE_ISOLATION": "true",
    }


def _run_verifier(
    tmp_path: Path, *, captured: bool, quote: str = "Hello world", tamper: str | None = None
) -> subprocess.CompletedProcess[str]:
    run_dir = tmp_path / "run"
    research_dir = tmp_path / "local_docs" / "research"
    run_dir.mkdir()
    research_dir.mkdir(parents=True)
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    urls = ["https://example.com/page", "https://example.org/page"]
    requested = "https://example.com/requested"
    final = "https://example.com/final"
    if tamper == "requested_url":
        urls = [requested, urls[1]]
    report = research_dir / "report.md"
    findings = []
    sources = []
    for source_id, url in enumerate(urls, 1):
        findings.append(
            {
                "claim": f"Claim {source_id}",
                "url": url,
                "quote": quote if source_id == 1 else "Second captured quote",
                "domain": "example.com" if source_id == 1 else "example.org",
                "confidence": "high",
                "needs_depth": False,
                "sub_question": "question",
                "source_id": source_id,
            }
        )
        sources.append(
            {
                "id": source_id,
                "url": url,
                "domain": "example.com" if source_id == 1 else "example.org",
                "title": f"Example {source_id}",
            }
        )
    if tamper == "bool_source":
        sources[0]["id"] = True
        findings[0]["source_id"] = True
    if tamper == "uncited":
        sources.append({"id": 3, "url": "https://example.net/page", "domain": "example.net", "title": "Extra"})
    if tamper == "duplicate_url":
        sources.append({"id": 3, "url": urls[0], "domain": "example.com", "title": "Duplicate"})
    plan = {
        "query": "test query",
        "mode": "flat",
        "generated_at": "2026-12-03T10:00:00-05:00",
        "sub_questions": ["question"],
        "md_path": str(report),
        "json_path": str(report.with_suffix(".json")),
    }
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    render_report = namespace["render_report"]
    rendered = render_report(plan, findings, sources)
    if tamper == "summary":
        rendered = rendered.replace("Claim 1[1].", "Fabricated claim[1].", 1)
    elif tamper == "quote":
        rendered = rendered.replace("> Hello world", "> Fabricated quote", 1)
    stage_md = run_dir / "report-candidate.md"
    stage_json = run_dir / "report-candidate.json"
    stage_md.write_text(rendered, encoding="utf-8")
    report_payload = {
        "query": plan["query"],
        "mode": plan["mode"],
        "generated_at": plan["generated_at"],
        "sub_questions": plan["sub_questions"],
        "findings": findings,
        "sources": sources,
        "limitations": [],
    }
    if tamper == "json":
        report_payload["query"] = "tampered"
    stage_json.write_text(json.dumps(report_payload), encoding="utf-8")
    (run_dir / "findings.json").write_text(json.dumps(findings), encoding="utf-8")
    (run_dir / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    nonce = "test-run-nonce"
    if tamper == "path":
        copied = research_dir / "copied.md"
        copied.write_text(rendered, encoding="utf-8")
        report_pointer = {
            "md_path": str(copied),
            "json_path": str(report.with_suffix(".json")),
            "stage_md": str(stage_md),
            "stage_json": str(stage_json),
        }
    else:
        report_pointer = {
            "md_path": str(report),
            "json_path": str(report.with_suffix(".json")),
            "stage_md": str(stage_md),
            "stage_json": str(stage_json),
        }
    (run_dir / "report-paths.json").write_text(json.dumps(report_pointer), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    if captured:
        first_row = {
            "ok": True,
            "url": urls[0],
            "content": "Hello   world from the captured page",
            "run_nonce": nonce,
        }
        if tamper == "requested_url":
            first_row["url"] = requested
            first_row["final_url"] = final
        rows = [
            first_row,
            {
                "ok": True,
                "url": urls[1],
                "content": "Second captured quote from another domain",
                "run_nonce": nonce,
            },
            {
                "ok": True,
                "url": "https://example.net/page",
                "content": "Extra captured page",
                "run_nonce": nonce,
            },
        ]
    else:
        rows = []
    (run_dir / "pages.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-", str(tmp_path), str(run_dir)],
        input=_verifier_code(),
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "DEEP_RESEARCH_PROJECT_ROOT": str(tmp_path),
            "DEEP_RESEARCH_RUN_DIR": str(run_dir),
            "DEEP_RESEARCH_NONCE": nonce,
            "DEEP_RESEARCH_RUN_STAMP": "test-stamp",
        },
        timeout=30,
    )


def test_retry_and_drilldown_templates_carry_the_run_contract() -> None:
    text = _text()
    for marker in (
        "You are a deep-research RETRY sub-agent.",
        "You are a deep-research drilldown sub-agent.",
    ):
        start = text.index(marker)
        block = text[start : text.index("```\n", start)]
        assert "Run environment file: <RUN_ENV_FILE>" in block
        assert "Partial directory: <DEEP_RESEARCH_PARTIAL_DIR>" in block
        assert '. "<RUN_ENV_FILE>"' in block
        assert '"ok": true' in block
        assert "new_tab=True" in block
        assert "NEVER use openbrowser-ai -p" in block


def test_deep_research_verifier_rejects_a_source_without_captured_content(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=False)
    assert result.returncode == 1
    assert "has no captured page row" in result.stdout


def test_deep_research_verifier_rejects_an_invented_quote(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, quote="Invented sentence")
    assert result.returncode == 1
    assert "quote is absent from captured page text" in result.stdout


def test_deep_research_verifier_accepts_a_captured_verbatim_quote(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "match captured page text" in result.stdout


def test_skill_keeps_options_before_separator_and_closes_one_tab_once() -> None:
    text = _text()
    search_lines = [line for line in text.splitlines() if "openbrowser-ai web-search --max-results" in line]
    assert search_lines
    for line in search_lines:
        assert line.rindex(" -- ") > line.index("--output")
        assert '-- "$(cat "' in line
    assert text.count("await close(") == 2
    assert text.count("await close(tab_id=tab_id)") == 1
    assert "7. After the last capture, close the agent tab once." in text
    assert "openbrowser-ai daemon force-stop >/dev/null 2>&1" in text
    assert "browser.current_target_id" in text
    assert "daemon-started" in text


def test_skill_uses_a_security_allowed_tab_marker() -> None:
    text = _text()
    assert "about:blank#<AGENT_STEM>" not in text
    assert "data:text/html,<title><AGENT_STEM></title>" in text


def test_deep_research_verifier_rejects_a_tampered_summary(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="summary")
    assert result.returncode == 1
    assert "Markdown differs" in result.stdout


def test_deep_research_verifier_rejects_a_tampered_quote(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="quote")
    assert result.returncode == 1
    assert "Markdown differs" in result.stdout


def test_deep_research_lib_rejects_low_confidence_and_private_urls() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    normalize = namespace["normalize"]
    base = {
        "claim": "A claim",
        "url": "https://example.com/page",
        "quote": "A quote",
        "domain": "example.com",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question",
    }
    assert normalize(base, ["question"]) is not None
    assert normalize({**base, "confidence": "low"}, ["question"]) is None
    for url in (
        "http://127.0.0.1/page",
        "http://127.1/page",
        "http://2130706433/page",
        "http://0177.0.0.1/page",
        "http://metadata.google.internal/page",
        "http://printer.lan/page",
        "http://foo.home.arpa/page",
        "http://example/page",
        "http://user:pass@example.com/page",
    ):
        assert normalize({**base, "url": url}, ["question"]) is None
    assert normalize({**base, "quote": " ".join(["word"] * 41)}, ["question"]) is None


def test_deep_research_lib_keeps_distinct_claims_from_one_url() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    normalize_rows = namespace["normalize_rows"]
    base = {
        "claim": "First claim",
        "url": "https://example.com/page",
        "quote": "First quote",
        "domain": "example.com",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question",
    }
    rows = normalize_rows([base, {**base, "claim": "Second claim", "quote": "Second quote"}], ["question"])
    assert len(rows) == 2


def test_deep_research_verifier_rejects_tampered_json_metadata(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="json")
    assert result.returncode == 1
    assert "report query differs from plan" in result.stdout


def test_deep_research_contract_binds_agent_and_cleanup_tokens() -> None:
    text = _text()
    assert "Agent stem: <AGENT_STEM>" in text
    assert "Parent claim file: <PARENT_CLAIM_FILE>" in text
    assert "DEEP_RESEARCH_PRESERVE_RUN" in text
    assert ".start.lock" in text
    assert "daemon-failed" in text


def test_deep_research_verifier_rejects_a_report_path_that_differs_from_plan(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="path")
    assert result.returncode == 1
    assert "Report paths differ from plan.json" in result.stdout


def test_ensure_daemon_script_passes_shell_syntax() -> None:
    script = _ensure_daemon_code()
    result = subprocess.run(["sh", "-n"], input=script, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_ensure_daemon_writes_failure_and_force_stops(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    bin_dir = tmp_path / "bin"
    run_dir.mkdir()
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    fake = bin_dir / "openbrowser-ai"
    fake.write_text(
        f'#!/bin/sh\necho "$@" >> {log}\ncase "$1" in\n  warm) exit 1 ;;\n  *) exit 0 ;;\nesac\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir)
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 1
    assert (run_dir / "daemon-failed").exists()
    calls = log.read_text(encoding="utf-8")
    assert "daemon ensure" in calls
    assert "warm" in calls
    assert "daemon force-stop" in calls


def test_ensure_daemon_recovers_after_a_failed_marker(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    bin_dir = tmp_path / "bin"
    run_dir.mkdir()
    bin_dir.mkdir()
    (run_dir / "daemon-failed").write_text("", encoding="utf-8")
    fake = bin_dir / "openbrowser-ai"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir)
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (run_dir / "daemon-ready").exists()
    assert not (run_dir / "daemon-failed").exists()


def _fenced_block_after(heading: str, language: str = "bash") -> str:
    text = _text()
    start = text.index(heading)
    fence = f"```{language}\n"
    start = text.index(fence, start) + len(fence)
    return text[start : text.index("```", start)]


def _python_block_after(heading: str) -> str:
    block = _fenced_block_after(heading)
    marker = "<<'PY'\n"
    return block.split(marker, 1)[1].rsplit("\nPY", 1)[0]


def _run_python_block(code: str, run_dir: Path, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-", str(run_dir)],
        input=code,
        text=True,
        capture_output=True,
        env={**os.environ, "DEEP_RESEARCH_RUN_DIR": str(run_dir), "DEEP_RESEARCH_PROJECT_ROOT": str(tmp_path)},
        timeout=30,
    )


def test_allowed_tools_cover_source_and_ls() -> None:
    text = _text()
    assert "  - Bash(source:*)" in text
    assert "  - Bash(ls:*)" in text
    assert "  - Bash(curl:*)" not in text
    assert "  - Bash(irm:*)" not in text


def test_first_wave_prompt_has_one_close_block_and_substitution_rule() -> None:
    text = _text()
    start = text.index("You are a deep-research sub-agent.")
    block = text[start : text.index("```\n", start)]
    assert block.count("await close(") == 1
    assert "Replace every placeholder" in block
    assert "Set `sub_question` exactly to the contents of `<QUESTION_FILE>`." in block


def test_retry_targets_include_covered_domains_and_urls(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    partial = run_dir / "partial"
    partial.mkdir(parents=True)
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(
        json.dumps({"sub_questions": ["question one", "question two"]}), encoding="utf-8"
    )
    base = {
        "claim": "Claim",
        "quote": "Quote",
        "confidence": "high",
        "needs_depth": False,
        "domain": "first.example.org",
        "sub_question": "question one",
    }
    (partial / "agent-01.json").write_text(
        json.dumps([{**base, "url": "https://first.example.org/page"}]), encoding="utf-8"
    )
    rows = [
        {
            **base,
            "claim": "Two",
            "quote": "Quote two",
            "url": "https://example.org/page",
            "domain": "example.org",
            "sub_question": "question two",
        },
        {
            **base,
            "claim": "Three",
            "quote": "Quote three",
            "url": "https://third.example.org/page",
            "domain": "third.example.org",
            "sub_question": "question two",
        },
    ]
    (partial / "agent-02.json").write_text(json.dumps(rows), encoding="utf-8")
    result = _run_python_block(_python_block_after("### 2.5. Step 4:"), run_dir, tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    targets = json.loads((run_dir / "retry-targets.json").read_text())
    assert targets[0]["stem"] == "agent-retry-01"
    assert targets[0]["existing_domains"] == ["first.example.org"]
    assert targets[0]["existing_urls"] == ["https://first.example.org/page"]
    assert targets[0]["missing_findings"] == 1
    assert targets[0]["missing_domains"] == 1


def test_drilldown_merge_requires_two_non_parent_hostnames(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    (run_dir / "findings-first-wave.json").write_text("[]\n", encoding="utf-8")
    (run_dir / "findings-retry.json").write_text("[]\n", encoding="utf-8")
    target = {
        "stem": "agent-drill-01",
        "parent_sub_question": "question one",
        "parent_domain": "parent.example.org",
        "parent_claim": "Parent claim",
        "parent_url": "https://parent.example.org/page",
        "partial": str(run_dir / "partial" / "agent-drill-01.json"),
    }
    (run_dir / "drill-targets.json").write_text(json.dumps([target]), encoding="utf-8")
    (run_dir / "partial").mkdir()
    base = {
        "claim": "Drill claim",
        "quote": "Drill quote",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question one",
    }
    one_domain = [
        {**base, "url": "https://parent.example.org/page", "domain": "parent.example.org"},
        {
            **base,
            "claim": "Other",
            "quote": "Other quote",
            "url": "https://other.example.org/page",
            "domain": "other.example.org",
        },
    ]
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(one_domain), encoding="utf-8")
    result = _run_python_block(_python_block_after("Merge drilldown findings"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((run_dir / "findings-drilldown.json").read_text()) == []
    assert "non-parent hostnames" in (run_dir / "drill-problems.json").read_text()

    two_domains = [
        {**base, "url": "https://alpha.example.org/page", "domain": "alpha.example.org"},
        {
            **base,
            "claim": "Beta",
            "quote": "Beta quote",
            "url": "https://beta.example.org/page",
            "domain": "beta.example.org",
        },
    ]
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(two_domains), encoding="utf-8")
    result = _run_python_block(_python_block_after("Merge drilldown findings"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads((run_dir / "findings-drilldown.json").read_text())
    assert len(rows) == 2
    assert all(row["parent_claim"] == "Parent claim" for row in rows)


def test_ensure_daemon_rechecks_a_stale_ready_marker(tmp_path: Path) -> None:
    import socket

    run_dir = tmp_path / "run"
    bin_dir = tmp_path / "bin"
    run_dir.mkdir()
    bin_dir.mkdir()
    (run_dir / "daemon-ready").write_text("", encoding="utf-8")
    socket_path = Path("/tmp") / f"obdr-test{run_dir.name[-6:]}.sock"
    socket_path.unlink(missing_ok=True)
    probe = socket.socket(socket.AF_UNIX)
    probe.bind(str(socket_path))
    probe.close()
    log = tmp_path / "calls.log"
    fake = bin_dir / "openbrowser-ai"
    fake.write_text(
        f'#!/bin/sh\necho "$@" >> {log}\ncase "$1 $2" in\n  *) exit 0 ;;\nesac\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir, socket_path)
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 0, result.stderr
    calls = log.read_text(encoding="utf-8")
    assert "daemon ensure" in calls
    assert "warm" in calls
    socket_path.unlink(missing_ok=True)


def test_ensure_daemon_keeps_failed_marker_when_force_stop_fails(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    bin_dir = tmp_path / "bin"
    run_dir.mkdir()
    bin_dir.mkdir()
    (run_dir / "daemon-failed").write_text("", encoding="utf-8")
    fake = bin_dir / "openbrowser-ai"
    fake.write_text('#!/bin/sh\n[ "$1 $2" = "daemon force-stop" ] && exit 1\nexit 0\n', encoding="utf-8")
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir)
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 1
    assert (run_dir / "daemon-failed").exists()


def test_render_report_escapes_claims_and_lists_limitations() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    render_report = namespace["render_report"]
    plan = {
        "query": "query",
        "mode": "flat",
        "generated_at": "2026-12-03T10:00:00-05:00",
        "sub_questions": ["question"],
        "limitations": ["retry gap [x]"],
    }
    findings = [
        {
            "claim": "A [bracket] claim",
            "quote": "Quote",
            "source_id": 1,
            "sub_question": "question",
        }
    ]
    sources = [{"id": 1, "url": "https://example.com/", "domain": "example.com", "title": "Example"}]
    report = render_report(plan, findings, sources)
    assert "A \\[bracket\\] claim" in report
    assert "## Limitations" in report
    assert "retry gap \\[x\\]" in report


def test_normalize_rejects_bad_idna_and_serializes_json_content() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    normalize = namespace["normalize"]
    base = {
        "claim": "A claim",
        "quote": "A quote",
        "domain": "example.com",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question",
        "url": "https://example.com/page",
    }
    assert normalize({**base, "url": "https://bad..host/page"}, ["question"]) is None
    assert normalize({**base, "url": "https://" + "a" * 64 + ".example/page"}, ["question"]) is None


def test_deep_research_verifier_rejects_a_boolean_source_id(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="bool_source")
    assert result.returncode == 1
    assert "source has an invalid id" in result.stdout


def test_deep_research_verifier_indexes_only_the_final_url(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="requested_url")
    assert result.returncode == 1
    assert "has no captured page row" in result.stdout


def test_cleanup_refuses_a_profile_outside_the_run_temporary_directory(tmp_path: Path) -> None:
    block = _fenced_block_after("### 2.10. Step 9:")
    env_file = tmp_path / "env.sh"
    victim = tmp_path / "victim"
    victim.mkdir()
    base = Path(os.environ.get("TMPDIR", "/tmp"))
    socket_path = base / "obdr-test.sock"
    run_dir = tmp_path / "local_docs" / "research" / ".runs" / "20261203-120000-1"
    run_dir.mkdir(parents=True)
    env_file.write_text(
        "\n".join(
            [
                f"export DEEP_RESEARCH_PROJECT_ROOT={tmp_path}",
                f"export DEEP_RESEARCH_RUN_DIR={run_dir}",
                "export DEEP_RESEARCH_RUN_STAMP=20261203-120000-1",
                "export DEEP_RESEARCH_SHORT_ID=test",
                f"export DEEP_RESEARCH_TMP_BASE={base}",
                f"export OPENBROWSER_SOCKET={socket_path}",
                f"export DEEP_RESEARCH_SOCKET={socket_path}",
                f"export OPENBROWSER_DAEMON_PROFILE_DIR={victim}",
                f"export DEEP_RESEARCH_PROFILE_DIR={victim}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    code = block.replace('. "<RUN_ENV_FILE>"', f'. "{env_file}"')
    result = subprocess.run(["sh"], input=code, text=True, capture_output=True, timeout=30)
    assert result.returncode == 1
    assert "profile path is outside the run temporary directory" in result.stderr
    assert victim.exists()


def test_deep_research_verifier_rejects_an_uncited_source(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="uncited")
    assert result.returncode == 1
    assert "every source must be cited" in result.stdout


def test_deep_research_verifier_rejects_duplicate_source_urls(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="duplicate_url")
    assert result.returncode == 1
    assert "source URLs must be unique" in result.stdout


def test_retry_target_reports_a_hostname_deficit_as_a_missing_finding(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    partial = run_dir / "partial"
    partial.mkdir(parents=True)
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    rows = [
        {
            "claim": f"Claim {index}",
            "quote": f"Quote {index}",
            "confidence": "high",
            "needs_depth": False,
            "domain": "one.example.org",
            "sub_question": "question one",
            "url": f"https://one.example.org/{index}",
        }
        for index in range(5)
    ]
    (partial / "agent-01.json").write_text(json.dumps(rows), encoding="utf-8")
    result = _run_python_block(_python_block_after("### 2.5. Step 4:"), run_dir, tmp_path)
    assert result.returncode == 1
    targets = json.loads((run_dir / "retry-targets.json").read_text())
    assert targets[0]["missing_findings"] == 1
    assert targets[0]["missing_domains"] == 1


def test_normalize_rejects_a_non_string_confidence() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    base = {
        "claim": "A claim",
        "url": "https://example.com/page",
        "quote": "A quote",
        "domain": "example.com",
        "confidence": [],
        "needs_depth": False,
        "sub_question": "question",
    }
    assert namespace["normalize"](base, ["question"]) is None


def test_render_report_escapes_html_in_claims_and_quotes() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    plan = {
        "query": "query",
        "mode": "flat",
        "generated_at": "2026-12-03T10:00:00-05:00",
        "sub_questions": ["question"],
    }
    findings = [
        {
            "claim": "<b>Claim</b>",
            "quote": "<script>alert(1)</script>",
            "source_id": 1,
            "sub_question": "question",
        }
    ]
    sources = [{"id": 1, "url": "https://example.com/", "domain": "example.com", "title": "<Title>"}]
    report = namespace["render_report"](plan, findings, sources)
    assert "&lt;b&gt;Claim&lt;/b&gt;" in report
    assert "&lt;script&gt;" in report
    assert "&lt;Title&gt;" in report


def test_cleanup_removes_a_valid_run_and_profile(tmp_path: Path) -> None:
    block = _fenced_block_after("### 2.10. Step 9:")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    fake = bin_dir / "openbrowser-ai"
    fake.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexit 0\n', encoding="utf-8")
    fake.chmod(0o755)
    stamp = "20261203-120000-1"
    run_dir = tmp_path / "local_docs" / "research" / ".runs" / stamp
    run_dir.mkdir(parents=True)
    (run_dir / "daemon-started").write_text("", encoding="utf-8")
    base = Path(os.environ.get("TMPDIR", "/tmp"))
    socket_path = base / "obdr-test.sock"
    profile = base / "obdr-profile-test"
    (run_dir / "run-identity.json").write_text(
        json.dumps(
            {
                "socket": str(socket_path),
                "profile": str(profile),
                "stamp": stamp,
                "short_id": "test",
                "tmp_base": str(base),
                "storage_state": str(run_dir / "storage-state.json"),
            }
        ),
        encoding="utf-8",
    )
    profile.mkdir(exist_ok=True)
    env_file = tmp_path / "env.sh"
    env_file.write_text(
        "\n".join(
            [
                f"export DEEP_RESEARCH_PROJECT_ROOT={tmp_path}",
                f"export DEEP_RESEARCH_RUN_DIR={run_dir}",
                f"export DEEP_RESEARCH_RUN_STAMP={stamp}",
                "export DEEP_RESEARCH_SHORT_ID=test",
                f"export DEEP_RESEARCH_TMP_BASE={base}",
                f"export OPENBROWSER_SOCKET={socket_path}",
                f"export DEEP_RESEARCH_SOCKET={socket_path}",
                f"export OPENBROWSER_DAEMON_PROFILE_DIR={profile}",
                f"export DEEP_RESEARCH_PROFILE_DIR={profile}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    code = block.replace('. "<RUN_ENV_FILE>"', f'. "{env_file}"')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "TMPDIR": str(base) + "/"}
    result = subprocess.run(["sh"], input=code, text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not run_dir.exists()
    assert not profile.exists()
    assert "daemon force-stop" in log.read_text(encoding="utf-8")


def test_drilldown_merge_rejects_rows_already_in_the_first_wave(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    existing = [
        {
            "claim": "Existing",
            "quote": "Existing quote",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://alpha.example.org/page",
            "domain": "alpha.example.org",
        },
        {
            "claim": "Existing two",
            "quote": "Existing two quote",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://beta.example.org/page",
            "domain": "beta.example.org",
        },
    ]
    (run_dir / "findings-first-wave.json").write_text(json.dumps(existing), encoding="utf-8")
    (run_dir / "findings-retry.json").write_text("[]\n", encoding="utf-8")
    target = {
        "stem": "agent-drill-01",
        "parent_sub_question": "question one",
        "parent_domain": "parent.example.org",
        "parent_claim": "Parent claim",
        "parent_url": "https://parent.example.org/page",
        "partial": str(run_dir / "partial" / "agent-drill-01.json"),
    }
    (run_dir / "drill-targets.json").write_text(json.dumps([target]), encoding="utf-8")
    (run_dir / "partial").mkdir()
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(existing), encoding="utf-8")
    result = _run_python_block(_python_block_after("Merge drilldown findings"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((run_dir / "findings-drilldown.json").read_text()) == []
    assert "non-parent hostnames" in (run_dir / "drill-problems.json").read_text()


def _step1_postprocess_code() -> str:
    text = _text()
    marker = 'python3 - "$SCRAPE_JSONL" "$DEEP_RESEARCH_RUN_DIR" "$DEEP_RESEARCH_NONCE"'
    start = text.index(marker)
    block = text[start:]
    return block.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


def _agent_postprocess_code() -> str:
    text = _text()
    marker = 'python3 - "$DEEP_RESEARCH_RUN_DIR/<AGENT_STEM>-pages.jsonl"'
    start = text.index(marker)
    block = text[start:]
    return block.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


def test_step1_postprocess_records_dropped_rows(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    rows = [
        {"ok": True, "url": "https://example.com/page", "content": "Captured text"},
        {"ok": False, "url": "https://example.com/bad", "content": ""},
    ]
    source = run_dir / "scraped-pages.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-", str(source), str(run_dir), "nonce"],
        input=_step1_postprocess_code(),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "dropped 1 shared rows" in (run_dir / "discovery-problems.txt").read_text()


def test_agent_postprocess_records_dropped_rows(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    rows = [
        {"ok": True, "url": "https://example.com/page", "content": "Captured text"},
        {"ok": False, "url": "https://example.com/bad", "content": ""},
    ]
    source = run_dir / "agent-01-pages.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    code = _agent_postprocess_code().replace("<AGENT_STEM>", "agent-01")
    result = subprocess.run(
        [sys.executable, "-", str(source), str(run_dir), "nonce"],
        input=code,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "dropped 1 rows" in (run_dir / "agent-01-problems.txt").read_text()


def test_collect_limitations_reads_the_recorded_problem_names(tmp_path: Path) -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "discovery-problems.txt").write_text("web-search failed\n", encoding="utf-8")
    (run_dir / "agent-01-problems.txt").write_text("scrape failed\n", encoding="utf-8")
    (run_dir / "tab-close-problems.txt").write_text("tab failed\n", encoding="utf-8")
    items = namespace["collect_limitations"](run_dir)
    assert any("web-search failed" in item for item in items)
    assert any("scrape failed" in item for item in items)
    assert not any("tab failed" in item for item in items)


def test_cleanup_refuses_a_prefix_colliding_run(tmp_path: Path) -> None:
    block = _fenced_block_after("### 2.10. Step 9:")
    base = Path(os.environ.get("TMPDIR", "/tmp"))
    run_dir = tmp_path / "local_docs" / "research" / ".runs" / "20261203-120000-10"
    run_dir.mkdir(parents=True)
    (run_dir / "important-evidence.txt").write_text("keep", encoding="utf-8")
    env_file = tmp_path / "env.sh"
    socket_path = base / "obdr-test.sock"
    profile = base / "obdr-profile-test"
    env_file.write_text(
        "\n".join(
            [
                f"export DEEP_RESEARCH_PROJECT_ROOT={tmp_path}",
                f"export DEEP_RESEARCH_RUN_DIR={run_dir}",
                "export DEEP_RESEARCH_RUN_STAMP=20261203-120000-1",
                "export DEEP_RESEARCH_SHORT_ID=test",
                f"export DEEP_RESEARCH_TMP_BASE={base}",
                f"export OPENBROWSER_SOCKET={socket_path}",
                f"export DEEP_RESEARCH_SOCKET={socket_path}",
                f"export OPENBROWSER_DAEMON_PROFILE_DIR={profile}",
                f"export DEEP_RESEARCH_PROFILE_DIR={profile}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    code = block.replace('. "<RUN_ENV_FILE>"', f'. "{env_file}"')
    result = subprocess.run(["sh"], input=code, text=True, capture_output=True, timeout=30)
    assert result.returncode == 1
    assert "run directory is outside the project run root" in result.stderr
    assert (run_dir / "important-evidence.txt").exists()


def test_ensure_daemon_rejects_a_mismatched_profile(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    bin_dir = tmp_path / "bin"
    run_dir.mkdir()
    bin_dir.mkdir()
    fake = bin_dir / "openbrowser-ai"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir)
    env["DEEP_RESEARCH_PROFILE_DIR"] = str(tmp_path / "other-profile")
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 1
    assert "profile differs from this run" in result.stderr


def test_drilldown_merge_rejects_cross_target_duplicates(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    (run_dir / "findings-first-wave.json").write_text("[]\n", encoding="utf-8")
    (run_dir / "findings-retry.json").write_text("[]\n", encoding="utf-8")
    rows = [
        {
            "claim": "Alpha",
            "quote": "Alpha quote",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://alpha.example.org/page",
            "domain": "alpha.example.org",
        },
        {
            "claim": "Beta",
            "quote": "Beta quote",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://beta.example.org/page",
            "domain": "beta.example.org",
        },
    ]
    targets = [
        {
            "stem": "agent-drill-01",
            "parent_sub_question": "question one",
            "parent_domain": "parent.example.org",
            "parent_claim": "Parent one",
            "parent_url": "https://parent.example.org/one",
            "partial": str(run_dir / "partial" / "agent-drill-01.json"),
        },
        {
            "stem": "agent-drill-02",
            "parent_sub_question": "question one",
            "parent_domain": "parent.example.org",
            "parent_claim": "Parent two",
            "parent_url": "https://parent.example.org/two",
            "partial": str(run_dir / "partial" / "agent-drill-02.json"),
        },
    ]
    (run_dir / "drill-targets.json").write_text(json.dumps(targets), encoding="utf-8")
    (run_dir / "partial").mkdir()
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(rows), encoding="utf-8")
    (run_dir / "partial" / "agent-drill-02.json").write_text(json.dumps(rows), encoding="utf-8")
    result = _run_python_block(_python_block_after("Merge drilldown findings"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(json.loads((run_dir / "findings-drilldown.json").read_text())) == 2


def test_retry_merge_records_invalid_rows(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    (run_dir / "findings-first-wave.json").write_text("[]\n", encoding="utf-8")
    partial = run_dir / "partial"
    partial.mkdir()
    low = {
        "claim": "Low",
        "url": "https://example.com/low",
        "quote": "Low quote",
        "domain": "example.com",
        "confidence": "low",
        "needs_depth": False,
        "sub_question": "question one",
    }
    good = {
        **low,
        "claim": "Good",
        "quote": "Good quote",
        "confidence": "high",
        "url": "https://example.org/good",
        "domain": "example.org",
    }
    (partial / "agent-retry-01.json").write_text(json.dumps([low, good]), encoding="utf-8")
    target = {
        "stem": "agent-retry-01",
        "partial": str(partial / "agent-retry-01.json"),
    }
    (run_dir / "retry-targets.json").write_text(json.dumps([target]), encoding="utf-8")
    code = _python_block_after("After retry agents finish, merge them:")
    result = _run_python_block(code, run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "invalid retry row" in (run_dir / "retry-problems.json").read_text()
    assert len(json.loads((run_dir / "findings-retry.json").read_text())) == 1


def test_capture_checks_a_literal_ip_final_url_and_dot_allowlist() -> None:
    text = _text()
    assert "literal_ip(final_url)" in text
    assert "  - Bash(.:*)" in text


def test_step0_writes_an_empty_storage_state_and_identity() -> None:
    text = _text()
    assert "export OPENBROWSER_STORAGE_STATE=" in text
    assert "storage-state.json" in text
    assert "run-identity.json" in text


def test_normalize_collapses_trailing_dot_and_idna_hosts() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    base = {
        "claim": "Claim",
        "quote": "Quote",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question",
    }
    first = namespace["normalize"]({**base, "url": "https://example.com/a", "domain": "example.com"}, ["question"])
    second = namespace["normalize"]({**base, "url": "https://example.com./b", "domain": "example.com"}, ["question"])
    assert first is not None and second is not None
    assert first["domain"] == second["domain"] == "example.com"
    punycode_row = namespace["normalize"](
        {**base, "url": "https://xn--bcher-kva.de/a", "domain": "xn--bcher-kva.de"}, ["question"]
    )
    assert punycode_row is not None
    assert punycode_row["domain"] == "xn--bcher-kva.de"
    assert namespace["normalize"]({**base, "url": "https://bücher.de/a", "domain": "bücher.de"}, ["question"]) is None
    assert namespace["safe_public_url"]("http://127.0.0.1。", resolve=False) is False
    assert namespace["safe_public_url"]("http://foo.local。", resolve=False) is False


def test_capture_literal_ip_helper_handles_trailing_dot_and_octal() -> None:
    text = _text()
    assert 'rstrip(".")' in text
    assert "socket.inet_aton(host)" in text


def test_ensure_daemon_rejects_a_same_basename_directory_swap(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    bin_dir = tmp_path / "bin"
    run_dir.mkdir()
    bin_dir.mkdir()
    fake = bin_dir / "openbrowser-ai"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir)
    env["DEEP_RESEARCH_TMP_BASE"] = str(tmp_path / "other")
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 1
    assert "socket directory differs from this run" in result.stderr


def test_agent_postprocess_records_a_zero_result_search(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    source = run_dir / "agent-01-pages.jsonl"
    source.write_text("", encoding="utf-8")
    code = _agent_postprocess_code().replace("<AGENT_STEM>", "agent-01")
    result = subprocess.run(
        [sys.executable, "-", str(source), str(run_dir), "nonce"],
        input=code,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no usable agent rows" in (run_dir / "agent-01-problems.txt").read_text()


def test_collect_limitations_reads_daemon_failed(tmp_path: Path) -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "daemon-failed").write_text("", encoding="utf-8")
    assert "daemon fallback failed" in namespace["collect_limitations"](run_dir)


def test_drilldown_merge_rejects_reworded_duplicates(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    existing = [
        {
            "claim": "Alpha",
            "quote": "Alpha quote",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://alpha.example.org/page",
            "domain": "alpha.example.org",
        },
        {
            "claim": "Beta",
            "quote": "Beta quote",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://beta.example.org/page",
            "domain": "beta.example.org",
        },
    ]
    (run_dir / "findings-first-wave.json").write_text(json.dumps(existing), encoding="utf-8")
    (run_dir / "findings-retry.json").write_text("[]\n", encoding="utf-8")
    target = {
        "stem": "agent-drill-01",
        "parent_sub_question": "question one",
        "parent_domain": "parent.example.org",
        "parent_claim": "Parent claim",
        "parent_url": "https://parent.example.org/page",
        "partial": str(run_dir / "partial" / "agent-drill-01.json"),
    }
    (run_dir / "drill-targets.json").write_text(json.dumps([target]), encoding="utf-8")
    (run_dir / "partial").mkdir()
    reworded = [{**row, "claim": row["claim"] + " reworded"} for row in existing]
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(reworded), encoding="utf-8")
    result = _run_python_block(_python_block_after("Merge drilldown findings"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((run_dir / "findings-drilldown.json").read_text()) == []
