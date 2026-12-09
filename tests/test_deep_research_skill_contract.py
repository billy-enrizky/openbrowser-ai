"""Executable contracts for the bundled deep-research skill."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "plugin" / "skills" / "deep-research" / "SKILL.md"


def _install_example_dns_shim() -> None:
    """Keep contract subprocesses independent of a host filter for example domains."""
    import atexit
    import shutil
    import tempfile

    shim_dir = Path(tempfile.mkdtemp(prefix="ob-example-dns-"))
    (shim_dir / "sitecustomize.py").write_text(
        "import socket\n"
        "_original = socket.getaddrinfo\n"
        "_IPS = {'example.com': '104.20.23.154', 'example.org': '104.20.26.136'}\n"
        "def getaddrinfo(host, port, *args, **kwargs):\n"
        "    return _original(_IPS.get(host, host), port, *args, **kwargs)\n"
        "socket.getaddrinfo = getaddrinfo\n",
        encoding="utf-8",
    )
    existing = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(shim_dir) + (os.pathsep + existing if existing else "")
    atexit.register(shutil.rmtree, shim_dir, ignore_errors=True)


_install_example_dns_shim()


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


def _safe_scrape_code() -> str:
    text = _text()
    marker = "cat > \"$RUN_DIR/safe_scrape.py\" <<'PY'\n"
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
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "run-identity.json").write_text(
        json.dumps(
            {
                "socket": str(socket_path),
                "profile": str(profile),
                "stamp": stamp,
                "short_id": short_id,
                "tmp_base": "/tmp",
                "storage_state": str(run_dir / "storage-state.json"),
                "config_path": str(run_dir / "config.json"),
                "config_dir": str(run_dir / "openbrowser-config"),
                "downloads_path": str(run_dir / "downloads"),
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
        "OPENBROWSER_CONFIG_PATH": str(run_dir / "config.json"),
        "OPENBROWSER_USER_DATA_DIR": "",
        "OPENBROWSER_DAEMON_PROFILE_ISOLATION": "true",
    }


def _run_verifier(
    tmp_path: Path,
    *,
    captured: bool,
    quote: str = "Hello world from the captured page",
    tamper: str | None = None,
    preexisting: bool = False,
    identity: bool = True,
    identity_profile: str | None = None,
    pointer_blocked: bool = False,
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
                "quote": quote if source_id == 1 else "Second captured quote from another domain",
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
    if preexisting:
        report.write_text("previously delivered report\n", encoding="utf-8")
        report.with_suffix(".json").write_text('{"previous": true}\n', encoding="utf-8")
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
    if pointer_blocked:
        (research_dir / ".reports").write_text("not a directory", encoding="utf-8")
    socket_path = "/tmp/obdr-test.sock"
    profile = "/tmp/obdr-profile-test"
    if identity:
        (run_dir / "run-identity.json").write_text(
            json.dumps(
                {
                    "socket": socket_path,
                    "profile": identity_profile or profile,
                    "stamp": run_dir.name,
                    "short_id": "test",
                    "tmp_base": "/tmp",
                    "storage_state": str(run_dir / "storage-state.json"),
                    "config_path": str(run_dir / "config.json"),
                    "config_dir": str(run_dir / "openbrowser-config"),
                    "downloads_path": str(run_dir / "downloads"),
                }
            ),
            encoding="utf-8",
        )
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
            "DEEP_RESEARCH_RUN_STAMP": run_dir.name,
            "DEEP_RESEARCH_SHORT_ID": "test",
            "DEEP_RESEARCH_TMP_BASE": "/tmp",
            "OPENBROWSER_SOCKET": socket_path,
            "OPENBROWSER_DAEMON_PROFILE_DIR": profile,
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
        assert "Replace every `<...>` placeholder" in block
        assert "NEVER use openbrowser-ai -p" in block


def test_deep_research_verifier_rejects_a_source_without_captured_content(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=False)
    assert result.returncode == 1
    assert "has no captured page row" in result.stdout


def test_deep_research_verifier_rejects_an_invented_quote(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, quote="Invented sentence")
    assert result.returncode == 1
    assert "finding is invalid" in result.stdout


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
    assert text.count("await close(") == 3
    assert text.count("await close(tab_id=tab_id)") == 1
    assert "7. After the last capture, close the agent tab once." in text
    assert "exec openbrowser-ai daemon force-stop" in text
    assert "stop-daemon.sh" in text
    assert "browser.current_target_id" in text
    assert "daemon-started" in text


def test_skill_uses_a_security_allowed_tab_marker() -> None:
    text = _text()
    assert "about:blank#<AGENT_STEM>" not in text
    assert "data:text/html,<title><AGENT_STEM></title>" in text


def test_deep_research_verifier_preserves_an_existing_report_on_failure(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, tamper="quote", preexisting=True)
    assert result.returncode == 1
    report = tmp_path / "local_docs" / "research" / "report.md"
    assert report.read_text(encoding="utf-8") == "previously delivered report\n"
    assert report.with_suffix(".json").read_text(encoding="utf-8") == '{"previous": true}\n'


def test_deep_research_verifier_rolls_back_when_pointer_write_fails(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, pointer_blocked=True)
    assert result.returncode == 1
    assert "published files were rolled back" in result.stdout
    assert not (tmp_path / "local_docs" / "research" / "report.md").exists()
    assert not (tmp_path / "local_docs" / "research" / "report.json").exists()


def test_deep_research_verifier_rejects_a_missing_run_identity(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, identity=False)
    assert result.returncode == 1
    assert "run-identity.json is missing" in result.stdout


def test_deep_research_verifier_rejects_a_mismatched_identity_profile(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True, identity_profile="/tmp/other-profile")
    assert result.returncode == 1
    assert "run-identity.json does not match" in result.stdout


def test_deep_research_verifier_writes_a_commit_pointer(tmp_path: Path) -> None:
    result = _run_verifier(tmp_path, captured=True)
    assert result.returncode == 0, result.stdout + result.stderr
    pointer = tmp_path / "local_docs" / "research" / ".reports" / "run.json"
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    assert payload["complete"] is True
    assert payload["md_path"].endswith("/report.md")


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
        "http://[64:ff9b::169.254.169.254]/page",
        "http://[64:ff9b::127.0.0.1]/page",
        "http://[64:ff9b:1::a9fe:a9fe]/page",
        "http://[2002:7f00:1::127.0.0.1]/page",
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


def test_safe_scrape_blocks_a_private_url_before_invoking_the_cli(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    helper = run_dir / "safe_scrape.py"
    helper.write_text(_safe_scrape_code(), encoding="utf-8")
    urls = run_dir / "urls.txt"
    urls.write_text("http://127.0.0.1/private\n", encoding="utf-8")
    output = run_dir / "pages.jsonl"
    result = subprocess.run(
        [sys.executable, str(helper), str(urls), str(output)],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert "no safe URLs" in result.stderr
    assert "blocked unsafe scrape URLs" in (run_dir / "pages-problems.txt").read_text(encoding="utf-8")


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
    assert "daemon ensure" not in calls
    assert "warm" in calls
    assert "daemon force-stop" in calls
    assert (run_dir / "daemon-started").exists()


def test_ensure_daemon_recovers_after_a_failed_marker(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    bin_dir = tmp_path / "bin"
    run_dir.mkdir()
    bin_dir.mkdir()
    (run_dir / "daemon-failed").write_text("", encoding="utf-8")
    status_file = tmp_path / "status.json"
    status_file.write_text(
        json.dumps(
            {
                "state": "ready",
                "needs_browser_recovery": False,
                "profile": {
                    "user_data_dir": str(Path("/tmp") / f"obdr-profile-test{run_dir.name[-6:]}"),
                    "storage_state": str(run_dir / "storage-state.json"),
                },
                "config": {"startup": {"resolved_path": str(run_dir / "config.json")}},
                "browser": {"health": {"healthy": True, "process_present": True}, "cdp": {"healthy": True}},
            }
        ),
        encoding="utf-8",
    )
    fake = bin_dir / "openbrowser-ai"
    script = """#!/bin/sh
echo "$@" >> "__CALLS__"
if [ "$1 $2" = "daemon status" ]; then
  cat "__STATUS__"
  exit 0
fi
exit 0
""".replace("__CALLS__", str(tmp_path / "calls.log")).replace("__STATUS__", str(status_file))
    fake.write_text(script, encoding="utf-8")
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir)
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (run_dir / "daemon-ready").exists()
    assert not (run_dir / "daemon-failed").exists()
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8")
    assert "daemon ensure" not in calls
    assert "warm" in calls
    assert "await navigate('https://example.com/')" in calls


def _stop_daemon_code() -> str:
    text = _text()
    marker = "cat > \"$RUN_DIR/stop-daemon.sh\" <<'SH'\n"
    start = text.index(marker) + len(marker)
    return text[start : text.index("\nSH\n", start)]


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
        env={
            **os.environ,
            "DEEP_RESEARCH_RUN_DIR": str(run_dir),
            "DEEP_RESEARCH_PROJECT_ROOT": str(tmp_path),
            "DEEP_RESEARCH_NONCE": "nonce",
        },
        timeout=30,
    )


def _write_captured(run_dir: Path, rows: list[dict[str, str]]) -> None:
    with (run_dir / "pages.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps({"ok": True, "url": row["url"], "content": row["quote"], "run_nonce": "nonce"}) + "\n"
            )


def test_allowed_tools_cover_source_and_ls() -> None:
    text = _text()
    assert "  - Bash(source:*)" in text
    assert "  - Bash(ls:*)" in text
    assert "  - Bash(curl:*)" not in text
    assert "  - Bash(irm:*)" not in text
    assert "  - Bash(openbrowser-ai map:*)" not in text
    assert "  - Bash(openbrowser-ai crawl:*)" not in text


def test_first_wave_prompt_has_one_close_block_and_substitution_rule() -> None:
    text = _text()
    start = text.index("You are a deep-research sub-agent.")
    block = text[start : text.index("```\n", start)]
    assert block.count("await close(") == 2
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
        "quote": "A sufficiently specific quote from the first page",
        "confidence": "high",
        "needs_depth": False,
        "domain": "example.com",
        "sub_question": "question one",
    }
    first = {**base, "url": "https://example.com/page"}
    (partial / "agent-01.json").write_text(json.dumps([first]), encoding="utf-8")
    rows = [
        {
            **base,
            "claim": "Two",
            "quote": "A sufficiently specific quote from the second page",
            "url": "https://example.org/page",
            "domain": "example.org",
            "sub_question": "question two",
        },
        {
            **base,
            "claim": "Three",
            "quote": "A sufficiently specific quote from the third page",
            "url": "https://iana.org/page",
            "domain": "iana.org",
            "sub_question": "question two",
        },
    ]
    (partial / "agent-02.json").write_text(json.dumps(rows), encoding="utf-8")
    _write_captured(run_dir, [first, *rows])
    result = _run_python_block(_python_block_after("### 2.5. Step 4:"), run_dir, tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    targets = json.loads((run_dir / "retry-targets.json").read_text())
    assert targets[0]["stem"] == "agent-retry-01"
    assert targets[0]["existing_domains"] == ["example.com"]
    assert targets[0]["existing_urls"] == ["https://example.com/page"]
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
        "parent_domain": "example.net",
        "parent_claim": "Parent claim",
        "parent_url": "https://example.net/page",
        "partial": str(run_dir / "partial" / "agent-drill-01.json"),
    }
    (run_dir / "drill-targets.json").write_text(json.dumps([target]), encoding="utf-8")
    (run_dir / "partial").mkdir()
    base = {
        "claim": "Drill claim",
        "quote": "A sufficiently specific drill quote from a page",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question one",
    }
    one_domain = [
        {**base, "url": "https://example.net/page", "domain": "example.net"},
        {
            **base,
            "claim": "Other",
            "quote": "Another sufficiently specific quote from the other page",
            "url": "https://example.org/page",
            "domain": "example.org",
        },
    ]
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(one_domain), encoding="utf-8")
    _write_captured(run_dir, one_domain)
    result = _run_python_block(_python_block_after("Merge drilldown findings"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((run_dir / "findings-drilldown.json").read_text()) == []
    assert "non-parent hostnames" in (run_dir / "drill-problems.json").read_text()

    two_domains = [
        {**base, "url": "https://example.com/page", "domain": "example.com"},
        {
            **base,
            "claim": "Beta",
            "quote": "A sufficiently specific beta quote from a page",
            "url": "https://example.org/page",
            "domain": "example.org",
        },
    ]
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(two_domains), encoding="utf-8")
    _write_captured(run_dir, two_domains)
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
    status_file = tmp_path / "status.json"
    status_file.write_text(
        json.dumps(
            {
                "state": "ready",
                "needs_browser_recovery": False,
                "profile": {
                    "user_data_dir": str(Path("/tmp") / f"obdr-profile-test{run_dir.name[-6:]}"),
                    "storage_state": str(run_dir / "storage-state.json"),
                },
                "config": {"startup": {"resolved_path": str(run_dir / "config.json")}},
                "browser": {"health": {"healthy": True, "process_present": True}, "cdp": {"healthy": True}},
            }
        ),
        encoding="utf-8",
    )
    fake = bin_dir / "openbrowser-ai"
    script = (
        """#!/bin/sh
echo "$@" >> "__CALLS__"
if [ "$1 $2" = "daemon status" ]; then
  if [ ! -f "__CALLED__" ]; then
    : > "__CALLED__"
    exit 1
  fi
  cat "__STATUS__"
  exit 0
fi
exit 0
""".replace("__CALLS__", str(log))
        .replace("__CALLED__", str(tmp_path / "status-called"))
        .replace("__STATUS__", str(status_file))
    )
    fake.write_text(script, encoding="utf-8")
    fake.chmod(0o755)
    env = _daemon_env(run_dir, bin_dir, socket_path)
    result = subprocess.run(["sh"], input=_ensure_daemon_code(), text=True, capture_output=True, env=env, timeout=30)
    assert result.returncode == 0, result.stderr
    calls = log.read_text(encoding="utf-8")
    assert "daemon status" in calls
    assert "daemon ensure" not in calls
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


def test_step4_records_a_missing_dispatched_partial(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    partial = run_dir / "partial"
    partial.mkdir(parents=True)
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    (run_dir / "dispatch-stems.json").write_text(json.dumps(["agent-01", "agent-02"]), encoding="utf-8")
    row = {
        "claim": "A supported claim",
        "quote": "A sufficiently specific quote from the captured page",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question one",
        "url": "https://example.com/captured",
        "domain": "example.com",
    }
    (partial / "agent-01.json").write_text(json.dumps([row]), encoding="utf-8")
    _write_captured(run_dir, [row])
    result = _run_python_block(_python_block_after("### 2.5. Step 4:"), run_dir, tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    problems = json.loads((run_dir / "first-wave-problems.json").read_text())
    assert any("agent-02.json: missing first-wave partial" in item for item in problems)


def test_retry_target_reports_a_hostname_deficit_as_a_missing_finding(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    partial = run_dir / "partial"
    partial.mkdir(parents=True)
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    rows = [
        {
            "claim": f"Claim {index}",
            "quote": f"A sufficiently specific quote number {index} from the one host",
            "confidence": "high",
            "needs_depth": False,
            "domain": "example.com",
            "sub_question": "question one",
            "url": f"https://example.com/{index}",
        }
        for index in range(5)
    ]
    (partial / "agent-01.json").write_text(json.dumps(rows), encoding="utf-8")
    _write_captured(run_dir, rows)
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
    (run_dir / "stop-daemon.sh").write_text(_stop_daemon_code(), encoding="utf-8")
    (run_dir / "stop-daemon.sh").chmod(0o755)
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
                "config_path": str(run_dir / "config.json"),
                "config_dir": str(run_dir / "openbrowser-config"),
                "downloads_path": str(run_dir / "downloads"),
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
            "quote": "A sufficiently specific existing quote from a page",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://example.com/page",
            "domain": "example.com",
        },
        {
            "claim": "Existing two",
            "quote": "A sufficiently specific second quote from a page",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://example.org/page",
            "domain": "example.org",
        },
    ]
    (run_dir / "findings-first-wave.json").write_text(json.dumps(existing), encoding="utf-8")
    (run_dir / "findings-retry.json").write_text("[]\n", encoding="utf-8")
    _write_captured(run_dir, existing)
    target = {
        "stem": "agent-drill-01",
        "parent_sub_question": "question one",
        "parent_domain": "example.net",
        "parent_claim": "Parent claim",
        "parent_url": "https://example.net/page",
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


def test_collect_limitations_skips_empty_problem_files(tmp_path: Path) -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "discovery-problems.txt").write_text("", encoding="utf-8")
    (run_dir / "agent-01-problems.txt").write_text("", encoding="utf-8")
    assert namespace["collect_limitations"](run_dir) == []


def test_step3_resets_retry_and_drill_state(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    partial = run_dir / "partial"
    partial.mkdir(parents=True)
    (run_dir / "plan.json").write_text(
        json.dumps({"sub_questions": ["question one", "question two", "question three"]}), encoding="utf-8"
    )
    stale = [
        run_dir / "findings-first-wave.json",
        run_dir / "findings-retry.json",
        run_dir / "findings-drilldown.json",
        run_dir / "retry-targets.json",
        run_dir / "drill-targets.json",
        run_dir / "first-wave-problems.json",
        run_dir / "retry-problems.json",
        run_dir / "drill-problems.json",
        run_dir / "tab-close-problems.txt",
        partial / "agent-retry-01.json",
        partial / "agent-drill-01.json",
        run_dir / "agent-retry-01-pages.jsonl",
        run_dir / "agent-drill-01-browser-pages.jsonl",
        run_dir / "agent-retry-01.tab",
        run_dir / "agent-drill-01.close-failed",
    ]
    for path in stale:
        path.write_text("{}\n", encoding="utf-8")
    result = _run_python_block(_python_block_after("### 2.4. Step 3:"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not any(path.exists() for path in stale)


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
    assert (run_dir / "daemon-failed").exists()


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
            "quote": "A sufficiently specific alpha quote from a page",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://example.com/page",
            "domain": "example.com",
        },
        {
            "claim": "Beta",
            "quote": "A sufficiently specific beta quote from a page",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://example.org/page",
            "domain": "example.org",
        },
    ]
    _write_captured(run_dir, rows)
    targets = [
        {
            "stem": "agent-drill-01",
            "parent_sub_question": "question one",
            "parent_domain": "example.net",
            "parent_claim": "Parent one",
            "parent_url": "https://example.net/one",
            "partial": str(run_dir / "partial" / "agent-drill-01.json"),
        },
        {
            "stem": "agent-drill-02",
            "parent_sub_question": "question one",
            "parent_domain": "example.net",
            "parent_claim": "Parent two",
            "parent_url": "https://example.net/two",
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
        "quote": "A sufficiently specific low quote from a page",
        "domain": "example.com",
        "confidence": "low",
        "needs_depth": False,
        "sub_question": "question one",
    }
    good = {
        **low,
        "claim": "Good",
        "quote": "A sufficiently specific good quote from a page",
        "confidence": "high",
        "url": "https://example.org/good",
        "domain": "example.org",
    }
    (partial / "agent-retry-01.json").write_text(json.dumps([low, good]), encoding="utf-8")
    _write_captured(run_dir, [good])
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


def test_open_block_creates_a_fresh_tab_and_checks_its_owner() -> None:
    text = _text()
    assert "page = await browser.new_page(marker)" in text
    assert "new tab {target_id} is already owned by" in text
    assert "await switch(tab_id=target_id)" in text


def test_allowed_tools_do_not_grant_direct_daemon_lifecycle_or_warm() -> None:
    text = _text()
    assert "  - Bash(openbrowser-ai daemon list:*)" in text
    assert "  - Bash(openbrowser-ai daemon status:*)" in text
    assert "  - Bash(openbrowser-ai daemon:*)" not in text
    assert "  - Bash(openbrowser-ai warm:*)" not in text
    assert "stop-daemon.sh" in text


def test_capture_checks_a_literal_ip_final_url_and_dot_allowlist() -> None:
    text = _text()
    assert "literal_ip(final_url)" in text
    assert "  - Bash(.:*)" in text


def test_step0_writes_an_empty_storage_state_and_identity() -> None:
    text = _text()
    assert "export OPENBROWSER_STORAGE_STATE=" in text
    assert "export OPENBROWSER_CONFIG_PATH=" in text
    assert "export HTTP_PROXY=" in text
    assert "export HTTPS_PROXY=" in text
    assert "export NO_PROXY=*" in text
    assert "storage-state.json" in text
    assert "run-identity.json" in text
    assert "safe_scrape.py" in text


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
    unicode_row = namespace["normalize"]({**base, "url": "https://bücher.de/a", "domain": "bücher.de"}, ["question"])
    assert unicode_row is not None
    assert unicode_row["domain"] == "xn--bcher-kva.de"
    assert namespace["safe_public_url"]("https://bücher.de/a", resolve=False) is True
    assert namespace["safe_public_url"]("http://127.0.0.1。", resolve=False) is False
    assert namespace["safe_public_url"]("http://foo.local。", resolve=False) is False


def test_public_guard_rejects_special_ranges_and_malformed_ipv6() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    for url in (
        "http://[::ffff:0:a9fe:a9fe]/",
        "http://[fec0::1]/",
        "http://[ff02::1]/",
        "http://239.255.255.250/",
    ):
        assert namespace["safe_public_url"](url, resolve=True) is False
    assert namespace["literal_ip"]("http://[::1") is False


def test_public_guard_allows_public_transition_addresses() -> None:
    import ipaddress

    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    assert namespace["_public_address"](ipaddress.ip_address("64:ff9b::8.8.8.8")) is True
    assert namespace["_public_address"](ipaddress.ip_address("2002:808:808::")) is True
    assert namespace["_public_address"](ipaddress.ip_address("64:ff9b::127.0.0.1")) is False
    assert namespace["_public_address"](ipaddress.ip_address("2002:7f00:1::127.0.0.1")) is False


def test_public_guard_resolves_the_exact_request_host() -> None:
    import socket as socket_module

    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    socket_obj = namespace["socket"]
    original = socket_obj.getaddrinfo

    def fake(host, *_args, **_kwargs):
        value = "127.0.0.1" if host == "www.exact-edge.example.org" else "8.8.8.8"
        return [(socket_module.AF_INET, socket_module.SOCK_STREAM, 6, "", (value, 0))]

    socket_obj.getaddrinfo = fake
    try:
        namespace["_resolved_public"].cache_clear()
        assert namespace["safe_public_url"]("http://www.exact-edge.example.org/page", resolve=True) is False
        assert namespace["safe_public_url"]("http://exact-edge.example.org/page", resolve=True) is True
    finally:
        socket_obj.getaddrinfo = original
        namespace["_resolved_public"].cache_clear()


def test_public_guard_rejects_resolved_nat64_and_six_to_four_private_addresses() -> None:
    import socket as socket_module

    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    socket_obj = namespace["socket"]
    original = socket_obj.getaddrinfo

    def fake(host, *_args, **_kwargs):
        value = "64:ff9b::127.0.0.1" if host == "nat64-edge.example.org" else "2002:7f00:1::127.0.0.1"
        return [(socket_module.AF_INET6, socket_module.SOCK_STREAM, 6, "", (value, 0, 0, 0))]

    socket_obj.getaddrinfo = fake
    try:
        namespace["_resolved_public"].cache_clear()
        assert namespace["safe_public_url"]("http://nat64-edge.example.org/page", resolve=True) is False
        assert namespace["safe_public_url"]("http://sixfour-edge.example.org/page", resolve=True) is False
    finally:
        socket_obj.getaddrinfo = original
        namespace["_resolved_public"].cache_clear()


def test_canonical_url_preserves_www_and_trailing_slash() -> None:
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    assert namespace["canonical_url"]("https://www.example.com/foo/") == "https://www.example.com/foo/"
    assert namespace["canonical_url"]("https://example.com/a//") == "https://example.com/a//"
    assert namespace["canonical_url"]("http://example.com:0/") == "http://example.com:0/"


def test_captured_map_keeps_distinct_paths_with_and_without_slash(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = [
        {"ok": True, "url": "https://example.com/foo/", "content": "slash quote", "run_nonce": "nonce"},
        {"ok": True, "url": "https://example.com/foo", "content": "plain quote", "run_nonce": "nonce"},
    ]
    (run_dir / "pages.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    namespace: dict[str, object] = {}
    exec(_lib_code(), namespace)
    captured = namespace["captured_map"](run_dir, "nonce")
    assert captured["https://example.com/foo/"] == ["slash quote"]
    assert captured["https://example.com/foo"] == ["plain quote"]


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
            "quote": "A sufficiently specific alpha quote from a page",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://example.com/page",
            "domain": "example.com",
        },
        {
            "claim": "Beta",
            "quote": "A sufficiently specific beta quote from a page",
            "confidence": "high",
            "needs_depth": False,
            "sub_question": "question one",
            "url": "https://example.org/page",
            "domain": "example.org",
        },
    ]
    (run_dir / "findings-first-wave.json").write_text(json.dumps(existing), encoding="utf-8")
    (run_dir / "findings-retry.json").write_text("[]\n", encoding="utf-8")
    _write_captured(run_dir, existing)
    target = {
        "stem": "agent-drill-01",
        "parent_sub_question": "question one",
        "parent_domain": "example.net",
        "parent_claim": "Parent claim",
        "parent_url": "https://example.net/page",
        "partial": str(run_dir / "partial" / "agent-drill-01.json"),
    }
    (run_dir / "drill-targets.json").write_text(json.dumps([target]), encoding="utf-8")
    (run_dir / "partial").mkdir()
    reworded = [{**row, "claim": row["claim"] + " reworded"} for row in existing]
    (run_dir / "partial" / "agent-drill-01.json").write_text(json.dumps(reworded), encoding="utf-8")
    result = _run_python_block(_python_block_after("Merge drilldown findings"), run_dir, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((run_dir / "findings-drilldown.json").read_text()) == []


def test_cleanup_preserve_mode_sanitizes_storage_state(tmp_path: Path) -> None:
    block = _fenced_block_after("### 2.10. Step 9:")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    fake = bin_dir / "openbrowser-ai"
    fake.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexit 0\n', encoding="utf-8")
    fake.chmod(0o755)
    stamp = "20261203-120000-2"
    run_dir = tmp_path / "local_docs" / "research" / ".runs" / stamp
    run_dir.mkdir(parents=True)
    (run_dir / "daemon-started").write_text("", encoding="utf-8")
    (run_dir / "preserve-run").write_text("", encoding="utf-8")
    (run_dir / "stop-daemon.sh").write_text(_stop_daemon_code(), encoding="utf-8")
    (run_dir / "stop-daemon.sh").chmod(0o755)
    (run_dir / "storage-state.json").write_text('{"cookies":[{"name":"secret"}],"origins":[]}\n', encoding="utf-8")
    (run_dir / "storage-state.json.bak").write_text(
        '{"cookies":[{"name":"secret-bak"}],"origins":[]}\n', encoding="utf-8"
    )
    (run_dir / ".storage-state.json.123.abcd.tmp").write_text(
        '{"cookies":[{"name":"secret-hidden"}],"origins":[]}\n', encoding="utf-8"
    )
    (run_dir / "downloads").mkdir()
    (run_dir / "downloads" / "page.pdf").write_text("download", encoding="utf-8")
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
                "config_path": str(run_dir / "config.json"),
                "config_dir": str(run_dir / "openbrowser-config"),
                "downloads_path": str(run_dir / "downloads"),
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
    assert run_dir.exists()
    assert json.loads((run_dir / "storage-state.json").read_text(encoding="utf-8")) == {"cookies": [], "origins": []}
    assert not (run_dir / "storage-state.json.bak").exists()
    assert not (run_dir / ".storage-state.json.123.abcd.tmp").exists()
    assert not (run_dir / "downloads").exists()
    assert not profile.exists()
    assert "daemon force-stop" in log.read_text(encoding="utf-8")


def test_step4_requires_captured_rows_and_minimum_quote_length(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    partial = run_dir / "partial"
    partial.mkdir(parents=True)
    (run_dir / "deep_research_lib.py").write_text(_lib_code(), encoding="utf-8")
    (run_dir / "plan.json").write_text(json.dumps({"sub_questions": ["question one"]}), encoding="utf-8")
    base = {
        "claim": "A supported claim",
        "confidence": "high",
        "needs_depth": False,
        "sub_question": "question one",
    }
    captured_row = {
        **base,
        "url": "https://example.com/captured",
        "domain": "example.com",
        "quote": "A sufficiently specific quote from the captured page",
    }
    uncaptured_row = {
        **base,
        "url": "https://example.org/uncaptured",
        "domain": "example.org",
        "quote": "A sufficiently specific quote from an uncaptured page",
    }
    short_row = {
        **base,
        "url": "https://iana.org/short",
        "domain": "iana.org",
        "quote": "Short quote",
    }
    (partial / "agent-01.json").write_text(json.dumps([captured_row, uncaptured_row, short_row]), encoding="utf-8")
    _write_captured(run_dir, [captured_row, short_row])
    result = _run_python_block(_python_block_after("### 2.5. Step 4:"), run_dir, tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    qualified = json.loads((run_dir / "findings-first-wave.json").read_text())
    assert [row["url"] for row in qualified] == ["https://example.com/captured"]
    problems = json.loads((run_dir / "first-wave-problems.json").read_text())
    assert any("uncaptured" in item for item in problems)
    targets = json.loads((run_dir / "retry-targets.json").read_text())
    assert targets[0]["existing_urls"] == ["https://example.com/captured"]


def test_open_block_allocates_a_fresh_tab_when_another_agent_holds_focus(tmp_path: Path) -> None:
    import asyncio

    text = _text()
    owned_at = text.index("def load_owned(exclude=None):")
    start = text.rindex("import json, os", 0, owned_at)
    end = text.index("await own_tab()", owned_at) + len("await own_tab()")
    block = text[start:end]
    block = block.replace("<AGENT_STEM>", "agent-02")

    class Profile:
        block_ip_addresses = False
        auto_download_pdfs = True
        downloads_path = ""
        cdp_url = "ws://127.0.0.1:9222/devtools/browser/test"
        enable_default_extensions = False
        args = ("--no-proxy-server",)
        user_data_dir = ""
        storage_state = ""
        disable_security = False
        proxy = None
        record_har_path = None
        record_video_dir = None
        traces_dir = None

    class BrowserSend:
        class Browser:
            @staticmethod
            async def setDownloadBehavior(params):
                assert params == {"behavior": "deny"}

    class BrowserClient:
        send = BrowserSend()

    class Browser:
        current_target_id = "T1"
        browser_profile = Profile()
        is_local = True
        cdp_client = BrowserClient()

        async def new_page(self, url: str):
            assert url.startswith("data:text/html")

            class Page:
                _target_id = "T2"

                async def get_target_info(self):
                    return {"targetId": self._target_id}

            return Page()

    calls: list[tuple[str, object]] = []

    async def switch(tab_id=None):
        calls.append(("switch", tab_id))

    async def navigate(url, **kwargs):
        calls.append(("navigate", (url, kwargs)))

    async def evaluate(code):
        return "agent-02" if "title" in code else "data:text/html,marker"

    async def close(tab_id=None):
        calls.append(("close", tab_id))

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "agent-01.tab").write_text(json.dumps({"stem": "agent-01", "target_id": "T1"}), encoding="utf-8")
    namespace = {
        "__name__": "open_block_test",
        "asyncio": asyncio,
        "browser": Browser(),
        "switch": switch,
        "navigate": navigate,
        "evaluate": evaluate,
        "close": close,
        "get_tabs": None,
        "os": os,
    }
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    storage_state = run_dir / "storage-state.json"
    storage_state.write_text('{"cookies":[],"origins":[]}\n', encoding="utf-8")
    browser = namespace["browser"]
    browser.browser_profile.user_data_dir = str(profile_dir)
    browser.browser_profile.storage_state = str(storage_state)
    old = os.environ.get("DEEP_RESEARCH_RUN_DIR")
    old_profile = os.environ.get("OPENBROWSER_DAEMON_PROFILE_DIR")
    old_storage = os.environ.get("OPENBROWSER_STORAGE_STATE")
    os.environ["DEEP_RESEARCH_RUN_DIR"] = str(run_dir)
    os.environ["OPENBROWSER_DAEMON_PROFILE_DIR"] = str(profile_dir)
    os.environ["OPENBROWSER_STORAGE_STATE"] = str(storage_state)
    try:
        body = "\n".join("    " + line for line in block.splitlines())
        wrapped = f"import asyncio\nasync def __run():\n{body}\nasyncio.run(__run())\n"
        exec(wrapped, namespace)
    finally:
        if old is None:
            os.environ.pop("DEEP_RESEARCH_RUN_DIR", None)
        else:
            os.environ["DEEP_RESEARCH_RUN_DIR"] = old
        if old_profile is None:
            os.environ.pop("OPENBROWSER_DAEMON_PROFILE_DIR", None)
        else:
            os.environ["OPENBROWSER_DAEMON_PROFILE_DIR"] = old_profile
        if old_storage is None:
            os.environ.pop("OPENBROWSER_STORAGE_STATE", None)
        else:
            os.environ["OPENBROWSER_STORAGE_STATE"] = old_storage
    assert ("switch", "T2") in calls
    assert not any(name == "navigate" for name, _value in calls)
    assert not (run_dir / "agent-02.close-failed").exists()
    assert json.loads((run_dir / "agent-02.tab").read_text(encoding="utf-8"))["target_id"] == "T2"
