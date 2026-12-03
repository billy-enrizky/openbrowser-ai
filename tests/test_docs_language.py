"""First-party documentation language checks.

The project keeps public prose affirmative: state what a feature does, what it
covers, and what the reader should do. Define a thing by its own behavior. Fenced code, inline code, and
conditional sentences such as "if it is not ready" keep their technical meaning
and are excluded from the scan.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDED_DIRS = (
    ".codex",
    ".opencode",
    "backend",
    "benchmarks",
    "docs",
    "examples",
    "frontend",
    "infra",
    "landing",
    "plugin",
    "src",
    "stress-tests",
)
PRUNED_DIRS = {".git", ".venv", ".worktrees", "local_docs", "nanochat", "node_modules"}
EXCLUDED_NAMES = {"AGENTS.md", "CLAUDE.md"}

_CONTRASTIVE_PATTERNS = (
    re.compile(r"(?<!if )\b(this|it|that)\s+is\s+not\b", re.IGNORECASE),
    re.compile(r"\bnot\s+just\b", re.IGNORECASE),
    re.compile(r",\s+not\s+\w", re.IGNORECASE),
    re.compile(r"\brather\s+than\b", re.IGNORECASE),
    re.compile(r"\binstead\s+of\b", re.IGNORECASE),
)
_COMPETITIVE_TERMS = re.compile(r"\bcompetitors?\b", re.IGNORECASE)
_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_CODE = re.compile(r"`[^`\n]*`")


def _markdown_files(root: Path = ROOT) -> list[Path]:
    files = [path for path in root.glob("*.md") if path.is_file() and path.name not in EXCLUDED_NAMES]
    for directory in INCLUDED_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [name for name in dirnames if name not in PRUNED_DIRS]
            for filename in filenames:
                if filename.endswith((".md", ".mdx")):
                    files.append(Path(dirpath) / filename)
    return sorted(set(files))


def _prose_lines(text: str):
    in_fence = False
    for number, line in enumerate(text.splitlines(), 1):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        yield number, _INLINE_CODE.sub(" CODE ", line)


def test_first_party_markdown_uses_affirmative_definitions() -> None:
    violations: list[str] = []
    for path in _markdown_files():
        for number, line in _prose_lines(path.read_text(encoding="utf-8")):
            for pattern in _CONTRASTIVE_PATTERNS:
                match = pattern.search(line)
                if match is not None:
                    relative = path.relative_to(ROOT)
                    violations.append(f"{relative}:{number}: {match.group(0)!r} in {line.strip()!r}")
                    break

    assert not violations, (
        "Rewrite these definitions as direct affirmative statements. "
        "State what the feature does and what the reader should do.\n" + "\n".join(violations)
    )


def test_markdown_scan_prunes_ignored_directories(tmp_path: Path) -> None:
    kept = tmp_path / "docs" / "kept.md"
    kept.parent.mkdir()
    kept.write_text("# Kept", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("The phase is `degraded`, not `ready`.", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("The phase is `degraded`, not `ready`.", encoding="utf-8")
    for ignored_dir in ("node_modules", ".venv", ".git", "nanochat", "local_docs"):
        ignored = tmp_path / "docs" / ignored_dir / "ignored.md"
        ignored.parent.mkdir(parents=True)
        ignored.write_text("The phase is `degraded`, not `ready`.", encoding="utf-8")

    found = _markdown_files(tmp_path)

    assert [path.relative_to(tmp_path).as_posix() for path in found] == ["docs/kept.md"]


def test_first_party_markdown_uses_other_framework_terminology() -> None:
    violations: list[str] = []
    for path in _markdown_files():
        for number, line in _prose_lines(path.read_text(encoding="utf-8")):
            match = _COMPETITIVE_TERMS.search(line)
            if match is not None:
                relative = path.relative_to(ROOT)
                violations.append(f"{relative}:{number}: {match.group(0)!r} in {line.strip()!r}")

    assert not violations, "Use 'other framework' or 'other frameworks' for third-party tools.\n" + "\n".join(
        violations
    )


def test_competitive_terminology_pattern_matches() -> None:
    assert _COMPETITIVE_TERMS.search("against every competitor")
    assert _COMPETITIVE_TERMS.search("all three competitors")


_SKILLS_DIR = ROOT / "plugin" / "skills"
_BLANKET_KEY_CLAIMS = (
    "requires an OpenAI / Anthropic / Google",
    "requires an LLM API key",
    "requires a real OpenAI key",
    "requires an OpenAI key",
    "needs an OpenAI key",
)


def test_skills_avoid_blanket_provider_key_claims() -> None:
    violations: list[str] = []
    for path in sorted(_SKILLS_DIR.glob("*/SKILL.md")):
        text = path.read_text(encoding="utf-8")
        for phrase in _BLANKET_KEY_CLAIMS:
            if phrase in text:
                violations.append(f"{path.relative_to(ROOT)}: {phrase}")

    assert not violations, (
        "Skills must scope provider keys to optional Agent routes and name the keyless local path.\n"
        + "\n".join(violations)
    )


def test_every_skill_documents_a_keyless_local_route() -> None:
    for path in sorted(_SKILLS_DIR.glob("*/SKILL.md")):
        text = path.read_text(encoding="utf-8").lower()
        assert "no separate" in text, f"{path.relative_to(ROOT)} must state the keyless local route"


def test_deep_research_documents_keyless_c_path_and_configured_p_route() -> None:
    text = (_SKILLS_DIR / "deep-research" / "SKILL.md").read_text(encoding="utf-8")
    for token in (
        "No separate API key is required.",
        "host assistant does the reasoning",
        "provider configured for the agent",
        "NEVER use openbrowser-ai -p",
    ):
        assert token in text


_OPENBROWSER_SKILLS = (
    "accessibility-audit",
    "deep-research",
    "e2e-testing",
    "file-download",
    "form-filling",
    "page-analysis",
    "setup",
    "web-scraping",
)


def _skill_frontmatter_description(name: str) -> str:
    text = (_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    frontmatter = text.split("---", 2)[1]
    lines = frontmatter.splitlines()
    start = lines.index("description: |") + 1
    description: list[str] = []
    for line in lines[start:]:
        if not line.startswith("  "):
            break
        description.append(line.strip())
    return "\n".join(description)


def test_skill_frontmatter_frontloads_keyless_routing() -> None:
    for name in _OPENBROWSER_SKILLS:
        description = _skill_frontmatter_description(name)
        assert "keyless" in description.lower(), f"{name} must front-load keyless routing"
        assert "user asks" in description, f"{name} must keep its trigger branch"


def test_deep_research_frontmatter_uses_host_reasoning_and_code_tools() -> None:
    description = _skill_frontmatter_description("deep-research")
    assert "host reasoning" in description
    assert "web_search" in description
    assert "scrape_web" in description
    assert "optional configured-provider" in description
    assert "using the openbrowser-ai agent" not in description


_NAMESPACED_MCP_TOOLS = (
    "create_context",
    "execute_code",
    "get_status",
    "reset_browser",
    "close_context",
    "web_search",
    "scrape_web",
)


def test_openbrowser_skills_allow_namespaced_mcp_tools() -> None:
    for name in _OPENBROWSER_SKILLS:
        text = (_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        tools = ("web_search", "scrape_web") if name == "deep-research" else _NAMESPACED_MCP_TOOLS
        for tool in tools:
            token = f"mcp__plugin_openbrowser_openbrowser__{tool}"
            assert token in text, f"{name} must allow {token}"


def test_openbrowser_skills_document_the_fast_mcp_and_cli_routes() -> None:
    for name in _OPENBROWSER_SKILLS:
        text = (_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        tokens = (
            ("web_search", "scrape_web", "openbrowser-ai -c", "openbrowser-ai warm")
            if name == "deep-research"
            else ("create_context", "execute_code", "close_context", "openbrowser-ai -c", "openbrowser-ai warm")
        )
        for token in tokens:
            assert token in text, f"{name} must document {token}"


def test_openbrowser_skills_use_the_current_web_search_command() -> None:
    for name in _OPENBROWSER_SKILLS:
        text = (_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        assert "openbrowser-ai search" not in text
        assert "0.1.60" not in text


def test_browser_skills_close_mcp_contexts_in_cleanup() -> None:
    for name in (
        "accessibility-audit",
        "e2e-testing",
        "file-download",
        "form-filling",
        "page-analysis",
        "web-scraping",
    ):
        text = (_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        assert "**MCP route cleanup.**" in text
        assert "close_context" in text


def test_skills_use_screenshotless_browser_state_reads() -> None:
    for path in sorted(_SKILLS_DIR.glob("*/SKILL.md")):
        text = path.read_text(encoding="utf-8")
        assert "browser.get_browser_state_summary()" not in text, path.relative_to(ROOT)
        assert "wait_for_load()" not in text, path.relative_to(ROOT)


def test_cli_skill_cleanup_traps_require_an_owned_daemon() -> None:
    for name in (
        "accessibility-audit",
        "e2e-testing",
        "file-download",
        "form-filling",
        "page-analysis",
        "web-scraping",
    ):
        text = (_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        assert "OPENBROWSER_DAEMON_OWNED" in text
        assert "run the workflow and cleanup in one shell block" in text
        assert 'if [ "${OPENBROWSER_DAEMON_OWNED:-0}" != "1" ]; then' in text
        assert "Bash(sleep:*)" in text


def test_deep_research_permissions_cover_its_shell_commands() -> None:
    text = (_SKILLS_DIR / "deep-research" / "SKILL.md").read_text(encoding="utf-8")
    assert "Bash(source:*)" in text
    assert "Bash(ls:*)" in text
    assert "Bash(rm:*)" in text
