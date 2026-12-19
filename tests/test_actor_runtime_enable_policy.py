"""Only the blocked-navigation containment path may enable the Runtime domain."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTOR = ROOT / "src/openbrowser/actor/page.py"
SESSION = ROOT / "src/openbrowser/browser/session.py"
ALLOWED = {"src/openbrowser/browser/session.py": "blocked-navigation containment"}


def find_disallowed(sources: dict[str, str]) -> list[tuple[str, int]]:
    """Return every Runtime.enable outside the explicit allowlist."""
    hits: list[tuple[str, int]] = []
    for name, text in sources.items():
        for lineno, line in enumerate(text.splitlines(), 1):
            if "Runtime.enable" in line and name not in ALLOWED:
                hits.append((name, lineno))
    return hits


def test_actor_source_does_not_enable_runtime():
    assert find_disallowed({"src/openbrowser/actor/page.py": ACTOR.read_text(encoding="utf-8")}) == []


def test_repository_only_enables_runtime_in_the_containment_path():
    sources: dict[str, str] = {}
    for path in (ROOT / "src" / "openbrowser").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "Runtime.enable" in text:
            sources[str(path.relative_to(ROOT))] = text
    assert set(sources) == set(ALLOWED)
    assert find_disallowed(sources) == []


def test_containment_path_keeps_the_one_allowed_enable():
    text = SESSION.read_text(encoding="utf-8")
    start = text.index("async def _contain_navigation_document")
    body = text[start:]
    next_function = body.find("\n\tasync def ", len("async def _contain_navigation_document"))
    body = body if next_function < 0 else body[:next_function]
    assert body.count("Runtime.enable") == 1


def test_policy_rejects_the_pre_fix_actor_block():
    broken = {
        "src/openbrowser/actor/page.py": (
            "\t\t\tawait asyncio.gather(\n"
            "\t\t\t\tself._client.send.Runtime.enable(session_id=self._session_id),\n"
            "\t\t\t)\n"
        )
    }
    assert find_disallowed(broken) == [("src/openbrowser/actor/page.py", 2)]
