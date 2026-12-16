"""Release workflows must not publish from a commit whose CI is not green.

The gate script is only useful when publishing cannot skip it. These contracts
fail when a job that builds or publishes is added without a dependency on the
release gate, or when the gate stops evaluating the release commit.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PUBLISH = ROOT / ".github/workflows/publish.yml"
FALLBACK = ROOT / ".github/workflows/publish-fallback.yml"

# The probe only prints dispatch inputs and publishes nothing.
UNGNARDED_ALLOWED = {"fallback-probe"}


def jobs(path: Path) -> dict:
    document = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    return document["jobs"]


def needs_of(job: dict) -> list[str]:
    value = job.get("needs") or []
    if isinstance(value, str):
        return [value]
    return list(value)


def reaches_gate(name: str, table: dict, seen: set[str] | None = None) -> bool:
    """Return True when the job depends on release-gate, directly or transitively."""
    if name == "release-gate":
        return True
    seen = set() if seen is None else seen
    if name in seen:
        return False
    seen.add(name)
    return any(reaches_gate(parent, table, seen) for parent in needs_of(table[name]))


def test_every_publish_job_depends_on_the_release_gate() -> None:
    table = jobs(PUBLISH)
    assert "release-gate" in table, "publish.yml must define a release-gate job"
    ungated = sorted(name for name in table if name not in UNGNARDED_ALLOWED and not reaches_gate(name, table))
    assert ungated == [], f"jobs can publish without the release gate: {ungated}"


def test_fallback_publish_jobs_depend_on_the_release_gate() -> None:
    table = jobs(FALLBACK)
    assert "release-gate" in table, "publish-fallback.yml must define a release-gate job"
    ungated = sorted(name for name in table if not reaches_gate(name, table))
    assert ungated == [], f"fallback jobs can publish without the release gate: {ungated}"


def test_gate_evaluates_the_release_commit_with_read_permissions() -> None:
    for path in (PUBLISH, FALLBACK):
        table = jobs(path)
        gate = table["release-gate"]
        script = "\n".join(step.get("run", "") for step in gate["steps"])
        assert "scripts/ci/release_gate.py" in script, f"{path.name} must run the gate script"
        assert "--commit" in script, f"{path.name} gate must evaluate an explicit commit"
        permissions = gate["permissions"]
        assert permissions.get("checks") == "read", f"{path.name} gate needs checks: read"
        assert permissions.get("actions") == "read", f"{path.name} gate needs actions: read"


def test_gate_waits_for_a_fallback_tag_when_one_is_named() -> None:
    table = jobs(PUBLISH)
    script = "\n".join(step.get("run", "") for step in table["release-gate"]["steps"])
    assert "FALLBACK_VERSION" in script, "publish.yml must gate the fallback tag, not the dispatch ref"
    fallback = "\n".join(step.get("run", "") for step in jobs(FALLBACK)["release-gate"]["steps"])
    assert "refs/tags/v" in fallback, "publish-fallback.yml must gate the tagged commit"


def test_release_gate_receipt_is_uploaded_even_on_failure() -> None:
    for path in (PUBLISH, FALLBACK):
        steps = jobs(path)["release-gate"]["steps"]
        upload = [step for step in steps if step.get("uses", "").startswith("actions/upload-artifact")]
        assert upload, f"{path.name} must upload the gate receipt"
        assert upload[0].get("if") == "always()", f"{path.name} receipt must upload on failure"


def test_gate_ignores_its_own_publish_run() -> None:
    for path in (PUBLISH, FALLBACK):
        table = jobs(path)
        script = "\n".join(step.get("run", "") for step in table["release-gate"]["steps"])
        assert "--ignore-run-id" in script, f"{path.name} gate must ignore its own run"
        assert "GITHUB_RUN_ID" in script, f"{path.name} gate must pass the current run id"
