"""Release asset uploads must name the target repository explicitly.

gh release upload infers the repository from the git remote when --repo is
absent, so an upload job without a checkout fails with "fatal: not a git
repository". The runtime installer release job failed that way on 0.1.268.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"


def upload_invocations() -> list[tuple[str, str, str, str]]:
    found: list[tuple[str, str, str, str]] = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        document = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
        for job_name, job in (document.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                run = step.get("run")
                if isinstance(run, str) and "gh release upload" in run:
                    found.append((path.name, str(job_name), str(step.get("name", "")), run))
    return found


def test_every_release_upload_names_the_repository() -> None:
    invocations = upload_invocations()
    assert invocations
    missing = [entry[:3] for entry in invocations if "--repo" not in entry[3]]
    assert missing == []
