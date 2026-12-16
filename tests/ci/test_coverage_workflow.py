"""The coverage job must stay parallel, file-scoped, and budgeted.

The suite took 919 to 951 seconds serially against a 900 second budget, so
releases depended on reruns. Four workers with file-scoped distribution take
about a quarter of the wall time and keep module state per file, which avoids
the cross-file global-state failure seen with per-test distribution.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/test.yml"


def coverage_run() -> str:
    document = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
    job = document["jobs"]["coverage"]
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_coverage_runs_in_parallel_with_file_scoped_distribution() -> None:
    run = coverage_run()
    assert "-n 4" in run, "coverage must use four workers, matching a runner"
    assert "--dist loadfile" in run, "coverage must keep a file on one worker"


def test_coverage_stays_inside_the_budget_wrapper() -> None:
    assert "scripts/ci/budget.py --name coverage" in coverage_run()


def test_coverage_still_measures_lines_and_branches() -> None:
    run = coverage_run()
    assert "--cov=src/openbrowser" in run
    assert "--cov-branch" in run
    assert "--cov-report=xml" in run
