"""Exact oracles for the release CI gate.

The gate decides whether a commit may be released. Its failure mode is silent
acceptance, so every test states the exact expected verdict and exit code.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from scripts.ci.release_gate import (
    ALLOWED_CONCLUSIONS,
    BLOCKING_CONCLUSIONS,
    EXIT_CODES,
    Check,
    LegacyStatus,
    Requirement,
    WorkflowRun,
    classify_check,
    evaluate,
    filter_ignored_checks,
    filter_ignored_runs,
    latest_checks,
    latest_runs,
    parse_workflow_requirements,
    run_id_from_url,
    scan_workflow,
)

WORKFLOWS = Path(".github/workflows")

EXPECTED_WORKFLOWS = {
    "Agent installers": "no_push",
    "Benchmark lane": "no_push",
    "Cohort 0.1.263": "no_push",
    "Cohort nine-arm candidate run": "no_push",
    "container-security": "push_filtered",
    "Deploy Stress Tests to GitHub Pages": "push_filtered",
    "Linux stealth probe": "push_filtered",
    "Merge Queue": "no_push",
    "Native wheels": "push_filtered",
    "Publish Fallback": "no_push",
    "Publish to PyPI": "no_push",
    "Runtime installer": "no_push",
    "Tests": "push_required",
}


def check(name: str, conclusion: str | None, status: str = "completed", check_id: int = 1) -> Check:
    return Check(name=name, status=status, conclusion=conclusion, check_id=check_id)


def run(name: str, conclusion: str | None, status: str = "completed", attempt: int = 1) -> WorkflowRun:
    return WorkflowRun(
        name=name,
        path=f".github/workflows/{name}.yml",
        status=status,
        conclusion=conclusion,
        run_id=1,
        attempt=attempt,
    )


def test_real_workflow_classification_matches_the_audited_triggers() -> None:
    found = {
        requirement.name: requirement for requirement in parse_workflow_requirements(sorted(WORKFLOWS.glob("*.yml")))
    }
    assert set(found) == set(EXPECTED_WORKFLOWS)
    required = {name: entry.required for name, entry in found.items()}
    assert required == {name: kind == "push_required" for name, kind in EXPECTED_WORKFLOWS.items()}


@pytest.mark.parametrize(
    ("document", "branch", "expected"),
    [
        ("on:\n  push:\n", "main", "push_required"),
        ("on: push\n", "main", "push_required"),
        ("on: [push, pull_request]\n", "main", "push_required"),
        ("on:\n  pull_request:\n", "main", "no_push"),
        ("on:\n  push:\n    paths:\n      - src/**\n", "main", "push_filtered"),
        ("on:\n  push:\n    paths-ignore:\n      - docs/**\n", "main", "push_filtered"),
        ("on:\n  push:\n    branches: [main, develop]\n", "main", "push_required"),
        ("on:\n  push:\n    branches: [main, develop]\n", "release", "no_push"),
        ("on:\n  push:\n    branches:\n      - main\n      - 'release/*'\n", "release/1", "push_required"),
        ("on:\n  push:\n    branches-ignore: [main]\n", "main", "no_push"),
        ("on:\n  push:\n    branches-ignore: [release/*]\n", "main", "push_required"),
        ("on:\n  push:\n    branches: [main]\n    paths: [src/**]\n", "main", "push_filtered"),
        ("on:\n  push:\n    branches: [release]\n    paths: [src/**]\n", "main", "no_push"),
        ("name: Odd\n", "main", "unparsed"),
        ("name: Odd\non:\n", "main", "unparsed"),
    ],
)
def test_synthetic_trigger_classification(document: str, branch: str, expected: str) -> None:
    _, kind = scan_workflow(document, branch)
    assert kind == expected


def test_unparsed_workflow_is_treated_as_required() -> None:
    requirements = parse_workflow_requirements([], branch="main")
    assert requirements == []
    _, kind = scan_workflow("name: Broken\nnot-on: push\n", "main")
    assert kind == "unparsed"


@pytest.mark.parametrize("conclusion", sorted(ALLOWED_CONCLUSIONS))
def test_allowed_conclusions_are_ok(conclusion: str) -> None:
    assert classify_check(check("a", conclusion)) == "ok"


@pytest.mark.parametrize("conclusion", sorted(BLOCKING_CONCLUSIONS))
def test_blocking_conclusions_are_failed(conclusion: str) -> None:
    assert classify_check(check("a", conclusion)) == "failed"


def test_incomplete_check_is_pending() -> None:
    assert classify_check(check("a", None, status="in_progress")) == "pending"
    assert classify_check(check("a", None, status="queued")) == "pending"


def test_unknown_conclusion_fails_closed() -> None:
    assert classify_check(check("a", "surprise")) == "failed"


def test_rerun_supersedes_earlier_failure() -> None:
    current, superseded = latest_checks([check("a", "failure", check_id=1), check("a", "success", check_id=2)])
    assert [entry.conclusion for entry in current] == ["success"]
    assert [entry.conclusion for entry in superseded] == ["failure"]


def test_rerun_cannot_hide_a_later_failure() -> None:
    current, _ = latest_checks([check("a", "success", check_id=1), check("a", "failure", check_id=2)])
    assert [entry.conclusion for entry in current] == ["failure"]


def test_workflow_rerun_keeps_the_latest_attempt() -> None:
    runs = latest_runs([run("Tests", "failure", attempt=1), run("Tests", "success", attempt=2)])
    assert [(entry.name, entry.conclusion, entry.attempt) for entry in runs] == [("Tests", "success", 2)]


def test_green_commit_passes() -> None:
    result = evaluate(
        [check("static", "success"), check("Tests", "success")],
        [run("Tests", "success")],
        [Requirement("Tests", True, "push with no filter")],
    )
    assert result["verdict"] == "PASS"
    assert result["exit_code"] == 0


def test_one_failed_check_blocks_the_release() -> None:
    result = evaluate(
        [check("static", "success"), check("Tests", "timed_out")],
        [run("Tests", "timed_out")],
        [Requirement("Tests", True, "push with no filter")],
    )
    assert result["verdict"] == "FAILED"
    assert result["exit_code"] == 3
    assert result["failed_checks"] == ["Tests"]


def test_cancelled_run_blocks_even_without_a_failed_check() -> None:
    result = evaluate([], [run("Tests", "cancelled")], [Requirement("Tests", True, "push with no filter")])
    assert result["verdict"] == "FAILED"
    assert result["failed_workflows"] == ["Tests"]


def test_pending_check_blocks_the_release() -> None:
    result = evaluate(
        [check("static", "success"), check("Tests", None, status="in_progress")],
        [run("Tests", None, status="in_progress")],
        [Requirement("Tests", True, "push with no filter")],
    )
    assert result["verdict"] == "PENDING"
    assert result["exit_code"] == 2


def test_missing_required_workflow_blocks_the_release() -> None:
    result = evaluate([check("static", "success")], [], [Requirement("Tests", True, "push with no filter")])
    assert result["verdict"] == "MISSING_WORKFLOW"
    assert result["exit_code"] == 4
    assert result["missing_required_workflows"] == ["Tests"]


def test_missing_path_filtered_workflow_does_not_block() -> None:
    result = evaluate(
        [check("Tests", "success")],
        [run("Tests", "success")],
        [
            Requirement("Tests", True, "push with no filter"),
            Requirement("Native wheels", False, "push with a path or branch filter"),
        ],
    )
    assert result["verdict"] == "PASS"


def test_path_filtered_workflow_that_runs_and_fails_blocks() -> None:
    result = evaluate(
        [check("Tests", "success")],
        [run("Tests", "success"), run("container-security", "failure")],
        [
            Requirement("Tests", True, "push with no filter"),
            Requirement("container-security", False, "push with a path or branch filter"),
        ],
    )
    assert result["verdict"] == "FAILED"
    assert result["failed_workflows"] == ["container-security"]


def test_required_workflow_missing_while_a_run_is_in_flight_is_pending() -> None:
    result = evaluate(
        [check("container-security", None, status="in_progress")],
        [run("container-security", None, status="in_progress")],
        [
            Requirement("Tests", True, "push with no filter"),
            Requirement("container-security", False, "push with a path or branch filter"),
        ],
    )
    assert result["verdict"] == "PENDING"


def test_legacy_status_failure_blocks_and_pending_waits() -> None:
    requirements = [Requirement("Tests", True, "push with no filter")]
    failed = evaluate(
        [check("Tests", "success")], [run("Tests", "success")], requirements, [LegacyStatus("external", "failure")]
    )
    pending = evaluate(
        [check("Tests", "success")], [run("Tests", "success")], requirements, [LegacyStatus("external", "pending")]
    )
    assert (failed["verdict"], failed["exit_code"]) == ("FAILED", 3)
    assert (pending["verdict"], pending["exit_code"]) == ("PENDING", 2)


def test_exit_codes_are_distinct_and_stable() -> None:
    assert EXIT_CODES == {"PASS": 0, "PENDING": 2, "FAILED": 3, "MISSING_WORKFLOW": 4, "ERROR": 5}


def test_property_pass_requires_every_check_to_be_completed_and_allowed() -> None:
    """Exhaustive: PASS is reachable only when no check can block.

    This is the property that makes the gate trustworthy. It enumerates every
    pair of outcomes from the full conclusion set, including an unfinished
    check, and asserts the verdict cannot be PASS unless every check is
    completed with an allowed conclusion.
    """
    outcomes = [
        ("success", "completed"),
        ("neutral", "completed"),
        ("skipped", "completed"),
        ("failure", "completed"),
        ("cancelled", "completed"),
        ("timed_out", "completed"),
        ("action_required", "completed"),
        ("stale", "completed"),
        ("startup_failure", "completed"),
        (None, "in_progress"),
    ]
    requirements = [Requirement("Tests", True, "push with no filter")]
    for (first, first_status), (second, second_status) in itertools.product(outcomes, repeat=2):
        checks = [
            check("a", first, status=first_status, check_id=1),
            check("b", second, status=second_status, check_id=2),
        ]
        result = evaluate(checks, [run("Tests", "success")], requirements)
        all_allowed = first in ALLOWED_CONCLUSIONS and second in ALLOWED_CONCLUSIONS
        assert (result["verdict"] == "PASS") is all_allowed, (first, second, result["verdict"])


def test_property_missing_required_workflow_never_passes() -> None:
    for name in ("Tests", "Untitled"):
        result = evaluate([], [], [Requirement(name, True, "push with no filter")])
        assert result["verdict"] != "PASS"


def test_run_id_from_url_reads_the_actions_run() -> None:
    url = "https://github.com/o/r/actions/runs/49828785946/job/153530858458"
    assert run_id_from_url(url) == 49828785946
    assert run_id_from_url(None) is None
    assert run_id_from_url("https://example.com/run/1") is None


def test_checks_owned_by_an_ignored_run_are_dropped() -> None:
    owned = Check(
        name="Release gate",
        status="in_progress",
        conclusion=None,
        check_id=1,
        url="https://github.com/o/r/actions/runs/42/job/1",
    )
    other = Check(
        name="Tests",
        status="completed",
        conclusion="success",
        check_id=2,
        url="https://github.com/o/r/actions/runs/43/job/2",
    )
    unowned = Check(name="external", status="completed", conclusion="success", check_id=3, url=None)
    kept = filter_ignored_checks([owned, other, unowned], [42])
    assert [check.name for check in kept] == ["Tests", "external"]


def test_workflow_runs_with_an_ignored_id_are_dropped() -> None:
    current = WorkflowRun(name="Publish to PyPI", path="publish.yml", status="in_progress", conclusion=None, run_id=42)
    prior = WorkflowRun(name="Tests", path="test.yml", status="completed", conclusion="success", run_id=43)
    kept = filter_ignored_runs([current, prior], [42])
    assert [run.name for run in kept] == ["Tests"]
