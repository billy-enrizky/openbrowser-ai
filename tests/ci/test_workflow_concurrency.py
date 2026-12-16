"""Scheduled CI must never share a concurrency group with a push run.

On 2026-12-16 a schedule run fired 20 minutes after this workflow file changed
on main, joined the push run's concurrency group, and cancelled it mid-flight.
The release gate correctly refused the commit because a cancelled check proves
nothing. Event-scoped groups make that collision impossible for every workflow,
not only the one that failed.
"""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def load(path: Path) -> dict:
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def triggers(document: dict) -> set[str]:
    value = document.get("on")
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {str(item) for item in value}
    if isinstance(value, dict):
        return {str(key) for key in value}
    return set()


def group_expression(document: dict) -> str | None:
    concurrency = document.get("concurrency")
    if concurrency is None:
        return None
    if isinstance(concurrency, str):
        return concurrency
    return str(concurrency.get("group", ""))


def concurrency_key(group: str, *, workflow: str, event: str, ref: str, pull_request: str | None) -> str:
    key = group.replace("${{ github.workflow }}", workflow)
    key = key.replace("${{ github.event_name }}", event)
    key = key.replace("${{ github.event.pull_request.number || github.ref }}", pull_request or ref)
    assert "${{" not in key, f"unhandled expression in concurrency group: {group!r}"
    return key


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda path: path.stem)
def test_scheduled_workflows_scope_concurrency_by_event(path: Path) -> None:
    document = load(path)
    if "schedule" not in triggers(document):
        return
    group = group_expression(document)
    if group is None:
        return
    assert "github.event_name" in group, (
        f"{path.name} runs on a schedule and shares a concurrency group with push runs; "
        "add ${{ github.event_name }} to the group"
    )


def test_tests_workflow_separates_push_schedule_and_dispatch_keys() -> None:
    group = group_expression(load(WORKFLOWS / "test.yml"))
    assert group is not None
    keys = {
        event: concurrency_key(group, workflow="Tests", event=event, ref="refs/heads/main", pull_request=None)
        for event in ("push", "schedule", "workflow_dispatch")
    }
    assert len(set(keys.values())) == len(keys), keys


def test_tests_workflow_keeps_pull_request_runs_scoped_to_their_pull_request() -> None:
    group = group_expression(load(WORKFLOWS / "test.yml"))
    assert group is not None
    first = concurrency_key(
        group, workflow="Tests", event="pull_request", ref="refs/pull/667/merge", pull_request="667"
    )
    retry = concurrency_key(
        group, workflow="Tests", event="pull_request", ref="refs/pull/667/merge", pull_request="667"
    )
    other = concurrency_key(
        group, workflow="Tests", event="pull_request", ref="refs/pull/668/merge", pull_request="668"
    )
    assert first == retry
    assert first != other
