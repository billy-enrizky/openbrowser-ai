#!/usr/bin/env python3
"""Refuse a release unless every CI check on the exact commit passed.

The gate is fail-closed. A check that is pending, missing, cancelled, stale, or
failed blocks the release. A path-filtered workflow that did not run is not a
failure, but only when its workflow file declares that filter. A workflow that
is not triggered by push is not required for a commit.

Exit codes:
    0  PASS
    2  PENDING, retry after the in-flight work finishes
    3  FAILED, at least one check failed
    4  MISSING_WORKFLOW, a required push workflow produced no run
    5  ERROR, the gate could not determine a verdict
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOG = logging.getLogger("release_gate")

ALLOWED_CONCLUSIONS = frozenset({"success", "neutral", "skipped"})
BLOCKING_CONCLUSIONS = frozenset(
    {
        "failure",
        "cancelled",
        "timed_out",
        "action_required",
        "stale",
        "startup_failure",
    }
)
IN_FLIGHT_STATUSES = frozenset({"queued", "in_progress", "requested", "waiting", "pending"})

PASS = "PASS"
PENDING = "PENDING"
FAILED = "FAILED"
MISSING_WORKFLOW = "MISSING_WORKFLOW"
ERROR = "ERROR"

EXIT_CODES = {PASS: 0, PENDING: 2, FAILED: 3, MISSING_WORKFLOW: 4, ERROR: 5}


@dataclass(frozen=True)
class Check:
    """One check run reported for a commit."""

    name: str
    status: str
    conclusion: str | None
    check_id: int
    url: str | None = None


@dataclass(frozen=True)
class WorkflowRun:
    """One workflow run reported for a commit."""

    name: str
    path: str
    status: str
    conclusion: str | None
    run_id: int
    attempt: int = 1


@dataclass(frozen=True)
class LegacyStatus:
    """One legacy commit status, from a CI system that is not Actions."""

    context: str
    state: str


@dataclass(frozen=True)
class Requirement:
    """Whether a workflow must run for every push."""

    name: str
    required: bool
    reason: str


def classify_check(check: Check) -> str:
    """Return ok, pending, or failed for a single check run."""
    if check.status != "completed":
        return "pending"
    if check.conclusion is None:
        return "pending"
    if check.conclusion in ALLOWED_CONCLUSIONS:
        return "ok"
    return "failed"


def latest_checks(checks: Iterable[Check]) -> tuple[list[Check], list[Check]]:
    """Keep the newest check per name, so a rerun supersedes its earlier attempt."""
    newest: dict[str, Check] = {}
    superseded: list[Check] = []
    for check in checks:
        current = newest.get(check.name)
        if current is None or check.check_id > current.check_id:
            if current is not None:
                superseded.append(current)
            newest[check.name] = check
        else:
            superseded.append(check)
    return list(newest.values()), superseded


def latest_runs(runs: Iterable[WorkflowRun]) -> list[WorkflowRun]:
    """Keep the newest attempt per workflow, so a rerun supersedes its earlier attempt."""
    newest: dict[str, WorkflowRun] = {}
    for run in runs:
        current = newest.get(run.name)
        if current is None or (run.attempt, run.run_id) > (current.attempt, current.run_id):
            newest[run.name] = run
    return list(newest.values())


def _strip_scalar(value: str) -> str:
    return value.strip().strip("\"'").strip()


def _inline_list(value: str) -> list[str]:
    inner = value.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    return [_strip_scalar(item) for item in inner.split(",") if _strip_scalar(item)]


def _push_properties(block: list[tuple[int, str]], push_index: int, trigger_indent: int) -> dict[str, list[str]]:
    """Collect the properties declared directly under a push trigger."""
    properties: dict[str, list[str]] = {}
    current: str | None = None
    current_indent = 0
    for indent, line in block[push_index + 1 :]:
        if indent <= trigger_indent:
            break
        match = re.match(r"^\s*([a-z-]+):\s*(.*)$", line)
        if match and indent == trigger_indent + 2:
            current = match.group(1)
            current_indent = indent
            properties.setdefault(current, [])
            inline = match.group(2).strip()
            if inline:
                properties[current].extend(_inline_list(inline))
            continue
        if current and indent > current_indent:
            item = re.match(r"^\s*-\s*(.+?)\s*$", line)
            if item:
                properties[current].extend(_inline_list(item.group(1)))
    return properties


def scan_workflow(text: str, branch: str = "main") -> tuple[str | None, str]:
    """Return the declared workflow name and its push classification for a branch.

    push_required means the workflow must produce a run for every push to the
    branch. push_filtered means a path filter makes absence expected. no_push
    means the workflow is not triggered by a push to the branch. Anything that
    cannot be parsed is treated as required, so a parsing gap never excuses a
    missing run.
    """
    name: str | None = None
    lines = text.splitlines()
    for line in lines:
        match = re.match(r"^name:\s*(.+?)\s*$", line)
        if match:
            name = _strip_scalar(match.group(1))
            break

    on_index = None
    for index, line in enumerate(lines):
        if re.match(r"^(?:on|\"on\"|'on'):\s*", line):
            on_index = index
            break
    if on_index is None:
        return name, "unparsed"

    inline = lines[on_index].split(":", 1)[1].strip()
    if inline:
        if not inline.startswith(("[", "{")):
            return (name, "push_required") if _strip_scalar(inline) == "push" else (name, "no_push")
        if re.search(r"\bpush\b", inline) is None:
            return name, "no_push"
        if re.search(r"\b(paths|paths-ignore|branches|branches-ignore)\b", inline) is None:
            return name, "push_required"
        properties = {key: [] for key in re.findall(r"\b(push)\b", inline)}
        inline_push = re.search(r"push:\s*\{([^}]*)\}", inline)
        if inline_push:
            for key in ("paths", "paths-ignore", "branches", "branches-ignore"):
                found = re.search(rf"{key}:\s*([^,}}]+)", inline_push.group(1))
                if found:
                    properties.setdefault(key, []).extend(_inline_list(found.group(1)))
        else:
            return name, "push_filtered"
    else:
        block: list[tuple[int, str]] = []
        for line in lines[on_index + 1 :]:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            if indent == 0:
                break
            block.append((indent, line))
        if not block:
            return name, "unparsed"
        trigger_indent = block[0][0]
        push_index = None
        for index, (indent, line) in enumerate(block):
            if indent == trigger_indent and re.match(r"^\s*push:\s*(.*)$", line):
                push_index = index
                break
        if push_index is None:
            return name, "no_push"
        properties = _push_properties(block, push_index, trigger_indent)
        inline_push = block[push_index][1].split(":", 1)[1].strip()
        if inline_push and inline_push not in {"{}", "~", "null"}:
            if not inline_push.startswith(("[", "{")):
                return name, "push_required"
            for key in ("paths", "paths-ignore", "branches", "branches-ignore"):
                found = re.search(rf"{key}:\s*([^,}}]+)", inline_push)
                if found:
                    properties.setdefault(key, []).extend(_inline_list(found.group(1)))

    branch_ok = True
    if properties.get("branches"):
        branch_ok = any(fnmatch.fnmatchcase(branch, pattern) for pattern in properties["branches"])
    if properties.get("branches-ignore"):
        branch_ok = branch_ok and not any(
            fnmatch.fnmatchcase(branch, pattern) for pattern in properties["branches-ignore"]
        )
    if not branch_ok:
        return name, "no_push"
    if properties.get("paths") or properties.get("paths-ignore"):
        return name, "push_filtered"
    return name, "push_required"


def parse_workflow_requirements(paths: Sequence[Path], branch: str = "main") -> list[Requirement]:
    """Derive which workflows must run on every push.

    A workflow is required when it triggers on push with no paths or branches
    filter. Anything that cannot be parsed is treated as required, so a parsing
    gap can never silently excuse a missing run.
    """
    requirements: list[Requirement] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            LOG.warning("cannot read workflow %s: %s", path, error)
            continue
        name, kind = scan_workflow(text, branch)
        label = name or path.stem
        if kind == "push_required":
            requirements.append(Requirement(label, True, "push with no filter"))
        elif kind == "push_filtered":
            requirements.append(Requirement(label, False, "push with a path or branch filter"))
        elif kind == "no_push":
            requirements.append(Requirement(label, False, "not triggered by push"))
        else:
            requirements.append(Requirement(label, True, "unparsed, treated as required"))
    return requirements


def evaluate(
    checks: Sequence[Check],
    runs: Sequence[WorkflowRun],
    requirements: Sequence[Requirement],
    statuses: Sequence[LegacyStatus] = (),
) -> dict[str, Any]:
    """Return the verdict and the evidence that produced it."""
    current_checks, superseded = latest_checks(checks)
    current_runs = latest_runs(runs)

    failed_checks = [check.name for check in current_checks if classify_check(check) == "failed"]
    pending_checks = [check.name for check in current_checks if classify_check(check) == "pending"]

    failed_runs = [
        run.name for run in current_runs if run.status == "completed" and run.conclusion not in ALLOWED_CONCLUSIONS
    ]
    pending_runs = [run.name for run in current_runs if run.status in IN_FLIGHT_STATUSES]

    failed_statuses = [status.context for status in statuses if status.state in {"failure", "error"}]
    pending_statuses = [status.context for status in statuses if status.state == "pending"]

    required = {requirement.name: requirement for requirement in requirements if requirement.required}
    seen = {run.name for run in current_runs}
    missing_required = sorted(name for name in required if name not in seen)
    anything_in_flight = bool(pending_checks or pending_runs or pending_statuses)

    if failed_checks or failed_runs or failed_statuses:
        verdict = FAILED
    elif pending_checks or pending_runs or pending_statuses:
        verdict = PENDING
    elif missing_required and not anything_in_flight:
        verdict = MISSING_WORKFLOW
    else:
        verdict = PASS

    return {
        "verdict": verdict,
        "exit_code": EXIT_CODES[verdict],
        "failed_checks": sorted(failed_checks),
        "pending_checks": sorted(pending_checks),
        "failed_workflows": sorted(set(failed_runs)),
        "pending_workflows": sorted(set(pending_runs)),
        "failed_statuses": sorted(failed_statuses),
        "pending_statuses": sorted(pending_statuses),
        "missing_required_workflows": missing_required,
        "required_workflows": sorted(required),
        "optional_workflows": sorted(requirement.name for requirement in requirements if not requirement.required),
        "checks": [
            asdict(check) | {"verdict": classify_check(check)}
            for check in sorted(current_checks, key=lambda item: item.name)
        ],
        "superseded_checks": [asdict(check) for check in sorted(superseded, key=lambda item: item.name)],
        "workflows": [asdict(run) for run in sorted(current_runs, key=lambda item: item.name)],
    }


def run_gh(arguments: Sequence[str]) -> Any:
    """Call the GitHub CLI and return parsed JSON."""
    command = ["gh", *arguments]
    LOG.debug("running %s", " ".join(command))
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} exited {completed.returncode}: {completed.stderr.strip()}")
    return json.loads(completed.stdout or "null")


def run_id_from_url(url: str | None) -> int | None:
    """Return the Actions run id embedded in a check run details URL."""
    match = re.search(r"/actions/runs/(\d+)/", url or "")
    return int(match.group(1)) if match else None


def filter_ignored_checks(checks: Iterable[Check], ignore_run_ids: Iterable[int] = ()) -> list[Check]:
    """Drop check runs owned by an ignored Actions run."""
    ignored = set(ignore_run_ids)
    if not ignored:
        return list(checks)
    return [check for check in checks if run_id_from_url(check.url) not in ignored]


def filter_ignored_runs(runs: Iterable[WorkflowRun], ignore_run_ids: Iterable[int] = ()) -> list[WorkflowRun]:
    """Drop workflow runs whose own id is ignored."""
    ignored = set(ignore_run_ids)
    if not ignored:
        return list(runs)
    return [run for run in runs if run.run_id not in ignored]


def fetch_checks(repo: str, commit: str, ignore_run_ids: Iterable[int] = ()) -> list[Check]:
    pages = run_gh(
        [
            "api",
            "--paginate",
            "--slurp",
            f"repos/{repo}/commits/{commit}/check-runs",
        ]
    )
    rows = [row for page in (pages or []) for row in page.get("check_runs", [])]
    checks = [
        Check(
            name=str(row["name"]),
            status=str(row["status"]),
            conclusion=row.get("conclusion"),
            check_id=int(row["id"]),
            url=row.get("details_url"),
        )
        for row in rows
    ]
    return filter_ignored_checks(checks, ignore_run_ids)


def fetch_runs(repo: str, commit: str, ignore_run_ids: Iterable[int] = ()) -> list[WorkflowRun]:
    pages = run_gh(
        [
            "api",
            "--paginate",
            "--slurp",
            f"repos/{repo}/actions/runs?head_sha={commit}&per_page=100",
        ]
    )
    rows = [row for page in (pages or []) for row in page.get("workflow_runs", [])]
    runs = [
        WorkflowRun(
            name=str(row["name"]),
            path=str(row["path"]),
            status=str(row["status"]),
            conclusion=row.get("conclusion"),
            run_id=int(row["id"]),
            attempt=int(row.get("run_attempt") or 1),
        )
        for row in rows
    ]
    return filter_ignored_runs(runs, ignore_run_ids)


def fetch_statuses(repo: str, commit: str) -> list[LegacyStatus]:
    payload = run_gh(["api", f"repos/{repo}/commits/{commit}/status"]) or {}
    rows = payload.get("statuses", [])
    newest: dict[str, LegacyStatus] = {}
    for row in rows:
        newest.setdefault(str(row["context"]), LegacyStatus(str(row["context"]), str(row["state"])))
    return list(newest.values())


def resolve_commit(reference: str) -> str:
    completed = subprocess.run(["git", "rev-parse", reference], capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"git rev-parse {reference} failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def write_receipt(receipt: Mapping[str, Any], output: str) -> None:
    if output == "-":
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOG.info("receipt written to %s", destination)


def default_receipt(commit: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"local_docs/verification/runtime/{stamp}-release-gate-{commit[:8]}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default="billy-enrizky/openbrowser-ai", help="owner/name")
    parser.add_argument("--commit", default="origin/main", help="git ref or SHA to gate")
    parser.add_argument("--workflows", default=".github/workflows", help="workflow directory")
    parser.add_argument("--branch", default="main", help="branch the commit targets")
    parser.add_argument(
        "--ignore-run-id",
        action="append",
        type=int,
        default=[],
        help="ignore checks and workflow runs owned by this Actions run id",
    )
    parser.add_argument("--output", default=None, help="receipt path, - for stdout")
    parser.add_argument("--verbose", action="store_true", help="log every command")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")

    try:
        commit = resolve_commit(args.commit)
        workflow_dir = Path(args.workflows)
        requirements = parse_workflow_requirements(sorted(workflow_dir.glob("*.y*ml")), args.branch)
        checks = fetch_checks(args.repo, commit, args.ignore_run_id)
        runs = fetch_runs(args.repo, commit, args.ignore_run_id)
        statuses = fetch_statuses(args.repo, commit)
    except (RuntimeError, ValueError, KeyError) as error:
        LOG.error("release gate could not run: %s", error)
        return EXIT_CODES[ERROR]

    result = evaluate(checks, runs, requirements, statuses)
    receipt = {
        "generated_at": datetime.now(UTC).isoformat(),
        "repo": args.repo,
        "commit": commit,
        "workflow_requirements": [asdict(requirement) for requirement in requirements],
        "ignored_run_ids": args.ignore_run_id,
        **result,
    }
    output = args.output or default_receipt(commit)
    try:
        write_receipt(receipt, output)
    except OSError as error:
        LOG.warning("could not write receipt: %s", error)

    verdict = result["verdict"]
    LOG.info("commit %s verdict %s", commit, verdict)
    for label in (
        "failed_checks",
        "pending_checks",
        "failed_workflows",
        "pending_workflows",
        "failed_statuses",
        "pending_statuses",
        "missing_required_workflows",
    ):
        if result[label]:
            LOG.error("  %s: %s", label, ", ".join(result[label]))
    LOG.info("  required workflows: %s", ", ".join(result["required_workflows"]) or "none")
    return int(result["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
