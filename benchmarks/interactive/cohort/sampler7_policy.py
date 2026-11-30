"""Independently recompute sampler7 eligibility from retained raw facts only."""

import math
from collections import Counter

STATUSES = frozenset(
    {
        "running",
        "sleeping",
        "disk-sleep",
        "stopped",
        "tracing-stop",
        "zombie",
        "dead",
        "wake-kill",
        "waking",
        "idle",
        "locked",
        "waiting",
        "parked",
        "suspended",
    }
)
PHASES = frozenset({"baseline", "native_run", "final"})
PID_FIELDS = ("error_pid", "error_pid_present", "error_pid_valid", "error_pid_match")


def require(condition):
    if not condition:
        raise ValueError("inconsistent sampler7 evidence")


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def positive_time(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def pid_fact(value, pid, *, strict=True):
    require(type(value["error_pid_present"]) is bool and type(value["error_pid_valid"]) is bool)
    if value["error_pid_present"]:
        if value["error_pid_valid"]:
            require(integer(value["error_pid"], 1))
            require(value["error_pid_match"] is (value["error_pid"] == pid))
        else:
            require(value["error_pid"] is None and value["error_pid_match"] is False)
        if strict:
            require(value["error_pid_valid"] is True and value["error_pid_match"] is True)
    else:
        require(value["error_pid_valid"] is False)
        require(value["error_pid"] is None and value["error_pid_match"] is None)


def probe(value, pid, *, diagnostic=False):
    require(isinstance(value, dict))
    require(integer(value["pid"], 1) and value["pid"] == pid)
    require(value["factory_pid"] is None or integer(value["factory_pid"], 1))
    if not diagnostic:
        require(value["factory_pid"] is None or value["factory_pid"] == pid)
    require(value["ctime"] is None or positive_time(value["ctime"]))
    require(value["status"] is None or value["status"] in STATUSES)
    require(value["status"] is None or positive_time(value["ctime"]))
    require(value["running"] is None or type(value["running"]) is bool)
    require(value["error_type"] is None or (isinstance(value["error_type"], str) and bool(value["error_type"])))
    require(value["errno"] is None or type(value["errno"]) is int)
    pid_fact(value, pid, strict=not diagnostic)
    matching_exit = value["error_type"] in {"NoSuchProcess", "ZombieProcess"} and value["error_pid_match"] is True
    if value["error_type"] in {"NoSuchProcess", "ZombieProcess"}:
        require(value["running"] is (False if matching_exit else None))
    if value["running"] is False:
        require(value["error_type"] is None or matching_exit)
    if value["running"] is True:
        require(value["error_type"] is None)
    if value["running"] is not None and value["status"] is None:
        require(value["running"] is False and matching_exit)
    require(value["status"] not in {"zombie", "dead"} or value["running"] is not True)
    if value["error_type"] is None:
        require(value["factory_pid"] == pid and positive_time(value["ctime"]))
        require(value["status"] in STATUSES and type(value["running"]) is bool)
        require(value["error_pid_present"] is False and value["errno"] is None)
    if value["factory_pid"] is None:
        require(value["error_type"] is not None)
        require(value["ctime"] is None and value["status"] is None)
        require(value["running"] is (False if matching_exit else None))
        if not diagnostic:
            require(matching_exit)
    elif value["factory_pid"] != pid:
        require(diagnostic and value["error_type"] == "ValueError")
        require(value["ctime"] is None and value["status"] is None and value["running"] is None)


def state(before, after):
    same = None if before["ctime"] is None or after["ctime"] is None else before["ctime"] == after["ctime"]
    if same is False:
        return False, "reused"
    if after["running"] is False or after["status"] in {"zombie", "dead"}:
        return same, "gone"
    if same is True and after["running"] is True and after["status"] is not None and after["error_type"] is None:
        return True, "same_alive"
    return same, "unknown"


def exit_signal(before, after):
    if after["error_type"] in {"NoSuchProcess", "ZombieProcess"} and after["error_pid_match"] is True:
        return "exit_exception"
    if after["status"] in {"zombie", "dead"} and (after["ctime"] is None or after["ctime"] == before["ctime"]):
        return "observed_zombie"
    if after["running"] is False and after["error_type"] is None:
        return "not_running"
    if positive_time(after["ctime"]) and after["ctime"] != before["ctime"]:
        return "replaced"
    raise ValueError("closing proof does not establish original identity ended")


def identities(values):
    require(isinstance(values, list))
    result = []
    for value in values:
        require(isinstance(value, dict) and set(value) == {"pid", "created_at"})
        require(value["pid"] is None or integer(value["pid"], 1))
        require(value["created_at"] is None or positive_time(value["created_at"]))
        result.append((value["pid"], value["created_at"]))
    require(len(set(result)) == len(result))
    return set(result)


def histogram(value):
    require(isinstance(value, dict))
    require(all(isinstance(k, str) and integer(v, 1) for k, v in value.items()))
    return Counter(value)


def check(snapshot):
    require(isinstance(snapshot, dict))
    require(type(snapshot["sampler_method_version"]) is int and snapshot["sampler_method_version"] == 7)
    for field in (
        "read_errors",
        "read_error_details_truncated",
        "raw_fatal_read_errors",
        "fatal_read_errors",
        "expected_exit_races",
        "samples",
        "unverified_processes",
        "cleanup_unverified_processes",
    ):
        require(integer(snapshot[field]))
    require(snapshot["fatal_read_errors"] == 0 and snapshot["unverified_processes"] == 0)
    require(snapshot["cleanup_unverified_processes"] == 0)
    require(snapshot["discovery_finalized"] is True)
    require(type(snapshot["discovery_barrier_epoch"]) is int and snapshot["discovery_barrier_epoch"] == 1)
    for field in ("discovery_end_fences_dropped", "discovery_late_probes"):
        require(type(snapshot[field]) is int and snapshot[field] == 0)
    details = snapshot["read_error_details"]
    dispositions = snapshot["discovery_lifecycle_resolutions"]
    fences = snapshot["discovery_end_fences"]
    require(all(isinstance(x, list) for x in (details, dispositions, fences)))
    require(all(len(x) <= 32 for x in (details, dispositions, fences)))
    require(snapshot["read_error_details_truncated"] == 0)
    require(len(details) == snapshot["read_errors"])
    errors = histogram(snapshot["read_error_types"])
    resolutions = histogram(snapshot["read_resolutions"])
    require(set(resolutions) <= {"unknown", "gone", "zombie", "replaced"})
    require(sum(errors.values()) == sum(resolutions.values()) == snapshot["read_errors"])
    require(resolutions["unknown"] == snapshot["raw_fatal_read_errors"])
    require(sum(resolutions[k] for k in ("gone", "zombie", "replaced")) == snapshot["expected_exit_races"])
    require(all(isinstance(d, dict) for d in details))
    for detail in details:
        validate_read_detail(detail, snapshot["samples"])
    detail_errors = Counter(d["error_type"] for d in details)
    detail_resolutions = Counter(d["resolution"] for d in details)
    require(not detail_errors - errors and not detail_resolutions - resolutions)
    unknown = [(i, d) for i, d in enumerate(details) if d["resolution"] == "unknown"]
    require(len(unknown) == snapshot["raw_fatal_read_errors"] == len(dispositions) == len(fences))
    require(snapshot["raw_fatal_read_errors"] == snapshot["fatal_read_errors"] + len(dispositions))
    require(identities(snapshot["raw_fatal_read_identities"]) == {(d["pid"], d["created_at"]) for _, d in unknown})
    require(identities(snapshot["fatal_read_identities"]) == set())
    require(snapshot["discovery_pid_unresolved_counts"] == {})
    by_probe = {}
    for item in fences:
        require(isinstance(item, dict) and integer(item["probe_id"], 1))
        require(item["probe_id"] not in by_probe)
        by_probe[item["probe_id"]] = item
    resolved_ids = set()
    resolved_indices = set()
    for item in dispositions:
        require(isinstance(item, dict) and integer(item["read_error_index"]))
        index = item["read_error_index"]
        require(index < len(details) and index not in resolved_indices)
        resolved_indices.add(index)
        detail = details[index]
        require(integer(item["probe_id"], 1) and item["probe_id"] not in resolved_ids)
        resolved_ids.add(item["probe_id"])
        require(item["resolution"] == "original_ended_before_capture_close")
        require(detail["resolution"] == "unknown" and detail["operation"] == "cmdline")
        require(detail["phase"] == "orphan_discovery" and detail["error_type"] in {"AccessDenied", "OSError"})
        require(integer(detail["pid"], 1) and detail["created_at"] is None)
        pid = detail["pid"]
        pid_fact(detail, pid)
        if detail["error_type"] == "AccessDenied":
            require(detail["error_pid_present"] is True)
        uid = detail["current_effective_uid"]
        require(integer(uid) and type(detail["effective_uid"]) is int and detail["effective_uid"] == uid)
        original = detail["discovery_probe"]
        require(isinstance(original, dict) and original["current_effective_uid"] == uid)
        require(type(original["current_effective_uid"]) is int)
        require(integer(detail["discovery_probe_id"], 1))
        require(detail["discovery_probe_id"] == item["probe_id"] == original["probe_id"])
        require(integer(original["probe_id"], 1) and original["capture_phase"] in PHASES)
        require(integer(detail["sample_index"]) and detail["sample_index"] <= snapshot["samples"])
        before = original["before"]
        probe(before, pid)
        require(before["running"] is True and before["status"] not in {"zombie", "dead"})
        require(before["error_type"] is None and positive_time(before["ctime"]))
        immediate = original["immediate"]
        probe(immediate, pid, diagnostic=True)
        same, observed_state = state(before, immediate)
        require(immediate["same_identity"] is same and immediate["state"] == observed_state)
        proof = by_probe[item["probe_id"]]
        require(item["proof"] == proof)
        require(integer(proof["pid"], 1) and proof["pid"] == pid)
        require(integer(proof["sample_index"]) and proof["sample_index"] == detail["sample_index"])
        require(proof["capture_phase"] == original["capture_phase"])
        require(proof["barrier_phase"] == "final")
        require(type(proof["barrier_epoch"]) is int and proof["barrier_epoch"] == snapshot["discovery_barrier_epoch"])
        require(integer(proof["barrier_sample_index"]) and proof["barrier_sample_index"] == snapshot["samples"])
        require(isinstance(proof["elapsed_s"], (int, float)) and not isinstance(proof["elapsed_s"], bool))
        require(math.isfinite(proof["elapsed_s"]) and proof["elapsed_s"] >= 0)
        for key in ("error_type", "effective_uid", "current_effective_uid", *PID_FIELDS):
            require(proof[key] == detail[key] and type(proof[key]) is type(detail[key]))
            require(item[key] == detail[key] and type(item[key]) is type(detail[key]))
        after = proof["fence"]
        probe(after, pid)
        same, observed_state = state(before, after)
        require(proof["same_identity"] is same and proof["state"] == observed_state)
        signal = exit_signal(before, after)
        require(proof["validated_exit"] is True and proof["exit_signal"] == signal)
        require(item["validated_exit"] is True and item["exit_signal"] == signal)
        require(positive_time(item["before_ctime"]) and item["before_ctime"] == before["ctime"])
        require(integer(item["pid"], 1) and item["pid"] == pid)
        require(item["resolved_state"] == observed_state and item["failure_phase"] == original["capture_phase"])
        for key in ("barrier_epoch", "barrier_sample_index", "barrier_phase"):
            require(item[key] == proof[key] and type(item[key]) is type(proof[key]))
    require(resolved_indices == {i for i, _ in unknown})
    require(resolved_ids == set(by_probe))


def policy_valid(snapshot):
    try:
        check(snapshot)
    except (TypeError, ValueError, KeyError, IndexError, OverflowError):
        return False
    return True


def row_policy_valid(row, *, warm):
    if not isinstance(row, dict):
        return False
    final = row.get("warm_final_resources") if warm else row.get("resources")
    if not isinstance(final, dict) or not policy_valid(final):
        return False
    if not warm:
        return True
    try:
        require(type(row["sampler_method_version"]) is int and row["sampler_method_version"] == 7)
        baseline = row["warm_baseline_resources"]
        require(isinstance(baseline, dict))
        require(type(baseline["sampler_method_version"]) is int and baseline["sampler_method_version"] == 7)
        require(baseline["discovery_finalized"] is False)
        require(type(baseline["discovery_barrier_epoch"]) is int and baseline["discovery_barrier_epoch"] == 0)
        require(baseline["discovery_lifecycle_resolutions"] == [] and baseline["discovery_end_fences"] == [])
        require(integer(baseline["samples"], 1) and baseline["samples"] <= final["samples"])
        require(integer(baseline["peak_tree_rss_bytes"], 1))
        for key in ("observed_child_processes", "observed_browser_processes", "observed_browser_during_native_run"):
            require(integer(baseline[key], 1))
        require(integer(baseline["raw_fatal_read_errors"]))
        require(baseline["raw_fatal_read_errors"] <= final["raw_fatal_read_errors"])
        require(type(baseline["fatal_read_errors"]) is int)
        require(baseline["fatal_read_errors"] == baseline["raw_fatal_read_errors"])
        details = baseline["read_error_details"]
        require(isinstance(details, list) and details == final["read_error_details"][: len(details)])
        for key in ("read_errors", "read_error_details_truncated", "expected_exit_races"):
            require(integer(baseline[key]) and baseline[key] <= final[key])
        require(baseline["read_errors"] == len(details) + baseline["read_error_details_truncated"])
        errors = histogram(baseline["read_error_types"])
        resolutions = histogram(baseline["read_resolutions"])
        require(sum(errors.values()) == sum(resolutions.values()) == baseline["read_errors"])
        require(resolutions["unknown"] == baseline["raw_fatal_read_errors"])
        require(not errors - histogram(final["read_error_types"]))
        require(not resolutions - histogram(final["read_resolutions"]))
        for flat, raw in (
            ("warm_peak_tree_rss_bytes", "peak_tree_rss_bytes"),
            ("warm_peak_child_footprint_bytes", "peak_child_footprint_bytes"),
            ("warm_fatal_read_errors", "fatal_read_errors"),
            ("warm_unverified_processes", "unverified_processes"),
            ("warm_observed_browser_during_native_run", "observed_browser_during_native_run"),
        ):
            require(type(row[flat]) is type(final[raw]) and row[flat] == final[raw])
        before = baseline["observed_tree_cpu_seconds"]
        after = final["observed_tree_cpu_seconds"]
        for value in (before, after, row["warm_task_tree_cpu_delta_seconds"]):
            require(isinstance(value, (int, float)) and not isinstance(value, bool))
            require(math.isfinite(value) and value >= 0)
        require(after >= before)
        require(row["warm_task_tree_cpu_delta_seconds"] == float(after) - float(before))
    except (TypeError, ValueError, KeyError, IndexError, OverflowError):
        return False
    return True


DETAIL_KEYS = frozenset(
    {
        "pid",
        "created_at",
        "operation",
        "phase",
        "sample_index",
        "error_type",
        "errno",
        "error_pid",
        "error_pid_present",
        "error_pid_valid",
        "error_pid_match",
        "effective_uid",
        "current_effective_uid",
        "discovery_probe_id",
        "discovery_probe",
        "resolution",
        "resolution_source",
        "memory_task_verification",
        "resolution_error_type",
        "resolution_errno",
    }
)
METRIC_OPERATIONS = frozenset(
    {
        "process_lookup",
        "is_running",
        "create_time",
        "status",
        "children",
        "child_identity",
        "memory_info",
        "cpu_times",
        "name",
        "exe",
        "cmdline",
        "footprint",
        "identity_recheck",
    }
)
MEMORY_VERIFICATIONS = frozenset(
    {
        "not_run",
        "no_such_process",
        "zombie_process",
        "success",
        "access_denied",
        "oserror",
        "pid_mismatch",
        "pid_reused",
        "malformed_identity",
        "unknown",
    }
)
READ_PROBE_KEYS = frozenset(
    {
        "stage",
        "operation",
        "expected_pid",
        "expected_pid_present",
        "expected_pid_valid",
        "expected_ctime",
        "expected_ctime_present",
        "expected_ctime_valid",
        "factory_pid",
        "factory_pid_present",
        "factory_pid_valid",
        "factory_pid_match",
        "ctime",
        "status",
        "running",
        "error_type",
        "errno",
        "error_pid",
        "error_pid_present",
        "error_pid_valid",
        "error_pid_match",
        "resolution",
        "verification",
    }
)


def read_probe_resolution(value, pid, created_at):
    require(isinstance(value, dict) and set(value) == READ_PROBE_KEYS)
    require(value["stage"] in {"identity", "memory"})
    for key in ("expected_pid_present", "expected_pid_valid", "expected_ctime_present", "expected_ctime_valid"):
        require(value[key] is True)
    require(type(value["expected_pid"]) is int and value["expected_pid"] == pid)
    require(positive_time(value["expected_ctime"]) and value["expected_ctime"] == created_at)
    require(type(value["factory_pid_present"]) is bool and type(value["factory_pid_valid"]) is bool)
    factory_matches = value["factory_pid_present"] is True and value["factory_pid_valid"] is True
    if factory_matches:
        require(integer(value["factory_pid"], 1) and value["factory_pid"] == pid)
        require(value["factory_pid_match"] is True)
    else:
        require(value["factory_pid_present"] is False and value["factory_pid_valid"] is False)
        require(value["factory_pid"] is None and value["factory_pid_match"] is None)
    require(value["ctime"] is None or positive_time(value["ctime"]))
    require(value["status"] is None or value["status"] in STATUSES)
    require(value["running"] is None or type(value["running"]) is bool)
    require(value["error_type"] is None or (isinstance(value["error_type"], str) and value["error_type"]))
    require(value["errno"] is None or type(value["errno"]) is int)
    pid_fact(value, pid)
    operation = value["operation"]
    if operation == "factory":
        require(not factory_matches and value["ctime"] is None and value["running"] is None and value["status"] is None)
    else:
        require(factory_matches)
    memory = value["stage"] == "memory"
    if memory:
        require(operation in {"factory", "create_time", "memory_info"})
        require(value["running"] is None and value["status"] is None)
    else:
        require(operation in {"factory", "is_running", "create_time", "status"})
        if operation in {"factory", "is_running"}:
            require(value["ctime"] is None and value["status"] is None)
        elif operation == "create_time":
            require(value["running"] is True and value["status"] is None)
        else:
            require(value["running"] is True and positive_time(value["ctime"]) and value["ctime"] == created_at)
    if value["error_type"] is not None:
        require(value["error_type"] in {"NoSuchProcess", "ZombieProcess"})
        require(value["error_pid_present"] is True and value["error_pid_match"] is True)
        require(value["ctime"] is None or operation in {"status", "memory_info"})
        require(value["status"] is None)
        if operation == "is_running":
            require(value["running"] is None)
        if memory and operation == "memory_info":
            require(value["ctime"] == created_at)
        result = "zombie" if value["error_type"] == "ZombieProcess" else "gone"
        verification = (
            ("zombie_process" if result == "zombie" else "no_such_process") if operation == "memory_info" else "not_run"
        )
    else:
        require(value["errno"] is None and value["error_pid_present"] is False)
        if memory:
            require(positive_time(value["ctime"]))
            if operation == "create_time":
                require(value["ctime"] != created_at)
                result, verification = "replaced", "pid_reused"
            else:
                require(operation == "memory_info" and value["ctime"] == created_at)
                result, verification = "alive", "success"
        elif operation == "is_running":
            require(value["running"] is False)
            result, verification = "gone", "not_run"
        elif operation == "create_time":
            require(positive_time(value["ctime"]) and value["ctime"] != created_at)
            result, verification = "replaced", "not_run"
        else:
            require(operation == "status" and value["status"] in STATUSES)
            result = "zombie" if value["status"] == "zombie" else "gone" if value["status"] == "dead" else "alive"
            verification = "not_run"
    require(value["resolution"] == result)
    require(value["verification"] == verification if memory else value["verification"] is None)
    return result, verification


def validate_read_detail(detail, samples):
    require(isinstance(detail, dict))
    require(set(detail) == DETAIL_KEYS | {"resolution_probe", "memory_probe"})
    require(isinstance(detail["error_type"], str) and detail["error_type"].isidentifier())
    require(
        isinstance(detail["operation"], str)
        and detail["operation"] in METRIC_OPERATIONS | {"pid", "uids", "process_iter"}
    )
    require(detail["phase"] in PHASES | {"cleanup", "orphan_discovery"})
    require(integer(detail["sample_index"]) and detail["sample_index"] <= samples)
    require(detail["errno"] is None or type(detail["errno"]) is int)
    require(detail["resolution_errno"] is None or type(detail["resolution_errno"]) is int)
    require(
        detail["resolution_error_type"] is None
        or (isinstance(detail["resolution_error_type"], str) and detail["resolution_error_type"].isidentifier())
    )
    require(detail["resolution"] in {"unknown", "gone", "zombie", "replaced"})
    require(detail["resolution_source"] in {"read_exception", "identity_fence", "memory_task_fence", "discovery_scan"})
    require(detail["memory_task_verification"] in MEMORY_VERIFICATIONS)
    require(detail["pid"] is None or integer(detail["pid"], 1))
    require(detail["created_at"] is None or positive_time(detail["created_at"]))
    for key in ("effective_uid", "current_effective_uid"):
        require(detail[key] is None or integer(detail[key]))
    require(detail["discovery_probe_id"] is None or integer(detail["discovery_probe_id"], 1))
    require(detail["discovery_probe"] is None or isinstance(detail["discovery_probe"], dict))
    for key in ("resolution_probe", "memory_probe"):
        require(detail.get(key) is None or isinstance(detail[key], dict))
    pid = detail["pid"]
    if detail["phase"] == "orphan_discovery":
        require(detail["resolution"] == "unknown" and detail["resolution_source"] == "discovery_scan")
        require(detail["created_at"] is None and detail["memory_task_verification"] == "not_run")
        require(detail["resolution_error_type"] is None and detail["resolution_errno"] is None)
        require(detail.get("resolution_probe") is None and detail.get("memory_probe") is None)
        pid_fact(detail, pid, strict=False)
        return
    require(integer(pid, 1) and positive_time(detail["created_at"]))
    require(detail["operation"] in METRIC_OPERATIONS)
    require(detail["effective_uid"] is None and detail["current_effective_uid"] is None)
    require(detail["discovery_probe_id"] is None and detail["discovery_probe"] is None)
    require(detail["resolution_source"] != "discovery_scan")
    pid_fact(detail, pid)
    if detail["resolution"] == "unknown":
        return
    if detail["resolution_source"] == "read_exception":
        require(detail["error_type"] in {"NoSuchProcess", "ZombieProcess"})
        require(detail["error_pid_present"] is True)
        expected = "zombie" if detail["error_type"] == "ZombieProcess" else "gone"
        require(detail["resolution"] == expected)
        require(detail["resolution_error_type"] == detail["error_type"])
        require(detail["resolution_errno"] == detail["errno"])
        require(detail["memory_task_verification"] == "not_run")
        require(detail.get("resolution_probe") is None and detail.get("memory_probe") is None)
        return
    resolution_probe = detail["resolution_probe"]
    first, _verification = read_probe_resolution(resolution_probe, pid, detail["created_at"])
    require(resolution_probe["stage"] == "identity")
    memory_probe = detail.get("memory_probe")
    if memory_probe is None:
        require(detail["resolution_source"] == "identity_fence")
        require(detail["memory_task_verification"] == "not_run")
        authority, observed = resolution_probe, first
    else:
        require(first == "alive")
        require(detail["operation"] == "memory_info" and detail["error_type"] == "AccessDenied")
        require(detail["error_pid_present"] is True)
        observed, verification = read_probe_resolution(memory_probe, pid, detail["created_at"])
        require(memory_probe["stage"] == "memory" and detail["memory_task_verification"] == verification)
        require(
            detail["resolution_source"]
            == ("memory_task_fence" if memory_probe["operation"] == "memory_info" else "identity_fence")
        )
        authority = memory_probe
    require(observed in {"gone", "zombie", "replaced"} and detail["resolution"] == observed)
    require(
        detail["resolution_error_type"] == authority["error_type"] and detail["resolution_errno"] == authority["errno"]
    )
