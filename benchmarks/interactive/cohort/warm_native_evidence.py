"""Independent warm-v3/native-root-v1 arithmetic and identity checks.

The sampler7 read-error policy is frozen separately and unchanged. No raw row
is normalized to the older worker-inclusive scoring method.
"""
from __future__ import annotations
import math
import re

import sampler7_policy as sampler


def number(value, *, positive=False):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and (value > 0 if positive else value >= 0))


def identity(value):
    if not isinstance(value, dict) or type(value.get('pid')) is not int or value['pid'] <= 0:
        raise ValueError('Invalid process identity')
    if not number(value.get('created_at'), positive=True):
        raise ValueError('Invalid create time')
    return value['pid'], value['created_at']


def baseline_valid(baseline, final):
    sampler.require(isinstance(baseline, dict))
    sampler.require(type(baseline['sampler_method_version']) is int and baseline['sampler_method_version'] == 7)
    sampler.require(baseline['discovery_finalized'] is False)
    sampler.require(type(baseline['discovery_barrier_epoch']) is int and baseline['discovery_barrier_epoch'] == 0)
    sampler.require(baseline['discovery_lifecycle_resolutions'] == [] and baseline['discovery_end_fences'] == [])
    sampler.require(sampler.integer(baseline['samples'], 1) and baseline['samples'] <= final['samples'])
    sampler.require(sampler.integer(baseline['peak_tree_rss_bytes'], 1))
    for key in ('observed_child_processes', 'observed_browser_processes', 'observed_browser_during_native_run'):
        sampler.require(sampler.integer(baseline[key], 1))
    sampler.require(sampler.integer(baseline['raw_fatal_read_errors']))
    sampler.require(baseline['raw_fatal_read_errors'] <= final['raw_fatal_read_errors'])
    sampler.require(type(baseline['fatal_read_errors']) is int)
    sampler.require(baseline['fatal_read_errors'] == baseline['raw_fatal_read_errors'])
    details = baseline['read_error_details']
    sampler.require(isinstance(details, list) and details == final['read_error_details'][:len(details)])
    for key in ('read_errors', 'read_error_details_truncated', 'expected_exit_races'):
        sampler.require(sampler.integer(baseline[key]) and baseline[key] <= final[key])
    sampler.require(baseline['read_errors'] == len(details) + baseline['read_error_details_truncated'])
    errors = sampler.histogram(baseline['read_error_types'])
    resolutions = sampler.histogram(baseline['read_resolutions'])
    sampler.require(sum(errors.values()) == sum(resolutions.values()) == baseline['read_errors'])
    sampler.require(resolutions['unknown'] == baseline['raw_fatal_read_errors'])
    sampler.require(not errors - sampler.histogram(final['read_error_types']))
    sampler.require(not resolutions - sampler.histogram(final['read_resolutions']))


def row_valid(row, *, controller_identity, worker_identity):
    try:
        require = sampler.require
        controller, worker = identity(controller_identity), identity(worker_identity)
        require(controller != worker)
        require(type(row['sampler_method_version']) is int and row['sampler_method_version'] == 7)
        require(type(row['native_service_method_version']) is int and row['native_service_method_version'] == 1)
        baseline, final = row['warm_baseline_resources'], row['warm_final_resources']
        require(sampler.policy_valid(final))
        baseline_valid(baseline, final)
        for snapshot in (baseline, final):
            require(type(snapshot['native_service_method_version']) is int and snapshot['native_service_method_version'] == 1)
            require(snapshot['native_service_roots_observed'] is True)
            require(snapshot['native_controller_excluded'] is True)
        require(row['warm_native_roots_observed'] is True and row['warm_native_controller_excluded'] is True)
        roots = final['native_service_roots']
        require(isinstance(roots, list) and len(roots) == 1)
        require(roots == baseline['native_service_roots'] == row['warm_native_service_roots'])
        root = roots[0]
        require(set(root) == {'pid', 'created_at', 'source', 'executable_basename', 'scope_digest', 'observed'})
        require(root['observed'] is True and identity(root) not in (controller, worker))
        require(root['source'] in {'popen', 'pid_file', 'owner_file', 'native_status', 'session_file'})
        require(isinstance(root['executable_basename'], str) and bool(root['executable_basename']))
        require('/' not in root['executable_basename'] and '\\' not in root['executable_basename'])
        require(isinstance(root['scope_digest'], str) and re.fullmatch(r'[0-9a-f]{64}', root['scope_digest']) is not None)
        expected_proof = {key: value for key, value in root.items() if key != 'observed'}
        for key in ('native_service_before', 'native_service_after'):
            proof = row[key]
            require(isinstance(proof, dict) and set(proof) == {'eligible', 'failure', 'proof'})
            require(proof['eligible'] is True and proof['failure'] is None and proof['proof'] == expected_proof)
        for snapshot in (baseline, final):
            processes = snapshot['processes']
            require(isinstance(processes, list))
            workers = [p for p in processes if p.get('role') == 'worker']
            require(len(workers) == 1 and identity(workers[0]) == worker)
            require(all(identity(p) != controller for p in processes))
            require(any(p.get('role') == 'child' and identity(p) == identity(root) for p in processes))
        mappings = {
            'warm_peak_tree_rss_bytes': 'peak_child_tree_rss_bytes',
            'warm_peak_worker_rss_bytes': 'peak_worker_rss_bytes',
            'warm_peak_child_footprint_bytes': 'peak_child_footprint_bytes',
            'warm_fatal_read_errors': 'fatal_read_errors',
            'warm_unverified_processes': 'unverified_processes',
            'warm_observed_child_processes': 'observed_child_processes',
            'warm_observed_browser_during_native_run': 'observed_browser_during_native_run',
            'warm_footprint_status': 'footprint_status',
        }
        for flat, raw in mappings.items():
            require(type(row[flat]) is type(final[raw]) and row[flat] == final[raw])
        for key in ('warm_peak_tree_rss_bytes', 'warm_peak_worker_rss_bytes', 'warm_peak_child_footprint_bytes'):
            require(number(row[key], positive=True))
        require(row['warm_footprint_status'] == 'observed')
        child_before, child_after = baseline['observed_child_cpu_seconds'], final['observed_child_cpu_seconds']
        tree_before, tree_after = baseline['observed_tree_cpu_seconds'], final['observed_tree_cpu_seconds']
        require(all(number(v) for v in (child_before, child_after, tree_before, tree_after)))
        require(child_after >= child_before and tree_after >= tree_before)
        require(tree_after >= child_after and tree_before >= child_before)
        require(row['warm_cpu_delta_error'] is None and row['warm_worker_cpu_delta_error'] is None)
        require(number(row['warm_task_tree_cpu_delta_seconds']))
        require(row['warm_task_tree_cpu_delta_seconds'] == float(child_after) - float(child_before))
        expected_worker_delta = (float(tree_after) - float(child_after)) - (float(tree_before) - float(child_before))
        require(row['warm_worker_task_cpu_delta_seconds'] == expected_worker_delta)
        require(row['warm_sampling_error'] is None)
        return True
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return False
