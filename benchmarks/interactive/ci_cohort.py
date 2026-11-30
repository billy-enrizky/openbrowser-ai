"""Frozen local seven-interface cohort with independent per-lane evidence.

All outputs are unpublished. Resource durations supply no latency claim.
No automatic retry or selective row replacement is performed.
"""
from __future__ import annotations
import argparse
import contextlib
import gzip
import hashlib
import importlib
import importlib.abc
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).with_name('cohort')))
import engine_evidence as engine_gate
import sampler7_policy as sampler_gate
import warm_native_evidence as native_gate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', required=True, type=Path)
parser.add_argument('--prefix', required=True, type=Path)
parser.add_argument('--wheel', required=True, type=Path)
parser.add_argument('--browser-cache', required=True, type=Path)
parser.add_argument('--tools-cache', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--samples', type=int, choices=[1, 5], required=True)
parser.add_argument('--max-load', type=float, default=4.5)
parser.add_argument('--measure', action='store_true')
args = parser.parse_args()
if not args.measure or args.output.exists():
    parser.error('Explicit measurement and a fresh output directory are required')
if any(name.startswith(('AWS_', 'BEDROCK_', 'ANTHROPIC_')) for name in os.environ):
    parser.error('Provider variables must not be inherited')
source, prefix, out = args.source.resolve(), args.prefix.resolve(), args.output.resolve()
sys.path[:0] = [str(source), str(source / 'src')]
os.chdir(source)
out.mkdir(parents=True)
payload_artifact_dir = out / 'payload-snapshots'
payload_artifact_dir.mkdir()
payload_captures = []
logging.basicConfig(level=logging.INFO, format='%(message)s')
runtime = Path(tempfile.mkdtemp(prefix='obc-', dir='/tmp')).resolve()

tools = args.tools_cache.resolve()
os.environ.update({
    'OPENBROWSER_BIN': str(prefix / 'bin/openbrowser-ai'),
    'OPENBROWSER_PYTHON': str(prefix / 'bin/python'),
    'AGENT_BROWSER_BIN': str(tools / 'npm/node_modules/.bin/agent-browser'),
    'BROWSER_USE_BIN': str(tools / 'browser-use-venv/bin/browser-use'),
    'CHROME_DEVTOOLS_MCP_BIN': str(tools / 'npm/node_modules/.bin/chrome-devtools-mcp'),
    'PLAYWRIGHT_CLI_BIN': str(tools / 'playwright-native-0.0.86-0.1.25/node_modules/.bin/playwright-cli'),
    'PLAYWRIGHT_MCP_BIN': str(tools / 'playwright-native-0.0.86-0.1.25/node_modules/.bin/playwright-mcp'),
    'PLAYWRIGHT_BROWSERS_PATH': str(args.browser_cache.resolve()),
    'OPENBROWSER_SETUP_LOGGING': 'false', 'ANONYMIZED_TELEMETRY': 'false',
    'OPENBROWSER_DISABLE_TELEMETRY': 'true', 'OPENBROWSER_MCP_TRANSPORT': 'lean',
    'DO_NOT_TRACK': '1', 'BH_UPDATE_CHECK': '0', 'BROWSER_USE_NO_UPDATE_CHECK': '1',
    'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'NO_PROXY': '127.0.0.1,::1,localhost',
})
blocked = []

class ForbiddenSDK(BaseException):
    pass

class NoProviders(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'boto3', 'botocore', 'anthropic'}:
            blocked.append(fullname)
            raise ForbiddenSDK('Provider SDK forbidden in local cohort')
        return None

sys.meta_path.insert(0, NoProviders())
from benchmarks.interactive.engine_binding import capture_engine_pin
from benchmarks.interactive.engine_preflight import configure_engine_environment
from benchmarks.interactive.resource_compare import binding_snapshot, source_manifest
from benchmarks.interactive.payload_fence import snapshot_payload
from benchmarks.interactive.run_benchmark import make_arm
import psutil

ARMS = ['agent-browser', 'browser-use', 'chrome-devtools-mcp', 'openbrowser-fast',
        'openbrowser-mcp-fast', 'playwright-cli', 'playwright-mcp']
COLD = ['wizard', 'modal', 'download', 'tabs', 'auth']
WARM = COLD[:-1]
LANES = ['cold-latency', 'warm-latency', 'cold-resource', 'warm-resource']

def dump(name, value):
    with (out / name).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')

def payload_roots():
    python_version = f'{sys.version_info.major}.{sys.version_info.minor}'
    node = shutil.which('node')
    if not node:
        raise RuntimeError('node_runtime_missing')
    roots = {
        'benchmark-python-dependencies': source / f'.venv/lib/python{python_version}/site-packages',
        'openbrowser-python-dependencies': prefix / f'lib/python{python_version}/site-packages',
        'openbrowser-native-entrypoint': prefix / 'bin/openbrowser-ai',
        'openbrowser-python-entrypoint': prefix / 'bin/openbrowser-ai-py',
        'browser-use-python-dependencies': tools / f'browser-use-venv/lib/python{python_version}/site-packages',
        'browser-use-entrypoint': tools / 'browser-use-venv/bin/browser-use',
        'node-interface-package-tree': tools / 'npm/node_modules',
        'playwright-interface-package-tree': tools / 'playwright-native-0.0.86-0.1.25/node_modules',
        'python-runtime-executable': Path(sys.executable).resolve(strict=True),
        'python-standard-library': Path(sysconfig.get_path('stdlib')).resolve(strict=True),
        'node-runtime-executable': Path(node).resolve(strict=True),
    }
    return roots

def capture_payload():
    capture_started = datetime.now(timezone.utc)
    capture_clock = time.monotonic_ns()
    roots = payload_roots()
    if not getattr(capture_payload, 'roots_checked', False):
        for label, path in roots.items():
            try:
                snapshot_payload({label: path})
            except Exception as error:
                raise RuntimeError(f'payload_root_failed:{label}:{path}:{error}') from error
        capture_payload.roots_checked = True
    payload = snapshot_payload(roots)
    manifest_bytes = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')
    compressed = gzip.compress(manifest_bytes, compresslevel=9, mtime=0)
    sequence = len(payload_captures)
    artifact_name = f'{sequence:02d}.json.gz'
    artifact = payload_artifact_dir / artifact_name
    with artifact.open('xb') as stream:
        stream.write(compressed)
    capture = {
        'sequence': sequence,
        'started_utc': capture_started.isoformat(),
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_ns': time.monotonic_ns() - capture_clock,
        'artifact': f'payload-snapshots/{artifact_name}',
        'artifact_sha256': hashlib.sha256(compressed).hexdigest(),
        'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'roots': {name: {key: item[key] for key in ('sha256', 'file_count', 'bytes')} for name, item in payload.items()},
    }
    payload_captures.append(capture)
    return {name: {key: item[key] for key in ('sha256', 'file_count', 'bytes')} for name, item in payload.items()}

def snapshot():
    pin.refresh()
    return {'source': source_manifest(), 'binding': binding_snapshot(ARMS), 'payload': capture_payload()}

class LoadSampler:
    """Sample the 1-minute load average during one measured lane."""

    def __init__(self, limit: float) -> None:
        self.limit = limit
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(tuple(float(v) for v in os.getloadavg()))
            self._stop.wait(1.0)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=5)
        return self.summary()

    def summary(self) -> dict:
        if not self.samples:
            return {'samples': 0, 'limit': self.limit, 'max_1m': None, 'max_5m': None, 'max_15m': None, 'ok': False}
        return {
            'samples': len(self.samples),
            'limit': self.limit,
            'max_1m': max(item[0] for item in self.samples),
            'max_5m': max(item[1] for item in self.samples),
            'max_15m': max(item[2] for item in self.samples),
            'ok': max(item[0] for item in self.samples) <= self.limit,
        }

def integer(value, minimum=0):
    return type(value) is int and value >= minimum

def basic_row_valid(row, *, warm, tasks):
    return (row.get('arm') in ARMS and row.get('task') in tasks
            and integer(row.get('sample')) and row['sample'] < args.samples
            and all(row.get(k) is True for k in ('ok', 'adapter_ok', 'oracle_ok', 'keychain_verified'))
            and engine_gate.engine_row_valid(row, public_pin, warm=warm))

def cold_resource_valid(row):
    data, cleanup = row.get('resources', {}), row.get('cleanup', {})
    return (sampler_gate.row_policy_valid(row, warm=False) and row.get('resource_ok') is True
            and row.get('worker_timed_out') is False and cleanup.get('verified') is True
            and cleanup.get('remaining') == [] and cleanup.get('errors') == []
            and type(cleanup.get('unverified_processes')) is int and cleanup['unverified_processes'] == 0
            and data.get('footprint_status') == 'observed'
            and all(native_gate.number(data.get(k), positive=k != 'observed_child_cpu_seconds')
                    for k in ('peak_child_tree_rss_bytes', 'peak_child_footprint_bytes', 'observed_child_cpu_seconds')))

pin = capture_engine_pin('matched-full-1255', args.browser_cache)
configure_engine_environment(pin, os.environ)
public_pin = pin.public_proof()
assert engine_gate.pin_valid(public_pin)
initial = snapshot()
initial_payload_capture = payload_captures[-1]
assert initial['binding'].get('verified') is True, initial['binding']
assert initial['source']['engine_pin'] == public_pin
tool_versions = {}
for name in ARMS:
    binary = Path(make_arm(name).binary)
    assert binary.is_file() and os.access(binary, os.X_OK), (name, binary)
    result = subprocess.run([str(binary), '--version'], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, (name, result.stderr)
    tool_versions[name] = {'version': result.stdout.strip(), 'entry_sha256': hashlib.sha256(binary.read_bytes()).hexdigest()}
controller_identity = {'pid': os.getpid(), 'created_at': psutil.Process().create_time()}
plan = {'schema_version': 2, 'purpose': 'Unpublished engine-matched local cohort candidate', 'publication_allowed': False,
        'samples': args.samples, 'arms': ARMS, 'cold_tasks': COLD, 'warm_tasks': WARM,
        'lanes': LANES, 'planned_observations': args.samples * 126,
        'cold_resource_pilot_required_rows': len(ARMS) * len(COLD) * args.samples,
        'formal_cold_resource_publication_rule': 'Publish the first complete N=5 cold-resource attempt with all 175 rows eligible; retain every attempt; never replace individual rows.',
        'retry_policy': 'No automatic retries or selective replacement; every attempt retained',
        'payload_method': 'payload-fence-v1', 'payload_root_locations': {name: str(path.resolve()) for name, path in payload_roots().items()},
        'node_version': subprocess.run([str(Path(shutil.which('node')).resolve()), '--version'], capture_output=True, text=True, timeout=20, check=True).stdout.strip(),
        'initial_payload_capture': initial_payload_capture,
        'wheel_sha256': hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
        'engine_pin': public_pin, 'initial': initial, 'tools': tool_versions,
        'controller_identity': controller_identity, 'owned_runtime_root': str(runtime),
        'load_gate': {'max_1m': args.max_load, 'sample_interval_s': 1.0, 'method': 'controller-load-gate-v1'},
        'load_before': os.getloadavg(), 'started_utc': datetime.now(timezone.utc).isoformat(),
        'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'gate_sources': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__).with_name('cohort') / 'engine_evidence.py',
            Path(__file__).with_name('cohort') / 'sampler7_policy.py',
            Path(__file__).with_name('cohort') / 'warm_native_evidence.py')}}
expected_source = os.environ.get('OPENBROWSER_BENCH_EXPECTED_SOURCE')
expected_wheel = os.environ.get('OPENBROWSER_BENCH_EXPECTED_WHEEL_SHA256')
if expected_source:
    assert plan['initial']['source']['source_commit'].startswith(expected_source), plan['initial']['source']['source_commit']
if expected_wheel:
    assert plan['wheel_sha256'] == expected_wheel, plan['wheel_sha256']
dump('plan.json', plan)
(out / 'controller-source.py').write_bytes(Path(__file__).read_bytes())
for gate in ('engine_evidence.py', 'sampler7_policy.py', 'warm_native_evidence.py'):
    (out / gate).write_bytes((Path(__file__).with_name('cohort') / gate).read_bytes())
receipts = []
try:
    for lane in LANES:
        warm, resource = lane.startswith('warm'), lane.endswith('resource')
        tasks = WARM if warm else COLD
        expected = len(ARMS) * len(tasks) * args.samples
        before = snapshot()
        before_payload_capture = payload_captures[-1]
        assert before == initial
        raw = out / (lane + '.jsonl')
        receipt = {'lane': lane, 'expected_observations': expected, 'valid': False,
                   'started_utc': datetime.now(timezone.utc).isoformat(), 'before': before,
                   'payload_before_capture': before_payload_capture}
        load_sampler = LoadSampler(args.max_load)
        try:
            load_sampler.start()
            names = {'cold-latency': 'run_benchmark', 'warm-latency': 'warm_benchmark',
                     'cold-resource': 'resource_compare', 'warm-resource': 'warm_resource_compare'}
            module = importlib.import_module('benchmarks.interactive.' + names[lane])
            arguments = ['--arms', *ARMS, '--tasks', *tasks, '--samples', str(args.samples), '--output', str(raw)]
            lane_runtime = runtime / str(LANES.index(lane))
            receipt['owned_runtime_scope'] = str(lane_runtime)
            arguments += ['--run-workdir' if warm and resource else '--workdir', str(lane_runtime)]
            if not resource:
                arguments += ['--rotate-arms']
                if not warm:
                    arguments += ['--warmups', '0']
            saved_argv = sys.argv
            with (out / (lane + '.log')).open('x') as log:
                handler = logging.StreamHandler(log)
                logging.getLogger().addHandler(handler)
                try:
                    sys.argv = [names[lane], *arguments]
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        code = module.main(arguments) if lane == 'warm-resource' else module.main()
                finally:
                    logging.getLogger().removeHandler(handler)
                    sys.argv = saved_argv
            load_summary = load_sampler.stop()
            after = snapshot()
            after_payload_capture = payload_captures[-1]
            dump(lane + '.provenance.json', {'before': before, 'after': after, 'lane': lane,
                 'payload_captures': [before_payload_capture, after_payload_capture]})
            entries = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
            rows = [r for r in entries if r.get('record_type') in (None, 'sample')]
            terminal = entries[-1] if resource else None
            row_results = []
            for row in rows:
                valid = basic_row_valid(row, warm=warm, tasks=tasks)
                order = ARMS[row['sample'] % len(ARMS):] + ARMS[:row['sample'] % len(ARMS)]
                valid = (valid and row.get('arm_order') == order and type(row.get('order')) is int
                         and 0 <= row['order'] < len(order) and order[row['order']] == row['arm'])
                if resource:
                    valid = valid and row.get('resource_ok') is True
                    if warm:
                        worker = terminal.get('worker_facts', {}).get(row['arm'], {})
                        valid = valid and native_gate.row_valid(row, controller_identity=controller_identity, worker_identity=worker)
                    else:
                        valid = valid and cold_resource_valid(row)
                else:
                    valid = valid and engine_gate.timing_row_valid(row, warm=warm)
                row_results.append({'task': row.get('task'), 'arm': row.get('arm'), 'sample': row.get('sample'), 'valid': valid})
            expected_keys = {(task, arm, sample) for task in tasks for arm in ARMS for sample in range(args.samples)}
            actual_keys = [(r['task'], r['arm'], r['sample']) for r in rows]
            plan_valid = len(rows) == expected and len(set(actual_keys)) == len(actual_keys) and set(actual_keys) == expected_keys
            terminal_valid = True
            if resource:
                terminal_valid = (terminal.get('record_type') == 'end'
                    and all(terminal.get(k) is True for k in ('terminal', 'valid', 'cleanup_verified', 'provenance_verified', 'source_unchanged', 'binding_unchanged'))
                    and terminal.get('observations') == expected and terminal.get('failures') == 0
                    and type(terminal.get('sampler_method_version')) is int and terminal['sampler_method_version'] == 7
                    and entries[0].get('engine_pin') == public_pin)
                if warm:
                    terminal_valid = (terminal_valid and entries[0].get('method') == 'warm-session-resources-v3'
                        and terminal.get('method') == 'warm-session-resources-v3'
                        and type(terminal.get('native_service_method_version')) is int and terminal['native_service_method_version'] == 1)
            receipt.update(exit_code=code, after=after, payload_after_capture=after_payload_capture,
                observations=len(rows), row_results=row_results, load=load_summary,
                terminal_valid=terminal_valid, plan_valid=plan_valid,
                valid=code == 0 and before == after == initial and plan_valid and terminal_valid
                      and all(r['valid'] for r in row_results) and load_summary['ok'] and not blocked)
        except BaseException as exc:
            receipt['error'] = {'type': type(exc).__name__, 'message': str(exc)}
            receipt['load'] = load_sampler.stop()
            try:
                receipt['after'] = snapshot()
                receipt['payload_after_capture'] = payload_captures[-1]
                if not (out / (lane + '.provenance.json')).exists():
                    dump(lane + '.provenance.json', {'before': before, 'after': receipt['after'], 'lane': lane,
                         'payload_captures': [before_payload_capture, receipt['payload_after_capture']]})
            except BaseException as post_error:
                receipt['postflight_error'] = type(post_error).__name__
        receipts.append(receipt)
        dump(lane + '.receipt.json', receipt)
        if not receipt['valid']:
            break
finally:
    end = {'publication_allowed': False, 'lanes': receipts, 'guard_violations': blocked,
           'payload_captures': payload_captures,
           'valid': len(receipts) == 4 and all(r['valid'] for r in receipts) and not blocked,
           'load_after': os.getloadavg(), 'finished_utc': datetime.now(timezone.utc).isoformat()}
    dump('controller-end.json', end)
raise SystemExit(0 if end['valid'] else 1)
