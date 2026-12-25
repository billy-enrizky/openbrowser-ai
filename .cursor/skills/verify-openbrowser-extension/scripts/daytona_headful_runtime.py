#!/usr/bin/env python3
"""Run the extension runtime verification headful in a Daytona Linux desktop.

The harness uploads the real extension dist, the Python broker package, the Rust
broker source, the plugin skills, and the three CDP verification scripts, starts the pinned Chrome for
Testing build on the Daytona X display, drives the real extension over CDP,
captures desktop frames while it runs, and deletes the sandbox afterward.

Usage:
    uv run --with 'daytona[v0-sdk]==2.18.0' --no-project python daytona_headful_runtime.py --mode all

The Daytona API key is read from the main repository .env file and is never
printed. Set OPENBROWSER_ENV_FILE to override that path. Set
OPENBROWSER_CHROME_VERSION to change the pinned Linux Chrome for Testing build.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CHROME_VERSION = '158.0.8127.88'
CHROME_URL = 'https://storage.googleapis.com/chrome-for-testing-public/{version}/linux64/chrome-linux64.zip'
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORKTREE = SCRIPT_DIR.parents[4] if len(SCRIPT_DIR.parents) > 4 else SCRIPT_DIR.parent
WORKTREE = Path(os.environ.get('OPENBROWSER_EXTENSION_WORK', str(DEFAULT_WORKTREE)))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main_repo_root(worktree: Path) -> Path:
    try:
        import subprocess

        common = subprocess.run(
            ['git', '-C', str(worktree), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        if common:
            return Path(common).resolve().parent
    except (OSError, Exception):
        pass
    return worktree


def load_daytona_key() -> str:
    candidates = []
    if os.environ.get('OPENBROWSER_ENV_FILE'):
        candidates.append(Path(os.environ['OPENBROWSER_ENV_FILE']))
    candidates.append(main_repo_root(WORKTREE) / '.env')
    candidates.append(Path('/Users/billy/Documents/openbrowser-production/.env'))
    for candidate in candidates:
        if candidate.is_file():
            for line in candidate.read_text().splitlines():
                if line.strip().startswith('DAYTONA_API_KEY='):
                    value = line.split('=', 1)[1].strip().strip('"').strip("'")
                    if value:
                        return value
    raise SystemExit('DAYTONA_API_KEY was not found in the repository .env file')


def build_upload(root: Path) -> Path:
    upload = Path(tempfile.mkdtemp(prefix='openbrowser-daytona-upload-'))
    dist = WORKTREE / 'extension' / 'dist'
    if not (dist / 'manifest.json').is_file():
        raise SystemExit(f'extension dist is missing at {dist}; run bun run build first')
    with zipfile.ZipFile(upload / 'extension-dist.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(dist.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(dist))
    with zipfile.ZipFile(upload / 'broker.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('openbrowser/__init__.py', '"""Broker-only package stub for container verification."""\n')
        for path in sorted((WORKTREE / 'src/openbrowser/broker').rglob('*.py')):
            archive.write(path, path.relative_to(WORKTREE / 'src'))
    with zipfile.ZipFile(upload / 'plugin.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((WORKTREE / 'plugin').rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                archive.write(path, path.relative_to(WORKTREE))
    rust_root = WORKTREE / 'rust'
    with zipfile.ZipFile(upload / 'rust.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(rust_root.rglob('*')):
            if path.is_file() and 'target' not in path.parts and '__pycache__' not in path.parts:
                archive.write(path, path.relative_to(rust_root))
    for name in (
        'extension_runtime.py',
        'extension_workspace_runtime.py',
        'extension_rust_parity_runtime.py',
    ):
        shutil.copy(SCRIPT_DIR / name, upload / name)
    return upload


def sandbox_exec(sandbox, command: str, timeout: int = 120):
    return sandbox.process.exec(command, timeout=timeout)


def run_mode(sandbox, out: Path, mode: str, chrome_version: str, record) -> dict:
    tag = mode
    harnesses = {
        'vertical': 'extension_runtime.py',
        'workspace': 'extension_workspace_runtime.py',
        'rust-parity': 'extension_rust_parity_runtime.py',
    }
    harness = harnesses[mode]
    env = (
        'DISPLAY=:0 '
        'OPENBROWSER_EXTENSION_WORK=/tmp/obwork '
        'OPENBROWSER_EVIDENCE_ROOT=/tmp/obwork '
        'OPENBROWSER_CHROME_FOR_TESTING=/tmp/chrome-linux64/chrome '
        'OPENBROWSER_DAYTONA_SANDBOX=1 '
        'OPENBROWSER_HEADFUL=1 '
        'OPENBROWSER_CHROME_NO_SANDBOX=1 '
        'OPENBROWSER_BROKER_PYTHON=/usr/local/bin/python3 '
        'PYTHONPATH=/tmp/obwork/src '
    )
    launch = (
        f'cd /tmp/obwork/scripts && nohup env {env} python3 {harness} '
        f'> /tmp/obwork/{tag}.log 2>&1; echo $? > /tmp/obwork/{tag}.exit'
    )
    started = sandbox_exec(sandbox, f"sh -c '{launch}' > /dev/null 2>&1 & echo $!", timeout=30)
    record(f'{tag}_harness_launched', started.exit_code == 0 and (started.result or '').strip().isdigit(), {'pid': (started.result or '').strip()})

    begin = time.monotonic()
    shot_index = 0
    last_shot = 0.0
    exit_code = None
    while time.monotonic() - begin < 300:
        time.sleep(2.0)
        probe = sandbox_exec(sandbox, f'cat /tmp/obwork/{tag}.exit 2>/dev/null || true', timeout=20)
        if (probe.result or '').strip():
            exit_code = int((probe.result or '').strip())
            break
        elapsed = time.monotonic() - begin
        if elapsed - last_shot >= 6.0 and shot_index < 6:
            try:
                shot = sandbox.computer_use.screenshot.take_full_screen()
                (out / f'desktop-{tag}-{shot_index + 1:02d}.png').write_bytes(base64.b64decode(shot.screenshot))
                shot_index += 1
                last_shot = elapsed
            except Exception as error:  # pragma: no cover - best effort desktop capture
                record('desktop_screenshot', False, str(error))
    elapsed = round(time.monotonic() - begin, 1)
    record(f'{tag}_harness_finished', exit_code is not None, {'exit_code': exit_code, 'elapsed_s': elapsed})
    log = sandbox_exec(sandbox, f'tail -120 /tmp/obwork/{tag}.log 2>/dev/null || true', timeout=30)
    (out / f'{tag}-tail.log').write_text(log.result or '')
    return {'mode': mode, 'harness': harness, 'exit_code': exit_code, 'elapsed_s': elapsed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('vertical', 'workspace', 'rust-parity', 'both', 'all'), default='both')
    parser.add_argument('--chrome-version', default=os.environ.get('OPENBROWSER_CHROME_VERSION', DEFAULT_CHROME_VERSION))
    args = parser.parse_args()

    os.environ['DAYTONA_API_KEY'] = load_daytona_key()
    from daytona import Daytona, DaytonaConfig

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = main_repo_root(WORKTREE) / 'local_docs' / 'verification' / 'daytona' / f'{stamp}-extension-headful'
    out.mkdir(parents=True, exist_ok=True)
    receipt = {
        'schema': 'openbrowser-daytona-extension-headful-v1',
        'started_at': datetime.now(timezone.utc).isoformat(),
        'chrome_version': args.chrome_version,
        'worktree': str(WORKTREE),
        'runner': {
            'path': str(Path(__file__).resolve()),
            'sha256': sha256_file(Path(__file__).resolve()),
        },
        'steps': [],
    }

    def record(name, ok, detail=None):
        receipt['steps'].append({'name': name, 'ok': bool(ok), 'detail': detail})
        print(name, 'OK' if ok else 'FAIL', (json.dumps(detail)[:400] if detail is not None else ''), flush=True)

    upload = build_upload(out)
    client = Daytona(DaytonaConfig(api_key=os.environ['DAYTONA_API_KEY']))
    v0 = client.v0
    sandbox = None
    try:
        sandbox = v0.create(timeout=240)
        receipt['sandbox_id'] = sandbox.id
        record('sandbox_created', True, {'id': sandbox.id})
        sandbox.computer_use.start()
        record('desktop_started', True)
        for name in (
            'extension-dist.zip',
            'broker.zip',
            'plugin.zip',
            'rust.zip',
            'extension_runtime.py',
            'extension_workspace_runtime.py',
            'extension_rust_parity_runtime.py',
        ):
            sandbox.fs.upload_file(str(upload / name), f'/tmp/obwork/{name}')
        record('artifacts_uploaded', True)

        setup = f'''
set -e
mkdir -p /tmp/obwork/extension/dist /tmp/obwork/src /tmp/obwork/scripts /tmp/obwork/rust
unzip -q -o /tmp/obwork/extension-dist.zip -d /tmp/obwork/extension/dist
unzip -q -o /tmp/obwork/broker.zip -d /tmp/obwork/src
unzip -q -o /tmp/obwork/plugin.zip -d /tmp/obwork
unzip -q -o /tmp/obwork/rust.zip -d /tmp/obwork/rust
mv /tmp/obwork/extension_runtime.py /tmp/obwork/extension_workspace_runtime.py /tmp/obwork/extension_rust_parity_runtime.py /tmp/obwork/scripts/
python3 -m pip install --break-system-packages --quiet websockets psutil pyjwt httpx 2>&1 | tail -2
python3 -c "import websockets, psutil, jwt, httpx; print('deps-ok')"
if ! command -v cc >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq build-essential pkg-config >/dev/null
  fi
fi
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable >/tmp/rustup-install.log 2>&1
fi
export PATH="$HOME/.cargo/bin:$PATH"
cd /tmp/obwork/rust
cargo build --locked --release -p openbrowser-broker > /tmp/obwork/rust-build.log 2>&1
test -x /tmp/obwork/rust/target/release/openbrowser-broker
/tmp/obwork/rust/target/release/openbrowser-broker --help | head -2
curl -L --fail --silent --show-error {CHROME_URL.format(version=args.chrome_version)} -o /tmp/chrome-linux64.zip
unzip -q -o /tmp/chrome-linux64.zip -d /tmp/
/tmp/chrome-linux64/chrome --version
'''
        setup_result = sandbox_exec(sandbox, setup, timeout=1200)
        record('sandbox_setup', setup_result.exit_code == 0, {'exit_code': setup_result.exit_code, 'output': (setup_result.result or '')[-800:]})
        if setup_result.exit_code != 0:
            raise RuntimeError('Daytona sandbox setup failed')

        if args.mode == 'both':
            modes = ('vertical', 'workspace')
        elif args.mode == 'all':
            modes = ('vertical', 'workspace', 'rust-parity')
        else:
            modes = (args.mode,)
        runs = [run_mode(sandbox, out, mode, args.chrome_version, record) for mode in modes]
        receipt['runs'] = runs

        try:
            shot = sandbox.computer_use.screenshot.take_full_screen()
            (out / 'desktop-final.png').write_bytes(base64.b64decode(shot.screenshot))
        except Exception as error:  # pragma: no cover - best effort desktop capture
            record('final_screenshot', False, str(error))

        archive_result = sandbox_exec(sandbox, 'tar czf /tmp/obwork/evidence.tgz -C /tmp/obwork local_docs 2>/dev/null; ls -l /tmp/obwork/evidence.tgz', timeout=60)
        record('evidence_archived', archive_result.exit_code == 0, (archive_result.result or '')[-200:])
        if archive_result.exit_code == 0:
            data = sandbox.fs.download_file('/tmp/obwork/evidence.tgz')
            (out / 'evidence.tgz').write_bytes(data)
            with tarfile.open(out / 'evidence.tgz') as archive:
                archive.extractall(out, filter='data')
            record('evidence_downloaded', True, {'bytes': (out / 'evidence.tgz').stat().st_size})
    except Exception as error:
        record('run_error', False, f'{type(error).__name__}: {error}')
        raise
    finally:
        if sandbox is not None:
            try:
                v0.delete(v0.get(sandbox.id))
                record('sandbox_deleted', True, {'id': sandbox.id})
            except Exception as error:
                record('sandbox_deleted', False, str(error))
        receipt['finished_at'] = datetime.now(timezone.utc).isoformat()
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=1))
        shutil.rmtree(upload, ignore_errors=True)
        print('OUT', out)
        client.close()

    runs = receipt.get('runs', [])
    ok = all(run['exit_code'] == 0 for run in runs)
    return 0 if ok else 4


if __name__ == '__main__':
    sys.exit(main())
