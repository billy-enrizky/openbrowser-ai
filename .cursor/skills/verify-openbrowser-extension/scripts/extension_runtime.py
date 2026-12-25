"""Headless real-extension runtime verification for the first vertical slice."""
import asyncio
import base64
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import platform
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
try:
    import Quartz
except ImportError:  # Linux headful verification has no Quartz window server.
    Quartz = None
import websockets

_SCRIPT_PATH = Path(__file__).resolve()
_DEFAULT_WORKTREE = _SCRIPT_PATH.parents[4] if len(_SCRIPT_PATH.parents) > 4 else _SCRIPT_PATH.parent
WORKTREE = Path(os.environ.get('OPENBROWSER_EXTENSION_WORK', str(_DEFAULT_WORKTREE)))
HEADFUL = os.environ.get('OPENBROWSER_HEADFUL') == '1'
DAYTONA_SANDBOX = os.environ.get('OPENBROWSER_DAYTONA_SANDBOX') == '1'
CHROME_NO_SANDBOX = os.environ.get('OPENBROWSER_CHROME_NO_SANDBOX') == '1' or (hasattr(os, 'geteuid') and os.geteuid() == 0)


def enforce_execution_mode():
    if not HEADFUL:
        return
    if sys.platform != 'linux' or not DAYTONA_SANDBOX:
        raise SystemExit(
            'Headful verification is only allowed inside a Daytona Linux sandbox. '
            'Local verification must stay headless. Run daytona_headful_runtime.py; '
            'it sets OPENBROWSER_DAYTONA_SANDBOX=1 inside the sandbox.'
        )


enforce_execution_mode()


def _main_repo_root(worktree):
    try:
        common = subprocess.run(
            ['git', '-C', str(worktree), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        if common:
            return Path(common).resolve().parent
    except (OSError, subprocess.CalledProcessError):
        pass
    return worktree


ROOT = Path(os.environ.get('OPENBROWSER_EVIDENCE_ROOT', str(_main_repo_root(WORKTREE))))
EXTENSION = WORKTREE / 'extension'
DIST = EXTENSION / 'dist'
DEFAULT_BROWSER = Path(
    '/Users/billy/.cache/puppeteer/chrome/mac_arm-158.0.8127.88/chrome-mac-arm64/'
    'Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing'
)
BROWSER = Path(os.environ.get('OPENBROWSER_CHROME_FOR_TESTING', str(DEFAULT_BROWSER)))
OUT = ROOT / 'local_docs/verification/extension'
SOURCE_FILES = (
    'src/openbrowser/broker/agent_runs.py',
    'src/openbrowser/broker/browser_audit.py',
    'src/openbrowser/broker/harnesses.py',
    'src/openbrowser/broker/imports.py',
    'src/openbrowser/broker/threads.py',
    'src/openbrowser/broker/server.py',
    'src/openbrowser/broker/terminal.py',
    'src/openbrowser/broker/projects.py',
    'src/openbrowser/broker/protocol.py',
    'src/openbrowser/broker/redaction.py',
    'src/openbrowser/broker/store.py',
    'extension/manifest.json',
    'extension/src/App.tsx',
    'extension/src/lib/chrome.ts',
    'extension/src/lib/tab-actions.ts',
    'extension/src/lib/tab-audit.ts',
    'extension/src/lib/tab-audit.test.ts',
    'extension/src/lib/protocol.ts',
    'extension/src/lib/subagents.ts',
    'extension/src/lib/workspace-types.ts',
    'extension/src/state/store.ts',
    'extension/src/shell/RightInspector.tsx',
    'extension/src/shell/ThreadList.tsx',
    'extension/src/shell/Views.tsx',
    'extension/src/shell/ActivityRail.tsx',
    'extension/src/shell/WorkspaceShell.tsx',
    'extension/src/styles.css',
    'extension/src/assets/fonts/Geist-Variable.woff2',
    'extension/src/assets/fonts/OFL-Geist.txt',
    'extension/dist/manifest.json',
    'tests/test_broker_agent_runs.py',
    'tests/test_broker_harnesses.py',
    'tests/test_broker_history_imports.py',
    'tests/test_broker_imports.py',
    'tests/test_broker_terminal.py',
    'tests/test_broker_projects.py',
    'tests/test_broker_protocol.py',
    '.cursor/skills/verify-openbrowser-extension/scripts/extension_runtime.py',
    '.cursor/skills/verify-openbrowser-extension/scripts/extension_workspace_runtime.py',
    '.cursor/skills/verify-openbrowser-extension/scripts/extension_rust_parity_runtime.py',
    '.cursor/skills/verify-openbrowser-extension/SKILL.md',
)
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RUN_DIR = OUT / STAMP
FIXTURE_HTML = b'<!doctype html><html><head><title>OpenBrowser Fixture</title></head><body><main><h1>Fixture page</h1><p>Scoped browser capability test.</p></main></body></html>'


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def script_provenance():
    directory = Path(__file__).resolve().parent
    return {
        name: file_sha256(directory / name)
        for name in (
            'extension_runtime.py',
            'extension_workspace_runtime.py',
            'extension_rust_parity_runtime.py',
            'daytona_headful_runtime.py',
        )
        if (directory / name).is_file()
    }


def tree_sha256(root):
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob('*')):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b'\0')
            digest.update(path.read_bytes())
            digest.update(b'\0')
    return digest.hexdigest()


def host_fingerprint():
    memory = psutil.virtual_memory()
    return {
        'hostname': socket.gethostname(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'python': platform.python_version(),
        'cpu_count': psutil.cpu_count(),
        'memory_total_bytes': int(memory.total),
        'loadavg': list(os.getloadavg()),
    }


def source_manifest():
    manifest = {}
    for relative in SOURCE_FILES:
        path = WORKTREE / relative
        if path.is_file():
            manifest[relative] = file_sha256(path)
    return manifest


def code_provenance():
    def git(*args):
        return subprocess.run(['git', '-C', str(WORKTREE), *args], text=True, capture_output=True).stdout.strip()
    status = git('status', '--porcelain')
    diff = subprocess.run(['git', '-C', str(WORKTREE), 'diff'], capture_output=True).stdout
    return {
        'head': git('rev-parse', 'HEAD'),
        'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
        'dirty': bool(status),
        'status_sha256': hashlib.sha256(status.encode()).hexdigest(),
        'diff_sha256': hashlib.sha256(diff).hexdigest(),
        'source_files': source_manifest(),
    }


def extension_provenance(extension_id):
    return {
        'id': extension_id,
        'version': json.loads((DIST / 'manifest.json').read_text())['version'],
        'dist_tree_sha256': tree_sha256(DIST),
    }


async def browser_provenance(browser_cdp):
    version = await browser_cdp.call('Browser.getVersion')
    return {**version, 'executable': str(BROWSER), 'executable_sha256': file_sha256(BROWSER)}


def artifact_manifest(run_dir):
    artifacts = {}
    for path in sorted(Path(run_dir).rglob('*')):
        if path.is_file():
            artifacts[path.relative_to(run_dir).as_posix()] = {
                'bytes': path.stat().st_size,
                'sha256': file_sha256(path),
            }
    return artifacts


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def window_snapshot(pids):
    result = []
    if Quartz is None:
        return result
    for window in Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionAll, Quartz.kCGNullWindowID):
        pid = int(window.get(Quartz.kCGWindowOwnerPID, -1))
        if pid in pids:
            result.append({
                'pid': pid,
                'number': int(window.get(Quartz.kCGWindowNumber, -1)),
                'layer': int(window.get(Quartz.kCGWindowLayer, -1)),
                'onscreen': bool(window.get(Quartz.kCGWindowIsOnscreen, False)),
                'name': str(window.get(Quartz.kCGWindowName, '')),
                'owner': str(window.get(Quartz.kCGWindowOwnerName, '')),
            })
    return result


def keychain_dialog_windows():
    result = []
    if Quartz is None:
        return result
    for window in Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionAll, Quartz.kCGNullWindowID):
        owner = str(window.get(Quartz.kCGWindowOwnerName, ''))
        name = str(window.get(Quartz.kCGWindowName, ''))
        text = f'{owner} {name}'.lower()
        if 'keychain' in text or owner in ('SecurityAgent', 'CoreServicesUIAgent'):
            result.append({'owner': owner, 'name': name, 'pid': int(window.get(Quartz.kCGWindowOwnerPID, -1))})
    return result


def process_tree(pid):
    try:
        root = psutil.Process(pid)
        processes = [root] + root.children(recursive=True)
    except psutil.Error:
        return []
    rows = []
    for process in processes:
        try:
            rows.append({'pid': process.pid, 'ppid': process.ppid(), 'name': process.name(), 'rss_bytes': int(process.memory_info().rss), 'cmdline': process.cmdline()})
        except (psutil.Error, OSError):
            pass
    return rows


def stop_process(process, timeout=10):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=timeout)


class CDP:
    def __init__(self, ws):
        self.ws = ws
        self.sequence = 0
        self.pending = {}
        self.events = []

    async def call(self, method, params=None, timeout=20):
        self.sequence += 1
        message_id = self.sequence
        await self.ws.send(json.dumps({'id': message_id, 'method': method, 'params': params or {}}))
        while True:
            message = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=timeout))
            if message.get('id') == message_id:
                if 'error' in message:
                    raise RuntimeError(f'{method}: {message["error"]}')
                return message.get('result', {})
            self.events.append(message)

    async def evaluate(self, expression, timeout=20):
        result = await self.call('Runtime.evaluate', {'expression': expression, 'returnByValue': True, 'awaitPromise': True}, timeout=timeout)
        if 'exceptionDetails' in result:
            raise RuntimeError(json.dumps(result['exceptionDetails']))
        return result.get('result', {}).get('value')

    async def wait_for(self, expression, timeout=20, description='condition'):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            try:
                budget = max(5.0, min(30.0, deadline - time.monotonic()))
                last = await self.evaluate(expression, timeout=budget)
                if last:
                    return last
            except Exception as error:
                last = str(error)
            await asyncio.sleep(0.1)
        raise TimeoutError(f'{description}: {last}')

    async def click(self, selector):
        rect = await self.evaluate(f'''((async () => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) return null;
          el.scrollIntoView({{block: 'center', inline: 'center'}});
          await Promise.race([new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))), new Promise((resolve) => setTimeout(resolve, 40))]);
          const r = el.getBoundingClientRect();
          return {{x: r.x + r.width / 2, y: r.y + r.height / 2, width: r.width, height: r.height}};
        }})())''')
        if not rect or rect['width'] <= 0 or rect['height'] <= 0:
            raise RuntimeError(f'element not clickable: {selector}')
        x, y = rect['x'], rect['y']
        await self.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': x, 'y': y})
        await self.call('Input.dispatchMouseEvent', {'type': 'mousePressed', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1})
        await asyncio.sleep(0.02)
        await self.call('Input.dispatchMouseEvent', {'type': 'mouseReleased', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1})

    async def set_input(self, selector, value):
        await self.evaluate(f'''(() => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) throw new Error('missing input ' + {json.dumps(selector)});
          const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
          const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
          setter.call(el, {json.dumps(value)});
          el.dispatchEvent(new Event('input', {{bubbles: true}}));
          el.dispatchEvent(new Event('change', {{bubbles: true}}));
          return true;
        }})()''')

    async def set_select(self, selector, value):
        await self.evaluate(f'''(() => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) throw new Error('missing select ' + {json.dumps(selector)});
          const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
          setter.call(el, {json.dumps(value)});
          el.dispatchEvent(new Event('change', {{bubbles: true}}));
          return true;
        }})()''')

    async def screenshot(self, path, timeout=60, attempts=2):
        last = None
        for _ in range(attempts):
            try:
                result = await self.call('Page.captureScreenshot', {'format': 'png', 'fromSurface': True}, timeout=timeout)
                path.write_bytes(base64.b64decode(result['data']))
                return sha256_bytes(path.read_bytes())
            except TimeoutError as error:
                last = error
                await asyncio.sleep(0.5)
        raise last


async def connect_target(url):
    ws = await websockets.connect(url, max_size=64 * 1024 * 1024)
    return CDP(ws)


async def get_json(url):
    return json.loads(await asyncio.to_thread(lambda: urllib.request.urlopen(url, timeout=3).read()))


async def wait_targets(port, predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        targets = await get_json(f'http://127.0.0.1:{port}/json/list')
        match = predicate(targets)
        if match:
            return match
        await asyncio.sleep(0.1)
    raise TimeoutError('target not found')


class FixtureServer(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), self.handler())
        self.httpd.posts = []
        self.httpd.gets = []
        self.port = self.httpd.server_address[1]

    def handler(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                self.server.gets.append({'path': parsed.path, 'query': query})
                if parsed.path == '/authorize':
                    redirect_uri = query.get('redirect_uri', [''])[0]
                    state = query.get('state', [''])[0]
                    if not redirect_uri.startswith('https://') or '.chromiumapp.org/' not in redirect_uri:
                        self.send_response(400)
                        self.send_header('Content-Length', '0')
                        self.end_headers()
                        return
                    separator = '&' if '?' in redirect_uri else '?'
                    location = f"{redirect_uri}{separator}{urllib.parse.urlencode({'code': 'runtime-oauth-code', 'state': state})}"
                    self.send_response(302)
                    self.send_header('Location', location)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(FIXTURE_HTML)))
                self.end_headers()
                self.wfile.write(FIXTURE_HTML)

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                body = self.rfile.read(length).decode(errors='replace')
                self.server.posts.append({'path': self.path, 'body': body, 'headers': dict(self.headers)})
                if self.path == '/token':
                    payload = json.dumps({
                        'access_token': 'runtime-access-token',
                        'refresh_token': 'runtime-refresh-token',
                        'expires_in': 3600,
                        'token_type': 'Bearer',
                        'scope': 'openid',
                    }).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'ok')

            def log_message(self, *args):
                pass
        return Handler

    def run(self):
        self.httpd.serve_forever()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


async def main():
    if not DIST.is_dir():
        raise SystemExit('extension dist is missing')
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    fixture = FixtureServer()
    fixture.start()
    work = Path(tempfile.mkdtemp(prefix='openbrowser-extension-runtime-', dir='/tmp'))
    profile = work / 'profile'
    profile.mkdir()
    browser_log = RUN_DIR / 'browser.log'
    broker_log = RUN_DIR / 'broker.log'
    baseline_keychain_dialogs = keychain_dialog_windows()
    env = os.environ.copy()
    env.update({'OPENBROWSER_HEADLESS': 'true', 'HOME': str(work / 'home'), 'XDG_CONFIG_HOME': str(work / 'xdg')})
    (work / 'home').mkdir()
    browser_args = [str(BROWSER)]
    if not HEADFUL:
        browser_args.append('--headless=new')
    if CHROME_NO_SANDBOX:
        browser_args.append('--no-sandbox')
    if sys.platform == 'darwin':
        browser_args.append('--use-mock-keychain')
    browser_args += [
        '--password-store=basic',
        '--remote-debugging-port=0',
        f'--user-data-dir={profile}',
        '--no-first-run',
        '--no-default-browser-check',
        '--disable-background-networking',
        '--disable-component-update',
        '--window-size=1440,1000',
        'about:blank',
    ]
    browser_process = subprocess.Popen(browser_args, stdout=browser_log.open('w'), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    broker_process = None
    checks = []
    artifacts = {}
    console_events = []
    trace_events = []
    started = time.perf_counter()

    def check(name, condition, detail=None):
        checks.append({'name': name, 'ok': bool(condition), 'detail': detail})
        print(json.dumps({'check': name, 'ok': bool(condition), 'detail': detail}), flush=True)
        if not condition:
            raise AssertionError(f'{name}: {detail}')

    try:
        port_file = profile / 'DevToolsActivePort'
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if port_file.exists():
                lines = port_file.read_text().splitlines()
                if len(lines) >= 2 and lines[0].isdigit():
                    break
            if browser_process.poll() is not None:
                raise RuntimeError(f'browser exited {browser_process.returncode}')
            await asyncio.sleep(0.05)
        else:
            raise TimeoutError('DevToolsActivePort')
        port = int(lines[0])
        browser_ws_url = f'ws://127.0.0.1:{port}{lines[1]}'
        browser_cdp = await connect_target(browser_ws_url)
        loaded = await browser_cdp.call('Extensions.loadUnpacked', {'path': str(DIST)})
        extension_id = loaded['id']
        check('extension_loaded', bool(extension_id), loaded)
        service_worker_target = await wait_targets(port, lambda targets: next((t for t in targets if t.get('type') == 'service_worker' and t.get('url') == f'chrome-extension://{extension_id}/background.js'), None))
        service_worker = await connect_target(service_worker_target['webSocketDebuggerUrl'])
        await service_worker.call('Runtime.enable')
        fixture_target = await browser_cdp.call('Target.createTarget', {'url': f'http://127.0.0.1:{fixture.port}/fixture', 'forTab': True})
        fixture_target_id = fixture_target['targetId']
        broker_port = free_port()
        broker_data = work / 'broker-data'
        broker_ready = work / 'broker-ready.json'
        broker_env = os.environ.copy()
        broker_env['OPENBROWSER_HEADLESS'] = 'true'
        broker_env['OPENBROWSER_BROKER_SECRET_BACKEND'] = 'file'
        broker_env['OPENBROWSER_BROKER_AUTO_IMPORT'] = '0'
        broker_env['OPENBROWSER_BROKER_IMPORT_HOME'] = str(work / 'home')
        broker_python = os.environ.get('OPENBROWSER_BROKER_PYTHON', '')
        broker_argv = [broker_python, '-m', 'openbrowser.broker.cli'] if broker_python else ['uv', 'run', 'python', '-m', 'openbrowser.broker.cli']
        broker_process = subprocess.Popen([
            *broker_argv,
            '--host', '127.0.0.1', '--port', str(broker_port),
            '--data-dir', str(broker_data), '--extension-id', extension_id,
            '--ready-file', str(broker_ready),
        ], cwd=WORKTREE, env=broker_env, stdout=broker_log.open('w'), stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not broker_ready.exists():
            await asyncio.sleep(0.05)
        if not broker_ready.exists():
            raise TimeoutError('broker ready file')
        pairing_code = (broker_data / 'pairing-secret').read_text().strip()
        check('broker_started', True, json.loads(broker_ready.read_text()))
        await browser_cdp.call('Extensions.triggerAction', {'id': extension_id, 'targetId': fixture_target_id})
        workspace_target = await wait_targets(port, lambda targets: next((t for t in targets if t.get('url') == f'chrome-extension://{extension_id}/workspace.html'), None))
        workspace = await connect_target(workspace_target['webSocketDebuggerUrl'])
        await workspace.call('Page.enable')
        await workspace.call('Runtime.enable')
        await workspace.call('Log.enable')
        await workspace.call('Accessibility.enable')
        await workspace.wait_for("document.querySelector('[data-testid=broker-url]') !== null", description='workspace rendered')
        check('action_opens_full_tab_workspace', True, workspace_target['url'])
        await workspace.call('Tracing.start', {'categories': 'devtools.timeline,disabled-by-default-devtools.timeline', 'transferMode': 'ReportEvents'})
        tracing = True
        await workspace.wait_for("document.querySelector('[data-testid=star-prompt]') !== null", description='star prompt')
        check('star_prompt_visible', True)
        await workspace.screenshot(RUN_DIR / 'star-prompt.png')
        await workspace.click('[data-testid=dismiss-star]')
        await workspace.wait_for("document.querySelector('[data-testid=star-prompt]') === null", description='star dismissed')
        check('star_prompt_dismissible', True)
        await asyncio.sleep(0.75)
        await workspace.set_input('[data-testid=broker-url]', f'ws://127.0.0.1:{broker_port}')
        await workspace.set_input('[data-testid=pairing-code]', pairing_code)
        await workspace.click('[data-testid=connect-button]')
        await asyncio.sleep(1.0)
        await asyncio.sleep(0.75)
        await workspace.set_input('[data-testid=broker-url]', f'ws://127.0.0.1:{broker_port}')
        await workspace.set_input('[data-testid=pairing-code]', pairing_code)
        await workspace.click('[data-testid=connect-button]')
        await asyncio.sleep(1.5)
        await workspace.wait_for("document.querySelectorAll('[data-testid=harness-select] option').length >= 2", description='capabilities loaded')
        check('broker_connected_and_capabilities_loaded', True)
        await workspace.set_select('[data-testid=harness-select]', 'openbrowser-code')
        await workspace.set_select('[data-testid=harness-select]', 'local-terminal')
        await workspace.wait_for("document.querySelector('[data-testid=model-select]')?.value === 'none' && document.querySelectorAll('[data-testid=model-select] option').length === 1", description='harness switch updates model')
        switched = await workspace.evaluate("({model: document.querySelector('[data-testid=model-select]').value, effort: document.querySelector('[data-testid=effort-select]').value, permission: document.querySelector('[data-testid=permission-select]').value})")
        check('harness_switch_updates_model_effort_permission', switched == {'model': 'none', 'effort': 'fixed', 'permission': 'supervised'}, switched)
        await workspace.set_select('[data-testid=harness-select]', 'openbrowser-code')
        await workspace.wait_for("document.querySelector('[data-testid=model-select]')?.value === 'gemini-2.5-flash'", description='harness switch restores model list')
        restored = await workspace.evaluate("({model: document.querySelector('[data-testid=model-select]').value, effort: document.querySelector('[data-testid=effort-select]').value, permission: document.querySelector('[data-testid=permission-select]').value})")
        check('harness_switch_restores_capability_defaults', restored == {'model': 'gemini-2.5-flash', 'effort': 'provider-default', 'permission': 'supervised'}, restored)
        await workspace.set_select('[data-testid=model-select]', 'gpt-5-mini')
        await workspace.set_select('[data-testid=effort-select]', 'low')
        await workspace.set_select('[data-testid=permission-select]', 'supervised')
        await workspace.click('[data-testid=auth-api-key]')
        await workspace.wait_for("document.querySelector('[data-testid=api-key-input]') !== null", description='api key path')
        check('api_key_path_available', True)
        await workspace.click('[data-testid=request-terminal]')
        await workspace.wait_for("document.querySelector('[data-testid=approve-terminal]') !== null", description='approval card')
        check('terminal_approval_requested', True)
        await workspace.click('[data-testid=approve-terminal]')
        await workspace.wait_for("document.querySelector('[data-testid=terminal-output]')?.textContent.includes('openbrowser-broker-ok')", description='terminal output')
        check('approved_terminal_output_streamed', True)
        await workspace.wait_for("document.querySelectorAll('.tab-row').length >= 2", description='tabs listed')
        fixture_tab_id = await workspace.evaluate("""(() => {
          const row = [...document.querySelectorAll('.tab-row')].find((item) => item.textContent.includes('OpenBrowser Fixture'));
          return row ? row.getAttribute('data-testid').replace('tab-row-', '') : null;
        })()""")
        check('fixture_tab_listed', bool(fixture_tab_id), fixture_tab_id)
        await workspace.click(f'[data-testid=scope-{fixture_tab_id}]')
        await workspace.wait_for(f"document.querySelector('[data-testid=capture-{fixture_tab_id}]')?.disabled === false", description='tab scope applied')
        await workspace.click(f'[data-testid=read-{fixture_tab_id}]')
        await workspace.wait_for("document.querySelector('[data-testid=tab-read-result]')?.textContent.includes('OpenBrowser Fixture')", description='tab read')
        check('authorized_tab_read', True)
        await workspace.click(f'[data-testid=capture-{fixture_tab_id}]')
        await workspace.wait_for("document.querySelector('.screenshot img')?.getAttribute('src')?.startsWith('data:image/png')", timeout=20, description='screenshot')
        screenshot_sha = await workspace.evaluate("document.querySelector('.screenshot figcaption')?.textContent")
        check('authorized_tab_screenshot', True, screenshot_sha)
        screenshot_src = await workspace.evaluate("document.querySelector('.screenshot img')?.getAttribute('src')")
        raw_png = base64.b64decode(screenshot_src.split(',', 1)[1])
        raw_digest = sha256_bytes(raw_png)
        check('screenshot_digest_is_raw_png_sha256', screenshot_sha == f'SHA-256 {raw_digest}', {'displayed': screenshot_sha, 'raw_sha256': raw_digest})
        await workspace.click('[data-testid=stop-terminal]')
        await workspace.wait_for("document.querySelector('.proof-pass') !== null", description='stop proof')
        stop_text = await workspace.evaluate("document.querySelector('.proof-pass')?.textContent")
        check('terminal_process_tree_gone', 'process group alive: false' in stop_text and 'leader alive: false' in stop_text and 'escaped processes alive: false' in stop_text and 'owned process group:' in stop_text, stop_text)
        await workspace.click('[data-testid=build-receipt]')
        await workspace.wait_for("document.querySelector('[data-testid=receipt-json]') !== null", description='receipt')
        receipt_text = await workspace.evaluate("document.querySelector('[data-testid=receipt-json]').textContent")
        receipt = json.loads(receipt_text)
        (RUN_DIR / 'receipt.json').write_text(json.dumps(receipt, indent=1))
        check('receipt_has_terminal_and_browser_path', bool(receipt.get('terminal_request')) and bool(receipt.get('stop')) and len(receipt.get('browser_actions', [])) >= 2, {'events': receipt.get('broker', {}).get('event_count'), 'browser_actions': len(receipt.get('browser_actions', []))})
        check('receipt_data_flow_is_local_only', receipt.get('data_flow', {}).get('sent_to_model') is False)

        for width in (375, 768, 1024, 1440):
            await workspace.call('Emulation.setDeviceMetricsOverride', {'width': width, 'height': 900, 'deviceScaleFactor': 1, 'mobile': width == 375})
            for theme in ('dark', 'light'):
                await workspace.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
                await asyncio.sleep(0.15)
                digest = await workspace.screenshot(RUN_DIR / f'workspace-{width}-{theme}.png')
                artifacts[f'{width}-{theme}'] = {'path': str(RUN_DIR / f'workspace-{width}-{theme}.png'), 'sha256': digest}
        await workspace.call('Emulation.setEmulatedMedia', {'features': [{'name': 'prefers-reduced-motion', 'value': 'reduce'}]})
        transition = await workspace.evaluate("getComputedStyle(document.querySelector('.button')).transitionDuration")
        check('reduced_motion_respected', transition in ('0s', '1e-05s', '0.00001s'), transition)
        await workspace.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'modifiers': 2, 'key': 'k', 'code': 'KeyK'})
        await workspace.wait_for("document.querySelector('.command-dialog') !== null", description='command palette')
        palette_state = await workspace.evaluate("({dialogs: document.querySelectorAll('.command-dialog').length, inputs: document.querySelectorAll('.command-dialog [cmdk-input]').length})")
        check('command_palette_keyboard', palette_state['dialogs'] == 1, palette_state)
        check('command_palette_single_side_effect', palette_state['dialogs'] == 1 and palette_state['inputs'] == 1, palette_state)
        await workspace.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'Escape', 'code': 'Escape'})
        ax = await workspace.call('Accessibility.getFullAXTree')
        unnamed_buttons = [node for node in ax.get('nodes', []) if node.get('role', {}).get('value') == 'button' and not node.get('name', {}).get('value')]
        check('accessibility_buttons_have_names', len(unnamed_buttons) == 0, {'unnamed': len(unnamed_buttons)})
        for event in workspace.events + service_worker.events:
            if event.get('method') in ('Runtime.consoleAPICalled', 'Log.entryAdded', 'Runtime.exceptionThrown'):
                console_events.append(event)
        severe = [event for event in console_events if event.get('method') == 'Runtime.exceptionThrown']
        check('no_uncaught_browser_exceptions', len(severe) == 0, {'exceptions': len(severe), 'console_events': len(console_events)})
        trace_result = await workspace.call('Tracing.end')
        tracing = False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            for event in list(workspace.events):
                if event.get('method') == 'Tracing.dataCollected':
                    trace_events.extend(event.get('params', {}).get('value', []))
                if event.get('method') == 'Tracing.tracingComplete':
                    deadline = 0
                    break
            await asyncio.sleep(0.05)
        (RUN_DIR / 'trace.json').write_text(json.dumps(trace_events))
        (RUN_DIR / 'console.json').write_text(json.dumps(console_events, indent=1))
        browser_pids = {row['pid'] for row in process_tree(browser_process.pid)}
        visible = [w for w in window_snapshot(browser_pids) if w['onscreen'] and w['layer'] == 0]
        if HEADFUL:
            check('headful_mode', True, {'platform': sys.platform, 'quartz': Quartz is not None, 'owned_pids': len(browser_pids)})
            if Quartz is not None:
                check('headful_browser_window_visible', len(visible) >= 1, {'owned_pids': len(browser_pids), 'visible': visible})
        else:
            check('no_visible_owned_browser_windows', len(visible) == 0, {'owned_pids': len(browser_pids), 'visible': visible})
        if Quartz is not None:
            current_dialogs = keychain_dialog_windows()
            new_dialogs = [dialog for dialog in current_dialogs if dialog not in baseline_keychain_dialogs]
            check('no_keychain_dialog', len(new_dialogs) == 0, {'baseline': baseline_keychain_dialogs, 'current': current_dialogs})
        browser_info = await browser_provenance(browser_cdp)
        try:
            await browser_cdp.call('Browser.close')
            browser_process.wait(timeout=5)
        except Exception:
            stop_process(browser_process)
        await asyncio.sleep(0.5)
        check('browser_process_tree_exited', not process_tree(browser_process.pid), browser_process.poll())
        stop_process(broker_process)
        broker_process = None
        check('broker_process_stopped', True)
        provenance = {
            'schema_version': 1,
            'state_machine_version': 'EX01-EX27,EX28,EX38',
            'mode': 'headful' if HEADFUL else 'headless',
            'host': host_fingerprint(),
            'browser': browser_info,
            'extension': extension_provenance(extension_id),
            'code': code_provenance(),
            'scripts': script_provenance(),
            'command': {'argv': sys.argv, 'cwd': os.getcwd()},
            'event_sequence_range': {'next_seq': receipt.get('broker', {}).get('next_seq')},
            'artifacts': artifact_manifest(RUN_DIR),
        }
        result = {
            'ok': True,
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'extension_id': extension_id,
            'browser': 'Chrome/158.0.8127.88',
            'browser_path': str(BROWSER),
            'checks': checks,
            'artifacts': artifacts,
            'receipt': str(RUN_DIR / 'receipt.json'),
            'console': str(RUN_DIR / 'console.json'),
            'trace': str(RUN_DIR / 'trace.json'),
            'elapsed_ms': round((time.perf_counter() - started) * 1000, 3),
            'loadavg': list(os.getloadavg()),
            'provenance': provenance,
        }
        (RUN_DIR / 'runtime-receipt.json').write_text(json.dumps(result, indent=1))
        print(json.dumps({'ok': True, 'run_dir': str(RUN_DIR), 'checks': len(checks), 'elapsed_ms': result['elapsed_ms']}, indent=1))
    except Exception as error:
        failure_provenance = None
        try:
            failure_provenance = {
                'schema_version': 1,
                'state_machine_version': 'EX01-EX27,EX28,EX38',
                'mode': 'headful' if HEADFUL else 'headless',
                'host': host_fingerprint(),
                'extension': extension_provenance(extension_id) if 'extension_id' in locals() else None,
                'code': code_provenance(),
                'scripts': script_provenance(),
                'command': {'argv': sys.argv, 'cwd': os.getcwd()},
            }
        except Exception:
            failure_provenance = None
        failure = {'ok': False, 'error': f'{type(error).__name__}: {error}', 'checks': checks, 'loadavg': list(os.getloadavg()), 'provenance': failure_provenance}
        if 'workspace' in locals():
            try:
                failure['ui_text'] = await workspace.evaluate('document.body.innerText')
                failure['session_storage'] = await workspace.evaluate('chrome.storage.session.get(null)')
            except Exception as capture_error:
                failure['capture_error'] = str(capture_error)
        journal = broker_data / 'events.jsonl'
        if journal.exists():
            shutil.copy(journal, RUN_DIR / 'broker-events.jsonl')
        (RUN_DIR / 'runtime-receipt.json').write_text(json.dumps(failure, indent=1))
        print(json.dumps(failure, indent=1))
        raise
    finally:
        try:
            if 'tracing' in locals() and tracing:
                pass
        except Exception:
            pass
        if browser_process.poll() is None:
            stop_process(browser_process)
        if broker_process is not None:
            stop_process(broker_process)
        fixture.stop()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    asyncio.run(main())
