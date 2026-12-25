"""Headless runtime verification for the full workspace shell and broker features."""
import asyncio
import base64
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse
from pathlib import Path

from extension_runtime import (
    BROWSER,
    CHROME_NO_SANDBOX,
    DIST,
    HEADFUL,
    Quartz,
    ROOT,
    WORKTREE,
    CDP,
    FixtureServer,
    connect_target,
    keychain_dialog_windows,
    free_port,
    artifact_manifest,
    browser_provenance,
    code_provenance,
    extension_provenance,
    host_fingerprint,
    process_tree,
    script_provenance,
    sha256_bytes,
    stop_process,
    wait_targets,
    window_snapshot,
)

OUT = ROOT / 'local_docs/verification/extension-workspace'
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RUN_DIR = OUT / STAMP
RUN_DIR.mkdir(parents=True, exist_ok=True)


def git(repo, *args):
    return subprocess.run(['git', *args], cwd=repo, text=True, capture_output=True, check=True)


def make_repo(path):
    path.mkdir(parents=True)
    git(path, 'init')
    git(path, 'config', 'user.email', 'runtime@example.invalid')
    git(path, 'config', 'user.name', 'Runtime Test')
    (path / 'README.md').write_text('# Runtime fixture\n')
    git(path, 'add', 'README.md')
    git(path, 'commit', '-m', 'initial')


def write_harness_fixtures(home: Path) -> Path:
    binary_dir = home / '.local' / 'bin'
    binary_dir.mkdir(parents=True, exist_ok=True)
    argv_log = home / 'codex-argv.json'
    codex = binary_dir / 'codex'
    codex.write_text(f"""#!{sys.executable}
import json
import sys
import time
from pathlib import Path

Path({str(argv_log)!r}).write_text(json.dumps(sys.argv))


def emit(value):
    print(json.dumps(value), flush=True)


emit({{"type": "thread.started", "thread_id": "runtime-codex"}})
if "parallel-workers" in sys.argv[-1]:
    emit({{"type": "item.started", "item": {{
        "id": "runtime-worker-tax", "type": "collab_tool_call", "tool": "spawn_agent", "status": "in_progress",
        "receiver_thread_ids": ["worker-tax"],
        "receiver_agents": [{{"thread_id": "worker-tax", "agent_nickname": "tax-rules"}}],
        "prompt": "Fix ACME-412 regional tax", "model": "gpt-5.6-luna",
        "agents_states": {{"worker-tax": "pending_init"}}
    }}}})
    time.sleep(0.1)
    emit({{"type": "item.completed", "item": {{
        "id": "runtime-worker-tax", "type": "collab_tool_call", "tool": "spawn_agent", "status": "completed",
        "receiver_thread_ids": ["worker-tax"],
        "receiver_agents": [{{"thread_id": "worker-tax", "agent_nickname": "tax-rules"}}],
        "prompt": "Fix ACME-412 regional tax", "model": "gpt-5.6-luna",
        "agents_states": {{"worker-tax": {{"status": "running", "message": "Inspecting checkout tax rules"}}}}
    }}}})
    emit({{"type": "item.completed", "item": {{
        "id": "runtime-worker-promo", "type": "collab_tool_call", "tool": "spawn_agent", "status": "completed",
        "receiver_thread_ids": ["worker-promo"],
        "receiver_agents": [{{"thread_id": "worker-promo", "agent_nickname": "promo-tests"}}],
        "prompt": "Add regression tests for EU promo codes", "model": "gpt-5.6-luna",
        "agents_states": {{"worker-promo": {{"status": "running", "message": "Writing regression tests"}}}}
    }}}})
    emit({{"type": "item.completed", "item": {{
        "id": "runtime-workers-wait", "type": "collab_tool_call", "tool": "wait", "status": "completed",
        "receiver_thread_ids": ["worker-tax", "worker-promo"],
        "agents_states": {{
            "worker-tax": {{"status": "completed", "message": "Done. Sent the result to the coordinator."}},
            "worker-promo": {{"status": "running", "message": "Running promo regression tests"}}
        }}
    }}}})
emit({{"type": "item.started", "item": {{"id": "runtime-cmd", "type": "command_execution", "command": "printf runtime-safe"}}}})
time.sleep(0.1)
emit({{"type": "item.completed", "item": {{"id": "runtime-cmd", "type": "command_execution", "command": "printf runtime-safe", "exit_code": 0, "aggregated_output": "runtime-safe"}}}})
emit({{"type": "item.completed", "item": {{"id": "runtime-msg-1", "type": "agent_message", "text": "Codex fixture"}}}})
time.sleep(0.1)
emit({{"type": "item.completed", "item": {{"id": "runtime-msg-2", "type": "agent_message", "text": " finished."}}}})
if "parallel-workers" in sys.argv[-1]:
    time.sleep(8)
if "sleep-for-stop" in sys.argv[-1]:
    time.sleep(30)
if "large-reply" in sys.argv[-1]:
    emit({{"type": "item.completed", "item": {{"id": "runtime-msg-large", "type": "agent_message", "text": "x" * 140000}}}})
emit({{"type": "turn.completed", "usage": {{"input_tokens": 11, "output_tokens": 7}}}})
""")
    codex.chmod(0o755)
    claude = binary_dir / 'claude'
    claude.write_text(f"""#!{sys.executable}
import json
import sys

print(json.dumps({{"type": "system", "subtype": "init", "session_id": "runtime-claude"}}), flush=True)
print(json.dumps({{"type": "result", "subtype": "success", "result": "Claude fixture " + sys.argv[-1], "usage": {{"input_tokens": 1, "output_tokens": 1}}}}), flush=True)
""")
    claude.chmod(0o755)
    (home / '.claude').mkdir(parents=True, exist_ok=True)
    (home / '.claude' / 'settings.json').write_text(json.dumps({'model': 'opus'}))
    return argv_log


def start_broker(port, data_dir, extension_id, skill_roots, provider_config=None, import_home=None, harness_home=None):
    ready = data_dir / 'ready.json'
    if ready.exists():
        ready.unlink()
    broker_python = os.environ.get('OPENBROWSER_BROKER_PYTHON', '')
    command = [broker_python, '-m', 'openbrowser.broker.cli'] if broker_python else ['uv', 'run', 'python', '-m', 'openbrowser.broker.cli']
    command += [
        '--host', '127.0.0.1', '--port', str(port),
        '--data-dir', str(data_dir), '--extension-id', extension_id,
        '--ready-file', str(ready),
    ]
    for root in skill_roots:
        command += ['--skill-target-root', str(root)]
    if provider_config:
        command += ['--provider-config', str(provider_config)]
    if harness_home is not None:
        command += ['--harness-home', str(harness_home)]
    env = os.environ.copy()
    env['OPENBROWSER_HEADLESS'] = 'true'
    env['OPENBROWSER_BROKER_SECRET_BACKEND'] = 'file'
    env['OPENBROWSER_BROKER_AUTO_IMPORT'] = '0'
    if import_home is not None:
        env['OPENBROWSER_BROKER_IMPORT_HOME'] = str(import_home)
    if harness_home is not None:
        env['OPENBROWSER_BROKER_HARNESS_SEARCH_PATH'] = str(harness_home / '.local' / 'bin')
    log = (RUN_DIR / f'broker-{port}.log').open('w')
    process = subprocess.Popen(command, cwd=WORKTREE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not ready.exists():
        time.sleep(0.05)
    if not ready.exists():
        raise TimeoutError('broker ready')
    return process, json.loads(ready.read_text())


async def broker_rpc(port, extension_id, pairing, method, payload=None):
    import websockets
    url = f'ws://127.0.0.1:{port}'
    async with websockets.connect(url, max_size=64 * 1024 * 1024, additional_headers={'Origin': f'chrome-extension://{extension_id}'}) as ws:
        await ws.send(json.dumps({'v': 1, 'type': 'pair', 'id': 'pair-1', 'payload': {'secret': pairing}}))
        paired = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        if paired.get('type') != 'pair.ok':
            raise RuntimeError(f'pair failed: {paired}')
        request_id = f'rpc-{method}'
        await ws.send(json.dumps({'v': 1, 'type': method, 'id': request_id, 'payload': payload or {}}))
        while True:
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            if message.get('id') == request_id:
                if message.get('type', '').endswith('.error'):
                    raise RuntimeError(f'{method}: {message}')
                return message.get('payload', {})


async def wait_for_run_rpc(broker_port, extension_id, pairing, run_id, timeout=30):
    import websockets

    deadline = time.monotonic() + timeout
    last = None
    async with websockets.connect(
        f'ws://127.0.0.1:{broker_port}',
        max_size=64 * 1024 * 1024,
        additional_headers={'Origin': f'chrome-extension://{extension_id}'},
    ) as ws:
        await ws.send(json.dumps({'v': 1, 'type': 'pair', 'id': 'pair-1', 'payload': {'secret': pairing}}))
        paired = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        if paired.get('type') != 'pair.ok':
            raise RuntimeError(f'pair failed: {paired}')
        attempt = 0
        while time.monotonic() < deadline:
            request_id = f'run-get-{attempt}'
            await ws.send(json.dumps({'v': 1, 'type': 'run.get', 'id': request_id, 'payload': {'run_id': run_id}}))
            while True:
                message = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
                if message.get('id') == request_id:
                    if message.get('type', '').endswith('.error'):
                        raise RuntimeError(f'run.get: {message}')
                    last = message.get('payload', {}).get('run', {})
                    break
            if last.get('status') in ('completed', 'failed', 'stopped'):
                return last
            attempt += 1
            await asyncio.sleep(0.05)
    raise TimeoutError(f'run {run_id} did not finalize: {last}')


async def bring_workspace_front(page):
    """Activate the extension tab so visibility-paused UI timers, such as Sonner toasts, can resume."""
    state = await page.evaluate("""(async () => {
      const current = await chrome.tabs.getCurrent();
      if (current && typeof current.id === 'number') await chrome.tabs.update(current.id, { active: true });
      return {tabId: current ? current.id : null, hidden: document.hidden, visibility: document.visibilityState};
    })()""")
    await page.wait_for("document.visibilityState === 'visible'", timeout=10, description='workspace tab visible')
    return state


async def click_text(page, text, tag='button'):
    await page.evaluate(f"""(() => {{
      const el = [...document.querySelectorAll({json.dumps(tag)})].find((item) => item.textContent.trim().includes({json.dumps(text)}));
      if (!el) throw new Error('missing element ' + {json.dumps(text)});
      el.click();
      return true;
    }})()""")


async def click_hittable(page, selector, attempts=50):
    """Click with a real hit test so a moving or covered target cannot be missed silently."""
    last = None
    for _ in range(attempts):
        probe = await page.evaluate(f"""((async () => {{
          const el = document.querySelector({json.dumps(selector)});
          if (!el) return {{ok: false, reason: 'missing'}};
          el.scrollIntoView({{block: 'center', inline: 'center'}});
          await Promise.race([new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))), new Promise((resolve) => setTimeout(resolve, 40))]);
          const r = el.getBoundingClientRect();
          const x = r.x + r.width / 2;
          const y = r.y + r.height / 2;
          const hit = document.elementFromPoint(x, y);
          return {{ok: hit === el || (hit !== null && el.contains(hit)), x, y, width: r.width, height: r.height, hit: hit ? hit.tagName + '.' + String(hit.className) : null}};
        }})())""")
        last = probe
        if probe and probe.get('ok'):
            x, y = probe['x'], probe['y']
            await page.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': x, 'y': y})
            await page.call('Input.dispatchMouseEvent', {'type': 'mousePressed', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1})
            await asyncio.sleep(0.02)
            await page.call('Input.dispatchMouseEvent', {'type': 'mouseReleased', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1})
            return probe
        await asyncio.sleep(0.1)
    raise TimeoutError(f'click target not hittable: {selector}: {last}')


async def visible_count(page, selector):
    return await page.evaluate(f"""(() => [...document.querySelectorAll({json.dumps(selector)})].filter((el) => {{
      const style = getComputedStyle(el);
      const rect = el.getBoundingClientRect();
      return style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
    }}).length)()""")


async def attach_tab_debugger(page, tab_id):
    return await page.evaluate(f"""(async () => {{
      const tab = await chrome.tabs.get({int(tab_id)});
      const response = await chrome.runtime.sendMessage({{
        type: 'debugger.attach',
        tabId: tab.id,
        windowId: tab.windowId,
        origin: new URL(tab.url).origin,
        documentId: tab.documentId ?? null,
        url: tab.url,
        consent: true,
      }});
      return {{ tab, response }};
    }})()""")


async def refresh_inspector_tabs(page):
    await page.evaluate("""(() => {
      const button = [...document.querySelectorAll('.inspector-actions button')].find((item) => item.textContent.includes('Refresh'));
      if (!button) throw new Error('inspector refresh button not found');
      button.click();
      return true;
    })()""")
    await asyncio.sleep(0.2)


async def wait_for_debugger_attachment(sw, tab_id, attached, timeout=10):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        targets = await sw.evaluate('chrome.debugger.getTargets()')
        last = targets
        current = any(target.get('tabId') == int(tab_id) and target.get('attached') for target in targets)
        if current is attached:
            return targets
        await asyncio.sleep(0.1)
    raise TimeoutError(f'debugger attachment={attached}: {last}')


async def main():
    fixture = FixtureServer()
    fixture.start()
    fixture_url = f'http://127.0.0.1:{fixture.port}/fixture'
    cross_origin_fixture = FixtureServer()
    cross_origin_fixture.start()
    work = Path(tempfile.mkdtemp(prefix='openbrowser-workspace-runtime-', dir='/tmp'))
    repo = work / 'runtime-repo'
    make_repo(repo)
    skill_roots = [work / 'codex' / 'skills', work / 'agents' / 'skills', work / 'claude' / 'skills']
    for root in skill_roots:
        root.parent.mkdir(parents=True, exist_ok=True)
    profile = work / 'profile'
    profile.mkdir()
    browser_log = RUN_DIR / 'browser.log'
    baseline_keychain_dialogs = keychain_dialog_windows()
    env = os.environ.copy()
    env.update({'OPENBROWSER_HEADLESS': 'true', 'HOME': str(work / 'home'), 'XDG_CONFIG_HOME': str(work / 'xdg')})
    (work / 'home').mkdir()
    codex_argv_log = write_harness_fixtures(work / 'home')
    import_secret = 'sk-runtimeimportsecret123456'
    codex_sessions = work / 'home' / '.codex' / 'sessions' / '2026' / '01' / '01'
    codex_sessions.mkdir(parents=True)
    codex_records = [
        {'timestamp': '2026-01-01T00:00:00Z', 'type': 'session_meta', 'payload': {'session_id': 'runtime-codex', 'cwd': str(repo), 'timestamp': '2026-01-01T00:00:00Z', 'git': {'branch': 'main'}}},
        {'timestamp': '2026-01-01T00:00:01Z', 'type': 'response_item', 'payload': {'type': 'message', 'id': 'runtime-m1', 'role': 'user', 'content': [{'type': 'input_text', 'text': f'Imported runtime question {import_secret}'}]}},
        {'timestamp': '2026-01-01T00:00:02Z', 'type': 'response_item', 'payload': {'type': 'message', 'id': 'runtime-m2', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': f'Imported runtime answer {import_secret}'}]}},
    ]
    (codex_sessions / 'rollout-runtime.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in codex_records))
    (work / 'home' / '.codex' / 'config.toml').write_text(f'model = "gpt-5"\n[mcp_servers.runtime]\ncommand = "npx"\n[mcp_servers.runtime.env]\nAPI_KEY = "{import_secret}"\n')
    claude_sessions = work / 'home' / '.claude' / 'projects' / '-tmp-runtime'
    claude_sessions.mkdir(parents=True)
    claude_records = [
        {'type': 'user', 'sessionId': 'runtime-claude', 'cwd': str(repo), 'gitBranch': 'main', 'uuid': 'runtime-u1', 'timestamp': '2026-01-02T00:00:00Z', 'message': {'role': 'user', 'content': [{'type': 'text', 'text': 'Claude imported question'}]}},
        {'type': 'assistant', 'sessionId': 'runtime-claude', 'cwd': str(repo), 'uuid': 'runtime-a1', 'timestamp': '2026-01-02T00:00:01Z', 'message': {'role': 'assistant', 'model': 'claude-runtime', 'content': [{'type': 'text', 'text': 'Claude imported answer'}]}},
    ]
    (claude_sessions / 'runtime-claude.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in claude_records))
    (work / 'home' / '.claude.json').write_text(json.dumps({'mcpServers': {'runtime': {'command': 'run', 'env': {'TOKEN': import_secret}}}}))
    (work / 'home' / '.gemini' / 'config').mkdir(parents=True)
    (work / 'home' / '.gemini' / 'config' / 'mcp_config.json').write_text(json.dumps({'mcpServers': {'remote': {'serverUrl': 'https://example.com/mcp?api_key=secret'}}}))
    (work / 'home' / '.gemini' / 'antigravity-cli' / 'cache').mkdir(parents=True)
    (work / 'home' / '.gemini' / 'antigravity-cli' / 'cache' / 'last_conversations.json').write_text(json.dumps({str(repo): 'runtime-conversation'}))
    (work / 'home' / '.gemini' / 'antigravity-cli' / 'projects.json').write_text(json.dumps({str(repo): 'runtime-project'}))
    (work / 'home' / '.gemini' / 'antigravity-cli' / 'cache' / 'conversation_metadata.json').write_text(json.dumps({'conversations': {'runtime-antigravity': {'summary': {'Title': 'Antigravity runtime task', 'ProjectID': 'runtime-project'}}}}))
    antigravity_transcript = work / 'home' / '.gemini' / 'antigravity-cli' / 'brain' / 'runtime-antigravity' / '.system_generated' / 'logs' / 'transcript_full.jsonl'
    antigravity_transcript.parent.mkdir(parents=True)
    antigravity_transcript.write_text(''.join(json.dumps(record) + '\n' for record in [
        {'step_index': 0, 'source': 'USER_EXPLICIT', 'type': 'USER_INPUT', 'content': '<USER_REQUEST>Antigravity runtime question</USER_REQUEST>', 'created_at': '2026-01-03T00:00:00Z'},
        {'step_index': 1, 'source': 'MODEL', 'type': 'PLANNER_RESPONSE', 'content': 'Antigravity runtime answer', 'created_at': '2026-01-03T00:00:01Z'},
    ]))
    cursor_transcript = work / 'home' / '.cursor' / 'projects' / '-tmp-runtime' / 'agent-transcripts' / 'runtime-cursor' / 'runtime-cursor.jsonl'
    cursor_transcript.parent.mkdir(parents=True)
    cursor_transcript.write_text(''.join(json.dumps(record) + '\n' for record in [
        {'role': 'user', 'timestamp': '2026-01-04T00:00:00Z', 'message': {'content': [{'type': 'text', 'text': 'Cursor runtime question'}]}},
        {'role': 'assistant', 'timestamp': '2026-01-04T00:00:01Z', 'message': {'content': [{'type': 'text', 'text': 'Cursor runtime answer'}]}},
    ]))
    cursor_chat = work / 'home' / '.cursor' / 'chats' / 'workspace-hash' / 'runtime-cursor'
    cursor_chat.mkdir(parents=True)
    (cursor_chat / 'meta.json').write_text(json.dumps({'title': 'Cursor runtime task', 'cwd': str(repo), 'createdAtMs': 1767484800000, 'updatedAtMs': 1767484801000}))
    opencode_dir = work / 'home' / '.local' / 'share' / 'opencode'
    opencode_dir.mkdir(parents=True)
    opencode = sqlite3.connect(opencode_dir / 'opencode.db')
    opencode.executescript('''
        CREATE TABLE session (id text PRIMARY KEY, project_id text, parent_id text, slug text, directory text, path text, title text, version text, model text, time_created integer, time_updated integer, time_archived integer);
        CREATE TABLE message (id text PRIMARY KEY, session_id text, time_created integer, time_updated integer, data text);
        CREATE TABLE part (id text PRIMARY KEY, message_id text, session_id text, time_created integer, time_updated integer, data text);
        CREATE TABLE session_message (id text PRIMARY KEY, session_id text, type text, seq integer, time_created integer, time_updated integer, data text);
        CREATE TABLE account (id text PRIMARY KEY, email text, access_token text, refresh_token text);
        CREATE TABLE credential (id text PRIMARY KEY, value text);
    ''')
    opencode.execute('INSERT INTO session VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', ('runtime-opencode', 'global', None, 'runtime-opencode', str(repo), str(repo), 'OpenCode runtime task', '1.0.0', json.dumps({'id': 'claude-sonnet-4-5', 'providerID': 'anthropic'}), 1797760000000, 1797760001000, None))
    opencode.execute('INSERT INTO message VALUES (?,?,?,?,?)', ('runtime-oc-m1', 'runtime-opencode', 1797760000001, 1797760000001, json.dumps({'role': 'user', 'time': {'created': 1797760000001}})))
    opencode.execute('INSERT INTO part VALUES (?,?,?,?,?,?)', ('runtime-oc-p1', 'runtime-oc-m1', 'runtime-opencode', 1797760000001, 1797760000001, json.dumps({'type': 'text', 'text': 'OpenCode runtime question'})))
    opencode.execute('INSERT INTO message VALUES (?,?,?,?,?)', ('runtime-oc-m2', 'runtime-opencode', 1797760000002, 1797760000002, json.dumps({'role': 'assistant', 'time': {'created': 1797760000002}})))
    opencode.execute('INSERT INTO part VALUES (?,?,?,?,?,?)', ('runtime-oc-p2', 'runtime-oc-m2', 'runtime-opencode', 1797760000002, 1797760000002, json.dumps({'type': 'text', 'text': 'OpenCode runtime answer'})))
    opencode.execute('INSERT INTO account VALUES (?,?,?,?)', ('runtime-account', 'private@example.com', import_secret, import_secret))
    opencode.execute('INSERT INTO credential VALUES (?,?)', ('runtime-credential', import_secret))
    opencode.commit()
    opencode.execute('INSERT INTO session VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', ('runtime-opencode-projection', 'global', None, 'runtime-projection', str(repo), str(repo), 'New session - 2026-12-20T00:00:00.000Z', '1.0.0', json.dumps({'id': 'gpt-5', 'providerID': 'openai'}), 1797760002000, 1797760002000, None))
    opencode.execute('INSERT INTO session_message VALUES (?,?,?,?,?,?,?)', ('runtime-oc-sm1', 'runtime-opencode-projection', 'user', 1, 1797760002001, 1797760002001, json.dumps({'time': {'created': 1797760002001}, 'text': 'OpenCode projection question'})))
    opencode.execute('INSERT INTO session_message VALUES (?,?,?,?,?,?,?)', ('runtime-oc-sm2', 'runtime-opencode-projection', 'assistant', 2, 1797760002002, 1797760002002, json.dumps({'time': {'created': 1797760002002}, 'content': [], 'finish': 'error'})))
    opencode.commit()
    opencode.close()
    browser_args = [str(BROWSER)]
    if not HEADFUL:
        browser_args.append('--headless=new')
    if CHROME_NO_SANDBOX:
        browser_args.append('--no-sandbox')
    if sys.platform == 'darwin':
        browser_args.append('--use-mock-keychain')
    browser_args += [
        '--password-store=basic', '--remote-debugging-port=0', f'--user-data-dir={profile}',
        '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
        '--disable-component-update', '--window-size=1440,1000', 'about:blank',
    ]
    browser = subprocess.Popen(browser_args, stdout=browser_log.open('w'), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    broker = None
    checks = []
    console_events = []
    extension_id = None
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
            await asyncio.sleep(0.05)
        port = int(lines[0])
        browser_cdp = await connect_target(f'ws://127.0.0.1:{port}{lines[1]}')
        loaded = await browser_cdp.call('Extensions.loadUnpacked', {'path': str(DIST)})
        extension_id = loaded['id']
        check('extension_loaded', True, extension_id)
        sw_target = await wait_targets(port, lambda ts: next((t for t in ts if t.get('type') == 'service_worker' and t.get('url') == f'chrome-extension://{extension_id}/background.js'), None))
        sw = await connect_target(sw_target['webSocketDebuggerUrl'])
        await sw.call('Runtime.enable')
        fixture_target = await browser_cdp.call('Target.createTarget', {'url': f'http://127.0.0.1:{fixture.port}/fixture', 'forTab': True})
        broker_port = free_port()
        broker_data = work / 'broker-data'
        broker_data.mkdir()
        (broker_data / 'projects.json').write_text(json.dumps([str(repo)]))
        provider_config = work / 'providers.json'
        oauth_config = {
            'client_id': 'runtime-client',
            'authorization_endpoint': f'http://127.0.0.1:{fixture.port}/authorize',
            'token_endpoint': f'http://127.0.0.1:{fixture.port}/token',
            'redirect_uri': f'https://{extension_id}.chromiumapp.org/oauth/callback',
            'scopes': ['openid'],
        }
        provider_config.write_text(json.dumps({
            'google': {'validation_url': f'http://127.0.0.1:{fixture.port}/models', 'oauth': oauth_config},
            'openai': {'validation_url': f'http://127.0.0.1:{fixture.port}/models', 'oauth': oauth_config},
            'anthropic': {'validation_url': f'http://127.0.0.1:{fixture.port}/models', 'oauth': oauth_config},
        }))
        broker, broker_info = start_broker(broker_port, broker_data, extension_id, skill_roots, provider_config, import_home=work / 'home', harness_home=work / 'home')
        check('broker_started', True, broker_info)
        await browser_cdp.call('Extensions.triggerAction', {'id': extension_id, 'targetId': fixture_target['targetId']})
        workspace_target = await wait_targets(port, lambda ts: next((t for t in ts if t.get('url') == f'chrome-extension://{extension_id}/workspace.html'), None))
        page = await connect_target(workspace_target['webSocketDebuggerUrl'])
        await page.call('Page.enable')
        await page.call('Runtime.enable')
        await page.call('Log.enable')
        await page.call('Accessibility.enable')
        await page.wait_for("document.querySelector('[data-testid=broker-url]') !== null", description='workspace')
        await asyncio.sleep(0.75)
        await page.set_input('[data-testid=broker-url]', f'ws://127.0.0.1:{broker_port}')
        pairing = (broker_data / 'pairing-secret').read_text().strip()
        await page.set_input('[data-testid=pairing-code]', pairing)
        await page.wait_for("document.querySelector('[data-testid=connect-button]')?.disabled === false", description='connect form ready')
        await page.click('[data-testid=connect-button]')
        await page.wait_for("document.querySelectorAll('[data-testid=harness-select] option').length >= 2", description='connected')
        check('workspace_connected', True)
        await page.wait_for(
            "document.querySelector('.ide-shell')?.getAttribute('data-wasm-engine') === 'openbrowser-wasm-rust'",
            timeout=15,
            description='Rust WASM core loaded in MV3',
        )
        check('rust_wasm_core_loaded_in_chrome_mv3', True, 'openbrowser-wasm-rust')
        connection_status = await page.evaluate("document.querySelector('[data-testid=connection-status]')?.getAttribute('data-status')")
        check('connection_status_oracle', connection_status == 'connected', connection_status)
        check('token_usage_unavailable_disclosed', 'Tokens: unavailable' in await page.evaluate('document.body.innerText'))

        # Parity modal surfaces (T3-GAP-01/04): SettingsModal and ProjectSourceSheet open and close cleanly via Escape.
        await page.click('[data-testid=topbar-settings-modal]')
        await page.wait_for("document.querySelector('[data-testid=settings-modal]') !== null", description='settings modal')
        await page.click('[data-testid=settings-section-voice]')
        voice_na = await page.evaluate("document.querySelector('[data-testid=settings-voice-na]')?.textContent || ''")
        check('parity_settings_modal_voice_na', 'no microphone permission' in voice_na.lower(), voice_na[:100])
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'Escape', 'code': 'Escape'})
        await page.wait_for("document.querySelector('[data-testid=settings-modal]') === null", description='settings modal closed')

        await page.click('[data-testid=topbar-add-project]')
        await page.wait_for("document.querySelector('[data-testid=project-source-sheet]') !== null", description='project source sheet')
        source_text = await page.evaluate("document.querySelector('[data-testid=project-source-sheet]')?.textContent || ''")
        check('parity_project_source_sheet_complete', all(k in source_text for k in ('New project', 'Local folder', 'Git URL', 'GitHub repository', 'Setup Required')), source_text[:140])
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'Escape', 'code': 'Escape'})
        await page.wait_for("document.querySelector('[data-testid=project-source-sheet]') === null", description='project source sheet closed')

        # First-run checklist is visible, dismissible, and does not block the workspace.
        await page.wait_for("document.querySelector('[data-testid=onboarding]') !== null", description='onboarding')
        check('onboarding_visible', True)
        await page.click('[aria-label="Dismiss setup checklist"]')
        await page.wait_for("document.querySelector('[data-testid=onboarding]') === null", description='onboarding dismissed')
        check('onboarding_dismissible', True)

        # The shell owns global keyboard behavior. One Ctrl+K has one visible effect.
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'modifiers': 2, 'key': 'k', 'code': 'KeyK'})
        await page.wait_for("document.querySelectorAll('.command-dialog').length === 1", description='single command palette')
        await asyncio.sleep(0.15)
        palette_state = await page.evaluate("({dialogs: document.querySelectorAll('.command-dialog').length, inputs: document.querySelectorAll('.command-dialog [cmdk-input]').length})")
        check('command_palette_single_instance', palette_state['dialogs'] == 1, palette_state)
        check('command_palette_single_side_effect', palette_state['dialogs'] == 1 and palette_state['inputs'] == 1, palette_state)
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'Escape', 'code': 'Escape'})
        await page.wait_for("document.querySelector('.command-dialog') === null", description='command palette closed')

        ui_reduction_js = r"""(() => {
          const visible = (el) => {
            const style = getComputedStyle(el);
            const rect = el.getBoundingClientRect();
            return style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
          };
          const directText = (el) => [...el.childNodes].filter((node) => node.nodeType === 3).map((node) => node.textContent).join(' ').trim();
          const uppercase = [...document.querySelectorAll('body *')].filter(visible).filter((el) => directText(el) && getComputedStyle(el).textTransform === 'uppercase').map(directText).slice(0, 20);
          const eyebrows = [...document.querySelectorAll('.eyebrow')].filter(visible).length;
          const separators = document.body.innerText.includes(' · ');
          const metadataBadges = [...document.querySelectorAll('.badge-neutral, .badge-accent, .badge .status-text')].filter(visible).length;
          const labelText = [...document.querySelectorAll('button, label, h1, h2, h3, [role="tab"], .rail-button, .group-heading, .statusbar, .field, .card-header, .view-header, .thread-list-header, .auth-tabs button')]
            .filter(visible)
            .filter((el) => !el.closest('pre, code, .receipt, .receipt-inline, .log, .timeline, .machine-text, .editor, .diff-view'))
            .map((el) => el.textContent.trim());
          const titles = [...document.querySelectorAll('[title]')].filter(visible).map((el) => el.getAttribute('title') || '');
          const jargon = [...labelText, ...titles].filter((text) => /\b(broker|pty|rpc|cdp)\b/i.test(text));
          return { uppercase, eyebrows, separators, metadataBadges, jargon };
        })()"""
        ui_snapshots = {}
        primary_counts = {}
        for view_id, label in (
            ('home', 'Home'),
            ('threads', 'Threads and Tasks'),
            ('projects', 'Workspaces and Projects'),
            ('automations', 'Automations and Bots'),
            ('connectors', 'Connectors'),
            ('skills', 'Skills, Extensions, Plugins'),
            ('imports', 'Imports'),
            ('search', 'Search'),
            ('settings', 'Settings'),
        ):
            await page.evaluate(f"document.querySelector('[aria-label=\"{label}\"]').click()")
            await asyncio.sleep(0.2)
            primary_counts[view_id] = await visible_count(page, '.button-primary')
            check(f'one_primary_{view_id}', primary_counts[view_id] <= 1, primary_counts[view_id])
            ui_snapshots[view_id] = await page.evaluate(ui_reduction_js)
        await page.evaluate("document.querySelector('[aria-label=\"Home\"]').click()")
        check('ui_no_eyebrows_or_all_caps', all(not snap['eyebrows'] and not snap['uppercase'] for snap in ui_snapshots.values()), {key: value for key, value in ui_snapshots.items() if value['eyebrows'] or value['uppercase']})
        check('ui_no_separator_dots', all(not snap['separators'] for snap in ui_snapshots.values()), {key: value for key, value in ui_snapshots.items() if value['separators']})
        check('ui_no_metadata_badges', all(not snap['metadataBadges'] for snap in ui_snapshots.values()), {key: value for key, value in ui_snapshots.items() if value['metadataBadges']})
        check('ui_no_codebase_jargon_in_labels', all(not snap['jargon'] for snap in ui_snapshots.values()), {key: value for key, value in ui_snapshots.items() if value['jargon']})

        default_harness = await page.evaluate("document.querySelector('[data-testid=harness-select]')?.value")
        native_auth = await page.evaluate("document.querySelector('[data-testid=native-harness-auth]')?.textContent || ''")
        check('default_local_harness_discovered', default_harness == 'codex', default_harness)
        check('native_harness_auth_disclosed', 'local Codex sign-in' in native_auth, native_auth)
        await page.set_select('[data-testid=harness-select]', 'openbrowser-code')
        await page.wait_for("document.querySelector('[data-testid=auth-api-key]') !== null", timeout=15, description='managed provider auth panel')

        # API key validation uses the configured provider endpoint and clears on demand.
        await page.click('[data-testid=auth-api-key]')
        await page.set_input('[data-testid=api-key-input]', 'sk-runtime-secret-value')
        await page.click('[data-testid=validate-api-key]')
        await page.wait_for("document.body.innerText.includes('API key: stored')", timeout=15, description='api key stored')
        check('api_key_validated_and_stored', True)
        await page.click('[data-testid=clear-api-key]')
        await page.wait_for("document.body.innerText.includes('API key: not stored')", timeout=15, description='api key cleared')
        check('api_key_cleared', True)

        permissions_before_oauth = await page.evaluate("(async () => await chrome.permissions.getAll())()")
        check(
            'chrome_permissions_least_privilege_before_oauth',
            sorted(permissions_before_oauth.get('permissions', [])) == ['debugger', 'nativeMessaging', 'sidePanel', 'storage', 'tabs']
            and permissions_before_oauth.get('origins', []) == [],
            permissions_before_oauth,
        )

        # Interactive chrome.identity OAuth path from the real extension page.
        await bring_workspace_front(page)
        await page.click('[data-testid=auth-oauth]')
        await page.wait_for("document.querySelector('[data-testid=oauth-signin]') !== null && document.querySelector('[data-testid=oauth-signin]')?.disabled === false", timeout=15, description='oauth sign-in button')
        ui_authorize_before = len([item for item in fixture.httpd.gets if item['path'] == '/authorize'])
        ui_token_before = len([item for item in fixture.httpd.posts if item['path'] == '/token'])
        await page.click('[data-testid=oauth-signin]')
        await page.wait_for("document.body.innerText.includes('OAuth: connected')", timeout=30, description='oauth ui connected')
        ui_authorizations = [item for item in fixture.httpd.gets if item['path'] == '/authorize']
        ui_tokens = [item for item in fixture.httpd.posts if item['path'] == '/token']
        check('oauth_ui_authorization_started', len(ui_authorizations) > ui_authorize_before, {'requests': len(ui_authorizations)})
        ui_query = ui_authorizations[-1]['query'] if ui_authorizations else {}
        expected_redirect = f'https://{extension_id}.chromiumapp.org/oauth/callback'
        check(
            'oauth_ui_pkce_and_redirect',
            ui_query.get('code_challenge_method') == ['S256']
            and bool(ui_query.get('code_challenge'))
            and bool(ui_query.get('state'))
            and ui_query.get('redirect_uri') == [expected_redirect],
            {key: ui_query.get(key) for key in ('code_challenge_method', 'state', 'redirect_uri')},
        )
        ui_token_form = parse_qs(ui_tokens[-1]['body']) if len(ui_tokens) > ui_token_before else {}
        check(
            'oauth_ui_token_exchange_no_secret',
            ui_token_form.get('grant_type') == ['authorization_code']
            and bool(ui_token_form.get('code_verifier'))
            and 'client_secret' not in ui_token_form,
            sorted(ui_token_form),
        )
        ui_oauth_status = await broker_rpc(broker_port, extension_id, pairing, 'auth.status', {'provider': 'google'})
        ui_oauth_payload = ui_oauth_status.get('oauth', {})
        check('oauth_ui_connected_in_broker', ui_oauth_payload.get('authenticated') is True and ui_oauth_payload.get('method') == 'oauth', ui_oauth_payload)
        ui_leak = await page.evaluate("document.documentElement.outerHTML.includes('runtime-access-token') || document.documentElement.outerHTML.includes('runtime-refresh-token') || location.href.includes('runtime-access-token') || location.href.includes('runtime-refresh-token')")
        check('oauth_ui_tokens_absent_from_dom_and_url', ui_leak is False)
        await page.click('[data-testid=revoke-oauth]')
        await page.wait_for("document.body.innerText.includes('OAuth: not connected')", timeout=15, description='oauth ui revoked')
        check('oauth_ui_revoked', True)
        await bring_workspace_front(page)
        permissions_after_oauth = await page.evaluate("(async () => await chrome.permissions.getAll())()")
        check(
            'chrome_permissions_after_oauth_only_identity_added',
            sorted(permissions_after_oauth.get('permissions', [])) == ['debugger', 'identity', 'nativeMessaging', 'sidePanel', 'storage', 'tabs']
            and permissions_after_oauth.get('origins', []) == [],
            permissions_after_oauth,
        )

        # OAuth PKCE broker flow, including state replay rejection, refresh, and revoke.
        oauth_started = await broker_rpc(broker_port, extension_id, pairing, 'auth.oauth.start', {'provider': 'google'})
        authorization = urlparse(oauth_started['authorization_url'])
        auth_params = parse_qs(authorization.query)
        check('oauth_pkce_challenge_present', auth_params.get('code_challenge_method') == ['S256'] and bool(auth_params.get('code_challenge')), sorted(auth_params))
        callback = f"{oauth_started['redirect_uri']}?code=runtime-code&state={oauth_started['state']}"
        oauth_status = await broker_rpc(broker_port, extension_id, pairing, 'auth.oauth.complete', {'provider': 'google', 'callback_url': callback})
        check('oauth_code_exchange_authenticated', oauth_status.get('authenticated') is True, oauth_status)
        replay_rejected = False
        try:
            await broker_rpc(broker_port, extension_id, pairing, 'auth.oauth.complete', {'provider': 'google', 'callback_url': callback})
        except RuntimeError:
            replay_rejected = True
        check('oauth_state_replay_rejected', replay_rejected)
        refreshed = await broker_rpc(broker_port, extension_id, pairing, 'auth.oauth.refresh', {'provider': 'google'})
        check('oauth_refresh_authenticated', refreshed.get('authenticated') is True and refreshed.get('has_refresh_token') is True, refreshed)
        revoked = await broker_rpc(broker_port, extension_id, pairing, 'auth.oauth.revoke', {'provider': 'google'})
        check('oauth_revoked', revoked.get('authenticated') is False and revoked.get('revoked') is True, revoked)

        # Tab create and close stay within explicit scope.
        before_tabs = await page.evaluate("[...document.querySelectorAll('.tab-row')].map((row) => row.getAttribute('data-testid'))")
        await page.click('[data-testid=create-tab]')
        await page.wait_for(f"document.querySelectorAll('.tab-row').length > {len(before_tabs)}", description='tab created')
        after_tabs = await page.evaluate("[...document.querySelectorAll('.tab-row')].map((row) => row.getAttribute('data-testid'))")
        created = next(item for item in after_tabs if item not in before_tabs)
        created_id = created.replace('tab-row-', '')
        audited_url = fixture_url + '?token=runtime-tab-secret'
        await page.evaluate(f"chrome.tabs.update({created_id}, {{url: {json.dumps(audited_url)}}})")
        await page.wait_for(f"(async () => {{ const tab = await chrome.tabs.get({created_id}); return tab.status === 'complete' && tab.url === {json.dumps(audited_url)}; }})()", description='created tab on web origin')
        await page.click('[data-testid=refresh-tabs]')
        await page.wait_for(f"document.querySelector('[data-testid=scope-{created_id}]') !== null", description='created tab refreshed')
        tab_oracles = await page.evaluate("""({
          total: Number(document.querySelector('[data-testid=tab-list-total]')?.getAttribute('data-count')),
          rows: document.querySelectorAll('.tab-row').length,
          refresh: document.querySelector('[data-testid=refresh-tabs]') !== null
        })""")
        check('tab_list_oracles_present', tab_oracles['total'] == tab_oracles['rows'] and tab_oracles['refresh'], tab_oracles)
        await page.click(f'[data-testid=scope-{created_id}]')
        await page.wait_for(f"document.querySelector('[data-testid=close-{created_id}]')?.disabled === false", description='created tab in scope')
        await page.click('[data-testid=group-tabs]')
        await page.wait_for(f"chrome.tabs.get({created_id}).then((tab) => tab.groupId >= 0)", description='tab grouped')
        check('tab_grouped_within_scope', True)
        await page.evaluate('window.confirm = () => false')
        await page.click(f'[data-testid=close-{created_id}]')
        await asyncio.sleep(0.4)
        declined_tab_still_open = await page.evaluate(f"(async () => Boolean(await chrome.tabs.get({created_id})))()")
        check('tab_close_declined_keeps_tab', declined_tab_still_open is True)
        await page.evaluate('window.confirm = () => true')
        await page.click(f'[data-testid=close-{created_id}]')
        await page.wait_for(f"document.querySelector('[data-testid=tab-row-{created_id}]') === null", description='tab closed')
        check('tab_create_and_close_scoped', True)
        tab_audit_payload = await broker_rpc(broker_port, extension_id, pairing, 'audit.list', {'limit': 500})
        tab_audit_events = [
            event for event in tab_audit_payload.get('events', [])
            if event.get('event') in ('browser.tab.action_recorded', 'browser.tab.action_rejected')
        ]
        create_rows = [event['payload'] for event in tab_audit_events if event['payload'].get('intent') == 'open_url']
        group_rows = [event['payload'] for event in tab_audit_events if event['payload'].get('intent') == 'group_tabs']
        close_rows = [event['payload'] for event in tab_audit_events if event['payload'].get('intent') == 'close_tab']
        expected_origin = urlparse(fixture_url).scheme + '://' + urlparse(fixture_url).netloc
        serialized_tab_audits = json.dumps(tab_audit_events)
        check(
            'tab_action_broker_audit_rows',
            bool(create_rows)
            and bool(group_rows)
            and any(row.get('outcome') == 'ok' and row.get('approval') == 'user_confirmed' for row in close_rows)
            and any(row.get('outcome') == 'declined' and row.get('error_code') == 'user_declined' for row in close_rows)
            and all(row.get('browser_surface') == 'user_chrome' for row in create_rows + group_rows + close_rows)
            and all(row.get('undo') == 'unavailable_with_reason' for row in close_rows)
            and 'runtime-tab-secret' not in serialized_tab_audits
            and '/fixture' not in serialized_tab_audits
            and any(
                target.get('origin') == expected_origin
                for row in group_rows
                for target in row.get('targets', [])
            ),
            {
                'create': len(create_rows),
                'group': len(group_rows),
                'close': len(close_rows),
                'close_outcomes': [row.get('outcome') for row in close_rows],
            },
        )
        replay_now = int(time.time() * 1000)
        replay_tab = await page.evaluate(
            f"(async () => {{ const tab = await chrome.tabs.create({{url: {json.dumps(fixture_url)}, active: false}}); return {{tab_id: tab.id, window_id: tab.windowId}}; }})()"
        )
        replay_payload = {
            'operation_id': 'runtime-tab-audit-replay-001',
            'intent': 'reload_tab',
            'browser_surface': 'user_chrome',
            'origin': f'chrome-extension://{extension_id}',
            'targets': [{'tab_id': int(replay_tab['tab_id']), 'window_id': int(replay_tab['window_id']), 'origin': expected_origin}],
            'approval': 'user_confirmed',
            'command_source': {'kind': 'user_command', 'turn_id': None},
            'started_at_ms': replay_now - 5,
            'finished_at_ms': replay_now,
            'outcome': 'ok',
            'error_code': None,
            'undo': 'not_applicable',
        }
        replay_first = await broker_rpc(broker_port, extension_id, pairing, 'browser.tab.record', replay_payload)
        replay_second = await broker_rpc(broker_port, extension_id, pairing, 'browser.tab.record', replay_payload)
        replay_audit = await broker_rpc(broker_port, extension_id, pairing, 'audit.list', {'limit': 500})
        replay_rows = [
            event for event in replay_audit.get('events', [])
            if event.get('event') == 'browser.tab.action_recorded'
            and event.get('payload', {}).get('operation_id') == replay_payload['operation_id']
        ]
        check(
            'tab_action_duplicate_replay_single_row',
            replay_first.get('duplicate') is False
            and replay_second.get('duplicate') is True
            and len(replay_rows) == 1,
            {'first': replay_first.get('duplicate'), 'second': replay_second.get('duplicate'), 'rows': len(replay_rows)},
        )
        await page.evaluate(f"chrome.tabs.remove({int(replay_tab['tab_id'])})")

        # Grouping spans multiple windows: each window gets its own group.
        second_window = await page.evaluate(f"""(async () => {{
          const win = await chrome.windows.create({{url: {json.dumps(fixture_url)}, focused: false}});
          return {{windowId: win.id, tabId: win.tabs && win.tabs[0] ? win.tabs[0].id : null}};
        }})()""")
        await page.click('[data-testid=create-tab]')
        await page.wait_for(f"document.querySelectorAll('.tab-row').length > {len(after_tabs)}", description='second tab created')
        current_rows = await page.evaluate("[...document.querySelectorAll('.tab-row')].map((row) => row.getAttribute('data-testid'))")
        second_created = next(item for item in current_rows if item not in after_tabs and item != f"tab-row-{second_window['tabId']}")
        second_created_id = second_created.replace('tab-row-', '')
        await page.evaluate(f"chrome.tabs.update({second_created_id}, {{url: {json.dumps(fixture_url)}}})")
        await page.wait_for(f"(async () => {{ const tab = await chrome.tabs.get({second_created_id}); return tab.status === 'complete' && tab.url === {json.dumps(fixture_url)}; }})()", description='second created tab on web origin')
        await page.wait_for(f"(async () => {{ const tab = await chrome.tabs.get({second_window['tabId']}); return tab.status === 'complete' && tab.url === {json.dumps(fixture_url)}; }})()", description='second window tab on web origin')
        await page.click('[data-testid=refresh-tabs]')
        await page.wait_for(f"document.querySelector('[data-testid=tab-row-{second_window['tabId']}]') !== null", description='second window tab listed')
        await page.click(f"[data-testid=scope-{second_created_id}]")
        await page.click(f"[data-testid=scope-{second_window['tabId']}]")
        await page.wait_for(f"document.querySelector('[data-testid=close-{second_created_id}]')?.disabled === false && document.querySelector('[data-testid=close-{second_window['tabId']}]')?.disabled === false", description='both windows in scope')
        await page.click('[data-testid=group-tabs]')
        group_state = await page.wait_for(f"""(async () => {{
          const first = await chrome.tabs.get({second_created_id});
          const second = await chrome.tabs.get({second_window['tabId']});
          if (first.groupId < 0 || second.groupId < 0) return false;
          let firstGroupWindow = null;
          let secondGroupWindow = null;
          try {{ firstGroupWindow = (await chrome.tabGroups.get(first.groupId)).windowId; }} catch (error) {{}}
          try {{ secondGroupWindow = (await chrome.tabGroups.get(second.groupId)).windowId; }} catch (error) {{}}
          return {{firstGroup: first.groupId, secondGroup: second.groupId, firstWindow: first.windowId, secondWindow: second.windowId, firstGroupWindow, secondGroupWindow}};
        }})()""", description='both windows grouped')
        check('tab_groups_span_windows_separately', group_state['firstGroup'] != group_state['secondGroup'] and group_state['firstGroupWindow'] in (None, group_state['firstWindow']) and group_state['secondGroupWindow'] in (None, group_state['secondWindow']), group_state)
        await page.evaluate(f"chrome.windows.remove({second_window['windowId']})")
        await page.evaluate('window.confirm = () => true')
        await page.click(f'[data-testid=close-{second_created_id}]')
        await page.wait_for(f"document.querySelector('[data-testid=tab-row-{second_created_id}]') === null", description='second tab closed')

        # Thread create, real local harness switching, streaming run, stop, and pin.
        await page.evaluate("document.querySelector('[aria-label=\"Threads and Tasks\"]').click()")
        await click_text(page, 'New thread')
        await page.wait_for("document.querySelector('.thread-row') !== null", description='thread row')
        await page.evaluate("document.querySelector('.thread-row').click()")
        await page.wait_for("document.querySelector('#thread-composer') !== null", description='composer')
        thread_id = await page.evaluate("new URL(location.href).searchParams.get('thread')")
        harness_options = await page.evaluate("[...document.querySelector('[data-testid=thread-harness-select]').options].map((item) => item.value)")
        check('local_harnesses_discovered', 'codex' in harness_options and 'claude-code' in harness_options, harness_options)
        await page.set_select('[data-testid=thread-harness-select]', 'codex')
        await page.wait_for("document.querySelector('[data-testid=thread-harness-select]')?.value === 'codex' && [...document.querySelector('[data-testid=thread-model-select]').options].some((item) => item.value === 'gpt-5.6-luna')", timeout=15, description='codex catalog ready')
        codex_models = await page.evaluate("[...document.querySelector('[data-testid=thread-model-select]').options].map((item) => item.value)")
        check('codex_catalog_has_configured_and_known_models', 'gpt-5' in codex_models and 'gpt-5.6-luna' in codex_models, codex_models)
        await page.set_select('[data-testid=thread-harness-select]', 'claude-code')
        await page.wait_for("document.querySelector('[data-testid=thread-harness-select]')?.value === 'claude-code' && [...document.querySelector('[data-testid=thread-model-select]').options].some((item) => item.value === 'opus')", timeout=15, description='claude catalog after harness switch')
        claude_models = await page.evaluate("[...document.querySelector('[data-testid=thread-model-select]').options].map((item) => item.value)")
        claude_selected = await page.evaluate("document.querySelector('[data-testid=thread-model-select]').value")
        check('harness_switch_replaces_models_atomically', 'opus' in claude_models and 'gpt-5.6-luna' not in claude_models and claude_selected in claude_models, {'models': claude_models, 'selected': claude_selected})
        await page.set_select('[data-testid=thread-harness-select]', 'codex')
        await page.wait_for("[...document.querySelector('[data-testid=thread-model-select]').options].some((item) => item.value === 'gpt-5.6-luna')", timeout=15, description='codex catalog restored')
        await page.set_select('[data-testid=thread-model-select]', 'gpt-5.6-luna')
        await page.set_select('[data-testid=thread-effort-select]', 'max')
        await page.set_select('[data-testid=thread-permission-select]', 'auto-accept-edits')
        await page.wait_for("document.querySelector('[data-testid=thread-permission-select]')?.value === 'auto-accept-edits'", description='run policy selected')
        await page.set_input('#thread-composer', 'Investigate the Safari checkout failure')
        await page.click('[data-testid=send-message]')
        await page.wait_for("document.querySelector('.thread-conversation')?.textContent.includes('Codex fixture finished.')", timeout=25, description='streamed fixture answer')
        await page.wait_for("document.querySelector('[data-testid=run-state]')?.getAttribute('data-status') === 'completed'", timeout=25, description='run completed')
        check('agent_run_streamed_and_completed', True)
        argv = json.loads(codex_argv_log.read_text())
        check('agent_run_uses_selected_model_effort_mode_and_prompt',
              '-m' in argv and argv[argv.index('-m') + 1] == 'gpt-5.6-luna'
              and '-c' in argv and argv[argv.index('-c') + 1] == 'model_reasoning_effort=max'
              and '-s' in argv and argv[argv.index('-s') + 1] == 'workspace-write'
              and argv[-1] == 'Investigate the Safari checkout failure', argv)
        audit_payload = await broker_rpc(broker_port, extension_id, pairing, 'audit.list', {'limit': 500})
        audit_events = audit_payload.get('events', [])
        delta_events = [event for event in audit_events if event.get('event') == 'run.delta']
        completed_events = [event for event in audit_events if event.get('event') == 'run.completed']
        completed_payload = completed_events[-1].get('payload', {}) if completed_events else {}
        completed_receipt = completed_payload.get('receipt') or {}
        session_events = [event for event in audit_events if event.get('event') == 'run.session']
        expected_usage = {'input_tokens': 11, 'output_tokens': 7, 'total_tokens': 18}
        check('agent_run_streams_deltas_tools_and_receipt',
              len(delta_events) >= 2 and any(event.get('event') == 'run.tool' for event in audit_events)
              and completed_payload.get('status') == 'completed'
              and completed_payload.get('usage') == expected_usage
              and completed_payload.get('harness_session_id') == 'runtime-codex'
              and bool(session_events)
              and completed_receipt.get('process_group_alive') is False
              and completed_receipt.get('leader_alive') is False,
              {'deltas': len(delta_events), 'completed': completed_payload})

        # Parallel harness workers: live center activity, right inspector cards, and parent-composer follow-up.
        await page.set_select('[data-testid=thread-permission-select]', 'full-access')
        await page.wait_for("document.querySelector('[data-testid=thread-permission-select]')?.value === 'full-access'", description='full-access selected for native workers')
        if await page.evaluate("document.querySelector('.inspector')?.hidden !== false"):
            await page.evaluate("document.querySelector('[aria-label=\"Show inspector\"]')?.click()")
        await page.wait_for("document.querySelector('.inspector')?.hidden === false", description='inspector visible for workers')
        await page.evaluate("""(() => {
          const tab = [...document.querySelectorAll('.inspector-tabs button')].find((item) => item.textContent === 'Subagents');
          if (!tab) throw new Error('Subagents tab missing');
          tab.click();
        })()""")
        await page.wait_for("document.querySelector('[data-testid=subagents-panel]') !== null && document.querySelector('.worker-empty') !== null", description='empty workers panel')
        await page.set_input('#thread-composer', 'parallel-workers: split tax and promo')
        await page.click('[data-testid=send-message]')
        await page.wait_for("document.querySelectorAll('[data-testid^=subagent-card-]').length === 2 && document.querySelector('[data-testid=subagent-card-worker-tax]')?.getAttribute('data-status') === 'completed' && document.querySelector('[data-testid=subagent-card-worker-promo]')?.getAttribute('data-status') === 'working' && document.querySelector('[data-testid=running-workers-pill]')?.textContent.includes('1 running')", timeout=25, description='live worker cards')
        live_workers = await page.evaluate("""(() => ({
          cards: [...document.querySelectorAll('[data-testid^=subagent-card-]')].map((item) => ({
            id: item.getAttribute('data-testid'),
            status: item.getAttribute('data-status'),
            text: item.textContent || ''
          })),
          center: [...document.querySelectorAll('.run-worker-line')].map((item) => item.textContent || ''),
          pill: document.querySelector('[data-testid=running-workers-pill]')?.textContent || '',
          panel: document.querySelector('[data-testid=subagents-panel]')?.textContent || ''
        }))()""")
        check('parallel_workers_live_in_thread_and_inspector',
              len(live_workers['cards']) == 2
              and any('tax-rules' in item['text'] and 'Fix ACME-412 regional tax' in item['text'] and 'Done. Sent the result to the coordinator.' in item['text'] for item in live_workers['cards'])
              and any('promo-tests' in item['text'] and 'Add regression tests for EU promo codes' in item['text'] and 'Running promo regression tests' in item['text'] for item in live_workers['cards'])
              and any('Started tax-rules on Codex' in text for text in live_workers['center'])
              and any('Started promo-tests on Codex' in text for text in live_workers['center'])
              and '1 running' in live_workers['pill']
              and 'Permission capped at full-access' in live_workers['panel'],
              live_workers)
        await page.call('Emulation.setDeviceMetricsOverride', {'width': 1440, 'height': 900, 'deviceScaleFactor': 1, 'mobile': False})
        if await page.evaluate("document.querySelector('[data-testid=toggle-thread-list]')?.getAttribute('aria-expanded') !== 'true'"):
            await page.click('[data-testid=toggle-thread-list]')
        await page.evaluate("document.documentElement.dataset.theme = 'dark'")
        await asyncio.sleep(0.15)
        await page.screenshot(RUN_DIR / 'workers-live-1440-dark.png')
        await page.evaluate("document.documentElement.dataset.theme = 'light'")
        await asyncio.sleep(0.15)
        await page.screenshot(RUN_DIR / 'workers-live-1440-light.png')
        await page.evaluate("document.documentElement.dataset.theme = 'dark'")
        check('workers_live_screenshots_captured', True)
        await page.click('[data-testid=subagent-ask-worker-tax]')
        await page.wait_for("document.querySelector('#thread-composer')?.value === '@tax-rules ' && document.activeElement?.id === 'thread-composer'", timeout=10, description='worker follow-up opens parent composer')
        followup_value = await page.evaluate("document.querySelector('#thread-composer')?.value")
        check('worker_followup_targets_parent_composer', followup_value == '@tax-rules ', followup_value)
        await page.set_input('#thread-composer', '')
        await page.wait_for("document.querySelector('[data-testid=run-state]')?.getAttribute('data-status') === 'completed'", timeout=25, description='parallel worker parent run completed')
        await page.wait_for("document.querySelector('[data-testid=subagent-card-worker-promo]')?.getAttribute('data-status') === 'interrupted'", timeout=15, description='unfinished worker interrupted with parent')
        settled_workers = await page.evaluate("""(() => ({
          tax: document.querySelector('[data-testid=subagent-card-worker-tax]')?.textContent || '',
          promo: document.querySelector('[data-testid=subagent-card-worker-promo]')?.textContent || '',
          taxStatus: document.querySelector('[data-testid=subagent-card-worker-tax]')?.getAttribute('data-status'),
          promoStatus: document.querySelector('[data-testid=subagent-card-worker-promo]')?.getAttribute('data-status'),
          conversation: document.querySelector('.thread-conversation')?.textContent || ''
        }))()""")
        check('parallel_workers_settle_with_parent_run',
              settled_workers['taxStatus'] == 'completed'
              and settled_workers['promoStatus'] == 'interrupted'
              and 'Worked for' in settled_workers['tax']
              and 'Done. Sent the result to the coordinator.' in settled_workers['tax']
              and '2 workers' in settled_workers['conversation'],
              settled_workers)
        await page.screenshot(RUN_DIR / 'workers-settled-1440-dark.png')
        worker_listing = await broker_rpc(broker_port, extension_id, pairing, 'run.list', {'thread_id': thread_id, 'limit': 1})
        worker_run_id = (worker_listing.get('runs') or [{}])[0].get('run_id')
        worker_run = (await broker_rpc(broker_port, extension_id, pairing, 'run.get', {'run_id': worker_run_id})).get('run', {}) if worker_run_id else {}
        worker_audit = await broker_rpc(broker_port, extension_id, pairing, 'audit.list', {'limit': 500})
        worker_events = [event for event in worker_audit.get('events', []) if event.get('event') == 'run.subagent']
        worker_completed = [event for event in worker_audit.get('events', []) if event.get('event') == 'run.completed'][-1].get('payload', {})
        worker_argv = json.loads(codex_argv_log.read_text())
        check('parallel_workers_durable_events_and_full_access_argv',
              len(worker_run.get('subagents') or []) == 2
              and all(item.get('permission_mode') == 'full-access' for item in worker_run.get('subagents') or [])
              and {item.get('name') for item in worker_run.get('subagents') or []} == {'tax-rules', 'promo-tests'}
              and '--no-subagents' not in worker_argv
              and len(worker_events) >= 4
              and worker_completed.get('subagent_count') == 2,
              {'run': worker_run.get('subagents'), 'argv': worker_argv, 'events': len(worker_events), 'completed_count': worker_completed.get('subagent_count')})

        # Stop authority: the broker kills the owned process group and keeps the partial reply.
        await page.set_input('#thread-composer', 'sleep-for-stop')
        await page.click('[data-testid=send-message]')
        await page.wait_for("document.querySelector('.chat-live')?.textContent.includes('Codex fixture finished.')", timeout=25, description='live run partial reply visible')
        await page.click('[data-testid=stop-run]')
        await page.wait_for("document.querySelector('[data-testid=run-state]')?.getAttribute('data-status') === 'stopped'", timeout=25, description='run stopped')
        stop_audit = await broker_rpc(broker_port, extension_id, pairing, 'audit.list', {'limit': 500})
        stopped_events = [event for event in stop_audit.get('events', []) if event.get('event') == 'run.stopped']
        stopped_payload = stopped_events[-1].get('payload', {}) if stopped_events else {}
        stop_receipt = stopped_payload.get('receipt') or {}
        check('agent_run_stop_reaps_process_group', bool(stopped_events) and stop_receipt.get('process_group_alive') is False and stop_receipt.get('leader_alive') is False, stop_receipt)
        stopped_run = (
            (await broker_rpc(broker_port, extension_id, pairing, 'run.get', {'run_id': stopped_payload.get('run_id')})).get('run', {})
            if stopped_payload.get('run_id') else {}
        )
        thread_detail = await broker_rpc(broker_port, extension_id, pairing, 'thread.get', {'thread_id': thread_id, 'message_limit': 30})
        partial_messages = [message for message in thread_detail.get('messages', []) if message.get('role') == 'assistant' and (message.get('metadata') or {}).get('partial') is True]
        partial_text = partial_messages[-1].get('content', '') if partial_messages else ''
        dom_partial = await page.evaluate("[...document.querySelectorAll('.chat-assistant .assistant-text')].map((item) => item.textContent)")
        check('agent_run_partial_reply_persisted',
              'Codex fixture finished.' in str(stopped_run.get('assistant_text') or '')
              and 'Codex fixture finished.' in partial_text
              and any('Codex fixture finished.' in text for text in dom_partial),
              {'run_text': stopped_run.get('assistant_text'), 'message_text': partial_text, 'dom': dom_partial})

        # Keyboard stop: Escape stops an active run when no dialog owns focus.
        await page.set_input('#thread-composer', 'sleep-for-stop')
        await page.click('[data-testid=send-message]')
        await page.wait_for("document.querySelector('.chat-live')?.textContent.includes('Codex fixture finished.')", timeout=25, description='escape run partial reply visible')
        hint_visible = await page.evaluate("document.querySelector('.working-hint')?.textContent === 'Esc to stop'")
        check('run_escape_hint_visible', hint_visible == True, hint_visible)
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'Escape', 'code': 'Escape'})
        await page.wait_for("document.querySelector('[data-testid=run-state]')?.getAttribute('data-status') === 'stopped'", timeout=25, description='escape stopped run')
        escape_audit = await broker_rpc(broker_port, extension_id, pairing, 'audit.list', {'limit': 500})
        escape_events = [event for event in escape_audit.get('events', []) if event.get('event') == 'run.stopped']
        escape_payload = escape_events[-1].get('payload', {}) if escape_events else {}
        escape_receipt = escape_payload.get('receipt') or {}
        check('escape_stops_active_run', bool(escape_events) and escape_receipt.get('process_group_alive') is False and escape_receipt.get('leader_alive') is False, escape_receipt)
        await page.wait_for("document.querySelectorAll('[data-sonner-toast]').length > 0", timeout=10, description='stop toast visible')
        toast_overlap = await page.evaluate("""(() => {
          const toastRects = [...document.querySelectorAll('[data-sonner-toast]')]
            .map((el) => el.getBoundingClientRect())
            .filter((rect) => rect.width > 0 && rect.height > 0);
          const selectors = ['.topbar', '.statusbar', '.thread-list-header', '.thread-search', '.composer', '[data-testid=send-message]', '.inspector-tabbar', '.explorer-toolbar', '.inspector-actions'];
          const controls = selectors.flatMap((selector) => [...document.querySelectorAll(selector)])
            .map((el) => ({selector: el.className || el.getAttribute('data-testid') || el.tagName, rect: el.getBoundingClientRect()}))
            .filter((item) => item.rect.width > 0 && item.rect.height > 0);
          const overlaps = [];
          for (const toast of toastRects) {
            for (const control of controls) {
              const width = Math.min(toast.right, control.rect.right) - Math.max(toast.left, control.rect.left);
              const height = Math.min(toast.bottom, control.rect.bottom) - Math.max(toast.top, control.rect.top);
              if (width > 1 && height > 1) overlaps.push({control: control.selector, area: Math.round(width * height)});
            }
          }
          const toastNodes = [...document.querySelectorAll('[data-sonner-toast]')];
          const pointerState = toastNodes.map((toast, index) => {
            const rect = toastRects[index];
            const center = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
            const close = toast.querySelector('[data-close-button]');
            let closeInteractive = true;
            if (close && toast.getAttribute('data-front') === 'true') {
              const closeRect = close.getBoundingClientRect();
              const hit = document.elementFromPoint(closeRect.left + closeRect.width / 2, closeRect.top + closeRect.height / 2);
              closeInteractive = hit === close || (hit !== null && close.contains(hit));
            }
            return {clickThrough: center === null || center.closest('[data-sonner-toast]') === null, closeInteractive};
          });
          return {toasts: toastRects.length, controls: controls.length, overlaps, pointerState};
        })()""")
        check(
            'toast_clear_of_primary_controls',
            toast_overlap['toasts'] > 0
            and len(toast_overlap['overlaps']) == 0
            and all(item['clickThrough'] and item['closeInteractive'] for item in toast_overlap['pointerState']),
            toast_overlap,
        )
        await page.wait_for("document.querySelector('.working-hint') === null", description='escape hint cleared')
        check('run_escape_hint_cleared', True)

        await page.evaluate("document.querySelector('.pin-button')?.click()")
        await page.wait_for("document.querySelector('.pin-button')?.getAttribute('aria-label') === 'Unpin thread'", description='thread pinned')
        check('thread_pin_action', True)

        # Run-limit timeout and reply-truncation UI oracles in a separate thread.
        await page.evaluate("""(() => {
          const button = [...document.querySelectorAll('button')].find((item) => item.textContent.trim() === 'New thread');
          if (!button) throw new Error('new thread button missing');
          button.click();
          return true;
        })()""")
        await page.wait_for(
            f"new URL(location.href).searchParams.get('thread') && new URL(location.href).searchParams.get('thread') !== {json.dumps(thread_id)} && document.querySelector('#thread-composer') !== null",
            description='run limits thread',
        )
        run_limits_thread_id = await page.evaluate("new URL(location.href).searchParams.get('thread')")
        timeout_started = await broker_rpc(
            broker_port,
            extension_id,
            pairing,
            'run.start',
            {
                'thread_id': run_limits_thread_id,
                'prompt': 'sleep-for-stop-timeout',
                'harness_id': 'codex',
                'model_id': 'gpt-5.6-luna',
                'effort_id': 'max',
                'permission_mode': 'auto-accept-edits',
                'timeout_seconds': 0.5,
                'provenance': {'kind': 'user', 'surface': 'runtime-timeout'},
            },
        )
        timeout_run = await wait_for_run_rpc(broker_port, extension_id, pairing, timeout_started['run_id'])
        timeout_receipt = timeout_run.get('receipt') or {}
        await page.wait_for("document.body.innerText.includes('Timed out')", timeout=20, description='timed out label')
        timeout_ui = await page.evaluate("({state: document.querySelector('[data-testid=run-state]')?.getAttribute('data-status'), label: document.body.innerText.includes('Timed out')})")
        check(
            'agent_run_timeout_ui_visible',
            timeout_run.get('status') == 'stopped'
            and timeout_run.get('timed_out') is True
            and timeout_receipt.get('process_group_alive') is False
            and timeout_receipt.get('leader_alive') is False
            and timeout_ui['label'] is True,
            {'run': timeout_run, 'ui': timeout_ui},
        )
        truncation_started = await broker_rpc(
            broker_port,
            extension_id,
            pairing,
            'run.start',
            {
                'thread_id': run_limits_thread_id,
                'prompt': 'large-reply',
                'harness_id': 'codex',
                'model_id': 'gpt-5.6-luna',
                'effort_id': 'max',
                'permission_mode': 'auto-accept-edits',
                'timeout_seconds': 30,
                'provenance': {'kind': 'user', 'surface': 'runtime-truncation'},
            },
        )
        truncation_run = await wait_for_run_rpc(
            broker_port, extension_id, pairing, truncation_started['run_id'], timeout=45
        )
        await page.wait_for("document.body.innerText.includes('Reply truncated')", timeout=25, description='reply truncation label')
        truncation_ui = await page.evaluate("({state: document.querySelector('[data-testid=run-state]')?.getAttribute('data-status'), label: document.body.innerText.includes('Reply truncated')})")
        check(
            'agent_run_reply_truncation_ui_visible',
            truncation_run.get('status') == 'completed'
            and truncation_run.get('output_truncated') is True
            and truncation_run.get('assistant_chars') == 131072
            and truncation_ui['label'] is True,
            {
                'status': truncation_run.get('status'),
                'assistant_chars': truncation_run.get('assistant_chars'),
                'output_truncated': truncation_run.get('output_truncated'),
                'ui': truncation_ui,
            },
        )
        truncation_dom = await page.evaluate("""(() => {
          const turns = [...document.querySelectorAll('.chat-assistant')];
          const turn = turns[turns.length - 1];
          const text = turn?.querySelector('.assistant-text')?.textContent || '';
          const expand = turn?.querySelector('[data-testid=assistant-expand]');
          return {
            rendered: text.length,
            expandLabel: expand?.textContent?.trim() || '',
            expanded: expand?.getAttribute('aria-expanded') || '',
            footnote: [...document.querySelectorAll('.run-footnote')].map((item) => item.textContent || '').join(' | '),
          };
        })()""")
        check(
            'assistant_long_reply_renders_bounded_preview',
            truncation_dom['rendered'] == 16000
            and truncation_dom['expandLabel'] == 'Show more'
            and truncation_dom['expanded'] == 'false'
            and 'Reply truncated' in truncation_dom['footnote'],
            truncation_dom,
        )
        await page.evaluate("document.querySelector('[data-testid=assistant-expand]')?.click()")
        await page.wait_for(
            """(() => {
              const turns = [...document.querySelectorAll('.chat-assistant')];
              const turn = turns[turns.length - 1];
              const expand = turn?.querySelector('[data-testid=assistant-expand]');
              return (turn?.querySelector('.assistant-text')?.textContent.length || 0) === 24000
                && expand?.getAttribute('aria-expanded') === 'true';
            })()""",
            timeout=60,
            description='assistant long reply next window',
        )
        expanded_dom = await page.evaluate("""(() => {
          const turns = [...document.querySelectorAll('.chat-assistant')];
          const turn = turns[turns.length - 1];
          return {
            rendered: turn?.querySelector('.assistant-text')?.textContent.length || 0,
            label: turn?.querySelector('[data-testid=assistant-expand]')?.textContent?.trim() || '',
            expanded: turn?.querySelector('[data-testid=assistant-expand]')?.getAttribute('aria-expanded') || '',
          };
        })()""")
        check(
            'assistant_long_reply_show_more_reveals_next_window',
            expanded_dom['rendered'] == 24000
            and expanded_dom['label'] == 'Show more'
            and expanded_dom['expanded'] == 'true',
            expanded_dom,
        )
        await page.evaluate(f"""(() => {{
          const url = new URL(location.href);
          url.searchParams.set('view', 'threads');
          url.searchParams.set('thread', {json.dumps(thread_id)});
          history.pushState(null, '', url);
          dispatchEvent(new PopStateEvent('popstate'));
          return true;
        }})()""")
        await page.wait_for(
            f"new URL(location.href).searchParams.get('thread') === {json.dumps(thread_id)} && document.querySelector('#thread-composer') !== null",
            description='original thread restored after run-limit checks',
        )

        # Thread sidebar resize, collapse, and state preservation.
        initial_width = await page.evaluate("Number(document.querySelector('[data-testid=thread-list-resize]')?.getAttribute('aria-valuenow'))")
        await page.evaluate("document.querySelector('[data-testid=thread-list-resize]')?.focus()")
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'ArrowRight', 'code': 'ArrowRight'})
        await page.wait_for(f"Number(document.querySelector('[data-testid=thread-list-resize]')?.getAttribute('aria-valuenow')) === {initial_width + 16}", description='thread sidebar keyboard resize')
        resized = await page.evaluate("({width: Number(document.querySelector('[data-testid=thread-list-resize]')?.getAttribute('aria-valuenow')), columns: getComputedStyle(document.querySelector('.ide-body')).gridTemplateColumns})")
        stored_width = await page.evaluate("(async () => (await chrome.storage.local.get('openbrowser.threadListWidth'))['openbrowser.threadListWidth'])()")
        check('thread_sidebar_keyboard_resize', resized['width'] == initial_width + 16 and stored_width == resized['width'], {'initial': initial_width, 'resized': resized, 'stored': stored_width})
        await page.evaluate("window.__threadListNode = document.querySelector('[data-testid=thread-list]'); true")
        await page.click('[data-testid=toggle-thread-list]')
        await page.wait_for("document.querySelector('[data-testid=thread-list]')?.hidden === true && document.querySelector('[data-testid=toggle-thread-list]')?.getAttribute('aria-expanded') === 'false'", description='thread sidebar collapsed')
        check('thread_sidebar_collapses', True)
        await page.click('[data-testid=toggle-thread-list]')
        await page.wait_for("document.querySelector('[data-testid=thread-list]')?.hidden === false", description='thread sidebar restored')
        preserved = await page.evaluate("window.__threadListNode === document.querySelector('[data-testid=thread-list]') && document.querySelector('[data-testid=toggle-thread-list]')?.getAttribute('aria-expanded') === 'true'")
        check('thread_sidebar_collapse_preserves_state', preserved)

        # Project list, files, diff, and worktree lifecycle.
        await page.evaluate("document.querySelector('[aria-label=\"Workspaces and Projects\"]').click()")
        await page.wait_for("document.body.innerText.includes('runtime-repo')", description='project listed')
        check('project_listed', True)
        await page.evaluate("""(() => {
          const card = [...document.querySelectorAll('.card')].find((item) => item.textContent.includes('runtime-repo') && [...item.querySelectorAll('button')].some((button) => button.textContent.trim() === 'Files'));
          const button = [...card.querySelectorAll('button')].find((item) => item.textContent.trim() === 'Files');
          button.click();
        })()""")
        await page.wait_for("document.querySelector('.inspector') !== null && document.querySelector('.inspector').hidden === false", description='inspector')
        await page.wait_for("document.querySelector('.file-row') !== null", description='file list')
        await page.evaluate("""(() => {
          const row = [...document.querySelectorAll('.file-row')].find((item) => item.textContent.includes('README.md'));
          row.click();
        })()""")
        await page.wait_for("document.querySelector('.editor')?.textContent.includes('Runtime fixture')", description='editor')
        check('project_file_read', True)

        # Files explorer: back, filter empty state, refresh against disk changes, read error and retry.
        await click_hittable(page, '[aria-label="Back to files"]')
        await page.wait_for("document.querySelector('.file-row') !== null", description='file list after back')
        check('explorer_back_to_files', True)
        filter_click = await click_hittable(page, 'button[aria-label="Filter files"]')
        await page.wait_for("document.querySelector('input[aria-label=\"Filter files\"]') !== null", description='file filter input')
        check('explorer_filter_click_hittable', filter_click.get('ok') is True and filter_click.get('width', 0) >= 24 and filter_click.get('height', 0) >= 24, filter_click)
        await page.set_input('input[aria-label="Filter files"]', 'zzz-no-such-file')
        await page.wait_for("document.body.innerText.includes('No matching files')", description='filter empty state')
        filter_empty = await page.evaluate("({empty: document.body.innerText.includes('No matching files'), rows: document.querySelectorAll('.file-row').length})")
        check('explorer_filter_empty_state', filter_empty['empty'] and filter_empty['rows'] == 0, filter_empty)
        await click_hittable(page, 'button[aria-label="Filter files"]')
        await page.wait_for("document.querySelector('input[aria-label=\"Filter files\"]') === null && document.querySelectorAll('.file-row').length > 0", description='filter cleared')
        check('explorer_filter_clears', True)

        marker = repo / 'refresh-marker.txt'
        marker.write_text('refresh marker\n')
        await click_hittable(page, 'button[aria-label="Refresh files"]')
        await page.wait_for("[...document.querySelectorAll('.file-row')].some((row) => row.textContent.includes('refresh-marker.txt'))", description='refresh shows new file')
        check('explorer_refresh_picks_up_new_file', True)
        marker.unlink()
        await click_hittable(page, 'button[aria-label="Refresh files"]')
        await page.wait_for("![...document.querySelectorAll('.file-row')].some((row) => row.textContent.includes('refresh-marker.txt'))", description='refresh drops deleted file')
        check('explorer_refresh_drops_deleted_file', True)

        offline_repo = work / 'runtime-repo-offline'
        repo.rename(offline_repo)
        await click_hittable(page, 'button[aria-label="Refresh files"]')
        await page.wait_for("document.querySelector('.explorer-error')?.getAttribute('role') === 'alert'", timeout=15, description='explorer read error')
        error_state = await page.evaluate("({text: document.querySelector('.explorer-error')?.textContent, retry: [...document.querySelectorAll('.explorer-error button')].some((button) => button.textContent.includes('Try again')), rows: document.querySelectorAll('.file-row').length})")
        check('explorer_read_error_state', 'permission' in str(error_state['text']).lower() and error_state['retry'] and error_state['rows'] == 0, error_state)
        offline_repo.rename(repo)
        await page.evaluate("""(() => {
          const button = document.querySelector('.explorer-error button');
          if (!button) throw new Error('retry button missing');
          button.click();
          return true;
        })()""")
        await page.wait_for("document.querySelector('.explorer-error') === null && document.querySelector('.file-row') !== null", description='explorer recovery')
        check('explorer_read_error_recovers', True)
        await page.evaluate("""(() => {
          const tab = [...document.querySelectorAll('.inspector-tabs button')].find((item) => item.textContent === 'Diff');
          tab.click();
        })()""")
        await page.wait_for("document.querySelector('.diff-view') !== null", description='diff')
        check('project_diff_loaded', True)

        # Browser actions requested by the broker are answered by the extension's scoped handler.
        await page.evaluate("document.querySelector('[aria-label=\"Show inspector\"]')?.click()")
        await page.evaluate("""(() => {
          const tab = [...document.querySelectorAll('.inspector-tabs button')].find((item) => item.textContent === 'Browser');
          tab.click();
        })()""")
        await page.wait_for("document.querySelector('.inspector-row') !== null", description='inspector browser rows')
        fixture_tab_id = await page.evaluate("""(() => {
          const row = [...document.querySelectorAll('.tab-row')].find((item) => item.textContent.includes('OpenBrowser Fixture'));
          return row ? row.getAttribute('data-testid').replace('tab-row-', '') : null;
        })()""")
        if not fixture_tab_id:
            raise AssertionError('fixture tab not found for broker RPC')
        scope_state = await page.evaluate(f"document.querySelector('[data-testid=inspector-scope-{fixture_tab_id}]')?.textContent")
        if scope_state == 'Include':
            await page.click(f'[data-testid=inspector-scope-{fixture_tab_id}]')
        await page.wait_for(f"document.querySelector('[data-testid=inspector-read-{fixture_tab_id}]')?.disabled === false", description='inspector read enabled')
        await page.click(f'[data-testid=inspector-read-{fixture_tab_id}]')
        await page.wait_for("document.querySelector('[data-testid=inspector-read-result]')?.textContent.includes('OpenBrowser Fixture')", timeout=15, description='broker tab read')
        check('broker_rpc_tab_read', True)
        permissions = await page.evaluate("(async () => await chrome.permissions.getAll())()")
        check('debugger_permission_declared_required', 'debugger' in permissions.get('permissions', []), permissions)
        check(
            'chrome_permissions_least_privilege',
            sorted(permissions.get('permissions', [])) == ['debugger', 'identity', 'nativeMessaging', 'sidePanel', 'storage', 'tabs']
            and permissions.get('origins', []) == [],
            permissions,
        )
        await page.click(f'[data-testid=inspector-capture-{fixture_tab_id}]')
        await page.wait_for("document.querySelector('.inspector-screenshot')?.getAttribute('src')?.startsWith('data:image/png')", timeout=20, description='broker screenshot')
        check('broker_rpc_tab_screenshot', True)
        check(
            'data_flow_notice_accurate',
            await page.evaluate("document.body.innerText.includes('Screenshots are captured locally, cross the authenticated loopback broker only for this workspace, and are not persisted in broker records or sent to models.')"),
        )
        screenshot_src = await page.evaluate("document.querySelector('.inspector-screenshot')?.getAttribute('src')")
        screenshot_response_sha = await page.evaluate("document.querySelector('.inspector-screenshot')?.getAttribute('data-sha256')")
        screenshot_base64 = screenshot_src.split(',', 1)[1]
        raw_png = base64.b64decode(screenshot_base64)
        raw_digest = sha256_bytes(raw_png)
        audit_payload = await broker_rpc(broker_port, extension_id, pairing, 'audit.list', {'limit': 100})
        screenshot_audits = [event for event in audit_payload.get('events', []) if event.get('event') == 'browser.action' and event.get('payload', {}).get('method') == 'screenshot']
        audit_sha = screenshot_audits[-1].get('payload', {}).get('sha256') if screenshot_audits else None
        check('screenshot_response_uses_raw_png_sha256', screenshot_response_sha == raw_digest, {'response': screenshot_response_sha, 'raw': raw_digest})
        check('screenshot_broker_audit_matches_response', audit_sha == screenshot_response_sha == raw_digest, {'audit': audit_sha, 'response': screenshot_response_sha, 'raw': raw_digest})

        # Cross-origin navigation revokes scope and detaches the debugger.
        original_fixture_url = fixture_url
        cross_origin_url = f'http://127.0.0.1:{cross_origin_fixture.port}/fixture'
        attached = await attach_tab_debugger(page, fixture_tab_id)
        check('debugger_attach_matches_current_document', attached['response'].get('ok') is True, attached)
        await wait_for_debugger_attachment(sw, fixture_tab_id, True)
        await page.evaluate(f"chrome.tabs.update({int(fixture_tab_id)}, {{url: {json.dumps(cross_origin_url)}}})")
        await page.wait_for(f"(async () => {{ const tab = await chrome.tabs.get({int(fixture_tab_id)}); return tab.url === {json.dumps(cross_origin_url)} && tab.status === 'complete'; }})()", description='cross-origin navigation')
        detached_targets = await wait_for_debugger_attachment(sw, fixture_tab_id, False)
        check('cross_origin_navigation_detached_debugger', True, detached_targets)
        await refresh_inspector_tabs(page)
        await page.wait_for(f"document.querySelector('[data-testid=inspector-scope-{fixture_tab_id}]')?.textContent === 'Include' && document.querySelector('[data-testid=inspector-read-{fixture_tab_id}]')?.disabled === true", description='cross-origin scope revoked')
        check('cross_origin_scope_revoked', True)

        # Same-origin document replacement also revokes scope and detaches.
        await page.evaluate(f"chrome.tabs.update({int(fixture_tab_id)}, {{url: {json.dumps(original_fixture_url)}}})")
        await page.wait_for(f"(async () => {{ const tab = await chrome.tabs.get({int(fixture_tab_id)}); return tab.url === {json.dumps(original_fixture_url)} && tab.status === 'complete'; }})()", description='fixture restored')
        await refresh_inspector_tabs(page)
        await page.click(f'[data-testid=inspector-scope-{fixture_tab_id}]')
        await page.wait_for(f"document.querySelector('[data-testid=inspector-read-{fixture_tab_id}]')?.disabled === false", description='fixture re-scoped')
        attached = await attach_tab_debugger(page, fixture_tab_id)
        check('debugger_attach_before_reload', attached['response'].get('ok') is True, attached)
        await wait_for_debugger_attachment(sw, fixture_tab_id, True)
        await page.evaluate(f"chrome.tabs.reload({int(fixture_tab_id)})")
        await wait_for_debugger_attachment(sw, fixture_tab_id, False)
        check('same_origin_reload_detached_debugger', True)
        await page.wait_for(f"(async () => (await chrome.tabs.get({int(fixture_tab_id)})).status === 'complete')()", description='same-origin reload complete')
        await refresh_inspector_tabs(page)
        document_id_available = bool(attached['tab'].get('documentId'))
        if document_id_available:
            await page.wait_for(f"document.querySelector('[data-testid=inspector-scope-{fixture_tab_id}]')?.textContent === 'Include' && document.querySelector('[data-testid=inspector-read-{fixture_tab_id}]')?.disabled === true", description='reload scope revoked')
            check('same_origin_reload_revoked_scope', True)
            await page.click(f'[data-testid=inspector-scope-{fixture_tab_id}]')
            await page.wait_for(f"document.querySelector('[data-testid=inspector-read-{fixture_tab_id}]')?.disabled === false", description='fixture scope restored')
        else:
            await page.wait_for(f"document.querySelector('[data-testid=inspector-read-{fixture_tab_id}]')?.disabled === false", description='URL-bound scope remains usable')
            check('same_origin_reload_scope_uses_url_fallback', True, {'documentId': 'unavailable in Chrome for Testing tabs.Tab'})
        second_fixture = await page.evaluate(f"""(async () => {{
          const first = await chrome.tabs.get({fixture_tab_id});
          const created = await chrome.tabs.create({{url: {json.dumps(original_fixture_url)}, windowId: first.windowId, active: false}});
          return created.id;
        }})()""")
        await page.wait_for(
            f"(async () => {{ const tab = await chrome.tabs.get({second_fixture}); return tab.status === 'complete' && tab.url === {json.dumps(original_fixture_url)}; }})()",
            timeout=15,
            description='second fixture tab complete',
        )
        await refresh_inspector_tabs(page)
        second_scope = await page.evaluate(f"document.querySelector('[data-testid=inspector-scope-{second_fixture}]')?.textContent")
        if second_scope == 'Include':
            await page.click(f'[data-testid=inspector-scope-{second_fixture}]')
        await page.wait_for(
            f"document.querySelector('[data-testid=inspector-read-{second_fixture}]')?.disabled === false",
            description='second fixture tab scoped',
        )
        concurrent = await page.evaluate(f"""(async () => {{
          const attach = async (tabId) => {{
            const tab = await chrome.tabs.get(tabId);
            return await chrome.runtime.sendMessage({{
              type: 'debugger.attach',
              tabId: tab.id,
              windowId: tab.windowId,
              origin: new URL(tab.url).origin,
              documentId: tab.documentId ?? null,
              url: tab.url,
              consent: true,
            }});
          }};
          const responses = await Promise.all([attach({fixture_tab_id}), attach({second_fixture})]);
          const grants = await chrome.runtime.sendMessage({{ type: 'debugger.grants' }});
          return {{ responses, grants }};
        }})()""")
        targets = await wait_for_debugger_attachment(sw, second_fixture, True)
        attached_ids = sorted(
            {
                int(target['tabId'])
                for target in targets
                if target.get('attached') and target.get('tabId') in (fixture_tab_id, second_fixture)
            }
        )
        grant_ids = [int(item.get('tab_id', -1)) for item in (concurrent.get('grants') or {}).get('grants', [])]
        check(
            'debugger_concurrent_attach_single_tab_exclusive',
            all((response or {}).get('ok') is True for response in concurrent['responses'])
            and len(attached_ids) == 1
            and len(grant_ids) == 1
            and attached_ids[0] == grant_ids[0],
            {'responses': concurrent['responses'], 'attached': attached_ids, 'grants': grant_ids},
        )
        await page.evaluate(f"""(async () => {{
          await chrome.runtime.sendMessage({{ type: 'debugger.detach', tabId: {fixture_tab_id} }});
          await chrome.runtime.sendMessage({{ type: 'debugger.detach', tabId: {second_fixture} }});
          await chrome.tabs.remove({second_fixture});
          return true;
        }})()""")
        await wait_for_debugger_attachment(sw, fixture_tab_id, False)
        grants_after = await page.evaluate(
            "(async () => (await chrome.runtime.sendMessage({ type: 'debugger.grants' }))?.grants?.length ?? -1)()"
        )
        check('debugger_detach_clears_grants', grants_after == 0, grants_after)

        for inspector_tab in ('Terminal', 'Files', 'Diff', 'Pull Request', 'Subagents', 'Approvals', 'Logs', 'Devices and Hosts', 'Side Chat'):
            await page.evaluate(f"""(() => {{
              const tab = [...document.querySelectorAll('.inspector-tabs button')].find((item) => item.textContent === {json.dumps(inspector_tab)});
              if (!tab) throw new Error('missing inspector tab ' + {json.dumps(inspector_tab)});
              tab.click();
            }})()""")
            await page.wait_for("document.querySelector('.inspector-body') !== null", description=f'inspector {inspector_tab}')
        check('all_inspector_tabs_render', True)
        initial_inspector_width = await page.evaluate("Number(document.querySelector('[data-testid=inspector-resize]')?.getAttribute('aria-valuenow'))")
        await page.evaluate("document.querySelector('[data-testid=inspector-resize]')?.focus()")
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'key': 'ArrowLeft', 'code': 'ArrowLeft'})
        await page.wait_for(f"Number(document.querySelector('[data-testid=inspector-resize]')?.getAttribute('aria-valuenow')) === {initial_inspector_width + 16}", description='inspector keyboard resize')
        inspector_resized = await page.evaluate("({width: Number(document.querySelector('[data-testid=inspector-resize]')?.getAttribute('aria-valuenow')), columns: getComputedStyle(document.querySelector('.ide-body')).gridTemplateColumns})")
        inspector_stored = await page.evaluate("(async () => (await chrome.storage.local.get('openbrowser.inspectorWidth'))['openbrowser.inspectorWidth'])()")
        check('inspector_keyboard_resize', inspector_resized['width'] == initial_inspector_width + 16 and inspector_stored == inspector_resized['width'], {'initial': initial_inspector_width, 'resized': inspector_resized, 'stored': inspector_stored})
        await page.evaluate("document.querySelector('[aria-label=\"Hide inspector\"]')?.click()")

        await page.set_select('#worktree-root', str(repo.resolve()))
        await page.set_input('#worktree-name', 'runtime-wt')
        await page.set_input('#worktree-branch', 'agent/runtime-wt')
        await page.wait_for("[...document.querySelectorAll('button')].find((item) => item.textContent.trim() === 'Create worktree')?.disabled === false", description='worktree form ready')
        await page.click('[data-testid=create-worktree]')
        await asyncio.sleep(1.0)
        await page.wait_for("document.body.innerText.includes('runtime-wt')", description='worktree created')
        check('worktree_created', (repo / '.worktrees' / 'runtime-wt').is_dir())
        await page.evaluate('window.confirm = () => true')
        await page.click('[data-testid=cleanup-runtime-wt]')
        await page.wait_for("!document.body.innerText.includes('runtime-wt')", timeout=15, description='worktree removed')
        archives = list((broker_data / 'archives').glob('runtime-wt-*'))
        check('worktree_cleanup_receipted', not (repo / '.worktrees' / 'runtime-wt').exists(), {'archives': len(archives)})

        # Automation creates a thread and an approval request when due.
        await page.evaluate("document.querySelector('[aria-label=\"Automations and Bots\"]').click()")
        await page.set_input('#automation-name', 'Runtime automation')
        await page.set_input('#automation-prompt', 'Check the runtime fixture')
        await page.set_input('#automation-cwd', str(repo))
        await page.set_input('#automation-argv', 'printf automation-ok')
        await page.set_input('#automation-interval', '5')
        await page.wait_for("[...document.querySelectorAll('button')].find((item) => item.textContent.trim() === 'Create automation')?.disabled === false", description='automation form ready')
        await click_text(page, 'Create automation')
        await page.wait_for("document.body.innerText.includes('Runtime automation')", description='automation created')
        check('automation_created', True)
        await page.evaluate("document.querySelector('[aria-label=\"Show inspector\"]')?.click()")
        await page.evaluate("""(() => {
          const tab = [...document.querySelectorAll('.inspector-tabs button')].find((item) => item.textContent === 'Approvals');
          tab.click();
        })()""")
        await page.wait_for("document.querySelector('.inspector')?.textContent.includes('printf automation-ok')", timeout=15, description='automation approval')
        check('automation_created_approval', True)

        # Delete the automation so its 5-second scheduler cannot create threads during later checks.
        await page.evaluate("document.querySelector('[aria-label=\"Automations and Bots\"]').click()")
        await page.wait_for("[...document.querySelectorAll('.card')].some((card) => card.offsetParent !== null && card.textContent.includes('Runtime automation'))", description='automation card for delete')
        await page.evaluate("""(() => {
          const card = [...document.querySelectorAll('.card')].find((item) => item.offsetParent !== null && item.textContent.includes('Runtime automation'));
          const button = [...card.querySelectorAll('button')].find((item) => item.textContent.trim() === 'Delete');
          if (!button) throw new Error('automation delete button missing');
          button.click();
          return true;
        })()""")
        await page.wait_for("![...document.querySelectorAll('.card')].some((card) => card.offsetParent !== null && card.textContent.includes('Runtime automation'))", timeout=15, description='automation deleted')
        automation_list = await broker_rpc(broker_port, extension_id, pairing, 'automation.list')
        check('automation_deleted_stops_scheduler', automation_list.get('automations') == [], automation_list)

        # Connector configuration and webhook delivery.
        await page.evaluate("document.querySelector('[aria-label=\"Connectors\"]').click()")
        await page.wait_for("document.body.innerText.includes('Webhooks')", description='connectors')
        await page.evaluate("""(() => {
          const select = document.querySelector('#connector-id');
          const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
          setter.call(select, 'webhooks');
          select.dispatchEvent(new Event('change', {bubbles: true}));
        })()""")
        await page.set_input('#webhook-url', f'http://127.0.0.1:{fixture.port}/hook')
        await page.set_input('#connector-secret', 'webhook-secret')
        await page.wait_for("[...document.querySelectorAll('button')].find((item) => item.textContent.trim() === 'Save connector')?.disabled === false", description='connector form ready')
        await click_text(page, 'Save connector')
        await page.wait_for("document.body.innerText.includes('Configured, not verified')", description='webhook saved')
        await click_text(page, 'Send test')
        await page.wait_for("document.body.innerText.includes('delivered') || document.body.innerText.includes('failed')", timeout=10, description='webhook test result')
        check('webhook_test_delivered', any(post['path'] == '/hook' for post in fixture.httpd.posts), {'posts': len(fixture.httpd.posts)})

        # Skill inventory and isolated install targets.
        await page.evaluate("document.querySelector('[aria-label=\"Skills, Extensions, Plugins\"]').click()")
        await page.wait_for("document.body.innerText.includes('Canonical source')", description='skill inventory')
        await click_text(page, 'Install or refresh')
        await page.wait_for("document.body.innerText.includes('Install receipt')", description='skill receipt')
        installed = [root / 'openbrowser' / 'setup' / 'SKILL.md' for root in skill_roots]
        check('skills_installed_to_isolated_targets', all(path.exists() for path in installed), [str(path) for path in installed])
        check('no_duplicate_skill_targets', len({path.resolve() for path in installed}) == 1)

        # Local harness discovery and incremental session import.
        discovered = await broker_rpc(broker_port, extension_id, pairing, 'imports.discover')
        discovered_by_id = {item['id']: item for item in discovered['harnesses']}
        check('imports_discover_local_harnesses', discovered_by_id['codex']['installed'] and discovered_by_id['claude-code']['installed'] and discovered_by_id['antigravity']['installed'] and discovered_by_id['cursor']['installed'] and discovered_by_id['opencode']['installed'], {key: discovered_by_id[key]['installed'] for key in ('codex', 'claude-code', 'antigravity', 'cursor', 'opencode')})
        check('imports_antigravity_transcript_discovered', discovered_by_id['antigravity']['sessions_supported'] is True and discovered_by_id['antigravity']['session_files'] == 1, discovered_by_id['antigravity'])
        check('imports_cursor_transcript_discovered', discovered_by_id['cursor']['sessions_supported'] is True and discovered_by_id['cursor']['session_files'] == 1, discovered_by_id['cursor'])
        check('imports_opencode_sessions_discovered', discovered_by_id['opencode']['sessions_supported'] is True and discovered_by_id['opencode']['session_files'] == 2, discovered_by_id['opencode'])
        check('imports_antigravity_session_cache', discovered_by_id['antigravity']['known_sessions'][0]['conversation_id'] == 'runtime-conversation', discovered_by_id['antigravity']['known_sessions'])
        check('imports_discovery_redacts_secrets', import_secret not in json.dumps(discovered) and 'api_key=secret' not in json.dumps(discovered))
        import_run = await broker_rpc(broker_port, extension_id, pairing, 'imports.run', {})
        check('imports_run_creates_sessions', import_run['sessions']['sessions'] == 6 and import_run['sessions']['messages'] == 11, import_run['sessions'])
        imported_sessions = await broker_rpc(broker_port, extension_id, pairing, 'imports.sessions', {'limit': 10})
        check('imports_sessions_listed', len(imported_sessions['sessions']) == 6, imported_sessions['sessions'])
        antigravity_session = next(item for item in imported_sessions['sessions'] if item['source'] == 'antigravity')
        antigravity_thread = await broker_rpc(broker_port, extension_id, pairing, 'thread.get', {'thread_id': antigravity_session['thread_id'], 'message_limit': 20})
        antigravity_text = '\n'.join(message['content'] for message in antigravity_thread['messages'])
        check('imports_antigravity_transcript_imported', 'Antigravity runtime question' in antigravity_text and 'Antigravity runtime answer' in antigravity_text and antigravity_session['title'] == 'Antigravity runtime task' and antigravity_session['project'] == str(repo), {'session': antigravity_session, 'text': antigravity_text})
        cursor_session = next(item for item in imported_sessions['sessions'] if item['source'] == 'cursor')
        cursor_thread = await broker_rpc(broker_port, extension_id, pairing, 'thread.get', {'thread_id': cursor_session['thread_id'], 'message_limit': 20})
        cursor_text = '\n'.join(message['content'] for message in cursor_thread['messages'])
        check('imports_cursor_transcript_imported', 'Cursor runtime question' in cursor_text and 'Cursor runtime answer' in cursor_text and cursor_session['title'] == 'Cursor runtime task' and cursor_session['project'] == str(repo), {'session': cursor_session, 'text': cursor_text})
        opencode_session = next(item for item in imported_sessions['sessions'] if item['source'] == 'opencode')
        opencode_thread = await broker_rpc(broker_port, extension_id, pairing, 'thread.get', {'thread_id': opencode_session['thread_id'], 'message_limit': 20})
        opencode_text = '\n'.join(message['content'] for message in opencode_thread['messages'])
        check('imports_opencode_session_imported', 'OpenCode runtime question' in opencode_text and 'OpenCode runtime answer' in opencode_text, opencode_text)
        check('imports_opencode_credentials_not_read', import_secret not in json.dumps(discovered) and import_secret not in opencode_text and 'private@example.com' not in opencode_text, opencode_text)
        projection_session = next(item for item in imported_sessions['sessions'] if item['source'] == 'opencode' and item['title'] == 'OpenCode projection question')
        projection_thread = await broker_rpc(broker_port, extension_id, pairing, 'thread.get', {'thread_id': projection_session['thread_id'], 'message_limit': 20})
        check('imports_opencode_projection_user_only', [message['content'] for message in projection_thread['messages']] == ['OpenCode projection question'], projection_thread['messages'])
        check('imports_session_titles_redacted', import_secret not in json.dumps(imported_sessions), imported_sessions['sessions'])
        first_import = next(item for item in imported_sessions['sessions'] if item['source'] == 'codex')
        imported_thread = await broker_rpc(broker_port, extension_id, pairing, 'thread.get', {'thread_id': first_import['thread_id'], 'message_limit': 20})
        imported_text = '\n'.join(message['content'] for message in imported_thread['messages'])
        check('imports_messages_redacted_in_journal', import_secret not in imported_text and '[REDACTED_API_KEY]' in imported_text, imported_text)
        await page.evaluate("document.querySelector('[aria-label=Imports]').click()")
        await page.wait_for("document.body.innerText.includes('Imported sessions') && document.body.innerText.includes('Codex') && document.body.innerText.includes('Claude Code') && document.body.innerText.includes('OpenCode')", description='imports view')
        check('imports_view_renders_harnesses', True)
        check('imports_view_hides_secrets', import_secret not in await page.evaluate('document.body.innerText'))
        await page.wait_for("document.querySelectorAll('.search-result').length >= 2", description='imported session rows')
        await page.evaluate("[...document.querySelectorAll('.search-result')].find((el) => el.textContent.includes('Imported runtime question')).click()")
        await page.wait_for("document.querySelector('.thread-topline') !== null && document.body.innerText.includes('Imported runtime')", description='imported thread opened')
        check('imports_open_thread', True)
        await page.evaluate("document.querySelector('[aria-label=Imports]').click()")
        await page.wait_for("document.querySelector('.toggle-row input') !== null", description='auto import toggle')
        await page.evaluate("document.querySelector('.toggle-row input').click()")
        await page.wait_for("document.querySelector('.toggle-row input')?.checked === true", description='auto import enabled')
        import_status = await broker_rpc(broker_port, extension_id, pairing, 'imports.status')
        check('imports_auto_toggle_persisted', import_status['auto_import'] is True, import_status)
        check('imports_state_reported', import_status['state'] in ('completed', 'checkpointed') and 'enabled_harnesses' in import_status, import_status)
        await page.evaluate("document.querySelector('.toggle-row input').click()")
        await page.wait_for("document.querySelector('.toggle-row input')?.checked === false", description='auto import disabled')
        disabled = await broker_rpc(broker_port, extension_id, pairing, 'imports.harness.set', {'harness_id': 'codex', 'enabled': False})
        check('imports_harness_disabled', disabled['enabled'] is False, disabled)
        disabled_status = await broker_rpc(broker_port, extension_id, pairing, 'imports.status')
        check('imports_harness_state_readable', disabled_status['enabled_harnesses']['codex'] is False, disabled_status['enabled_harnesses'])
        await broker_rpc(broker_port, extension_id, pairing, 'imports.harness.set', {'harness_id': 'codex', 'enabled': True})
        purged = await broker_rpc(broker_port, extension_id, pairing, 'imports.purge', {'harnesses': ['codex']})
        check('imports_purge_removes_projection', purged['deleted'] == 1, purged)
        remaining = await broker_rpc(broker_port, extension_id, pairing, 'imports.sessions', {'limit': 10})
        check('imports_purge_scoped_to_harness', all(item['source'] != 'codex' for item in remaining['sessions']), remaining['sessions'])
        reimported = await broker_rpc(broker_port, extension_id, pairing, 'imports.run', {'reimport': True})
        check('imports_reimport_after_purge', reimported['sessions']['sessions'] == 1, reimported['sessions'])
        for index in range(101):
            bulk_records = [
                {'timestamp': '2026-01-03T00:00:00Z', 'type': 'session_meta', 'payload': {'session_id': f'bulk-{index}', 'cwd': str(repo), 'timestamp': '2026-01-03T00:00:00Z'}},
                {'timestamp': '2026-01-03T00:00:01Z', 'type': 'response_item', 'payload': {'type': 'message', 'id': f'bulk-{index}-m1', 'role': 'user', 'content': [{'type': 'input_text', 'text': f'Bulk session {index}'}]}},
            ]
            (codex_sessions / f'rollout-bulk-{index}.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in bulk_records))
        pre_bulk_threads = {
            item['thread_id'] for item in (await broker_rpc(broker_port, extension_id, pairing, 'thread.list', {'limit': 500}))['threads']
        }
        bulk = await broker_rpc(broker_port, extension_id, pairing, 'imports.run', {'reimport': True})
        post_bulk_threads = {
            item['thread_id']: item.get('title', '')
            for item in (await broker_rpc(broker_port, extension_id, pairing, 'thread.list', {'limit': 500}))['threads']
        }
        post_bulk_sessions = (await broker_rpc(broker_port, extension_id, pairing, 'imports.sessions', {'limit': 500}))['sessions']
        new_bulk_import_threads = {item['thread_id'] for item in post_bulk_sessions} - pre_bulk_threads
        new_bulk_all_threads = set(post_bulk_threads) - pre_bulk_threads
        extra_non_import_threads = {
            thread_id: post_bulk_threads[thread_id]
            for thread_id in sorted(new_bulk_all_threads - new_bulk_import_threads)
        }
        non_bulk_new_sessions = [
            item['session_id'] for item in post_bulk_sessions
            if item['thread_id'] in new_bulk_import_threads and 'bulk-' not in item['session_id']
        ]
        check(
            'imports_bulk_sessions_created',
            bulk['sessions']['sessions'] == 101 and len(new_bulk_all_threads) == 101 and not extra_non_import_threads,
            {'run': bulk['sessions'], 'new_threads': len(new_bulk_all_threads), 'extra_non_import_threads': extra_non_import_threads, 'non_bulk_new_sessions': non_bulk_new_sessions},
        )
        first_page = await broker_rpc(broker_port, extension_id, pairing, 'imports.sessions', {'limit': 100, 'offset': 0})
        check('imports_pagination_first_page', len(first_page['sessions']) == 100 and first_page['has_more'] is True, {'count': len(first_page['sessions']), 'has_more': first_page['has_more']})
        second_page = await broker_rpc(broker_port, extension_id, pairing, 'imports.sessions', {'limit': 100, 'offset': first_page['next_offset']})
        check('imports_pagination_second_page', len(second_page['sessions']) >= 1 and second_page['has_more'] is False, {'count': len(second_page['sessions']), 'has_more': second_page['has_more']})
        await page.evaluate("document.querySelector('[aria-label=Search]').click()")
        await page.evaluate("document.querySelector('[aria-label=Imports]').click()")
        await page.wait_for("document.body.innerText.includes('Bulk session 0')", description='bulk sessions visible')
        for _ in range(10):
            await page.evaluate("[...document.querySelectorAll('.view-stack .show-more button')].find((el) => el.offsetParent !== null)?.click()")
            await asyncio.sleep(0.1)
        await page.wait_for("document.body.innerText.includes('Imported runtime question')", description='reimported session visible')
        visible_sessions = await page.evaluate("document.querySelectorAll('.search-result').length")
        check('imports_ui_loads_beyond_100', visible_sessions > 100, visible_sessions)
        import_digest = await page.screenshot(RUN_DIR / 'workspace-imports.png')
        check('imports_screenshot', True, import_digest)

        # Archive identity: identical copies share one thread, divergent copies stay separate.
        archive_sessions = work / 'home' / '.codex' / 'archived_sessions' / '2026' / '01' / '01'
        archive_sessions.mkdir(parents=True)
        shutil.copyfile(codex_sessions / 'rollout-runtime.jsonl', archive_sessions / 'rollout-runtime.jsonl')
        alias_run = await broker_rpc(broker_port, extension_id, pairing, 'imports.run', {'reimport': True})
        alias_sessions = await broker_rpc(broker_port, extension_id, pairing, 'imports.sessions', {'limit': 500})
        alias_codex = [item for item in alias_sessions['sessions'] if item['group_id'] == 'runtime-codex']
        check(
            'imports_archive_alias_dedupes',
            alias_run['sessions']['sessions'] == 0
            and alias_run['sessions']['messages'] == 0
            and len(alias_codex) == 1
            and alias_codex[0]['messages'] == 2,
            {'run': alias_run['sessions'], 'sessions': alias_codex},
        )
        divergent_records = [
            codex_records[0],
            codex_records[1],
            {'timestamp': '2026-01-01T00:00:03Z', 'type': 'response_item', 'payload': {'type': 'message', 'id': 'runtime-m3', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Divergent archive answer'}]}},
        ]
        (archive_sessions / 'rollout-divergent.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in divergent_records))
        divergent_run = await broker_rpc(broker_port, extension_id, pairing, 'imports.run', {'reimport': True})
        divergent_sessions = await broker_rpc(broker_port, extension_id, pairing, 'imports.sessions', {'limit': 500})
        divergent_codex = [item for item in divergent_sessions['sessions'] if item['group_id'] == 'runtime-codex']
        divergent_details = {}
        for item in divergent_codex:
            thread = await broker_rpc(broker_port, extension_id, pairing, 'thread.get', {'thread_id': item['thread_id'], 'message_limit': 20})
            divergent_details[item['session_id']] = [message['content'] for message in thread['messages']]
        active_key = next(key for key in divergent_details if ':sessions/' in key)
        archive_key = next(key for key in divergent_details if ':archived_sessions/' in key)
        check(
            'imports_divergent_archive_keeps_full_threads',
            divergent_run['sessions']['sessions'] == 1
            and divergent_run['sessions']['messages'] == 2
            and len(divergent_codex) == 2
            and sum(item['messages'] for item in divergent_codex) == 4
            and divergent_details[active_key] == [
                'Imported runtime question [REDACTED_API_KEY]',
                'Imported runtime answer [REDACTED_API_KEY]',
            ]
            and divergent_details[archive_key] == [
                'Imported runtime question [REDACTED_API_KEY]',
                'Divergent archive answer',
            ],
            {'run': divergent_run['sessions'], 'sessions': divergent_codex, 'contents': divergent_details},
        )

        # Global search and settings.
        await page.evaluate("document.querySelector('[aria-label=\"Search\"]').click()")
        await page.set_input('[aria-label="Global search"]', 'Safari')
        await page.evaluate("document.querySelector('.search-bar button').click()")
        await page.wait_for("[...document.querySelectorAll('.card')].some((card) => card.querySelector('.card-header h2')?.textContent === 'Threads' && card.querySelectorAll('.search-result').length > 0)", description='search result')
        check('global_search_finds_message', True)
        await page.evaluate("document.querySelector('[aria-label=\"Settings\"]').click()")
        await click_text(page, 'Load audit')
        await page.wait_for("document.querySelector('.log')?.textContent.length > 0", description='audit log')
        check('settings_audit_loaded', True)

        # Side panel entry: the visible topbar button must open the real side-panel document.
        await bring_workspace_front(page)
        await page.wait_for("document.querySelectorAll('[data-sonner-toast]').length === 0", timeout=15, description='toasts dismissed')
        entry = await page.evaluate("""(() => {
          const el = document.querySelector('[data-testid=open-side-panel]');
          if (!el) return null;
          const rect = el.getBoundingClientRect();
          const style = getComputedStyle(el);
          return { text: el.textContent.trim(), width: rect.width, height: rect.height, visible: style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0 };
        })()""")
        check('side_panel_entry_visible', bool(entry and entry['visible'] and 'side panel' in entry['text'].lower()), entry)
        click_target = await page.evaluate("""(() => {
          const el = document.querySelector('[data-testid=open-side-panel]');
          if (!el) return null;
          const rect = el.getBoundingClientRect();
          const hit = document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2);
          return { entry: hit === el || el.contains(hit), hit: hit ? { tag: hit.tagName, cls: String(hit.className).slice(0, 80), text: (hit.textContent || '').trim().slice(0, 80) } : null };
        })()""")
        check('side_panel_entry_clickable', bool(click_target and click_target['entry']), click_target)
        workspace_client_id = await page.evaluate("""(async () => {
          const key = 'openbrowser.broker.clientId.workspace';
          const stored = await chrome.storage.session.get(key);
          return stored[key] ?? null;
        })()""")
        check('workspace_session_client_present', bool(workspace_client_id), workspace_client_id)
        await page.click('[data-testid=open-side-panel]')
        side_target = await wait_targets(port, lambda ts: next((t for t in ts if t.get('type') == 'page' and t.get('url') == f'chrome-extension://{extension_id}/sidepanel.html'), None))
        side = await connect_target(side_target['webSocketDebuggerUrl'])
        await side.call('Runtime.enable')
        await side.wait_for("document.querySelector('[data-testid=broker-url]') !== null", description='side panel')
        check('side_panel_document_renders', True)
        app_entry = await side.evaluate("""(() => {
          const el = document.querySelector('[data-testid=open-side-panel]');
          if (!el) return null;
          const rect = el.getBoundingClientRect();
          return { text: el.textContent.trim(), width: rect.width, height: rect.height };
        })()""")
        check('side_panel_app_entry_visible', bool(app_entry and app_entry['width'] > 0 and app_entry['height'] > 0), app_entry)
        await side.set_input('[data-testid=broker-url]', f'ws://127.0.0.1:{broker_port}')
        await side.set_input('[data-testid=pairing-code]', pairing)
        await side.wait_for("document.querySelector('[data-testid=connect-button]')?.disabled === false", description='side panel connect ready')
        await side.click('[data-testid=connect-button]')
        await side.wait_for("document.querySelector('[data-testid=connection-status]')?.getAttribute('data-status') === 'connected'", timeout=15, description='side panel connected')
        side_client_id = await side.evaluate("""(async () => {
          const key = 'openbrowser.broker.clientId.sidepanel';
          const stored = await chrome.storage.session.get(key);
          return stored[key] ?? null;
        })()""")
        workspace_client_after = await page.evaluate("""(async () => {
          const key = 'openbrowser.broker.clientId.workspace';
          const stored = await chrome.storage.session.get(key);
          return stored[key] ?? null;
        })()""")
        workspace_status = await page.evaluate("document.querySelector('[data-testid=connection-status]')?.getAttribute('data-status')")
        check('side_panel_session_client_present', bool(side_client_id), side_client_id)
        check('side_panel_session_isolated', bool(workspace_client_id and side_client_id and workspace_client_id != side_client_id and workspace_client_after == workspace_client_id), {'workspace': workspace_client_id, 'sidepanel': side_client_id, 'workspace_after': workspace_client_after})
        check('side_panel_does_not_replace_workspace_socket', workspace_status == 'connected' and workspace_client_after == workspace_client_id, {'workspace_status': workspace_status, 'workspace_before': workspace_client_id, 'workspace_after': workspace_client_after})
        side_oracles = await side.evaluate("""({
          connection: document.querySelector('[data-testid=connection-status]')?.getAttribute('data-status'),
          tabs: document.querySelector('[data-testid=tab-list-total]')?.getAttribute('data-count'),
          refresh: document.querySelector('[data-testid=refresh-tabs]') !== null
        })""")
        check('side_panel_app_oracles_present', side_oracles['connection'] == 'connected' and side_oracles['tabs'] is not None and side_oracles['refresh'], side_oracles)
        await side.ws.close()
        await browser_cdp.call('Target.closeTarget', {'targetId': side_target['id']})
        await wait_targets(port, lambda ts: not any(t.get('url') == f'chrome-extension://{extension_id}/sidepanel.html' for t in ts))
        await page.evaluate("document.querySelector('[aria-label=\"Threads and Tasks\"]').click()")
        await page.wait_for("document.querySelector('.thread-row') !== null", timeout=15, description='thread rows for screenshots')
        await page.evaluate("""(() => {
          const row = [...document.querySelectorAll('.thread-row')].find((item) => item.textContent.includes('New thread'));
          if (!row) throw new Error('running thread row missing');
          row.click();
        })()""")
        await page.wait_for("document.querySelector('[data-testid=thread-workspace]') !== null && document.body.innerText.includes('Codex fixture finished.')", timeout=15, description='running thread for screenshots')
        await page.wait_for("document.fonts.status === 'loaded'", timeout=15, description='fonts loaded')
        font_state = await page.evaluate("""(() => {
          const loaded = [...document.fonts]
            .filter((face) => face.family.replace(/["']/g, '').toLowerCase() === 'geist')
            .map((face) => face.status);
          return {family: getComputedStyle(document.body).fontFamily, loaded, status: document.fonts.status};
        })()""")
        check('geist_font_loaded_and_applied', 'Geist' in font_state['family'] and 'loaded' in font_state['loaded'], font_state)
        token_state = await page.evaluate("""(() => {
          const read = (theme) => {
            document.documentElement.dataset.theme = theme;
            const root = getComputedStyle(document.documentElement);
            const thread = document.querySelector('.thread-workspace');
            const composer = document.querySelector('.composer-card');
            return {
              canvas: root.getPropertyValue('--canvas').trim(),
              sidebar: root.getPropertyValue('--sidebar').trim(),
              frame: root.getPropertyValue('--frame').trim(),
              composerVar: root.getPropertyValue('--composer').trim(),
              muted: root.getPropertyValue('--muted').trim(),
              primary: root.getPropertyValue('--primary').trim(),
              threadBg: thread ? getComputedStyle(thread).backgroundColor : '',
              composerBg: composer ? getComputedStyle(composer).backgroundColor : '',
            };
          };
          const dark = read('dark');
          const light = read('light');
          document.documentElement.dataset.theme = 'dark';
          return {dark, light};
        })()""")
        check(
            'orca_dark_and_light_tokens_applied',
            token_state['dark']['canvas'] == '#292929'
            and token_state['dark']['sidebar'] == '#2a2a2a'
            and token_state['dark']['frame'] == '#202020'
            and token_state['dark']['composerVar'] == '#303030'
            and token_state['dark']['threadBg'] == 'rgb(41, 41, 41)'
            and token_state['dark']['composerBg'] == 'rgb(48, 48, 48)'
            and token_state['light']['canvas'] in ('#fff', '#ffffff')
            and token_state['light']['sidebar'] == '#f5f5f5'
            and token_state['light']['frame'] == '#ededed'
            and token_state['light']['composerVar'] == '#f7f7f7'
            and token_state['light']['threadBg'] == 'rgb(255, 255, 255)'
            and token_state['light']['composerBg'] == 'rgb(247, 247, 247)',
            token_state,
        )
        turn_state = await page.evaluate("""({
          statuses: [...document.querySelectorAll('.chat-assistant .turn-status')].map((el) => el.textContent.trim()),
          assistantText: [...document.querySelectorAll('.chat-assistant .assistant-text')].map((el) => el.textContent.trim()).slice(-4),
        })""")
        check(
            'turn_status_worked_for_line_visible',
            any(text.startswith('Worked for') for text in turn_state['statuses'])
            and any('Codex fixture finished.' in text for text in turn_state['assistantText']),
            turn_state,
        )
        composer_state = await page.evaluate("""(() => {
          const card = document.querySelector('.composer-card');
          const topbar = document.querySelector('.topbar');
          const context = document.querySelector('.composer-context');
          return {
            placeholder: document.querySelector('#thread-composer')?.getAttribute('placeholder') || '',
            context: context?.textContent.trim() || '',
            topbarHeight: topbar ? topbar.getBoundingClientRect().height : 0,
            cardRadius: card ? getComputedStyle(card).borderRadius : '',
            cardWidth: card ? card.getBoundingClientRect().width : 0,
          };
        })()""")
        check(
            'composer_matches_orca_layout_and_copy',
            composer_state['placeholder'] == 'Ask anything, @ to mention files, / for commands'
            and bool(composer_state['context'])
            and composer_state['topbarHeight'] <= 40.5
            and composer_state['cardRadius'] == '14px'
            and composer_state['cardWidth'] > 0,
            composer_state,
        )
        for width in (375, 768, 1024, 1440):
            await page.call('Emulation.setDeviceMetricsOverride', {'width': width, 'height': 900, 'deviceScaleFactor': 1, 'mobile': width == 375})
            inspector_open = await page.evaluate("document.querySelector('.inspector') !== null && !document.querySelector('.inspector').hidden")
            list_expanded = await page.evaluate("document.querySelector('[data-testid=toggle-thread-list]')?.getAttribute('aria-expanded') === 'true'")
            if width == 1440:
                if not list_expanded:
                    await page.click('[data-testid=toggle-thread-list]')
                if not inspector_open:
                    await page.click('[aria-label="Show inspector"]')
                await page.evaluate("""(() => {
                  const tab = [...document.querySelectorAll('.inspector-tabs button')].find((item) => item.textContent === 'Files');
                  if (tab) tab.click();
                })()""")
            elif width == 1024:
                if inspector_open:
                    await page.click('[aria-label="Hide inspector"]')
                if not list_expanded:
                    await page.click('[data-testid=toggle-thread-list]')
            else:
                if inspector_open:
                    await page.click('[aria-label="Hide inspector"]')
                if list_expanded:
                    await page.click('[data-testid=toggle-thread-list]')
            await asyncio.sleep(0.25)
            metrics = await page.evaluate("({scroll: document.documentElement.scrollWidth, inner: innerWidth, main: document.querySelector('.ide-main')?.getBoundingClientRect().width, threads: document.querySelector('.thread-list')?.getBoundingClientRect().width || 0, composer: document.querySelector('#thread-composer')?.getBoundingClientRect().width || 0})")
            check(f'layout_no_overflow_{width}', metrics['scroll'] <= width + 1 and metrics['main'] > 0 and metrics['composer'] > 0, metrics)
            status_metrics = await page.evaluate("""(() => {
              const bar = document.querySelector('.statusbar');
              if (!bar) return null;
              const rect = bar.getBoundingClientRect();
              return {height: rect.height, scroll: bar.scrollWidth, client: bar.clientWidth, text: bar.textContent || ''};
            })()""")
            check(
                f'statusbar_fits_{width}',
                bool(status_metrics and status_metrics['height'] <= 34 and status_metrics['scroll'] <= status_metrics['client'] + 1 and 'Tokens:' in status_metrics['text']),
                status_metrics,
            )
            if width == 375:
                await page.click('[data-testid=toggle-thread-list]')
                await page.wait_for("document.querySelector('[data-testid=thread-list]')?.hidden === false", description='narrow sidebar opened')
                overlay_metrics = await page.evaluate("""(() => {
                  const el = document.querySelector('[data-testid=thread-list]');
                  const rect = el.getBoundingClientRect();
                  return {left: rect.left, right: rect.right, width: rect.width, scroll: document.documentElement.scrollWidth, inner: innerWidth};
                })()""")
                check(
                    'narrow_thread_sidebar_fits_viewport',
                    overlay_metrics['left'] >= 48 and overlay_metrics['right'] <= 375 and overlay_metrics['scroll'] <= 376,
                    overlay_metrics,
                )
                await page.click('[data-testid=toggle-thread-list]')
                await page.wait_for("document.querySelector('[data-testid=thread-list]')?.hidden === true", description='narrow sidebar closed')
            for theme in ('dark', 'light'):
                await page.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
                await asyncio.sleep(0.2)
                digest = await page.screenshot(RUN_DIR / f'workspace-{width}-{theme}.png')
                check(f'screenshot_{width}_{theme}', True, digest)
        # Rendered accessibility checks on the live DOM.
        contrast_js = r"""(() => {
          const parse = (value) => {
            const match = value.match(/rgba?\(([^)]+)\)/);
            if (!match) return null;
            const parts = match[1].split(',').map((item) => parseFloat(item.trim()));
            return [parts[0], parts[1], parts[2], parts.length > 3 ? parts[3] : 1];
          };
          const composite = (fg, bg) => {
            const alpha = fg[3];
            return [0, 1, 2].map((index) => fg[index] * alpha + bg[index] * (1 - alpha));
          };
          const luminance = (rgb) => {
            const values = rgb.map((value) => {
              const channel = value / 255;
              return channel <= 0.03928 ? channel / 12.92 : Math.pow((channel + 0.055) / 1.055, 2.4);
            });
            return values[0] * 0.2126 + values[1] * 0.7152 + values[2] * 0.0722;
          };
          const ratio = (a, b) => {
            const high = Math.max(luminance(a), luminance(b));
            const low = Math.min(luminance(a), luminance(b));
            return (high + 0.05) / (low + 0.05);
          };
          const backgroundFor = (element) => {
            const layers = [];
            let node = element;
            while (node) {
              const bg = parse(getComputedStyle(node).backgroundColor);
              if (bg && bg[3] > 0) layers.push(bg);
              node = node.parentElement;
            }
            let base = [255, 255, 255];
            for (let index = layers.length - 1; index >= 0; index -= 1) base = composite(layers[index], base);
            return base;
          };
          const effectiveOpacity = (element) => {
            let value = 1;
            let node = element;
            while (node) {
              value *= parseFloat(getComputedStyle(node).opacity || '1');
              node = node.parentElement;
            }
            return value;
          };
          const violations = [];
          for (const element of document.querySelectorAll('body *')) {
            if (!(element instanceof HTMLElement)) continue;
            if (element.closest('button:disabled') || element.closest('[data-sonner-toast]')) continue;
            const style = getComputedStyle(element);
            if (style.display === 'none' || style.visibility === 'hidden') continue;
            const text = [...element.childNodes].filter((node) => node.nodeType === 3).map((node) => node.textContent).join('').trim();
            if (!text) continue;
            const rect = element.getBoundingClientRect();
            if (rect.width === 0 || rect.height === 0) continue;
            const fg = parse(style.color);
            if (!fg) continue;
            const bg = backgroundFor(element);
            const alpha = fg[3] * effectiveOpacity(element);
            const effectiveFg = [fg[0], fg[1], fg[2], alpha];
            const value = ratio(composite(effectiveFg, bg), bg);
            const size = parseFloat(style.fontSize);
            const bold = parseInt(style.fontWeight, 10) >= 700;
            const large = size >= 24 || (size >= 18.66 && bold);
            if (value < (large ? 3 : 4.5)) {
              violations.push({ tag: element.tagName, cls: String(element.className).slice(0, 60), text: text.slice(0, 60), ratio: Number(value.toFixed(2)), size, fg: effectiveFg, bg });
            }
          }
          return violations.slice(0, 40);
        })()"""
        await bring_workspace_front(page)
        await page.evaluate("document.head.appendChild(Object.assign(document.createElement('style'), {id: 'audit-no-transition', textContent: '* { transition: none !important; }'}))")
        for theme in ('dark', 'light'):
            await page.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
            await asyncio.sleep(0.05)
            contrast = await page.evaluate(contrast_js)
            check(f'contrast_violations_{theme}', len(contrast) == 0, contrast)
        await page.evaluate("document.getElementById('audit-no-transition')?.remove()")
        small_targets = await page.evaluate("""[...document.querySelectorAll('button, a, input, select, textarea, [role=tab]')].filter((el) => {
          if (el.closest('[data-sonner-toast]') || el.classList.contains('sr-only')) return false;
          const rect = el.getBoundingClientRect();
          return rect.width > 0 && rect.height > 0 && (rect.width < 24 || rect.height < 24);
        }).map((el) => ({ tag: el.tagName, label: el.getAttribute('aria-label') || el.textContent.trim().slice(0, 40), width: el.getBoundingClientRect().width, height: el.getBoundingClientRect().height }))""")
        check('touch_targets_meet_24px', len(small_targets) == 0, small_targets)
        unlabeled = await page.evaluate("""[...document.querySelectorAll('input, select, textarea')].filter((el) => {
          const labelled = (el.labels && el.labels.length > 0) || el.getAttribute('aria-label') || el.getAttribute('aria-labelledby');
          return !labelled;
        }).map((el) => ({ tag: el.tagName, id: el.id, name: el.getAttribute('name') }))""")
        check('form_controls_have_labels', len(unlabeled) == 0, unlabeled)
        headings = await page.evaluate("[...document.querySelectorAll('h1, h2, h3, h4, h5, h6')].map((el) => Number(el.tagName[1]))")
        hierarchy_ok = bool(headings) and headings[0] == 1 and all(b - a <= 1 for a, b in zip(headings, headings[1:]))
        check('heading_hierarchy_has_no_skips', hierarchy_ok, headings)
        await page.call('Emulation.setEmulatedMedia', {'features': [{'name': 'prefers-reduced-motion', 'value': 'reduce'}]})
        transition = await page.evaluate("getComputedStyle(document.querySelector('.button')).transitionDuration")
        check('reduced_motion_respected', transition in ('0s', '1e-05s', '0.00001s'), transition)
        ax = await page.call('Accessibility.getFullAXTree')
        unnamed = [node for node in ax.get('nodes', []) if node.get('role', {}).get('value') == 'button' and not node.get('name', {}).get('value')]
        check('accessibility_buttons_have_names', len(unnamed) == 0, {'unnamed': len(unnamed)})

        # A pending approval is cancelled by the broker restart and the stale request is cleared.
        await page.evaluate("document.querySelector('[aria-label=\"Home\"]')?.click()")
        await page.wait_for("document.querySelector('[data-testid=request-terminal]') !== null && document.querySelector('[data-testid=request-terminal]').getBoundingClientRect().width > 0", description='terminal request entry')
        await page.wait_for("""(() => {
          const el = document.querySelector('[data-testid=request-terminal]');
          if (!el) return false;
          el.scrollIntoView({block: 'center', inline: 'center'});
          const r = el.getBoundingClientRect();
          const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
          return hit === el || el.contains(hit);
        })()""", description='terminal request clickable')
        await asyncio.sleep(0.2)
        await page.click('[data-testid=request-terminal]')
        try:
            await page.wait_for("document.querySelector('.approval-card') !== null", timeout=10, description='pending approval')
        except TimeoutError:
            diagnostic = await page.evaluate("({status: document.querySelector('[data-testid=connection-status]')?.getAttribute('data-status'), button: document.querySelector('[data-testid=request-terminal]')?.disabled, toasts: [...document.querySelectorAll('[data-sonner-toast]')].map((el) => el.textContent), text: document.body.innerText.slice(-2500)})")
            approvals_state = await broker_rpc(broker_port, extension_id, pairing, 'approval.list')
            print(json.dumps({'diagnostic': diagnostic, 'approvals': approvals_state}, indent=1), flush=True)
            raise
        check('approval_pending_before_restart', True)

        # Alt+A opens the detailed approval review and never decides the request.
        await page.call('Input.dispatchKeyEvent', {'type': 'keyDown', 'modifiers': 1, 'key': 'a', 'code': 'KeyA'})
        await page.wait_for("document.querySelector('.inspector') !== null && !document.querySelector('.inspector').hidden && [...document.querySelectorAll('.inspector-tabs button')].some((el) => el.textContent === 'Approvals' && el.classList.contains('active'))", description='approval review opened')
        await page.wait_for("document.querySelector('[data-approval-request]') !== null", description='pending approval focused')
        review_state = await broker_rpc(broker_port, extension_id, pairing, 'approval.list')
        pending_after_review = [item for item in review_state.get('approvals', []) if not item.get('decision')]
        check('alt_a_reviews_without_approving', len(pending_after_review) > 0, {'pending': len(pending_after_review)})
        await page.evaluate("window.__inspectorNode = document.querySelector('.inspector'); document.querySelector('[aria-label=\"Hide inspector\"]')?.click()")
        await page.wait_for("document.querySelector('.inspector')?.hidden === true", description='inspector hidden')
        collapsed_layout = await page.evaluate("""(() => {
          const el = document.querySelector('.inspector');
          const style = getComputedStyle(el);
          const rect = el.getBoundingClientRect();
          return {same: window.__inspectorNode === el, hidden: el.hidden, display: style.display, visibility: style.visibility, width: rect.width, height: rect.height};
        })()""")
        check(
            'inspector_collapse_hides_layout',
            collapsed_layout['same']
            and collapsed_layout['hidden'] is True
            and collapsed_layout['display'] == 'none'
            and collapsed_layout['width'] == 0
            and collapsed_layout['height'] == 0,
            collapsed_layout,
        )
        await page.evaluate("document.querySelector('[aria-label=\"Show inspector\"]')?.click()")
        await page.wait_for("document.querySelector('.inspector')?.hidden === false", description='inspector restored')
        restored_layout = await page.evaluate("""(() => {
          const el = document.querySelector('.inspector');
          const style = getComputedStyle(el);
          const rect = el.getBoundingClientRect();
          return {same: window.__inspectorNode === el, hidden: el.hidden, display: style.display, visibility: style.visibility, width: rect.width, height: rect.height};
        })()""")
        check(
            'inspector_collapse_preserves_state',
            restored_layout['same']
            and restored_layout['hidden'] is False
            and restored_layout['display'] != 'none'
            and restored_layout['width'] > 0
            and restored_layout['height'] > 0,
            restored_layout,
        )
        await page.evaluate("document.querySelector('[aria-label=\"Hide inspector\"]')?.click()")

        # Start a live run, restart the broker in place, and verify reconnect reconciliation.
        await page.evaluate("document.querySelector('[aria-label=\"Threads and Tasks\"]').click()")
        await page.wait_for("document.querySelector('.thread-row') !== null", timeout=15, description='thread row before live reconnect')
        await page.evaluate(f"""(() => {{
          const url = new URL(location.href);
          url.searchParams.set('view', 'threads');
          url.searchParams.set('thread', {json.dumps(thread_id)});
          history.pushState(null, '', url);
          dispatchEvent(new PopStateEvent('popstate'));
          return true;
        }})()""")
        await page.wait_for(
            f"new URL(location.href).searchParams.get('thread') === {json.dumps(thread_id)} && document.querySelector('#thread-composer') !== null && document.body.innerText.includes('Investigate the Safari checkout failure')",
            timeout=20,
            description='original composer before live reconnect',
        )
        await page.set_input('#thread-composer', 'sleep-for-stop-reconnect')
        await page.wait_for("document.querySelectorAll('[data-testid=send-message]').length === 1 && document.querySelector('[data-testid=send-message]')?.disabled === false", timeout=10, description='send ready before live reconnect')
        send_probe = await page.evaluate("""(async () => {
          const el = document.querySelector('[data-testid=send-message]');
          el.scrollIntoView({block: 'center', inline: 'center'});
          await Promise.race([new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))), new Promise((resolve) => setTimeout(resolve, 40))]);
          const r = el.getBoundingClientRect();
          const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
          return {
            count: document.querySelectorAll('[data-testid=send-message]').length,
            disabled: el.disabled,
            rect: {x: r.x, y: r.y, width: r.width, height: r.height},
            viewport: {width: innerWidth, height: innerHeight},
            hitOnButton: Boolean(hit && (hit === el || el.contains(hit))),
            hit: hit ? {tag: hit.tagName, cls: String(hit.className).slice(0, 100), testid: hit.getAttribute('data-testid'), text: (hit.textContent || '').trim().slice(0, 80)} : null,
          };
        })()""")
        check(
            'reconnect_send_button_hittable',
            send_probe['count'] == 1
            and send_probe['disabled'] is False
            and send_probe['hitOnButton'] is True
            and send_probe['rect']['y'] > 0
            and send_probe['rect']['y'] + send_probe['rect']['height'] < send_probe['viewport']['height'],
            send_probe,
        )
        await page.click('[data-testid=send-message]')
        await asyncio.sleep(0.4)
        post_click = await page.evaluate("""({
          thread: new URL(location.href).searchParams.get('thread'),
          sendDisabled: document.querySelector('[data-testid=send-message]')?.disabled,
          composer: document.querySelector('#thread-composer')?.value,
          state: document.querySelector('[data-testid=run-state]')?.getAttribute('data-status'),
          live: document.querySelector('.chat-live') !== null,
          active: document.activeElement ? {tag: document.activeElement.tagName, testid: document.activeElement.getAttribute('data-testid')} : null,
          toasts: [...document.querySelectorAll('[data-sonner-toast]')].map((el) => el.textContent),
        })""")
        if not post_click['live']:
            runs_after_click = await broker_rpc(broker_port, extension_id, pairing, 'run.list', {'thread_id': thread_id, 'limit': 3})
            print(json.dumps({'reconnect_post_click': post_click, 'broker_runs': runs_after_click}, indent=1), flush=True)
        try:
            await page.wait_for("document.querySelector('.chat-live') !== null", timeout=25, description='live run before reconnect')
        except TimeoutError:
            diagnostic = await page.evaluate("({thread: new URL(location.href).searchParams.get('thread'), sendDisabled: document.querySelector('[data-testid=send-message]')?.disabled, composer: document.querySelector('#thread-composer')?.value, state: document.querySelector('[data-testid=run-state]')?.getAttribute('data-status'), toasts: [...document.querySelectorAll('[data-sonner-toast]')].map((el) => el.textContent), body: document.body.innerText.slice(-1800)})")
            print(json.dumps({'reconnect_live_diagnostic': diagnostic}, indent=1), flush=True)
            raise
        stop_process(broker)
        broker = None
        await page.wait_for("document.querySelector('.statusbar')?.textContent.includes('reconnecting') || document.querySelector('.statusbar')?.textContent.includes('disconnected')", timeout=15, description='reconnect state')
        broker, _ = start_broker(broker_port, broker_data, extension_id, skill_roots, provider_config, import_home=work / 'home', harness_home=work / 'home')
        await page.wait_for("document.querySelector('.statusbar')?.textContent.includes('connected')", timeout=30, description='reconnected')
        await page.wait_for("['failed', 'stopped'].includes(document.querySelector('[data-testid=run-state]')?.getAttribute('data-status'))", timeout=30, description='live run reconciled after restart')
        reconnect_state = await page.evaluate("({state: document.querySelector('[data-testid=run-state]')?.getAttribute('data-status'), thread_id: new URL(location.href).searchParams.get('thread')})")
        check('reconnect_reconciles_active_run', reconnect_state['state'] in ('failed', 'stopped') and reconnect_state['thread_id'] == thread_id, reconnect_state)
        await page.wait_for("document.body.innerText.includes('Investigate the Safari checkout failure')", timeout=15, description='thread survived restart')
        check('reconnect_restores_durable_thread', True, {'thread_id': reconnect_state['thread_id']})

        await page.evaluate("document.querySelector('[aria-label=\"Home\"]')?.click()")
        await page.wait_for("document.querySelector('.approval-card') === null", timeout=15, description='stale approval cleared')
        cancellation_logged = await page.evaluate("document.body.innerText.includes('cancelled by the broker restart')")
        check('approval_cancelled_after_restart', cancellation_logged)

        for event in page.events + sw.events:
            if event.get('method') in ('Runtime.consoleAPICalled', 'Log.entryAdded', 'Runtime.exceptionThrown'):
                console_events.append(event)
        severe = [event for event in console_events if event.get('method') == 'Runtime.exceptionThrown']
        check('no_uncaught_browser_exceptions', len(severe) == 0, {'exceptions': len(severe), 'console_events': len(console_events)})
        browser_pids = {row['pid'] for row in process_tree(browser.pid)}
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
        (RUN_DIR / 'console.json').write_text(json.dumps(console_events, indent=1))
        browser_info = await browser_provenance(browser_cdp)
        try:
            await browser_cdp.call('Browser.close')
            browser.wait(timeout=5)
        except Exception:
            stop_process(browser)
        check('browser_process_tree_exited', not process_tree(browser.pid), browser.poll())
        broker_receipt = await broker_rpc(broker_port, extension_id, pairing, 'receipt.get')
        stop_process(broker)
        broker = None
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
            'command': {'argv': __import__('sys').argv, 'cwd': os.getcwd()},
            'event_sequence_range': {'next_seq': broker_receipt.get('next_seq')},
            'artifacts': artifact_manifest(RUN_DIR),
        }
        result = {'ok': True, 'generated_at': datetime.now(timezone.utc).isoformat(), 'checks': checks, 'console': str(RUN_DIR / 'console.json'), 'elapsed_ms': round((time.perf_counter() - started) * 1000, 3), 'loadavg': list(os.getloadavg()), 'provenance': provenance}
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
                'extension': extension_provenance(extension_id) if extension_id else None,
                'code': code_provenance(),
                'scripts': script_provenance(),
                'command': {'argv': sys.argv, 'cwd': os.getcwd()},
            }
        except Exception:
            failure_provenance = None
        failure = {'ok': False, 'error': f'{type(error).__name__}: {error}', 'checks': checks, 'loadavg': list(os.getloadavg()), 'provenance': failure_provenance}
        try:
            (RUN_DIR / 'failure-events.json').write_text(json.dumps(page.events + sw.events, indent=1))
        except Exception:
            pass
        try:
            await page.screenshot(RUN_DIR / 'failure.png')
            failure_state = await page.evaluate("({width: innerWidth, height: innerHeight, text: document.body.innerText.slice(0, 4000)})")
            (RUN_DIR / 'failure-state.json').write_text(json.dumps(failure_state, indent=1))
        except Exception:
            pass
        (RUN_DIR / 'runtime-receipt.json').write_text(json.dumps(failure, indent=1))
        print(json.dumps(failure, indent=1))
        raise
    finally:
        if browser.poll() is None:
            stop_process(browser)
        if broker is not None:
            stop_process(broker)
        fixture.stop()
        cross_origin_fixture.stop()
        if sys.platform == 'darwin':
            subprocess.run(['security', 'delete-generic-password', '-s', 'ai.openbrowser.broker', '-a', 'connector:webhooks:credential'], capture_output=True)
            subprocess.run(['security', 'delete-generic-password', '-s', 'ai.openbrowser.broker', '-a', 'api-key:openai'], capture_output=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    asyncio.run(main())
