async def unused_dead(callback=lambda: missing_default, value=1 + "x"):
    total = [item async for item in await get_tabs()]
    yield total
    return value


import asyncio
import json as _json

async def find(role=None, name=None, element_id=None, tag=None):
    summary = await browser.get_browser_state_summary(include_screenshot=False)
    for idx, node in summary.dom_state.selector_map.items():
        ax = node.ax_node
        if element_id and node.attributes.get('id') == element_id:
            return idx
        if role and ax and ax.role == role and (name is None or ax.name == name):
            return idx
        if tag and node.tag_name == tag and (name is None or (ax and ax.name == name)):
            return idx
    raise RuntimeError('element not found role=%s name=%s id=%s' % (role, name, element_id))

async def wait_js(expression, timeout=15.0, interval=0.025):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if await evaluate(expression):
            return True
        await asyncio.sleep(interval)
    raise RuntimeError('timeout waiting for: ' + expression)

async def current_tabs():
    return [(tab["target_id"], tab["url"], tab["title"]) for tab in await get_tabs()]

await navigate('http://127.0.0.1:50001/login')
await fill_selector('#username', 'bench')
await fill_selector('#password', 'bench-pass-42')
await click_selector('#login-submit')
await wait_for_selector('#secret', timeout=15)
secret = await evaluate("document.getElementById('secret').textContent")
await browser.export_storage_state('/tmp/run/storage_state.json')
print(_json.dumps({"secret": secret}))
