"""Program fixture docstring."""

import asyncio
import json as _json

async def find(role=None, name=None, element_id=None, tag=None):
    """Docstring for find."""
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

async def wait_js(expression, timeout=15.00, interval=0.025):
    """Docstring for wait_js."""
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if await evaluate(expression):
            return True
        await asyncio.sleep(interval)
    raise RuntimeError('timeout waiting for: ' + expression)

async def current_tabs():
    """Docstring for current_tabs."""
    return [(tab["target_id"], tab["url"], tab["title"]) for tab in await get_tabs()]

await navigate('http://127.0.0.1:50001/wizard')
await fill_selector('#name', 'Alice Bench')
await fill_selector('#email', 'alice@example.com')
await click_selector('#country-ca')
await wait_for_selector('#province-group:not([hidden])', timeout=15)
await click_selector('#province-on')
await click_selector('#step1-next')
await wait_for_selector('#step2', timeout=15)
await click_selector('#plan-pro')
await fill_selector('#seats', '5')
await click_selector('#step2-next')
await wait_for_selector('#step3', timeout=15)
await click_selector('#terms')
await click_selector('#submit')
await wait_for_selector('#quote', timeout=15)
print(_json.dumps({"quote": await evaluate("document.getElementById('quote').textContent")}))
# variant c trailing comment
