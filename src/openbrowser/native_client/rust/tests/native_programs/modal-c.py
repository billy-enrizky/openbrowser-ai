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

await navigate('http://127.0.0.1:50001/modal')
await click_selector('#open-modal')
await wait_for_selector('#modal:not([hidden])')
await send_keys(keys='Escape')
await wait_for_selector('#modal[hidden]')
await click_selector('#open-modal')
await fill_selector('#project-search', 'Atlas')
await wait_js("[...document.querySelectorAll('#project-list [role=option]')].filter(o => !o.hidden).length === 1")
option_id = await evaluate(
    "Array.from(document.querySelectorAll('#project-list [role=option]'))"
    ".find(o => !o.hidden && o.textContent.trim() === 'Project Atlas')?.id"
)
if not option_id:
    raise RuntimeError('Project Atlas option has no stable fixture id')
await click_selector('#' + option_id)
await wait_js("document.getElementById('selected-value').textContent === 'Project Atlas'")
print(_json.dumps({"selected": await evaluate("document.getElementById('selected-value').textContent")}))
# variant c trailing comment
