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

_step_ms = {}

async def _time_step(name, operation):
    """Docstring for _time_step."""
    started = asyncio.get_running_loop().time()
    try:
        return await operation
    finally:
        _step_ms[name] = _step_ms.get(name, 0.0) + (asyncio.get_running_loop().time() - started) * 1000

await _time_step('navigate', navigate('http://127.0.0.1:50001/tabs'))
tabs = await _time_step('enumerate_initial_tabs', get_tabs())
original = next((tab["target_id"] for tab in tabs if tab["active"]), tabs[0]["target_id"] if tabs else None)

async def open_detail():
    """Docstring for open_detail."""
    deadline = asyncio.get_event_loop().time() + 20
    last_error = None
    while asyncio.get_event_loop().time() < deadline:
        tabs = await current_tabs()
        detail_tabs = [tab for tab in reversed(tabs) if tab[0] != original and "/detail" in tab[1]]
        for tab in detail_tabs:
            try:
                await switch(tab_id=tab[0])
            except RuntimeError as error:
                last_error = error
                if 'closed' not in str(error).lower():
                    raise
                continue
            await asyncio.sleep(0.150)
            return tab[0]
        await asyncio.sleep(0.1)
    raise RuntimeError('detail tab did not open: %s' % last_error)

detail = await _time_step(
    'click_selector_and_wait_for_new_tab',
    click_selector_and_wait_for_new_tab("#compare"),
)
await _time_step('switch_to_detail', switch(tab_id=detail))
for attempt in range(3):
    try:
        # The click helper waits for the selector inside its own deadline, so
        # a separate wait_for_selector round trip is unnecessary.
        await _time_step('click_approve', click_selector('#approve', timeout=15))
        await _time_step(
            'wait_for_approval',
            wait_js("document.getElementById('approved').textContent === 'approved'", timeout=5),
        )
        break
    except RuntimeError:
        if attempt == 2:
            raise
        detail = await open_detail()
        await switch(tab_id=detail)
await _time_step('switch_to_original', switch(tab_id=original))
await _time_step(
    'wait_for_original_status',
    wait_js("document.getElementById('status').textContent === 'approved:42'"),
)
# Close the detail tab after focus returns to the original tab. The close
# action then skips focus repair because the closing target is in the
# background.
await _time_step('close_detail', close(tab_id=detail))
print(_json.dumps({
    "status": await _time_step('read_status', evaluate("document.getElementById('status').textContent")),
    "original_title": await _time_step('read_original_title', evaluate("document.title")),
    "step_ms": {name: round(value, 3) for name, value in _step_ms.items()},
}))
# variant c trailing comment
