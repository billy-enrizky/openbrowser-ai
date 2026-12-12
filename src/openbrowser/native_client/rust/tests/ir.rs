use openbrowser_native_client::ir::{recognize_mcp_program, recognize_program, RECOGNIZER_VERSION};

const TABS_PROGRAM: &str = r#"
import asyncio
import json as _json

async def wait_js(expression, timeout=15.0, interval=0.025):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await evaluate(expression):
            return True
        await asyncio.sleep(interval)
    raise RuntimeError('timeout waiting for: ' + expression)

_step_ms = {}

async def _time_step(name, operation):
    started = asyncio.get_running_loop().time()
    try:
        return await operation
    finally:
        _step_ms[name] = _step_ms.get(name, 0.0) + (asyncio.get_running_loop().time() - started) * 1000

await _time_step('navigate', navigate('http://127.0.0.1/tabs'))
tabs = await get_tabs()
original = next((tab["target_id"] for tab in tabs if tab["active"]), tabs[0]["target_id"] if tabs else None)
detail = await _time_step('popup', click_selector_and_wait_for_new_tab('#compare'))
await _time_step('switch', switch(tab_id=detail))
await _time_step('approve', click_selector('#approve', timeout=15))
await _time_step(
    'wait',
    wait_js("document.getElementById('approved').textContent === 'approved'", timeout=5),
)
await _time_step('back', switch(tab_id=original))
await _time_step('close', close(tab_id=detail))
print(_json.dumps({
    "status": await evaluate("document.getElementById('status').textContent"),
    "step_ms": {name: round(value, 3) for name, value in _step_ms.items()},
}))
"#;

#[test]
fn recognizes_the_tabs_program_shape() {
    let program = recognize_program(TABS_PROGRAM).expect("tabs program should be recognized");
    assert_eq!(RECOGNIZER_VERSION, "native-program-v2");
    let kinds: Vec<&str> = program
        .ir
        .get("defs")
        .and_then(|item| item.as_array())
        .expect("defs array")
        .iter()
        .filter_map(|item| item.get("name").and_then(|name| name.as_str()))
        .collect();
    assert!(kinds.contains(&"wait_js"));
    assert!(kinds.contains(&"_time_step"));
    let body = program
        .ir
        .get("body")
        .and_then(|item| item.as_array())
        .expect("body array");
    assert!(body.len() >= 10);
    let last = body.last().expect("last statement");
    assert_eq!(
        last.get("kind").and_then(|item| item.as_str()),
        Some("expr")
    );
}

#[test]
fn comprehension_forms_and_target_kinds_are_distinct() {
    let program = recognize_program(TABS_PROGRAM).expect("tabs program");
    let rendered = program.ir.to_string();
    for form in ["\"form\":\"generator\"", "\"form\":\"dict\""] {
        assert!(rendered.contains(form), "missing {form}");
    }
    let list_source = r#"
import asyncio
import json as _json

ids = [tab["target_id"] for tab in await get_tabs()]
print(_json.dumps({}))
"#;
    let list_program = recognize_program(list_source).expect("list comprehension program");
    assert!(list_program.ir.to_string().contains("\"form\":\"list\""));
    assert!(rendered.contains("\"kind\":\"name_target\""));
    assert!(rendered.contains("\"kind\":\"subscript_target\""));
    assert!(rendered.contains("\"kind\":\"tuple_target\""));
}

#[test]
fn drops_unreachable_definitions_without_validating_them() {
    let shipped = TABS_PROGRAM;
    let variant = TABS_PROGRAM.replace(
        "await _time_step('navigate', navigate('http://127.0.0.1/tabs'))",
        r#"async def unused_broken(callback=lambda: undefined_name, thing=1 + "x"):
    total = [item async for item in await get_tabs()]
    yield total
    return thing

await _time_step('navigate', navigate('http://127.0.0.1/tabs'))"#,
    );
    let base = recognize_program(shipped).expect("shipped program");
    let pruned = recognize_program(&variant).expect("dead definition must not be validated");
    assert_eq!(base.sha256, pruned.sha256);
    assert!(!pruned.reachable.contains("unused_broken"));
}

#[test]
fn dead_definition_bodies_are_not_serialized() {
    let variant = TABS_PROGRAM.replace(
        "await _time_step('navigate', navigate('http://127.0.0.1/tabs'))",
        r#"async def unused():
    raise RuntimeError("never")

await _time_step('navigate', navigate('http://127.0.0.1/tabs'))"#,
    );
    let program = recognize_program(&variant).expect("variant");
    let rendered = program.ir.to_string();
    assert!(!rendered.contains("never"));
}

#[test]
fn recognizes_human_click_selector() {
    let source = r#"
import asyncio
import json as _json

await navigate('http://127.0.0.1/tabs')
await human_click_selector('#target', timeout=2)
print(_json.dumps({}))
"#;
    let program = recognize_program(source).expect("human click selector program");
    assert!(program.ir.to_string().contains("human_click_selector"));
}

#[test]
fn recognizes_human_type() {
    let source = r#"
import asyncio
import json as _json

await navigate('http://127.0.0.1/form')
await human_type('hello world', typo_rate=0.03)
print(_json.dumps({}))
"#;
    let program = recognize_program(source).expect("human type program");
    assert!(program.ir.to_string().contains("human_type"));
}

#[test]
fn rejects_unknown_helper_keywords() {
    let source = r#"
import asyncio
import json as _json

await click_selector('#a', mystery=1)
print(_json.dumps({}))
"#;
    let error = recognize_program(source).expect_err("unknown keyword must reject");
    assert!(error.contains("unexpected keyword"), "{error}");
}

#[test]
fn rejects_unsupported_attributes() {
    let source = r#"
import asyncio
import json as _json

value = summary.dom_state
print(_json.dumps({}))
"#;
    let error = recognize_program(source).expect_err("attribute must reject");
    assert!(error.contains("unsupported attribute"), "{error}");
}

#[test]
fn rejects_non_ascii_string_literals() {
    let source = "import asyncio\nimport json as _json\n\nawait navigate('http://127.0.0.1:50001/\u{e9}')\nprint(_json.dumps({}))\n";
    let error = recognize_program(source).expect_err("non-ascii literal must reject");
    assert!(error.contains("printable ASCII"), "{error}");
}

#[test]
fn mcp_accepts_multiple_prints_while_cli_keeps_structured_output() {
    let source = "print('alpha')\nprint('beta')\n";
    assert!(recognize_program(source).is_err());
    let program = recognize_mcp_program(source).expect("MCP should accept ordinary prints");
    assert_eq!(program.ir["body"].as_array().unwrap().len(), 2);
}

#[test]
fn rejects_unsupported_imports() {
    let source = r#"
import os
import json as _json

print(_json.dumps({}))
"#;
    let error = recognize_program(source).expect_err("import must reject");
    assert!(error.contains("unsupported import"), "{error}");
}

#[test]
fn rejects_unknown_statements_and_expressions() {
    let source = r#"
import asyncio
import json as _json

class Thing:
    pass
print(_json.dumps({}))
"#;
    let error = recognize_program(source).expect_err("class must reject");
    assert!(error.contains("unsupported statement"), "{error}");
}

#[test]
fn helper_arity_is_preflight_checked() {
    let source = r#"
import asyncio
import json as _json

await fill_selector('#name')
print(_json.dumps({}))
"#;
    let error = recognize_program(source).expect_err("missing argument must reject");
    assert!(error.contains("requires"), "{error}");
}

#[test]
fn dead_definitions_do_not_affect_the_canonical_hash() {
    let base = recognize_program(TABS_PROGRAM).expect("base");
    let variant = TABS_PROGRAM.replace(
        "await _time_step('navigate', navigate('http://127.0.0.1/tabs'))",
        r#"async def dead_one():
    return 1

async def dead_two(where=undefined_name):
    return await missing_helper()

await _time_step('navigate', navigate('http://127.0.0.1/tabs'))"#,
    );
    let pruned = recognize_program(&variant).expect("variant");
    assert_eq!(base.sha256, pruned.sha256);
}
