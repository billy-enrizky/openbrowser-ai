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
fn recognizes_path_read_and_write() {
    let source = "Path('/tmp/openbrowser-native-path.txt').write_text('alpha')\ntext = Path('/tmp/openbrowser-native-path.txt').read_text()\nprint(text[:5])\n";
    let program = recognize_program(source).expect("Path read/write should be native");
    assert!(!program.structured_output);
}

#[test]
fn rejects_path_method_keywords_and_arity() {
    let keyword = "Path('/tmp/x').write_text('x', encoding='utf-8')\n";
    let error = recognize_program(keyword).expect_err("Path method keywords must reject");
    assert!(error.contains("Path method keyword arguments"), "{error}");

    let arity = "Path('/tmp/x').read_text('extra')\n";
    let error = recognize_program(arity).expect_err("Path.read_text arity must reject");
    assert!(error.contains("read_text takes no arguments"), "{error}");

    let constructor = "Path()\n";
    let error = recognize_program(constructor).expect_err("Path constructor arity must reject");
    assert!(error.contains("Path() requires 1 positional"), "{error}");
}

#[test]
fn recognizes_open_and_time_cache_buster() {
    let source = "url = 'http://127.0.0.1:50001/' + str(int(__import__('time').time()))\nawait navigate(url)\nopen('/tmp/openbrowser-native-open.txt', 'w').write('alpha beta')\nprint(open('/tmp/openbrowser-native-open.txt').read())\n";
    let program = recognize_program(source).expect("open and time should be native");
    assert!(!program.structured_output);
}

#[test]
fn rejects_unsupported_open_and_time_forms() {
    let cases = [
        ("open('/tmp/x', 'a')\n", "mode must be the literal"),
        (
            "open('/tmp/x', 'w', encoding='utf-8')\n",
            "unexpected keyword",
        ),
        ("open('/tmp/x').write('x')\n", "write requires a write-only"),
        ("open('/tmp/x', 'w').read()\n", "read requires a read-only"),
        ("__import__('os')\n", "limited to the time module"),
    ];
    for (source, expected) in cases {
        let error = recognize_program(source).expect_err("form must reject");
        assert!(error.contains(expected), "{source}: {error}");
    }
}

#[test]
fn accepts_multiline_unicode_and_rejects_unsupported_literals() {
    let source = "await navigate('http://127.0.0.1:50001/\u{e9}')\nprint('\u{2605} \u{b7}')\nprint('''line one\n\tline two''')\n";
    recognize_program(source).expect("multi-line unicode literals should be native");
    for ch in ['\u{0001}', '\u{00a0}', '\u{200b}', '\u{2028}'] {
        let source = format!("print('{ch}')\n");
        let error = recognize_program(&source).expect_err("unsupported literal must reject");
        assert!(error.contains("supported characters"), "{source}: {error}");
    }
}

#[test]
fn cli_accepts_ordinary_prints_without_structured_output() {
    let source = "print('alpha')\nprint('beta')\n";
    let program = recognize_program(source).expect("CLI should accept ordinary prints");
    assert!(!program.structured_output);
    assert_eq!(program.ir["body"].as_array().unwrap().len(), 2);
    let mcp = recognize_mcp_program(source).expect("MCP should accept ordinary prints");
    assert_eq!(mcp.ir["body"].as_array().unwrap().len(), 2);
}

#[test]
fn structured_print_sets_the_structured_output_flag() {
    let source = "import json as _json\nprint(_json.dumps({'ok': True}))\n";
    let program = recognize_program(source).expect("structured print should be native");
    assert!(program.structured_output);
}

#[test]
fn no_print_and_raw_print_are_native_without_structured_output() {
    let no_print = "await navigate('http://127.0.0.1:50001/')\n";
    let no_print_program =
        recognize_program(no_print).expect("action-only program should be native");
    assert!(!no_print_program.structured_output);

    let raw_print =
        "await navigate('http://127.0.0.1:50001/')\nprint(await evaluate('document.title'))\n";
    let raw_print_program = recognize_program(raw_print).expect("raw print should be native");
    assert!(!raw_print_program.structured_output);
}

#[test]
fn recognizes_slice_expressions() {
    let source = "text = await evaluate('document.body.innerText')\nprint(text[:4000])\n";
    let program = recognize_program(source).expect("slice should be native");
    assert!(!program.structured_output);
}

#[test]
fn rejects_print_keyword_arguments() {
    let source = "await navigate('about:blank')\nprint('x', flush=True)\n";
    let error = recognize_program(source).expect_err("print keywords must fall back");
    assert!(error.contains("print keyword arguments"), "{error}");
}

#[test]
fn recognizes_page_title_helper() {
    let source = "await navigate('about:blank')\ntitle = await page_title()\nprint(title)\n";
    let program = recognize_program(source).expect("page_title helper should be recognized");
    assert!(!program.structured_output);
}

#[test]
fn recognizes_int_builtin() {
    let source = "value = int('42')\nawait navigate('http://127.0.0.1:50001/')\nprint(value)\n";
    let program = recognize_program(source).expect("int builtin should be recognized");
    assert!(!program.structured_output);
}

#[test]
fn recognizes_wait_helper_and_rejects_extra_arguments() {
    let source = "await navigate('http://127.0.0.1:50001/')\nawait wait(0.1)\n";
    let program = recognize_program(source).expect("wait helper should be recognized");
    assert!(!program.structured_output);
    let error = recognize_program("await wait(0.1, 2)\n").expect_err("wait arity must reject");
    assert!(error.contains("at most 1 positional"), "{error}");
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
fn recognizes_browser_cdp_set_viewport() {
    let source = "await browser._cdp_set_viewport(390, 844, mobile=True)\nprint(await evaluate('window.innerWidth'))\n";
    let program = recognize_program(source).expect("current-session viewport should be native");
    assert!(!program.structured_output);
}

#[test]
fn rejects_unsupported_viewport_forms() {
    let cases = [
        (
            "await browser._cdp_set_viewport(390)\n",
            "requires width and height",
        ),
        (
            "await browser._cdp_set_viewport('390', 844)\n",
            "must be integer literals",
        ),
        (
            "await browser._cdp_set_viewport(0, 844)\n",
            "between 1 and 10000",
        ),
        (
            "await browser._cdp_set_viewport(390, 844, target_id='x')\n",
            "unexpected keyword argument 'target_id'",
        ),
        (
            "await browser._cdp_set_viewport(390, 844, device_scale_factor=2.0)\n",
            "unexpected keyword argument 'device_scale_factor'",
        ),
        (
            "await browser._cdp_set_viewport(390, 844, mobile=1)\n",
            "mobile must be a bool literal",
        ),
    ];
    for (source, expected) in cases {
        let error = recognize_program(source).expect_err("viewport form must reject");
        assert!(error.contains(expected), "{source}: {error}");
    }
}

#[test]
fn recognizes_browser_take_screenshot_statement() {
    let source = "await navigate('about:blank')\nawait browser.take_screenshot(path='/tmp/ob-shot.png', full_page=True)\nprint('done')\n";
    let program = recognize_program(source).expect("standalone screenshot should be native");
    assert!(!program.structured_output);
}

#[test]
fn rejects_take_screenshot_value_use_and_bad_forms() {
    let cases = [
        (
            "shot = await browser.take_screenshot(path='/tmp/x.png')\n",
            "standalone await statement",
        ),
        (
            "print(await browser.take_screenshot(path='/tmp/x.png'))\n",
            "standalone await statement",
        ),
        (
            "await browser.take_screenshot(full_page=True)\n",
            "requires a path string",
        ),
        (
            "await browser.take_screenshot('/tmp/x.png')\n",
            "keyword arguments only",
        ),
        (
            "await browser.take_screenshot(path='/tmp/x.png', format='jpeg')\n",
            "unexpected keyword argument 'format'",
        ),
        (
            "await browser.take_screenshot(path='/tmp/x.png', full_page=1)\n",
            "full_page must be a bool literal",
        ),
        (
            "await browser.take_screenshot(path='')\n",
            "path must not be empty",
        ),
    ];
    for (source, expected) in cases {
        let error = recognize_program(source).expect_err("form must reject");
        assert!(error.contains(expected), "{source}: {error}");
    }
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

#[test]
fn recognizes_send_keys_positional_and_keyword() {
    for source in [
        "await send_keys('Tab')\nprint('done')\n",
        "await send_keys(keys='Enter')\nprint('done')\n",
        "await send_keys('Control+a')\nprint('done')\n",
        "await send_keys('abc')\nprint('done')\n",
        "await send_keys('')\nprint('done')\n",
    ] {
        let program = recognize_program(source).expect("supported send_keys should be native");
        assert!(!program.structured_output);
    }
}

#[test]
fn rejects_unsupported_send_keys_forms() {
    let cases = [
        ("await send_keys()\n", "requires a string literal argument"),
        (
            "await send_keys('Tab', keys='Enter')\n",
            "multiple values for argument 'keys'",
        ),
        (
            "await send_keys(keys='Tab', keys='Enter')\n",
            "keyword argument repeated",
        ),
        (
            "await send_keys(keys=value)\n",
            "keys must be a string literal",
        ),
        (
            "await send_keys(value)\n",
            "argument must be a string literal",
        ),
        (
            "await send_keys('Tab', 'Enter')\n",
            "takes at most 1 positional argument",
        ),
        (
            "await send_keys(keys='Tab', timeout=1)\n",
            "unexpected keyword argument 'timeout'",
        ),
        ("await send_keys('Control+')\n", "outside the native subset"),
        ("await send_keys('Hyper+a')\n", "outside the native subset"),
        ("await send_keys('café')\n", "outside the native subset"),
    ];
    for (source, expected) in cases {
        let error = recognize_program(source).expect_err("send_keys form must reject");
        assert!(error.contains(expected), "{source}: {error}");
    }
}
