//! Async subset and helper-runtime protocol tests with a mock runtime.

use std::cell::RefCell;
use std::rc::Rc;

use openbrowser_native_client::interp::{
    py_repr, ExecError, HelperCall, HelperRuntime, Interp, PyException,
};

#[derive(Default)]
struct MockLog {
    calls: RefCell<Vec<String>>,
}

struct MockHelpers {
    log: Rc<MockLog>,
}

impl HelperRuntime for MockHelpers {
    fn call(
        &mut self,
        call: HelperCall,
    ) -> Result<openbrowser_native_client::interp::Value, PyException> {
        self.log
            .calls
            .borrow_mut()
            .push(format!("call:{}", call.name));
        Ok(openbrowser_native_client::interp::Value::Str(Rc::from(
            "done",
        )))
    }
    fn spawn(&mut self, call: HelperCall) -> Result<u64, PyException> {
        self.log
            .calls
            .borrow_mut()
            .push(format!("spawn:{}", call.name));
        Ok(7)
    }
    fn join(&mut self, id: u64) -> Result<openbrowser_native_client::interp::Value, PyException> {
        self.log.calls.borrow_mut().push(format!("join:{id}"));
        Ok(openbrowser_native_client::interp::Value::Int(42))
    }
}

#[test]
fn await_helper_and_async_user_function() {
    let log = Rc::new(MockLog::default());
    let mut interp = Interp::new().with_helpers(Box::new(MockHelpers { log: log.clone() }));
    interp
        .run_module("import asyncio\nimport json as _json\nasync def run(url):\n    await navigate(url)\n    return 7\ny = await run('http://x')\n", "<test>")
        .expect("module");
    assert_eq!(py_repr(&interp.lookup("y").unwrap()), "7");
    assert_eq!(log.calls.borrow().as_slice(), ["call:navigate"]);
}

#[test]
fn create_task_arms_before_the_next_awaited_helper() {
    let log = Rc::new(MockLog::default());
    let mut interp = Interp::new().with_helpers(Box::new(MockHelpers { log: log.clone() }));
    interp
        .run_module(
            "import asyncio\nimport json as _json\ntask = asyncio.create_task(wait_for_download(timeout=90))\nawait click_selector('#download')\noutcome = await task\n",
            "<test>",
        )
        .expect("module");
    assert_eq!(py_repr(&interp.lookup("outcome").unwrap()), "42");
    assert_eq!(
        log.calls.borrow().as_slice(),
        ["spawn:wait_for_download", "call:click_selector", "join:7"]
    );
}

#[test]
fn event_loop_time_is_monotonic_float() {
    let mut interp = Interp::new();
    interp
        .run_module(
            "import asyncio\nvalue = asyncio.get_event_loop().time()\n",
            "<test>",
        )
        .expect("module");
    let value = interp.lookup("value").expect("value");
    match value {
        openbrowser_native_client::interp::Value::Float(_) => {}
        other => panic!("expected float, got {other:?}"),
    }
}

#[test]
fn json_dumps_serializes_supported_values() {
    let mut interp = Interp::new();
    interp
        .run_module(
            "import json as _json\nvalue = _json.dumps({'a': [1, None, True]})\n",
            "<test>",
        )
        .expect("module");
    let value = interp.lookup("value").expect("value");
    assert_eq!(py_repr(&value), "'{\"a\":[1,null,true]}'");
}

#[test]
fn awaiting_a_non_coroutine_is_a_type_error() {
    let mut interp = Interp::new();
    let error = interp.eval_source("await 1").unwrap_err();
    match error {
        ExecError::Py(error) => assert_eq!(error.class, "TypeError"),
        ExecError::Unsupported(reason) => panic!("unexpected unsupported: {reason}"),
    }
}
