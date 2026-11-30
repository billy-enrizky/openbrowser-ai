//! Channel bridge tests: out-of-order background replies and arm-before-click order.

use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

use openbrowser_native_client::helper_bridge::{
    ChannelHelpers, HelperReply, HelperRequest, SendValue,
};
use openbrowser_native_client::interp::{py_repr, Interp, PyException};

#[test]
fn background_task_replies_out_of_order_and_joins_correctly() {
    let (request_tx, request_rx) = channel::<HelperRequest>();
    let (reply_tx, reply_rx) = channel::<HelperReply>();
    let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let server_log = log.clone();
    let server = thread::spawn(move || {
        while let Ok(request) = request_rx.recv() {
            let method = request.method.clone();
            server_log.lock().unwrap().push(format!(
                "{}:{}",
                if request.background { "spawn" } else { "call" },
                method
            ));
            if request.background {
                let delayed = reply_tx.clone();
                let id = request.id;
                thread::spawn(move || {
                    thread::sleep(Duration::from_millis(50));
                    let _ = delayed.send(HelperReply {
                        id,
                        result: Ok(SendValue::Int(42)),
                    });
                });
            } else {
                let _ = reply_tx.send(HelperReply {
                    id: request.id,
                    result: Ok(SendValue::Str("ok".to_string())),
                });
            }
        }
    });
    let helpers = ChannelHelpers::new(request_tx, reply_rx);
    let mut interp = Interp::new().with_helpers(Box::new(helpers));
    interp
        .run_module(
            "import asyncio\ntask = asyncio.create_task(wait_for_download(timeout=90))\nawait click_selector('#download')\noutcome = await task\n",
            "<test>",
        )
        .expect("module");
    assert_eq!(py_repr(&interp.lookup("outcome").unwrap()), "42");
    let calls = log.lock().unwrap().clone();
    assert_eq!(calls, ["spawn:wait_for_download", "call:click_selector"]);
    drop(interp);
    let _ = thread::spawn(move || server);
}

#[test]
fn send_value_round_trips_nested_structures() {
    let value = SendValue::Dict(vec![
        (
            SendValue::Str("a".to_string()),
            SendValue::List(vec![SendValue::Int(1), SendValue::None]),
        ),
        (SendValue::Str("b".to_string()), SendValue::Bool(true)),
    ]);
    let back = value.clone().into_value();
    assert_eq!(py_repr(&back), "{'a': [1, None], 'b': True}");
    assert_eq!(SendValue::from_value(&back).unwrap(), value);
}

#[test]
fn helper_failure_is_a_catchable_python_exception() {
    let (request_tx, request_rx) = channel::<HelperRequest>();
    let (reply_tx, reply_rx) = channel::<HelperReply>();
    thread::spawn(move || {
        while let Ok(request) = request_rx.recv() {
            let result = Err(PyException {
                class: "LookupError",
                message: "No element matches CSS selector '#missing' within 0 seconds".to_string(),
            });
            let _ = reply_tx.send(HelperReply {
                id: request.id,
                result,
            });
        }
    });
    let helpers = ChannelHelpers::new(request_tx, reply_rx);
    let mut interp = Interp::new().with_helpers(Box::new(helpers));
    interp
        .run_module(
            "try:\n    await click_selector('#missing')\nexcept LookupError as error:\n    message = str(error)\n",
            "<test>",
        )
        .expect("module");
    assert_eq!(
        py_repr(&interp.lookup("message").unwrap()),
        "\"No element matches CSS selector '#missing' within 0 seconds\""
    );
}
