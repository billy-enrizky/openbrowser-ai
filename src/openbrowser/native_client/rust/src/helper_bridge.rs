//! Bridge between the synchronous interpreter and the async browser helpers.
//!
//! The interpreter runs on a blocking thread and sends helper calls over a
//! channel; the service runtime performs them on the Browser and replies. This
//! keeps the interpreter single-threaded while helpers stay async, and lets
//! `asyncio.create_task` start a helper (for example the download waiter)
//! before the next awaited helper runs.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use tokio::sync::mpsc::UnboundedSender;

use crate::interp::{exception, HelperCall, HelperRuntime, PyException, Value};
use std::rc::Rc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendValue {
    None,
    Bool(bool),
    Int(i64),
    Float(u64),
    Str(String),
    List(Vec<SendValue>),
    Tuple(Vec<SendValue>),
    Dict(Vec<(SendValue, SendValue)>),
}

impl SendValue {
    pub fn from_value(value: &Value) -> Result<SendValue, PyException> {
        Ok(match value {
            Value::None => SendValue::None,
            Value::Bool(item) => SendValue::Bool(*item),
            Value::Int(item) => SendValue::Int(*item),
            Value::Float(item) => SendValue::Float(item.to_bits()),
            Value::Str(text) => SendValue::Str(text.to_string()),
            Value::List(items) => SendValue::List(
                items
                    .borrow()
                    .iter()
                    .map(SendValue::from_value)
                    .collect::<Result<_, _>>()?,
            ),
            Value::Tuple(items) => SendValue::Tuple(
                items
                    .iter()
                    .map(SendValue::from_value)
                    .collect::<Result<_, _>>()?,
            ),
            Value::Dict(items) => SendValue::Dict(
                items
                    .borrow()
                    .iter()
                    .map(|(key, item)| {
                        Ok((SendValue::from_value(key)?, SendValue::from_value(item)?))
                    })
                    .collect::<Result<_, PyException>>()?,
            ),
            other => {
                return Err(exception(
                    "TypeError",
                    format!(
                        "value is not transferable to the helper runtime: {}",
                        crate::interp::type_name(other)
                    ),
                ))
            }
        })
    }

    pub fn into_value(self) -> Value {
        match self {
            SendValue::None => Value::None,
            SendValue::Bool(item) => Value::Bool(item),
            SendValue::Int(item) => Value::Int(item),
            SendValue::Float(bits) => Value::Float(f64::from_bits(bits)),
            SendValue::Str(text) => Value::Str(Rc::from(text.as_str())),
            SendValue::List(items) => Value::List(Rc::new(std::cell::RefCell::new(
                items.into_iter().map(SendValue::into_value).collect(),
            ))),
            SendValue::Tuple(items) => Value::Tuple(Rc::new(
                items.into_iter().map(SendValue::into_value).collect(),
            )),
            SendValue::Dict(items) => Value::Dict(Rc::new(std::cell::RefCell::new(
                items
                    .into_iter()
                    .map(|(key, item)| (key.into_value(), item.into_value()))
                    .collect(),
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HelperRequest {
    pub id: u64,
    pub method: String,
    pub args: Vec<SendValue>,
    pub kwargs: Vec<(String, SendValue)>,
    pub background: bool,
}

#[derive(Debug)]
pub struct HelperReply {
    pub id: u64,
    pub result: Result<SendValue, PyException>,
}

enum RequestSender {
    Std(Sender<HelperRequest>),
    Tokio(UnboundedSender<HelperRequest>),
}

pub struct ChannelHelpers {
    requests: RequestSender,
    replies: Receiver<HelperReply>,
    next_id: u64,
    cached: HashMap<u64, Result<SendValue, PyException>>,
}

impl ChannelHelpers {
    pub fn new(requests: Sender<HelperRequest>, replies: Receiver<HelperReply>) -> Self {
        Self {
            requests: RequestSender::Std(requests),
            replies,
            next_id: 1,
            cached: HashMap::new(),
        }
    }

    pub fn with_tokio(
        requests: UnboundedSender<HelperRequest>,
        replies: Receiver<HelperReply>,
    ) -> Self {
        Self {
            requests: RequestSender::Tokio(requests),
            replies,
            next_id: 1,
            cached: HashMap::new(),
        }
    }

    fn send(&mut self, call: HelperCall, background: bool) -> Result<u64, PyException> {
        let id = self.next_id;
        self.next_id += 1;
        let args = call
            .args
            .iter()
            .map(SendValue::from_value)
            .collect::<Result<Vec<_>, _>>()?;
        let kwargs = call
            .kwargs
            .iter()
            .map(|(key, value)| Ok((key.clone(), SendValue::from_value(value)?)))
            .collect::<Result<Vec<_>, PyException>>()?;
        let request = HelperRequest {
            id,
            method: call.name,
            args,
            kwargs,
            background,
        };
        match &self.requests {
            RequestSender::Std(sender) => sender
                .send(request)
                .map_err(|_| exception("RuntimeError", "helper runtime is not available"))?,
            RequestSender::Tokio(sender) => sender
                .send(request)
                .map_err(|_| exception("RuntimeError", "helper runtime is not available"))?,
        }
        Ok(id)
    }

    fn wait(&mut self, id: u64) -> Result<SendValue, PyException> {
        if let Some(result) = self.cached.remove(&id) {
            return result;
        }
        loop {
            let reply = self
                .replies
                .recv()
                .map_err(|_| exception("RuntimeError", "helper runtime stopped"))?;
            if reply.id == id {
                return reply.result;
            }
            self.cached.insert(reply.id, reply.result);
        }
    }
}

impl HelperRuntime for ChannelHelpers {
    fn call(&mut self, call: HelperCall) -> Result<Value, PyException> {
        let id = self.send(call, false)?;
        self.wait(id).map(SendValue::into_value)
    }

    fn spawn(&mut self, call: HelperCall) -> Result<u64, PyException> {
        self.send(call, true)
    }

    fn join(&mut self, id: u64) -> Result<Value, PyException> {
        self.wait(id).map(SendValue::into_value)
    }
}
