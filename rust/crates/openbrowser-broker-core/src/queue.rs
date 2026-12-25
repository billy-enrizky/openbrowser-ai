use crate::capabilities::intersect_permission_mode;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const MAX_QUEUED_MESSAGES_PER_THREAD: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ThreadDraft {
    pub thread_id: String,
    pub content: String,
    pub harness_id: Option<String>,
    pub model_id: Option<String>,
    pub effort_id: Option<String>,
    pub permission_mode: Option<String>,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct QueuedMessage {
    pub queue_id: String,
    pub thread_id: String,
    pub prompt: String,
    pub permission_mode: String,
    pub order_seq: u64,
    pub created_at_ms: i64,
    pub status: String, // queued | running | steered | drained | paused | cancelled | failed
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SteerRecord {
    pub steer_id: String,
    pub run_id: String,
    pub thread_id: String,
    pub instruction: String,
    pub effective_permission_mode: String,
    pub created_at_ms: i64,
}

/// EX29: Thread queue and steer state machine.
/// Invariants:
/// - At most one active run per thread (`active_run_id`).
/// - Durable FIFO order (`order_seq` strictly monotonic).
/// - Steer attaches only to an active run and intersects permission ceiling with parent.
/// - Stop pauses queued messages; they do not auto-start.
/// - Restart reconciliation preserves queued messages and marks interrupted active runs failed.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ThreadQueueState {
    pub thread_id: String,
    pub state: String, // idle | queued | starting | running | draining | drained | cancelled | failed
    pub active_run_id: Option<String>,
    pub active_permission_mode: Option<String>,
    pub paused: bool,
    pub next_order_seq: u64,
    pub queue: VecDeque<QueuedMessage>,
    pub steers: Vec<SteerRecord>,
    pub draft: Option<ThreadDraft>,
}

impl ThreadQueueState {
    pub fn new(thread_id: &str) -> Self {
        Self {
            thread_id: thread_id.into(),
            state: "idle".into(),
            active_run_id: None,
            active_permission_mode: None,
            paused: false,
            next_order_seq: 1,
            queue: VecDeque::new(),
            steers: Vec::new(),
            draft: None,
        }
    }

    pub fn enqueue(
        &mut self,
        queue_id: String,
        prompt: String,
        permission_mode: String,
        now_ms: i64,
    ) -> Result<QueuedMessage, String> {
        if prompt.trim().is_empty() {
            return Err("queued prompt is required".into());
        }
        if self.queue.len() >= MAX_QUEUED_MESSAGES_PER_THREAD {
            return Err(format!(
                "thread queue limit ({MAX_QUEUED_MESSAGES_PER_THREAD}) reached"
            ));
        }
        let item = QueuedMessage {
            queue_id,
            thread_id: self.thread_id.clone(),
            prompt,
            permission_mode,
            order_seq: self.next_order_seq,
            created_at_ms: now_ms,
            status: "queued".into(),
        };
        self.next_order_seq += 1;
        self.queue.push_back(item.clone());
        if self.active_run_id.is_none() {
            self.state = "queued".into();
        }
        Ok(item)
    }

    pub fn start_next(&mut self, run_id: String) -> Result<QueuedMessage, String> {
        if self.active_run_id.is_some() {
            return Err("queue_starts_second_active_run: thread already has an active run".into());
        }
        if self.paused {
            return Err("thread queue is paused after stop; resume explicitly before starting".into());
        }
        let mut next = self
            .queue
            .pop_front()
            .ok_or_else(|| "thread queue is empty".to_string())?;
        next.status = "running".into();
        self.active_run_id = Some(run_id);
        self.active_permission_mode = Some(next.permission_mode.clone());
        self.state = "running".into();
        Ok(next)
    }

    pub fn steer_active(
        &mut self,
        steer_id: String,
        instruction: String,
        requested_permission: &str,
        now_ms: i64,
    ) -> Result<SteerRecord, String> {
        if instruction.trim().is_empty() {
            return Err("steer instruction is required".into());
        }
        let run_id = self
            .active_run_id
            .clone()
            .ok_or_else(|| "steer_resurrects_stopped_run: no active run to steer".to_string())?;
        let parent_perm = self
            .active_permission_mode
            .as_deref()
            .unwrap_or("supervised");
        let effective = intersect_permission_mode(parent_perm, requested_permission)?;
        let record = SteerRecord {
            steer_id,
            run_id,
            thread_id: self.thread_id.clone(),
            instruction,
            effective_permission_mode: effective,
            created_at_ms: now_ms,
        };
        self.steers.push(record.clone());
        Ok(record)
    }

    /// Stop pauses the queue so queued messages do not auto-start after a user stop.
    pub fn stop_active(&mut self) {
        self.active_run_id = None;
        self.active_permission_mode = None;
        self.paused = !self.queue.is_empty();
        for item in &mut self.queue {
            item.status = "paused".into();
        }
        self.state = "cancelled".into();
    }

    pub fn complete_active(&mut self) -> Option<QueuedMessage> {
        self.active_run_id = None;
        self.active_permission_mode = None;
        if self.queue.is_empty() {
            self.state = "drained".into();
            None
        } else if self.paused {
            self.state = "queued".into();
            None
        } else {
            self.state = "draining".into();
            self.queue.front().cloned()
        }
    }

    pub fn cancel_queued(&mut self, queue_id: &str) -> Result<QueuedMessage, String> {
        let pos = self
            .queue
            .iter()
            .position(|m| m.queue_id == queue_id)
            .ok_or_else(|| "queued message not found".to_string())?;
        let mut removed = self.queue.remove(pos).unwrap();
        removed.status = "cancelled".into();
        if self.active_run_id.is_none() && self.queue.is_empty() {
            self.state = "idle".into();
        }
        Ok(removed)
    }

    /// Reconciles after broker restart: active run is cleared to failed with receipt,
    /// queued items remain durable and paused in FIFO order.
    pub fn reconcile_after_restart(&mut self) -> Option<String> {
        let interrupted = self.active_run_id.take();
        self.active_permission_mode = None;
        if interrupted.is_some() {
            self.state = "failed".into();
            if !self.queue.is_empty() {
                self.paused = true;
                for item in &mut self.queue {
                    item.status = "paused".into();
                }
            }
        }
        interrupted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_fifo_single_active_and_steer_ceiling() {
        let mut q = ThreadQueueState::new("th-1");
        q.enqueue("q1".into(), "first".into(), "supervised".into(), 100)
            .unwrap();
        q.enqueue("q2".into(), "second".into(), "full-access".into(), 101)
            .unwrap();
        let started = q.start_next("run-1".into()).unwrap();
        assert_eq!(started.queue_id, "q1");
        assert!(q.start_next("run-2".into()).is_err());

        let steer = q
            .steer_active("st-1".into(), "focus on tests".into(), "full-access", 102)
            .unwrap();
        assert_eq!(steer.effective_permission_mode, "supervised");

        q.stop_active();
        assert!(q.paused);
        assert!(q.steer_active("st-2".into(), "late".into(), "supervised", 103).is_err());
        assert!(q.start_next("run-3".into()).is_err());
    }
}
