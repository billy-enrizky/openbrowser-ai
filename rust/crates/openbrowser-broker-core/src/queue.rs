use crate::capabilities::intersect_permission_mode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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
    /// Broker-validated, redacted page data for tabs mentioned with `@tab:<id>`.
    /// This stays in durable queue storage until the queued run starts and is never
    /// part of the client or event projection returned by `public_view`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mention_context: Option<Value>,
    /// Broker-validated flat provenance retained for the run record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Value>,
}

impl QueuedMessage {
    /// The queue item shape sent to clients and events. Private mention data is never included.
    pub fn public_view(&self) -> Value {
        json!({
            "queue_id": &self.queue_id,
            "thread_id": &self.thread_id,
            "prompt": &self.prompt,
            "permission_mode": &self.permission_mode,
            "order_seq": self.order_seq,
            "created_at_ms": self.created_at_ms,
            "status": &self.status,
        })
    }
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
        self.enqueue_with_metadata(queue_id, prompt, permission_mode, None, None, now_ms)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_with_metadata(
        &mut self,
        queue_id: String,
        prompt: String,
        permission_mode: String,
        mention_context: Option<Value>,
        provenance: Option<Value>,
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
            status: if self.paused {
                "paused".into()
            } else {
                "queued".into()
            },
            mention_context,
            provenance,
        };
        self.next_order_seq += 1;
        self.queue.push_back(item.clone());
        if self.active_run_id.is_none() && !self.paused {
            self.state = "queued".into();
        }
        Ok(item)
    }

    /// The public queue shape sent to clients and events. Per-message private context is omitted.
    pub fn public_view(&self) -> Value {
        json!({
            "thread_id": &self.thread_id,
            "state": &self.state,
            "active_run_id": &self.active_run_id,
            "active_permission_mode": &self.active_permission_mode,
            "paused": self.paused,
            "next_order_seq": self.next_order_seq,
            "queue": self.queue.iter().map(QueuedMessage::public_view).collect::<Vec<_>>(),
            "steers": &self.steers,
            "draft": &self.draft,
        })
    }

    pub fn start_next(&mut self, run_id: String) -> Result<QueuedMessage, String> {
        if self.active_run_id.is_some() {
            return Err("queue_starts_second_active_run: thread already has an active run".into());
        }
        if self.paused {
            return Err(
                "thread queue is paused after stop; resume explicitly before starting".into(),
            );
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

    /// Stops only when `run_id` is still the active run. A stale stop for an older run
    /// must never clear or pause a newer run on the same thread.
    pub fn stop_active_run(&mut self, run_id: &str) -> bool {
        if self.active_run_id.as_deref() != Some(run_id) {
            return false;
        }
        self.stop_active();
        true
    }

    pub fn complete_active(&mut self) -> Option<QueuedMessage> {
        self.active_run_id.as_ref()?;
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

    /// Explicit resume after a user stop. Paused items return to `queued`; the caller
    /// then pops the front item with `start_drained`.
    pub fn resume_after_stop(&mut self) -> bool {
        if !self.paused || self.queue.is_empty() || self.active_run_id.is_some() {
            return false;
        }
        self.paused = false;
        for item in &mut self.queue {
            if item.status == "paused" {
                item.status = "queued".into();
            }
        }
        self.state = "queued".into();
        true
    }

    /// Explicit resume for either a stop-paused queue or a queue that became idle
    /// without an active run (for example after a failed drain spawn). Automatic
    /// draining owns the `draining` state and must not be raced. Messages that
    /// failed to start are kept as failed records and skipped; resume starts the
    /// next waiting message.
    pub fn resume_pending(&mut self) -> bool {
        if self.active_run_id.is_some() || self.state == "draining" {
            return false;
        }
        if self.queue.is_empty() {
            return false;
        }
        while self
            .queue
            .front()
            .is_some_and(|item| item.status == "failed")
        {
            self.queue.pop_front();
        }
        if self.queue.is_empty() {
            self.paused = false;
            self.state = "idle".into();
            return false;
        }
        self.paused = false;
        for item in &mut self.queue {
            if item.status == "paused" {
                item.status = "queued".into();
            }
        }
        self.state = "queued".into();
        true
    }

    /// A message that could not start during an automatic drain is marked failed
    /// and the queue pauses so the thread never stays stuck in `draining`. Only
    /// the message that was draining can fail.
    pub fn drain_failed(&mut self, queue_id: &str) -> bool {
        if self.state != "draining" {
            return false;
        }
        let Some(front) = self.queue.front_mut() else {
            return false;
        };
        if front.queue_id != queue_id {
            return false;
        }
        front.status = "failed".into();
        self.paused = true;
        self.state = "queued".into();
        true
    }

    /// Atomically pops the expected front queue item for an automatic drain or an
    /// explicit resume, then marks it the active run.
    pub fn start_drained(
        &mut self,
        queue_id: &str,
        run_id: String,
    ) -> Result<QueuedMessage, String> {
        if self.active_run_id.is_some() {
            return Err("queue_starts_second_active_run: thread already has an active run".into());
        }
        if self.paused {
            return Err(
                "thread queue is paused after stop; resume explicitly before starting".into(),
            );
        }
        let front = self
            .queue
            .front()
            .ok_or_else(|| "thread queue is empty".to_string())?;
        if front.queue_id != queue_id {
            return Err("queue_front_changed".into());
        }
        let mut next = self.queue.pop_front().unwrap();
        next.status = "running".into();
        self.active_run_id = Some(run_id);
        self.active_permission_mode = Some(next.permission_mode.clone());
        self.state = "running".into();
        Ok(next)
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
            self.paused = false;
            self.state = "idle".into();
        }
        Ok(removed)
    }

    /// A queued run whose terminal could not start is restored to the front and the
    /// queue is paused for an explicit retry. The prompt is never silently dropped.
    pub fn fail_active(&mut self, restore_front: Option<QueuedMessage>) {
        self.active_run_id = None;
        self.active_permission_mode = None;
        if let Some(mut item) = restore_front {
            item.status = "paused".into();
            self.queue.push_front(item);
        }
        if self.queue.is_empty() {
            self.paused = false;
            self.state = "idle".into();
        } else {
            self.paused = true;
            for item in &mut self.queue {
                if item.status == "queued" {
                    item.status = "paused".into();
                }
            }
            self.state = "failed".into();
        }
    }

    /// Reconciles after broker restart: active run is cleared to failed with receipt,
    /// queued items remain durable and paused in FIFO order. Buffered work never
    /// auto-starts after a restart; it requires explicit resume.
    pub fn reconcile_after_restart(&mut self) -> Option<String> {
        let interrupted = self.active_run_id.take();
        self.active_permission_mode = None;
        if interrupted.is_some() {
            self.state = "failed".into();
        }
        if !self.queue.is_empty() {
            self.paused = true;
            for item in &mut self.queue {
                if item.status != "running" {
                    item.status = "paused".into();
                }
            }
            if interrupted.is_none() && self.state != "failed" {
                self.state = "queued".into();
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
        assert!(q
            .steer_active("st-2".into(), "late".into(), "supervised", 103)
            .is_err());
        assert!(q.start_next("run-3".into()).is_err());
    }

    #[test]
    fn drains_next_after_completion_and_never_drains_after_stop() {
        let mut q = ThreadQueueState::new("th-2");
        q.enqueue("q1".into(), "first".into(), "supervised".into(), 1)
            .unwrap();
        q.enqueue("q2".into(), "second".into(), "supervised".into(), 2)
            .unwrap();
        q.start_next("run-1".into()).unwrap();
        let next = q
            .complete_active()
            .expect("front queued item returned for drain");
        assert_eq!(next.queue_id, "q2");
        assert_eq!(q.state, "draining");
        let started = q.start_drained("q2", "run-2".into()).unwrap();
        assert_eq!(started.queue_id, "q2");
        assert_eq!(q.active_run_id.as_deref(), Some("run-2"));
        assert_eq!(q.state, "running");
        q.enqueue("q3".into(), "third".into(), "supervised".into(), 3)
            .unwrap();
        // A stop clears the active run and pauses the queue. A late terminal exit must not drain.
        q.stop_active();
        assert_eq!(q.complete_active(), None);
        assert_eq!(q.state, "cancelled");
        assert!(q.paused);
        assert!(q.start_drained("q3", "run-3".into()).is_err());
        assert_eq!(q.queue.front().unwrap().queue_id, "q3");
        assert_eq!(q.queue.front().unwrap().status, "paused");
    }

    #[test]
    fn explicit_resume_returns_paused_items_to_queued() {
        let mut q = ThreadQueueState::new("th-3");
        q.enqueue("q1".into(), "first".into(), "supervised".into(), 1)
            .unwrap();
        q.start_next("run-1".into()).unwrap();
        q.enqueue("q2".into(), "second".into(), "supervised".into(), 2)
            .unwrap();
        q.stop_active();
        assert!(q.paused);
        assert!(q.resume_after_stop());
        assert!(!q.paused);
        assert_eq!(q.queue.front().unwrap().status, "queued");
        let started = q.start_drained("q2", "run-2".into()).unwrap();
        assert_eq!(started.status, "running");
        assert_eq!(q.active_run_id.as_deref(), Some("run-2"));
        assert!(!q.resume_after_stop());
    }

    #[test]
    fn stale_stop_does_not_pause_new_run_and_cancel_clears_pause() {
        let mut q = ThreadQueueState::new("th-4");
        q.enqueue("q1".into(), "first".into(), "supervised".into(), 1)
            .unwrap();
        q.start_next("run-new".into()).unwrap();
        q.enqueue("q2".into(), "second".into(), "supervised".into(), 2)
            .unwrap();
        assert!(!q.stop_active_run("run-old"));
        assert_eq!(q.active_run_id.as_deref(), Some("run-new"));
        assert!(!q.paused);
        q.cancel_queued("q2").unwrap();
        q.stop_active_run("run-new");
        assert!(!q.paused);
        assert_eq!(q.state, "cancelled");
    }

    #[test]
    fn restart_pauses_buffered_work_until_explicit_resume() {
        let mut q = ThreadQueueState::new("th-5");
        q.enqueue("q1".into(), "first".into(), "supervised".into(), 1)
            .unwrap();
        assert_eq!(q.state, "queued");
        assert!(q.reconcile_after_restart().is_none());
        assert!(q.paused);
        assert_eq!(q.queue.front().unwrap().status, "paused");
        assert!(q.resume_pending());
        assert!(!q.paused);
        let started = q.start_drained("q1", "run-1".into()).unwrap();
        assert_eq!(started.status, "running");
    }

    #[test]
    fn a_drain_failure_marks_the_front_failed_and_resume_skips_it() {
        let mut q = ThreadQueueState::new("th-7");
        q.enqueue("q1".into(), "first".into(), "supervised".into(), 1)
            .unwrap();
        q.enqueue("q2".into(), "second".into(), "supervised".into(), 2)
            .unwrap();
        q.start_next("run-1".into()).unwrap();
        let next = q.complete_active().unwrap();
        assert_eq!(next.queue_id, "q2");
        assert_eq!(q.state, "draining");
        assert!(!q.drain_failed("q1"), "only the draining message can fail");
        assert!(q.drain_failed("q2"));
        assert_eq!(q.state, "queued");
        assert!(q.paused);
        assert_eq!(q.queue.front().unwrap().status, "failed");
        q.enqueue("q3".into(), "third".into(), "supervised".into(), 3)
            .unwrap();
        assert!(q.resume_pending());
        assert!(!q.paused);
        assert_eq!(q.queue.len(), 1);
        assert_eq!(q.queue.front().unwrap().queue_id, "q3");
        assert_eq!(q.queue.front().unwrap().status, "queued");
    }

    #[test]
    fn queued_metadata_roundtrips_and_legacy_rows_still_load() {
        let mut q = ThreadQueueState::new("th-meta");
        let context = json!([{
            "tab_id": 2,
            "scope": "in-scope",
            "title": "Guide",
            "url": "https://docs.example.com",
            "text": "Visible page text",
            "truncated": false
        }]);
        let provenance = json!({
            "kind": "user",
            "surface": "thread-composer",
            "mentioned_tab_count": 1,
            "mentioned_tabs": "tab:2@https://docs.example.com#in-scope"
        });
        let item = q
            .enqueue_with_metadata(
                "q-meta".into(),
                "inspect @tab:2".into(),
                "supervised".into(),
                Some(context.clone()),
                Some(provenance.clone()),
                100,
            )
            .unwrap();
        assert_eq!(item.mention_context.as_ref(), Some(&context));
        assert_eq!(item.provenance.as_ref(), Some(&provenance));

        let persisted = serde_json::to_value(&q).unwrap();
        assert_eq!(persisted["queue"][0]["mention_context"], context);
        assert_eq!(persisted["queue"][0]["provenance"], provenance);
        let loaded: ThreadQueueState = serde_json::from_value(persisted).unwrap();
        assert_eq!(
            loaded.queue.front().unwrap().mention_context.as_ref(),
            Some(&context)
        );
        assert_eq!(
            loaded.queue.front().unwrap().provenance.as_ref(),
            Some(&provenance)
        );

        let public = q.public_view();
        assert!(public["queue"][0].get("mention_context").is_none());
        assert!(public["queue"][0].get("provenance").is_none());
        assert_eq!(public["queue"][0]["prompt"], "inspect @tab:2");

        let legacy = json!({
            "queue_id": "q-old",
            "thread_id": "th-meta",
            "prompt": "before metadata",
            "permission_mode": "supervised",
            "order_seq": 7,
            "created_at_ms": 99,
            "status": "queued"
        });
        let old: QueuedMessage = serde_json::from_value(legacy).unwrap();
        assert!(old.mention_context.is_none());
        assert!(old.provenance.is_none());
    }

    #[test]
    fn failed_drain_restores_prompt_and_pauses_queue() {
        let mut q = ThreadQueueState::new("th-6");
        q.enqueue("q1".into(), "first".into(), "supervised".into(), 1)
            .unwrap();
        q.enqueue("q2".into(), "second".into(), "supervised".into(), 2)
            .unwrap();
        q.start_next("run-1".into()).unwrap();
        let next = q.complete_active().unwrap();
        assert_eq!(q.state, "draining");
        let started = q.start_drained(&next.queue_id, "run-2".into()).unwrap();
        assert_eq!(started.queue_id, "q2");
        q.fail_active(Some(started));
        assert_eq!(q.active_run_id, None);
        assert!(q.paused);
        assert_eq!(q.state, "failed");
        assert_eq!(q.queue.len(), 1);
        assert_eq!(q.queue.front().unwrap().queue_id, "q2");
        assert_eq!(q.queue.front().unwrap().status, "paused");
    }
}
