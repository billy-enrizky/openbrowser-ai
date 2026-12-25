use crate::capabilities::intersect_permission_mode;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const MAX_OBSERVED_WORKERS: usize = 64;
pub const MAX_OBSERVED_WORKERS_BYTES: usize = 32_768;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerRecord {
    pub worker_id: String,
    pub thread_id: String,
    pub worktree_slug: String,
    pub harness_id: String,
    pub model_id: String,
    pub permission_mode: String,
    pub status: String, // starting | working | completed | failed | interrupted | stopped
    pub summary: String,
    pub started_at_ms: i64,
    pub updated_at_ms: i64,
}

impl WorkerRecord {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.status.as_str(),
            "completed" | "failed" | "interrupted" | "stopped"
        )
    }
}

/// EX32 / EX38: Orchestrator and parallel worker coordinator.
/// Invariants:
/// - Each worker owns a distinct thread_id and distinct worktree_slug.
/// - Worker permission mode is strictly `parent_permission ∩ requested_permission`.
/// - Parent stop propagates to every active worker before parent reaches terminal state.
/// - Parent completion is refused while any worker is still active.
/// - Terminal worker status never reverts to active except via explicit `resume_agent`.
/// - Restart reconciliation never leaves a worker active.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrchestratorRun {
    pub orchestrator_id: String,
    pub parent_thread_id: String,
    pub parent_permission_mode: String,
    pub max_parallel_workers: usize,
    pub state: String, // idle | planning | launching | running | stopping | completed | failed | cancelled
    pub workers: Vec<WorkerRecord>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

impl OrchestratorRun {
    pub fn new(
        orchestrator_id: String,
        parent_thread_id: String,
        parent_permission_mode: String,
        max_parallel_workers: usize,
        now_ms: i64,
    ) -> Self {
        Self {
            orchestrator_id,
            parent_thread_id,
            parent_permission_mode,
            max_parallel_workers: max_parallel_workers.clamp(1, MAX_OBSERVED_WORKERS),
            state: "planning".into(),
            workers: Vec::new(),
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        }
    }

    pub fn add_worker(
        &mut self,
        worker_id: String,
        thread_id: String,
        worktree_slug: String,
        harness_id: String,
        model_id: String,
        requested_permission: &str,
        summary: String,
        now_ms: i64,
    ) -> Result<WorkerRecord, String> {
        if self.workers.len() >= self.max_parallel_workers.min(MAX_OBSERVED_WORKERS) {
            return Err("parallel worker cap reached".into());
        }
        if self.workers.iter().any(|w| w.worker_id == worker_id) {
            return Err("duplicate_event_duplicates_worker: worker_id already exists".into());
        }
        if thread_id == self.parent_thread_id
            || self.workers.iter().any(|w| w.thread_id == thread_id)
        {
            return Err("each worker requires its own isolated thread_id".into());
        }
        if worktree_slug.trim().is_empty()
            || self
                .workers
                .iter()
                .any(|w| w.worktree_slug == worktree_slug)
        {
            return Err(
                "shared_worktree_collision: each worker must own a unique worktree_slug".into(),
            );
        }
        let effective_perm =
            intersect_permission_mode(&self.parent_permission_mode, requested_permission)?;
        let record = WorkerRecord {
            worker_id,
            thread_id,
            worktree_slug,
            harness_id,
            model_id,
            permission_mode: effective_perm,
            status: "starting".into(),
            summary,
            started_at_ms: now_ms,
            updated_at_ms: now_ms,
        };
        self.workers.push(record.clone());
        let bytes = serde_json::to_vec(&self.workers).unwrap_or_default().len();
        if bytes > MAX_OBSERVED_WORKERS_BYTES {
            self.workers.pop();
            return Err("worker list exceeds 32 KiB bound".into());
        }
        self.state = "running".into();
        self.updated_at_ms = now_ms;
        Ok(record)
    }

    pub fn update_worker_status(
        &mut self,
        worker_id: &str,
        next_status: &str,
        explicit_resume: bool,
        now_ms: i64,
    ) -> Result<(), String> {
        let worker = self
            .workers
            .iter_mut()
            .find(|w| w.worker_id == worker_id)
            .ok_or_else(|| "unknown worker_id".to_string())?;
        let next_active = matches!(next_status, "starting" | "working");
        if worker.is_terminal() && next_active && !explicit_resume {
            return Err(
                "terminal_worker_reverts_working: terminal worker cannot revert to active without resume_agent"
                    .into(),
            );
        }
        worker.status = next_status.into();
        worker.updated_at_ms = now_ms;
        self.updated_at_ms = now_ms;
        Ok(())
    }

    pub fn active_worker_count(&self) -> usize {
        self.workers.iter().filter(|w| !w.is_terminal()).count()
    }

    pub fn stop_parent(&mut self, now_ms: i64) -> Vec<String> {
        self.state = "stopping".into();
        let mut stopped = Vec::new();
        for w in &mut self.workers {
            if !w.is_terminal() {
                w.status = "stopped".into();
                w.updated_at_ms = now_ms;
                stopped.push(w.worker_id.clone());
            }
        }
        self.state = "cancelled".into();
        self.updated_at_ms = now_ms;
        stopped
    }

    pub fn complete_parent(&mut self, now_ms: i64) -> Result<(), String> {
        if self.active_worker_count() > 0 {
            return Err(
                "parent_complete_with_running_workers: cannot complete parent while workers are active"
                    .into(),
            );
        }
        self.state = "completed".into();
        self.updated_at_ms = now_ms;
        Ok(())
    }

    pub fn reconcile_after_restart(&mut self, now_ms: i64) -> usize {
        let mut reconciled = 0;
        for w in &mut self.workers {
            if !w.is_terminal() {
                w.status = "failed".into();
                w.updated_at_ms = now_ms;
                reconciled += 1;
            }
        }
        if matches!(self.state.as_str(), "launching" | "running" | "stopping") {
            self.state = "failed".into();
            self.updated_at_ms = now_ms;
        }
        reconciled
    }

    pub fn validate_invariants(&self) -> Result<(), String> {
        let mut slugs = BTreeSet::new();
        for w in &self.workers {
            if !slugs.insert(&w.worktree_slug) {
                return Err("shared_worktree_collision".into());
            }
            let bounded = intersect_permission_mode(&self.parent_permission_mode, &w.permission_mode)?;
            if bounded != w.permission_mode {
                return Err("worker_escalates_permission".into());
            }
        }
        if self.state == "completed" && self.active_worker_count() > 0 {
            return Err("parent_complete_with_running_workers".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_worker_isolation_permission_and_parent_stop() {
        let mut orch = OrchestratorRun::new("orch-1".into(), "th-parent".into(), "supervised".into(), 4, 100);
        let w = orch
            .add_worker("w-1".into(), "th-w1".into(), "wt-w1".into(), "codex".into(), "gpt-5.6-luna".into(), "full-access", "task 1".into(), 101)
            .unwrap();
        assert_eq!(w.permission_mode, "supervised");
        assert!(orch
            .add_worker("w-2".into(), "th-w2".into(), "wt-w1".into(), "codex".into(), "gpt-5.6-luna".into(), "supervised", "task 2".into(), 102)
            .is_err());
        assert!(orch.complete_parent(103).is_err());

        let stopped = orch.stop_parent(104);
        assert_eq!(stopped, vec!["w-1"]);
        assert_eq!(orch.active_worker_count(), 0);
        assert!(orch.update_worker_status("w-1", "working", false, 105).is_err());
    }
}
