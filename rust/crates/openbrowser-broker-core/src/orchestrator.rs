use crate::capabilities::intersect_permission_mode;
use crate::queue::SteerRecord;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const MAX_OBSERVED_WORKERS: usize = 64;
pub const MAX_OBSERVED_WORKERS_BYTES: usize = 32_768;
pub const MAX_WORKER_STEERS: usize = 20;
pub const MAX_WORKER_STEER_INSTRUCTION_BYTES: usize = 4_096;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerRecord {
    pub worker_id: String,
    pub thread_id: String,
    pub worktree_slug: String,
    pub harness_id: String,
    pub model_id: String,
    pub permission_mode: String,
    pub status: String,
    pub summary: String,
    pub started_at_ms: i64,
    pub updated_at_ms: i64,
    #[serde(default)]
    pub worktree_id: Option<String>,
    #[serde(default)]
    pub worktree_path: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    #[serde(default)]
    pub effort_id: Option<String>,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub terminal_id: Option<String>,
    #[serde(default)]
    pub pid: Option<u32>,
    #[serde(default)]
    pub pgid: Option<i32>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub process_tree_gone: Option<bool>,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub finished_at_ms: Option<i64>,
    #[serde(default)]
    pub steers: Vec<SteerRecord>,
}

impl WorkerRecord {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.status.as_str(),
            "completed" | "failed" | "interrupted" | "stopped"
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRunSync {
    pub worker: WorkerRecord,
    pub orchestrator_transition: Option<String>,
}

/// EX32 / EX38: Orchestrator and parallel worker coordinator.
/// Invariants:
/// - Each worker owns a distinct thread_id, worktree_slug, worktree_id, and child run.
/// - A worker becomes `working` only after its thread, worktree, run, and terminal are attached.
/// - Worker permission mode is strictly `parent_permission ∩ requested_permission`.
/// - Parent stop propagates to every active worker and its child run before terminal state.
/// - Parent completion is refused while any worker is still active.
/// - Terminal worker status never reverts to active except via explicit `resume_agent`.
/// - Restart reconciliation marks active workers and child runs failed and persists the result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrchestratorRun {
    pub orchestrator_id: String,
    pub parent_thread_id: String,
    pub parent_permission_mode: String,
    pub max_parallel_workers: usize,
    pub state: String,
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

    pub fn mark_launching(&mut self, now_ms: i64) {
        if self.state == "planning" {
            self.state = "launching".into();
            self.updated_at_ms = now_ms;
        }
    }

    pub fn mark_running(&mut self, now_ms: i64) {
        if matches!(self.state.as_str(), "planning" | "launching") {
            self.state = "running".into();
            self.updated_at_ms = now_ms;
        }
    }

    pub fn begin_stop(&mut self, now_ms: i64) {
        if !self.is_terminal() {
            self.state = "stopping".into();
            self.updated_at_ms = now_ms;
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self.state.as_str(), "completed" | "failed" | "cancelled")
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
            worktree_id: None,
            worktree_path: None,
            branch: None,
            effort_id: None,
            run_id: None,
            terminal_id: None,
            pid: None,
            pgid: None,
            error: None,
            process_tree_gone: None,
            exit_code: None,
            finished_at_ms: None,
            steers: Vec::new(),
        };
        self.workers.push(record.clone());
        let bytes = serde_json::to_vec(&self.workers).unwrap_or_default().len();
        if bytes > MAX_OBSERVED_WORKERS_BYTES {
            self.workers.pop();
            return Err("worker list exceeds 32 KiB bound".into());
        }
        if self.state != "launching" {
            self.state = "running".into();
        }
        self.updated_at_ms = now_ms;
        Ok(record)
    }

    pub fn attach_worktree(
        &mut self,
        worker_id: &str,
        worktree_id: String,
        worktree_path: String,
        branch: String,
        worktree_slug: String,
        now_ms: i64,
    ) -> Result<WorkerRecord, String> {
        if worktree_id.trim().is_empty()
            || worktree_path.trim().is_empty()
            || branch.trim().is_empty()
            || worktree_slug.trim().is_empty()
        {
            return Err("worker_worktree_incomplete: worktree attachment is required".into());
        }
        if self.workers.iter().any(|w| {
            w.worker_id != worker_id && w.worktree_id.as_deref() == Some(worktree_id.as_str())
        }) {
            return Err("shared_worktree_collision: worktree_id already attached".into());
        }
        let worker = self
            .workers
            .iter_mut()
            .find(|w| w.worker_id == worker_id)
            .ok_or_else(|| "unknown worker_id".to_string())?;
        if worker.is_terminal() {
            return Err(
                "terminal_worker_reverts_working: cannot attach to a terminal worker".into(),
            );
        }
        worker.worktree_id = Some(worktree_id);
        worker.worktree_path = Some(worktree_path);
        worker.branch = Some(branch);
        worker.worktree_slug = worktree_slug;
        worker.updated_at_ms = now_ms;
        self.updated_at_ms = now_ms;
        Ok(worker.clone())
    }

    pub fn attach_run(
        &mut self,
        worker_id: &str,
        run_id: String,
        terminal_id: String,
        pid: Option<u32>,
        pgid: Option<i32>,
        now_ms: i64,
    ) -> Result<WorkerRecord, String> {
        if run_id.trim().is_empty() || terminal_id.trim().is_empty() {
            return Err("worker_working_without_run: run and terminal are required".into());
        }
        if self
            .workers
            .iter()
            .any(|w| w.worker_id != worker_id && w.run_id.as_deref() == Some(run_id.as_str()))
        {
            return Err(
                "duplicate_worker_run: child run is already owned by another worker".into(),
            );
        }
        let worker = self
            .workers
            .iter_mut()
            .find(|w| w.worker_id == worker_id)
            .ok_or_else(|| "unknown worker_id".to_string())?;
        if worker.is_terminal() {
            return Err(
                "terminal_worker_reverts_working: cannot attach a run to a terminal worker".into(),
            );
        }
        if worker.worktree_id.as_deref().unwrap_or("").is_empty()
            || worker.worktree_path.as_deref().unwrap_or("").is_empty()
        {
            return Err(
                "worker_working_without_worktree: worktree must be attached before run".into(),
            );
        }
        worker.run_id = Some(run_id);
        worker.terminal_id = Some(terminal_id);
        worker.pid = pid;
        worker.pgid = pgid;
        worker.status = "working".into();
        worker.error = None;
        worker.finished_at_ms = None;
        worker.updated_at_ms = now_ms;
        let snapshot = worker.clone();
        self.state = "running".into();
        self.updated_at_ms = now_ms;
        Ok(snapshot)
    }

    pub fn record_launch_failure(
        &mut self,
        worker_id: &str,
        error: String,
        now_ms: i64,
    ) -> Result<WorkerRecord, String> {
        let worker = self
            .workers
            .iter_mut()
            .find(|w| w.worker_id == worker_id)
            .ok_or_else(|| "unknown worker_id".to_string())?;
        if worker.is_terminal() {
            return Err("terminal_worker_reverts_working: cannot fail a terminal worker".into());
        }
        worker.status = "failed".into();
        worker.error = Some(error);
        worker.finished_at_ms = Some(now_ms);
        worker.updated_at_ms = now_ms;
        worker.process_tree_gone = Some(true);
        let snapshot = worker.clone();
        self.refresh_aggregate_state(now_ms);
        Ok(snapshot)
    }

    pub fn apply_run_outcome(
        &mut self,
        run_id: &str,
        run_status: &str,
        error: Option<&str>,
        exit_code: Option<i32>,
        process_tree_gone: Option<bool>,
        now_ms: i64,
    ) -> Result<Option<WorkerRunSync>, String> {
        let Some(index) = self
            .workers
            .iter()
            .position(|w| w.run_id.as_deref() == Some(run_id))
        else {
            return Ok(None);
        };
        let next_status = match run_status {
            "starting" => "starting",
            "running" | "streaming" | "stopping" => "working",
            "completed" => "completed",
            "stopped" => "stopped",
            "failed" => "failed",
            _ => "failed",
        };
        let next_active = matches!(next_status, "starting" | "working");
        if self.workers[index].is_terminal() && next_active {
            return Err(
                "terminal_worker_reverts_working: terminal worker cannot revert to active without resume_agent"
                    .into(),
            );
        }
        let prior = self.workers[index].clone();
        let changed = prior.status != next_status
            || (error.is_some() && prior.error.as_deref() != error)
            || (exit_code.is_some() && prior.exit_code != exit_code)
            || (process_tree_gone.is_some() && prior.process_tree_gone != process_tree_gone)
            || (!next_active && prior.finished_at_ms.is_none());
        if !changed {
            return Ok(None);
        }
        let before_state = self.state.clone();
        let worker = &mut self.workers[index];
        worker.status = next_status.into();
        worker.updated_at_ms = now_ms;
        worker.exit_code = exit_code;
        worker.process_tree_gone = process_tree_gone;
        if next_active {
            worker.error = None;
            worker.finished_at_ms = None;
        } else {
            if let Some(err) = error {
                worker.error = Some(err.to_string());
            }
            worker.finished_at_ms = worker.finished_at_ms.or(Some(now_ms));
        }
        let snapshot = worker.clone();
        self.refresh_aggregate_state(now_ms);
        let transition = if self.state != before_state
            && matches!(self.state.as_str(), "completed" | "failed" | "cancelled")
        {
            Some(self.state.clone())
        } else {
            None
        };
        Ok(Some(WorkerRunSync {
            worker: snapshot,
            orchestrator_transition: transition,
        }))
    }

    fn refresh_aggregate_state(&mut self, now_ms: i64) {
        if self.is_terminal() {
            return;
        }
        if self.state == "stopping" {
            return;
        }
        let active = self.active_worker_count();
        if active > 0 {
            if self.workers.iter().any(|w| w.status == "working") {
                self.state = "running".into();
            }
            self.updated_at_ms = now_ms;
            return;
        }
        if self.workers.is_empty() {
            return;
        }
        self.state = if self.workers.iter().any(|w| w.status == "failed") {
            "failed".into()
        } else if self.workers.iter().any(|w| w.status == "stopped") {
            "cancelled".into()
        } else {
            "completed".into()
        };
        self.updated_at_ms = now_ms;
    }

    pub fn steer_worker(
        &mut self,
        worker_id: &str,
        steer_id: String,
        instruction: String,
        requested_permission: &str,
        now_ms: i64,
    ) -> Result<SteerRecord, String> {
        if instruction.trim().is_empty() {
            return Err("steer instruction is required".into());
        }
        if instruction.contains('\0') {
            return Err("steer instruction must not contain NUL bytes".into());
        }
        if instruction.len() > MAX_WORKER_STEER_INSTRUCTION_BYTES {
            return Err(format!(
                "steer instruction exceeds the {MAX_WORKER_STEER_INSTRUCTION_BYTES}-byte budget"
            ));
        }
        let prior: Vec<SteerRecord>;
        let record = {
            let worker = self
                .workers
                .iter_mut()
                .find(|w| w.worker_id == worker_id)
                .ok_or_else(|| "unknown worker_id".to_string())?;
            if worker.is_terminal() {
                return Err("steer_terminal_worker: cannot steer a terminal worker".into());
            }
            let run_id = worker.run_id.clone().ok_or_else(|| {
                "worker_steer_without_run: worker has no active run to steer".to_string()
            })?;
            let effective =
                intersect_permission_mode(&worker.permission_mode, requested_permission)?;
            let record = SteerRecord {
                steer_id,
                run_id,
                thread_id: worker.thread_id.clone(),
                instruction,
                effective_permission_mode: effective,
                created_at_ms: now_ms,
            };
            prior = worker.steers.clone();
            worker.steers.push(record.clone());
            if worker.steers.len() > MAX_WORKER_STEERS {
                let overflow = worker.steers.len() - MAX_WORKER_STEERS;
                worker.steers.drain(0..overflow);
            }
            worker.updated_at_ms = now_ms;
            record
        };
        if serde_json::to_vec(&self.workers).unwrap_or_default().len() > MAX_OBSERVED_WORKERS_BYTES
        {
            if let Some(worker) = self.workers.iter_mut().find(|w| w.worker_id == worker_id) {
                worker.steers = prior;
            }
            return Err("worker list exceeds 32 KiB bound".into());
        }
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
        if !next_active {
            worker.finished_at_ms = worker.finished_at_ms.or(Some(now_ms));
        }
        self.refresh_aggregate_state(now_ms);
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
                w.finished_at_ms = Some(now_ms);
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
                w.error = Some("broker restarted before worker completed".into());
                w.finished_at_ms = Some(now_ms);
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
        let mut worktree_ids = BTreeSet::new();
        let mut threads = BTreeSet::new();
        let mut runs = BTreeSet::new();
        for w in &self.workers {
            if w.thread_id == self.parent_thread_id || !threads.insert(&w.thread_id) {
                return Err("worker_shares_parent_thread".into());
            }
            if !slugs.insert(&w.worktree_slug) {
                return Err("shared_worktree_collision".into());
            }
            if let Some(id) = w.worktree_id.as_deref() {
                if !worktree_ids.insert(id) {
                    return Err("shared_worktree_collision".into());
                }
            }
            if let Some(id) = w.run_id.as_deref() {
                if !runs.insert(id) {
                    return Err("duplicate_worker_run".into());
                }
            }
            if w.status == "working"
                && (w.run_id.is_none() || w.terminal_id.is_none() || w.worktree_id.is_none())
            {
                return Err("worker_working_without_run".into());
            }
            let bounded =
                intersect_permission_mode(&self.parent_permission_mode, &w.permission_mode)?;
            if bounded != w.permission_mode {
                return Err("worker_escalates_permission".into());
            }
            for steer in &w.steers {
                if w.run_id.as_deref() != Some(steer.run_id.as_str()) {
                    return Err("worker_steer_run_mismatch".into());
                }
                if steer.thread_id != w.thread_id {
                    return Err("worker_steer_thread_mismatch".into());
                }
                let steer_bounded = intersect_permission_mode(
                    &w.permission_mode,
                    &steer.effective_permission_mode,
                )?;
                if steer_bounded != steer.effective_permission_mode {
                    return Err("worker_steer_escalates_permission".into());
                }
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
        let mut orch = OrchestratorRun::new(
            "orch-1".into(),
            "th-parent".into(),
            "supervised".into(),
            4,
            100,
        );
        let w = orch
            .add_worker(
                "w-1".into(),
                "th-w1".into(),
                "wt-w1".into(),
                "codex".into(),
                "gpt-5.6-luna".into(),
                "full-access",
                "task 1".into(),
                101,
            )
            .unwrap();
        assert_eq!(w.permission_mode, "supervised");
        assert!(orch
            .add_worker(
                "w-2".into(),
                "th-w2".into(),
                "wt-w1".into(),
                "codex".into(),
                "gpt-5.6-luna".into(),
                "supervised",
                "task 2".into(),
                102
            )
            .is_err());
        assert!(orch.complete_parent(103).is_err());

        let stopped = orch.stop_parent(104);
        assert_eq!(stopped, vec!["w-1"]);
        assert_eq!(orch.active_worker_count(), 0);
        assert!(orch
            .update_worker_status("w-1", "working", false, 105)
            .is_err());
    }

    #[test]
    fn worker_becomes_working_only_after_worktree_and_run_attach() {
        let mut orch = OrchestratorRun::new(
            "orch-2".into(),
            "th-parent".into(),
            "supervised".into(),
            4,
            100,
        );
        orch.mark_launching(101);
        orch.add_worker(
            "w-1".into(),
            "th-w1".into(),
            "wt-w1".into(),
            "codex".into(),
            "gpt-5.6-luna".into(),
            "supervised",
            "task 1".into(),
            102,
        )
        .unwrap();
        let no_worktree = orch.attach_run(
            "w-1".into(),
            "run-1".into(),
            "term-1".into(),
            Some(10),
            Some(10),
            103,
        );
        assert!(no_worktree
            .unwrap_err()
            .contains("worker_working_without_worktree"));
        orch.attach_worktree(
            "w-1".into(),
            "wt-id-1".into(),
            "/tmp/wt-w1".into(),
            "task/wt-w1".into(),
            "wt-w1".into(),
            104,
        )
        .unwrap();
        let attached = orch
            .attach_run(
                "w-1".into(),
                "run-1".into(),
                "term-1".into(),
                Some(10),
                Some(10),
                105,
            )
            .unwrap();
        assert_eq!(attached.status, "working");
        assert_eq!(attached.run_id.as_deref(), Some("run-1"));
        assert_eq!(orch.state, "running");
        orch.validate_invariants().unwrap();
    }

    #[test]
    fn run_outcome_updates_worker_and_orchestrator_state() {
        let mut orch = OrchestratorRun::new(
            "orch-3".into(),
            "th-parent".into(),
            "supervised".into(),
            4,
            100,
        );
        orch.mark_launching(101);
        orch.add_worker(
            "w-1".into(),
            "th-w1".into(),
            "wt-w1".into(),
            "codex".into(),
            "gpt-5.6-luna".into(),
            "supervised",
            "task 1".into(),
            102,
        )
        .unwrap();
        orch.attach_worktree(
            "w-1".into(),
            "wt-id-1".into(),
            "/tmp/wt-w1".into(),
            "task/wt-w1".into(),
            "wt-w1".into(),
            103,
        )
        .unwrap();
        orch.attach_run(
            "w-1".into(),
            "run-1".into(),
            "term-1".into(),
            Some(10),
            Some(10),
            104,
        )
        .unwrap();
        let sync = orch
            .apply_run_outcome("run-1", "completed", None, Some(0), Some(true), 105)
            .unwrap()
            .unwrap();
        assert_eq!(sync.worker.status, "completed");
        assert_eq!(sync.worker.process_tree_gone, Some(true));
        assert_eq!(sync.orchestrator_transition.as_deref(), Some("completed"));
        assert_eq!(orch.state, "completed");
        let duplicate = orch
            .apply_run_outcome("run-1", "completed", None, Some(0), Some(true), 106)
            .unwrap();
        assert!(duplicate.is_none());
    }

    #[test]
    fn restart_reconcile_clears_workers_and_marks_error() {
        let mut orch = OrchestratorRun::new(
            "orch-4".into(),
            "th-parent".into(),
            "supervised".into(),
            4,
            100,
        );
        orch.mark_launching(101);
        orch.add_worker(
            "w-1".into(),
            "th-w1".into(),
            "wt-w1".into(),
            "codex".into(),
            "gpt-5.6-luna".into(),
            "supervised",
            "task 1".into(),
            102,
        )
        .unwrap();
        let count = orch.reconcile_after_restart(103);
        assert_eq!(count, 1);
        assert_eq!(orch.state, "failed");
        assert_eq!(orch.workers[0].status, "failed");
        assert!(orch.workers[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("restarted"));
        assert_eq!(orch.workers[0].finished_at_ms, Some(103));
    }

    #[test]
    fn worker_steer_targets_only_working_worker_run_and_clamps_permission() {
        let mut orch = OrchestratorRun::new(
            "orch-5".into(),
            "th-parent".into(),
            "supervised".into(),
            4,
            100,
        );
        orch.mark_launching(101);
        for (id, thread, slug, now) in [
            ("w-1", "th-w1", "wt-w1", 102),
            ("w-2", "th-w2", "wt-w2", 103),
        ] {
            orch.add_worker(
                id.into(),
                thread.into(),
                slug.into(),
                "codex".into(),
                "gpt-5.6-luna".into(),
                "supervised",
                format!("task {id}"),
                now,
            )
            .unwrap();
        }
        assert!(orch
            .steer_worker("w-1", "s-0".into(), "too early".into(), "supervised", 104)
            .unwrap_err()
            .contains("worker_steer_without_run"));
        for (id, _thread, slug, run, now) in [
            ("w-1", "th-w1", "wt-w1", "run-1", 105),
            ("w-2", "th-w2", "wt-w2", "run-2", 106),
        ] {
            orch.attach_worktree(
                id.into(),
                format!("{slug}-id"),
                format!("/tmp/{slug}"),
                format!("task/{slug}"),
                slug.into(),
                now,
            )
            .unwrap();
            orch.attach_run(
                id.into(),
                run.into(),
                format!("term-{id}"),
                Some(10),
                Some(10),
                now,
            )
            .unwrap();
        }

        assert!(orch
            .steer_worker("w-1", "s-empty".into(), "   ".into(), "supervised", 107)
            .unwrap_err()
            .contains("steer instruction is required"));
        let steer = orch
            .steer_worker(
                "w-1",
                "s-1".into(),
                "focus on the parser tests".into(),
                "full-access",
                108,
            )
            .unwrap();
        assert_eq!(steer.run_id, "run-1");
        assert_eq!(steer.thread_id, "th-w1");
        assert_eq!(steer.effective_permission_mode, "supervised");
        assert_eq!(orch.workers[0].steers.len(), 1);
        assert_eq!(
            orch.workers[0].steers[0].instruction,
            "focus on the parser tests"
        );
        assert!(orch.workers[1].steers.is_empty());
        orch.validate_invariants().unwrap();

        for index in 0..(MAX_WORKER_STEERS + 3) {
            orch.steer_worker(
                "w-1",
                format!("s-cap-{index}"),
                format!("steer {index}"),
                "supervised",
                109 + index as i64,
            )
            .unwrap();
        }
        assert_eq!(orch.workers[0].steers.len(), MAX_WORKER_STEERS);
        assert_eq!(orch.workers[0].steers[0].steer_id, "s-cap-3");

        orch.apply_run_outcome("run-2", "completed", None, Some(0), Some(true), 200)
            .unwrap();
        assert!(orch
            .steer_worker("w-2", "s-late".into(), "late".into(), "supervised", 201)
            .unwrap_err()
            .contains("steer_terminal_worker"));
        assert!(orch.workers[1].steers.is_empty());
    }
}
