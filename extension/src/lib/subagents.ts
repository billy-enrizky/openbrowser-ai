import type { RunSubagent, RunSubagentStatus } from "./workspace-types";

const TERMINAL = new Set<RunSubagentStatus>(["completed", "failed", "interrupted", "stopped"]);

export const MAX_CLIENT_SUBAGENTS = 64;

export function isActiveSubagent(worker: RunSubagent): boolean {
  return !TERMINAL.has(worker.status);
}

export function activeSubagents(workers: RunSubagent[]): RunSubagent[] {
  return workers.filter(isActiveSubagent);
}

export function mergeSubagent(workers: RunSubagent[], incoming: RunSubagent): RunSubagent[] {
  const at = workers.findIndex((item) => item.agent_id === incoming.agent_id);
  if (at < 0) return [...workers, incoming].slice(-MAX_CLIENT_SUBAGENTS);
  const existing = workers[at];
  let status = incoming.status;
  if (TERMINAL.has(existing.status) && !TERMINAL.has(incoming.status) && incoming.action !== "resume_agent") {
    status = existing.status;
  }
  const merged: RunSubagent = {
    ...existing,
    ...incoming,
    name: incoming.name || existing.name,
    task: incoming.task || existing.task,
    summary: incoming.summary || existing.summary,
    model_id: incoming.model_id || existing.model_id,
    harness_id: incoming.harness_id || existing.harness_id,
    status,
    finished_at_ms: TERMINAL.has(status) ? existing.finished_at_ms ?? incoming.finished_at_ms ?? Date.now() : null,
    steps: incoming.steps ?? existing.steps,
    steps_truncated: incoming.steps_truncated ?? existing.steps_truncated,
  };
  const next = [...workers];
  next[at] = merged;
  return next;
}

export function subagentStatusLabel(status: RunSubagentStatus): string {
  const labels: Record<RunSubagentStatus, string> = {
    starting: "Starting",
    working: "Working",
    completed: "Completed",
    failed: "Failed",
    interrupted: "Interrupted",
    stopped: "Stopped",
  };
  return labels[status];
}

export function subagentActionLabel(action: string): string {
  const labels: Record<string, string> = {
    spawn_agent: "Started",
    send_input: "Sent follow-up",
    send_message: "Sent message",
    followup_task: "Queued follow-up",
    resume_agent: "Resumed",
    close_agent: "Closed",
    wait: "Waiting",
    worker_result: "Finished",
    subagent: "Updated",
  };
  return labels[action] ?? action.replaceAll("_", " ");
}

export function subagentDuration(worker: RunSubagent, now = Date.now()): string {
  const end = worker.finished_at_ms ?? now;
  const seconds = Math.max(0, Math.round((end - worker.started_at_ms) / 1000));
  if (seconds < 60) return `${seconds}s`;
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

export function subagentStepLabel(type: string): string {
  const words = type.trim().toLowerCase().replaceAll("_", " ").replaceAll("-", " ");
  if (!words) return "Step";
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function subagentStepStatusVisible(status: string | null): boolean {
  if (status === null) return false;
  const normalized = status.trim().toLowerCase();
  return normalized !== "done" && normalized !== "completed";
}
