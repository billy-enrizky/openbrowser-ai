import type { RunSubagent, RunSubagentStatus } from "./workspace-types";

const TERMINAL = new Set<RunSubagentStatus>(["completed", "failed", "interrupted", "stopped"]);

export const MAX_CLIENT_SUBAGENTS = 64;

export function isActiveSubagent(worker: RunSubagent): boolean {
  return !TERMINAL.has(worker.status);
}

export function activeSubagents(workers: RunSubagent[]): RunSubagent[] {
  return workers.filter(isActiveSubagent);
}

function mergeWorkerSteps(existing: RunSubagent["steps"], incoming: RunSubagent["steps"]): RunSubagent["steps"] {
  if (!incoming) return existing;
  if (!existing || incoming.length >= existing.length) return incoming;
  const existingLast = existing[existing.length - 1]?.index ?? -1;
  const incomingLast = incoming[incoming.length - 1]?.index ?? -1;
  return incomingLast > existingLast ? incoming : existing;
}

export function mergeSubagentList(workers: RunSubagent[], incoming: RunSubagent[]): RunSubagent[] {
  return incoming.reduce((list, worker) => mergeSubagent(list, worker), workers);
}

export function mergeSubagent(workers: RunSubagent[], incoming: RunSubagent): RunSubagent[] {
  const at = workers.findIndex((item) => item.agent_id === incoming.agent_id);
  if (at < 0) return [...workers, incoming].slice(-MAX_CLIENT_SUBAGENTS);
  const existing = workers[at];
  const resume = incoming.action === "resume_agent";
  const existingUpdated = Number(existing.updated_at_ms);
  const incomingUpdated = Number(incoming.updated_at_ms);
  const olderRevision =
    Number.isFinite(existingUpdated)
    && Number.isFinite(incomingUpdated)
    && existingUpdated > 0
    && incomingUpdated > 0
    && incomingUpdated < existingUpdated;
  const staleTerminal = TERMINAL.has(existing.status) && !TERMINAL.has(incoming.status) && !resume;
  if (!resume && (olderRevision || staleTerminal)) return workers;
  const status = incoming.status;
  const revision = Math.max(
    Number.isFinite(existingUpdated) ? existingUpdated : 0,
    Number.isFinite(incomingUpdated) ? incomingUpdated : 0,
  );
  const merged: RunSubagent = {
    ...existing,
    ...incoming,
    name: incoming.name || existing.name,
    task: incoming.task || existing.task,
    summary: incoming.summary || existing.summary,
    action: incoming.action || existing.action,
    model_id: incoming.model_id || existing.model_id,
    harness_id: incoming.harness_id || existing.harness_id,
    status,
    finished_at_ms: TERMINAL.has(status) ? existing.finished_at_ms ?? incoming.finished_at_ms ?? Date.now() : null,
    steps: mergeWorkerSteps(existing.steps, incoming.steps),
    steps_truncated: Boolean(existing.steps_truncated || incoming.steps_truncated),
    updated_at_ms: revision > 0 ? revision : existing.updated_at_ms,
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
