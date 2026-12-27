export interface Thread {
  thread_id: string;
  title: string;
  project: string;
  branch: string;
  worktree: string;
  pr_url: string;
  harness_id: string;
  profile_id?: string | null;
  model_id: string;
  effort_id: string;
  permission_mode: string;
  status: "active" | "working" | "settled" | "snoozed" | "archived";
  pinned: boolean;
  snoozed_until_ms: number | null;
  archived: boolean;
  created_at_ms: number;
  updated_at_ms: number;
  pending_queue_count?: number;
  draft?: boolean;
}

export interface ThreadQueueItem {
  queue_id: string;
  thread_id: string;
  prompt: string;
  permission_mode: string;
  order_seq: number;
  created_at_ms: number;
  status: string;
}

export interface ThreadSteerRecord {
  steer_id: string;
  run_id: string;
  thread_id: string;
  instruction: string;
  effective_permission_mode: string;
  created_at_ms: number;
}

export interface ThreadDraft {
  thread_id: string;
  content: string;
  harness_id: string | null;
  model_id: string | null;
  effort_id: string | null;
  permission_mode: string | null;
  updated_at_ms: number;
}

export interface ThreadQueueState {
  thread_id: string;
  state: string;
  active_run_id: string | null;
  active_permission_mode: string | null;
  paused: boolean;
  next_order_seq: number;
  queue: ThreadQueueItem[];
  steers: ThreadSteerRecord[];
  draft: ThreadDraft | null;
}

export interface ThreadMessage {
  message_id: string;
  thread_id: string;
  role: string;
  kind: string;
  content: string;
  metadata: Record<string, unknown>;
  ts: number;
  created_at_ms?: number;
}

export interface OrchestratorWorker {
  worker_id: string;
  orchestrator_id?: string;
  parent_thread_id?: string;
  orchestrator_state?: string;
  parent_permission_mode?: string;
  thread_id: string;
  worktree_slug: string;
  worktree_id: string | null;
  worktree_path: string | null;
  branch: string | null;
  harness_id: string;
  profile_id?: string | null;
  model_id: string;
  effort_id: string | null;
  permission_mode: string;
  status: string;
  summary: string;
  run_id: string | null;
  terminal_id: string | null;
  pid: number | null;
  pgid: number | null;
  error: string | null;
  process_tree_gone: boolean | null;
  exit_code: number | null;
  started_at_ms: number;
  updated_at_ms: number;
  finished_at_ms: number | null;
  steers?: ThreadSteerRecord[];
}

export interface Orchestrator {
  orchestrator_id: string;
  parent_thread_id: string;
  parent_permission_mode: string;
  max_parallel_workers: number;
  state: string;
  workers: OrchestratorWorker[];
  created_at_ms: number;
  updated_at_ms: number;
}

export interface Worktree {
  id: string;
  slug: string;
  path: string;
  branch: string;
  owned: boolean;
  pushed: boolean;
  pr_url: string | null;
  created_at_ms: number;
  available?: boolean;
  detached?: boolean;
  head?: string;
  dirty?: boolean | null;
  changed_files?: number | null;
  has_upstream?: boolean;
  ahead?: number;
  behind?: number;
  status_error?: string | null;
}

export interface Project {
  id: string;
  path: string;
  name: string;
  branch: string;
  head: string;
  dirty: boolean | null;
  changed_files: number | null;
  is_default: boolean;
  source_kind?: string;
  worktrees?: Worktree[];
  created_at_ms?: number;
}

export interface Automation {
  automation_id: string;
  name: string;
  prompt: string;
  argv: string[] | null;
  cwd: string;
  interval_seconds: number;
  enabled: boolean;
  created_at_ms: number;
  last_run_at_ms: number | null;
  next_run_at_ms: number;
}

export interface Connector {
  id: string;
  name: string;
  auth: string;
  configured: boolean;
  verified: boolean;
  config: Record<string, unknown>;
}

export interface SkillInventory {
  source: string;
  version: string;
  sha256: string;
  valid: boolean;
  skills: Array<{ path: string; name: string | null; has_description: boolean; valid: boolean }>;
  targets: Array<{ root: string; target: string; root_exists: boolean; exists: boolean; symlink?: string; current?: boolean; conflict?: string }>;
}

export interface ApprovalRequest {
  request_id: string;
  thread_id?: string | null;
  argv: string[];
  cwd: string;
  env_keys: string[];
  permission_mode: string;
  provenance: Record<string, unknown>;
  timeout_seconds: number;
  command_hash: string;
  requires_approval: boolean;
  status?: string;
  decision?: string | null;
  decided_at_ms?: number | null;
}

export function approvalPending(item: Pick<ApprovalRequest, "status" | "decision">): boolean {
  if (typeof item.status === "string" && item.status.length > 0) return item.status === "pending";
  return !item.decision;
}

export function approvalOutcome(item: Pick<ApprovalRequest, "status" | "decision">): string {
  if (typeof item.status === "string" && item.status.length > 0) return item.status;
  return item.decision ?? "pending";
}

export interface RunTool {
  name: string;
  status: string;
  call_id: string | null;
  summary: string;
  ts: number;
}

export type RunSubagentStatus = "starting" | "working" | "completed" | "failed" | "interrupted" | "stopped";

export interface RunSubagentToolCall {
  name: string;
  input: string;
}

export interface RunSubagentStep {
  index: number;
  type: string;
  status: string | null;
  text: string | null;
  tool_calls: RunSubagentToolCall[];
}

export interface RunSubagent {
  agent_id: string;
  name: string;
  harness_id: string;
  model_id: string | null;
  task: string;
  status: RunSubagentStatus;
  summary: string;
  action: string;
  call_id: string | null;
  permission_mode: string | null;
  started_at_ms: number;
  updated_at_ms: number;
  finished_at_ms: number | null;
  steps?: RunSubagentStep[];
  steps_truncated?: boolean;
}

export interface AgentRun {
  run_id: string;
  thread_id: string | null;
  harness_id: string;
  profile_id?: string | null;
  model_id: string;
  effort_id: string;
  permission_mode: string;
  provider_id: string | null;
  cwd: string;
  prompt_sha256: string;
  prompt_chars: number;
  provenance: Record<string, unknown>;
  surface?: string | null;
  command_preview: string[];
  status: "starting" | "running" | "streaming" | "stopping" | "completed" | "failed" | "stopped";
  created_at_ms: number;
  updated_at_ms: number;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  terminal_id: string | null;
  pid: number | null;
  pgid: number | null;
  exit_code: number | null;
  assistant_text: string;
  assistant_chars: number;
  assistant_sha256: string | null;
  raw_output: string;
  output_truncated: boolean;
  raw_truncated?: boolean;
  tools: RunTool[];
  tools_truncated?: boolean;
  subagents: RunSubagent[];
  subagents_truncated?: boolean;
  usage: Record<string, unknown>;
  harness_session_id: string | null;
  timed_out?: boolean;
  timeout_seconds?: number;
  error: string | null;
  receipt: Record<string, unknown> | null;
  assistant_message_id: string | null;
}

export interface HostSession {
  client_id: string;
  owner: string;
  created_at_ms: number;
  last_seen_at_ms: number;
  connected: boolean;
}

export function elapsed(ms: number): string {
  const seconds = Math.max(0, Math.floor((Date.now() - ms) / 1000));
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m`;
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return `${hours}h`;
  return `${Math.floor(hours / 24)}d`;
}

export function eventLabel(event: string): string {
  const labels: Record<string, string> = {
    "approval.cancelled": "Approval cancelled",
    "approval.decided": "Approval decided",
    "approval.requested": "Approval requested",
    "automation.fired": "Automation started",
    "run.requested": "Agent run requested",
    "run.started": "Agent run started",
    "run.delta": "Agent response streaming",
    "run.tool": "Agent tool updated",
    "run.subagent": "Worker updated",
    "orchestrator.planned": "Orchestrator planned",
    "orchestrator.started": "Orchestrator started",
    "orchestrator.updated": "Orchestrator updated",
    "orchestrator.stopped": "Orchestrator stopped",
    "worker.started": "Worker started",
    "worker.updated": "Worker updated",
    "worker.error": "Worker error",
    "run.usage": "Agent usage updated",
    "run.completed": "Agent run completed",
    "run.failed": "Agent run failed",
    "run.stopped": "Agent run stopped",
    "terminal.started": "Terminal started",
    "terminal.exited": "Terminal exited",
    "terminal.stopped": "Terminal stopped",
    "thread.created": "Thread created",
    "thread.message": "Thread message added",
    "thread.updated": "Thread updated",
  };
  return labels[event] ?? event.replaceAll(".", " ").replaceAll("_", " ");
}

export function terminalOutputText(payload: Record<string, unknown> | undefined): string {
  const value = payload?.data ?? payload?.chunk ?? "";
  return typeof value === "string" ? value : "";
}

export interface ImportedHarness {
  id: string;
  name: string;
  installed: boolean;
  roots: string[];
  sessions_supported: boolean;
  session_note: string;
  session_files: number;
  session_files_truncated: boolean;
  session_scan_truncated: boolean;
  session_bytes: number;
  session_store?: {
    kind: string;
    user_version?: number;
    tables?: string[];
    sha256?: string;
    error?: string;
  } | null;
  enabled: boolean;
  suppressed: boolean;
  config_files: Array<{ path: string; exists: boolean; bytes?: number; sha256?: string; skipped?: string }>;
  instruction_files: Array<{ path: string; bytes: number; sha256: string }>;
  mcp_servers: Array<{ name: string; transport: string; command: string; args: string[]; url: string | null; env_keys: string[]; header_keys: string[]; disabled: boolean }>;
  mcp_servers_truncated: boolean;
  skills: Array<{ name: string; path: string; valid: boolean; sha256: string }>;
  skills_truncated: boolean;
  settings: Record<string, unknown>;
  settings_truncated: boolean;
  known_sessions: Array<{ workspace: string; conversation_id: string; source: string }>;
  known_sessions_truncated: boolean;
  last_import: { sessions: number; messages: number; updated_at_ms: number } | null;
}

export interface ImportStatus {
  auto_import: boolean;
  state: "idle" | "importing" | "checkpointed" | "completed" | "paused_budget" | "failed";
  state_error: string | null;
  enabled_harnesses: Record<string, boolean>;
  suppressed_harnesses: Record<string, boolean>;
  pending_tombstones: string[];
  running: boolean;
  last_error: string | null;
  pending_files: { path: string; error: string; retry_after_ms: number | null }[];
  pending_files_total: number;
  abandoned_files: { path: string; error: string; retry_after_ms: number | null }[];
  abandoned_files_total: number;
  next_retry_at_ms: number | null;
  last_run: Record<string, unknown> | null;
  files_tracked: number;
  sessions_imported: number;
  messages_imported: number;
  journal_bytes: number;
  journal_quota_bytes: number | null;
  import_journal_budget_bytes: number;
  has_more: boolean;
  budget_blocked: boolean;
}

export interface ImportedSession {
  source: string;
  session_id: string;
  group_id: string;
  thread_id: string;
  path: string;
  project: string;
  branch: string;
  model: string;
  title: string;
  messages: number;
  parts: number;
  skipped: number;
  complete: boolean;
  truncated: boolean;
  offset: number;
  incomplete_since_ms: number | null;
  abandoned: boolean;
  source_ts: number;
  size: number;
  mtime_ms: number;
  updated_at_ms: number;
}
