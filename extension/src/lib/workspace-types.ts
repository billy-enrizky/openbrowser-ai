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
  several_agents?: boolean;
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

/** Day numbers count from Monday (0) to Sunday (6), the same as the broker. */
export type AutomationSchedule =
  | { kind: "daily" | "weekdays"; time: string }
  | { kind: "days"; days: number[]; time: string }
  | { kind: "every_hours"; hours: number }
  | { kind: "once"; at_ms: number };

export type AutomationResult = "waiting for approval" | "working" | "done" | "stopped" | "failed" | "gone";

export interface AutomationRecent {
  thread_id: string | null;
  run_id: string | null;
  at_ms: number;
  result: AutomationResult;
}

export interface Automation {
  automation_id: string;
  name: string;
  prompt: string;
  argv: string[] | null;
  cwd: string;
  harness_id?: string | null;
  model_id?: string | null;
  effort_id?: string | null;
  can_change_files?: boolean;
  schedule?: AutomationSchedule | null;
  /** Only older automations that repeat after a number of seconds have this. */
  interval_seconds: number | null;
  enabled: boolean;
  created_at_ms: number;
  last_run_at_ms: number | null;
  next_run_at_ms: number | null;
  run_state?: string;
  last_error?: string | null;
  last_result?: AutomationResult | null;
  recent?: AutomationRecent[];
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

const EVENT_LABELS: Record<string, string> = {
  "agent.account.cleared": "Account removed",
  "agent.account.saved": "Account saved",
  "agent.install.progress": "Agent installation",
  "agent.sign_in.progress": "Agent sign-in",
  "approval.cancelled": "Question withdrawn",
  "approval.decided": "Question answered",
  "approval.requested": "An agent asked for permission",
  "automation.created": "Automation added",
  "automation.deleted": "Automation deleted",
  "automation.fired": "Automation started",
  "automation.updated": "Automation changed",
  "browser.tab.action": "Tab used",
  "client.paired": "Browser connected",
  "client.revoked": "Browser signed out",
  "mcp.config.applied": "MCP servers changed",
  "mcp.config.diffed": "MCP servers checked",
  "orchestrator.planned": "Workers planned",
  "orchestrator.started": "Workers started",
  "orchestrator.stopped": "Workers stopped",
  "orchestrator.updated": "Workers changed",
  "project.added": "Project added",
  "run.completed": "Answer finished",
  "run.delta": "Answer is coming",
  "run.failed": "Answer failed",
  "run.requested": "Message sent",
  "run.started": "Agent started",
  "run.stopped": "Answer stopped",
  "run.subagent": "Worker changed",
  "run.tool": "Tool used",
  "run.usage": "Tokens counted",
  "selection.changed": "Agent or model chosen",
  "settings.updated": "Settings changed",
  "terminal.exited": "Command finished",
  "terminal.started": "Command started",
  "terminal.stopped": "Command stopped",
  "thread.created": "Thread created",
  "thread.message": "Message added",
  "thread.updated": "Thread changed",
  "worker.error": "Worker failed",
  "worker.started": "Worker started",
  "worker.updated": "Worker changed",
};

export function eventLabel(event: string): string {
  const words = event.replaceAll(/[._]/g, " ");
  return EVENT_LABELS[event] ?? words.charAt(0).toUpperCase() + words.slice(1);
}

export function terminalOutputText(payload: Record<string, unknown> | undefined): string {
  const value = payload?.data ?? payload?.chunk ?? "";
  return typeof value === "string" ? value : "";
}

export interface ImportedHarness {
  id: string;
  name: string;
  installed: boolean;
  enabled: boolean;
  suppressed: boolean;
  session_files: number;
  mcp_servers: { name: string }[];
  skills: { name: string }[];
}

export interface ImportStatus {
  auto_import: boolean;
  last_error: string | null;
  last_run?: { sessions?: { session_files_truncated?: boolean; session_scan_truncated?: boolean } };
}

export interface ImportedSession {
  source: string;
  session_id: string;
  group_id: string;
  title: string;
  project: string;
  /// Null when the file is too large to count its messages.
  messages: number | null;
  /// The agent can go on with it in a thread.
  can_continue?: boolean;
  updated_at_ms?: number;
}

export type SetupAccountKind = "api_key" | "bedrock" | "vertex" | "azure" | "litellm";

export type SetupNext = "agents" | "sign_in" | "project" | null;

export interface SetupAgent {
  id: string;
  name: string;
  installed: boolean;
  version: string | null;
  ready: boolean;
  method: string | null;
  accounts: SetupAccountKind[];
  install: string;
  sign_in: string;
}

export interface SetupStatus {
  agents: SetupAgent[];
  git: boolean;
  project: boolean;
  next: SetupNext;
}

export interface AgentInstallProgress {
  agent_id: string;
  state: "downloading" | "installing" | "done" | "failed";
  error: string | null;
}

export interface AgentSignInProgress {
  agent_id: string;
  state: "waiting" | "done" | "failed" | "cancelled";
  url: string | null;
  error: string | null;
}

export interface AgentAccountSaveInput {
  agent_ids: string[];
  kind: SetupAccountKind;
  fields: Record<string, string>;
  model?: string | null;
}

export interface AgentAccountSaveResult {
  agent_id: string;
  ok: boolean;
  error?: string;
  models?: string[];
}
