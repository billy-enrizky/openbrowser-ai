import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { toast } from "sonner";
import {
  Activity,
  ArrowUp,
  AtSign,
  Check,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  CircleAlert,
  Clock3,
  FileText,
  FolderGit2,
  FolderOpen,
  GitBranch,
  ListPlus,
  LoaderCircle,
  Paperclip,
  Pin,
  PinOff,
  Server,
  ShieldCheck,
  Square,
  Terminal,
  Users,
  Wrench,
  X,
} from "lucide-react";
import { Badge, Button, Card, CardHeader, EmptyState, Field, InlineMeta, Input, LoadingState, Select, ShowMore, Skeleton } from "../components/ui";
import { ExternalLink } from "../components/ExternalLink";
import { RichText } from "../components/RichText";
import { isRichText } from "../lib/rich-text";
import { projectDisplayLabel } from "../lib/project-label";
import { THEME_LABELS, THEME_PREFERENCES, type ResolvedTheme, type ThemePreference } from "../lib/theme";
import { activeProfileForHarness, defaultSelectionForHarness, GIT_NETWORK_TIMEOUT_MS, MAX_ATTACHMENT_CONTENT_CHARS, modelsForProfile, PICK_FOLDER_TIMEOUT_MS, profilesForHarness, selectionForProfile, usageBreakdown, userErrorMessage, type BrokerClient, type Capabilities, type Selection } from "../lib/protocol";
import { useWorkspaceStore } from "../state/store";
import { capturePageSnapshot, type BrowserTab } from "../lib/chrome";
import { activeSubagents, isActiveSubagent, mergeSubagent, mergeSubagentList, subagentStatusLabel } from "../lib/subagents";
import { eventLabel, type AgentRun, type Automation, type Connector, type ImportedHarness, type ImportedSession, type ImportStatus, type Project, type RunSubagent, type Worktree, type RunTool, type SkillInventory, type Thread, type ThreadMessage, type ThreadQueueState } from "../lib/workspace-types";
import { SessionMessages } from "./SessionMessages";
import { HostsSettings } from "./HostsSettings";
import { WorktreeCard } from "./WorktreeCard";
import { TabMentionPicker } from "./TabMentionPicker";
import { TabActivityPanel } from "./TabActivityPanel";
import { listDecoratedTabs } from "../lib/tab-aliases";
import {
  buildTabMentionContext,
  buildTabMentionProvenance,
  filterTabMentions,
  findActiveTabMention,
  insertTabMention,
  parseTabMentionIds,
  removeTabMention,
  tabMentionLabel,
  type ActiveTabMention,
} from "../lib/tab-mentions";

const ACTIVE_RUN_STATUSES = new Set(["starting", "running", "streaming", "stopping"]);
const TERMINAL_RUN_STATUSES = new Set(["completed", "failed", "stopped"]);
const RUN_STATUS_RANK: Record<string, number> = {
  starting: 0,
  running: 1,
  streaming: 2,
  stopping: 3,
  completed: 4,
  failed: 4,
  stopped: 4,
};
const MAX_RUN_ASSISTANT_CHARS = 131_072;
const ASSISTANT_RENDER_CHARS = 16_000;
const ASSISTANT_RENDER_STEP = 8_000;
const ASSISTANT_WBR_CHUNK = 500;
const RUN_STATUS_LABEL: Record<string, string> = {
  starting: "Starting",
  running: "Running",
  streaming: "Working",
  stopping: "Stopping",
  completed: "Completed",
  failed: "Failed",
  stopped: "Stopped",
};

export function assistantTextChildren(text: string): ReactNode[] {
  const children: ReactNode[] = [];
  let key = 0;
  for (const part of text.split(/(\s+)/)) {
    if (!part) continue;
    if (/^\s+$/.test(part) || part.length <= ASSISTANT_WBR_CHUNK) {
      children.push(part);
      continue;
    }
    for (let offset = 0; offset < part.length; offset += ASSISTANT_WBR_CHUNK) {
      if (offset > 0) children.push(<wbr key={`assistant-wbr-${key++}`} />);
      children.push(part.slice(offset, offset + ASSISTANT_WBR_CHUNK));
    }
  }
  return children;
}

export function AssistantText({ text, broker }: { text: string; broker?: BrokerClient }) {
  const [rendered, setRendered] = useState(ASSISTANT_RENDER_CHARS);
  const bounded = text.length > ASSISTANT_RENDER_CHARS;
  const complete = !bounded || rendered >= text.length;
  const shown = complete ? text : text.slice(0, rendered);
  const rich = isRichText(shown);
  return (
    <>
      <div className={rich ? "assistant-text assistant-text-rich" : "assistant-text"}>
        {rich ? <RichText text={shown} broker={broker} variant="assistant" /> : assistantTextChildren(shown)}
      </div>
      {bounded ? (
        <div className="assistant-expand">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            data-testid="assistant-expand"
            aria-expanded={rendered > ASSISTANT_RENDER_CHARS}
            onClick={() => setRendered((value) => (complete ? ASSISTANT_RENDER_CHARS : value + ASSISTANT_RENDER_STEP))}
          >
            {complete ? "Show less" : "Show more"}
          </Button>
        </div>
      ) : null}
    </>
  );
}

interface RunDraft {
  run_id: string;
  text: string;
  nextOffset: number;
  tools: RunTool[];
  subagents: RunSubagent[];
  status: AgentRun["status"];
  error: string | null;
  usage: Record<string, unknown>;
  harness_session_id: string | null;
  output_truncated: boolean;
  subagents_truncated: boolean;
  timed_out: boolean;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  updated_at_ms: number;
}

function codePointLength(value: string): number {
  return Array.from(value).length;
}

function draftFromRun(run: AgentRun): RunDraft {
  return {
    run_id: run.run_id,
    text: run.assistant_text ?? "",
    nextOffset: run.assistant_chars ?? codePointLength(run.assistant_text ?? ""),
    tools: run.tools ?? [],
    subagents: run.subagents ?? [],
    status: run.status,
    error: run.error,
    usage: run.usage ?? {},
    harness_session_id: run.harness_session_id ?? null,
    output_truncated: Boolean(run.output_truncated),
    subagents_truncated: Boolean(run.subagents_truncated),
    timed_out: Boolean(run.timed_out),
    started_at_ms: run.started_at_ms,
    finished_at_ms: run.finished_at_ms,
    updated_at_ms: run.updated_at_ms,
  };
}

function runStatusRank(status: string): number {
  return RUN_STATUS_RANK[status] ?? 0;
}

function mergeTool(tools: RunTool[], incoming: RunTool): RunTool[] {
  const next = [...tools];
  const at = incoming.call_id ? next.findIndex((item) => item.call_id === incoming.call_id) : -1;
  if (at >= 0) {
    const existing = next[at];
    const existingTs = Number(existing.ts);
    const incomingTs = Number(incoming.ts);
    const olderRevision =
      Number.isFinite(existingTs)
      && Number.isFinite(incomingTs)
      && existingTs > 0
      && incomingTs > 0
      && incomingTs < existingTs;
    const staleStarted = incoming.status === "started" && existing.status !== "started";
    if (!olderRevision && !staleStarted) next[at] = incoming;
  } else if (!next.some((item) => item.name === incoming.name && item.status === incoming.status && item.summary === incoming.summary)) {
    next.push(incoming);
  }
  return next.slice(-200);
}

function mergeRunDraft(previous: RunDraft | null, record: AgentRun): RunDraft {
  const incoming = draftFromRun(record);
  if (!previous || previous.run_id !== incoming.run_id) return incoming;
  const previousUpdated = Number.isFinite(previous.updated_at_ms) ? previous.updated_at_ms : 0;
  const incomingUpdated = Number.isFinite(incoming.updated_at_ms) ? incoming.updated_at_ms : 0;
  const incomingWins = incomingUpdated >= previousUpdated;
  const status = runStatusRank(incoming.status) >= runStatusRank(previous.status) ? incoming.status : previous.status;
  const keepPreviousText = previous.nextOffset > incoming.nextOffset;
  const tools = incoming.tools.reduce((list, tool) => mergeTool(list, tool), previous.tools);
  const subagents = mergeSubagentList(previous.subagents, incoming.subagents);
  const hasUsage = Object.keys(incoming.usage).length > 0;
  return {
    ...incoming,
    text: keepPreviousText ? previous.text : incoming.text,
    nextOffset: Math.max(previous.nextOffset, incoming.nextOffset),
    output_truncated: previous.output_truncated || incoming.output_truncated,
    tools,
    subagents,
    subagents_truncated: Boolean(previous.subagents_truncated || incoming.subagents_truncated),
    status,
    error: incoming.error ?? previous.error,
    usage: incomingWins ? (hasUsage ? incoming.usage : previous.usage) : (Object.keys(previous.usage).length > 0 ? previous.usage : incoming.usage),
    harness_session_id: incoming.harness_session_id ?? previous.harness_session_id,
    timed_out: Boolean(previous.timed_out || incoming.timed_out),
    started_at_ms: previous.started_at_ms ?? incoming.started_at_ms,
    finished_at_ms: TERMINAL_RUN_STATUSES.has(status) ? previous.finished_at_ms ?? incoming.finished_at_ms : incoming.finished_at_ms ?? previous.finished_at_ms,
    updated_at_ms: Math.max(previousUpdated, incomingUpdated),
  };
}

function mergeRunRecord(previous: AgentRun | null, incoming: AgentRun): AgentRun {
  if (!previous || previous.run_id !== incoming.run_id) return incoming;
  if (runStatusRank(incoming.status) < runStatusRank(previous.status)) return previous;
  if (incoming.updated_at_ms < previous.updated_at_ms && runStatusRank(incoming.status) === runStatusRank(previous.status)) return previous;
  return incoming;
}

function selectionForThread(thread: Thread, capabilities: Capabilities, fallback: Selection | null): Selection | null {
  const harness =
    capabilities.harnesses.find((item) => item.id === thread.harness_id) ??
    capabilities.harnesses.find((item) => item.id === fallback?.harness_id) ??
    capabilities.harnesses.find((item) => item.supports.agent_run) ??
    capabilities.harnesses[0];
  if (!harness) return fallback;
  const model =
    harness.models.find((item) => item.id === thread.model_id) ??
    harness.models.find((item) => item.id === fallback?.model_id) ??
    harness.models[0];
  if (!model) return fallback;
  const effort = model.efforts.find((item) => item.id === thread.effort_id) ?? model.efforts[0];
  const mode = harness.permission_modes.find((item) => item.id === thread.permission_mode) ?? harness.permission_modes[0];
  if (!effort || !mode) return fallback;
  return {
    harness_id: harness.id,
    model_id: model.id,
    effort_id: effort.id,
    permission_mode: mode.id,
    provider_id: model.provider,
  };
}

function durationFor(run: AgentRun | RunDraft | null): string {
  if (!run || !run.started_at_ms) return "";
  const end = run.finished_at_ms ?? Date.now();
  const seconds = Math.max(0, Math.round((end - run.started_at_ms) / 1000));
  if (seconds < 60) return `${seconds}s`;
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

function usageLabel(usage: Record<string, unknown>): string {
  const breakdown = usageBreakdown(usage);
  if (breakdown.input !== undefined && breakdown.output !== undefined) {
    return `Input ${breakdown.input.toLocaleString()} / Output ${breakdown.output.toLocaleString()} tokens`;
  }
  if (breakdown.total !== undefined) {
    return `Total ${breakdown.total.toLocaleString()} tokens (input/output split not reported)`;
  }
  if (breakdown.input !== undefined) return `Input ${breakdown.input.toLocaleString()} tokens (output not reported)`;
  if (breakdown.output !== undefined) return `Output ${breakdown.output.toLocaleString()} tokens (input not reported)`;
  return "";
}

function turnStatusLabel(run: AgentRun | RunDraft | null): string {
  if (!run) return "";
  const duration = durationFor(run);
  if (run.status === "completed") return duration ? `Worked for ${duration}` : "Worked";
  if (ACTIVE_RUN_STATUSES.has(run.status)) return duration ? `Working for ${duration}` : "Working";
  if (run.status === "stopped") return duration ? `Stopped after ${duration}` : "Stopped";
  if (run.status === "failed") return duration ? `Failed after ${duration}` : "Failed";
  const label = RUN_STATUS_LABEL[run.status] ?? run.status;
  return duration ? `${label} for ${duration}` : label;
}

function formatToolName(tool: RunTool): string {
  return tool.name === "shell" ? "Terminal" : tool.name;
}

function toolStatusLabel(status: string): string {
  if (status === "started") return "Running";
  if (status === "failed") return "Failed";
  return "Completed";
}

function summarizeToolPreview(summary: string): string {
  return summary.replace(/\s+/g, " ").trim();
}

function ToolActivityItem({
  tool,
  expanded,
  onToggle,
}: {
  tool: RunTool;
  expanded: boolean;
  onToggle: () => void;
}) {
  const bodyId = useId();
  const preview = tool.summary ? summarizeToolPreview(tool.summary) : "";
  return (
    <div
      className="run-tool-row"
      data-testid="run-tool-row"
      data-expanded={expanded ? "true" : "false"}
    >
      <button
        type="button"
        className="run-tool-item-trigger"
        data-testid="run-tool-item-toggle"
        aria-expanded={expanded}
        aria-controls={expanded ? bodyId : undefined}
        title={expanded ? "Collapse tool call" : "Expand tool call"}
        onClick={onToggle}
      >
        <span className="run-tool-chevron" aria-hidden="true">
          {expanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        </span>
        <span className={`run-tool-state run-tool-${tool.status}`} aria-hidden="true">
          {tool.status === "failed" ? <CircleAlert size={13} /> : tool.status === "started" ? <LoaderCircle size={13} className="spin" /> : <Check size={13} />}
        </span>
        <span className="run-tool-name">{formatToolName(tool)}</span>
        {!expanded && preview ? <code className="run-tool-item-preview">{preview}</code> : null}
        {expanded ? <span className="run-tool-item-status">{toolStatusLabel(tool.status)}</span> : null}
      </button>
      {expanded ? (
        <div id={bodyId} className="run-tool-item-body" data-testid="run-tool-item-body">
          {tool.summary ? (
            <code className="run-tool-summary" data-testid="run-tool-summary">{tool.summary}</code>
          ) : (
            <span className="run-tool-empty-detail">No command details recorded.</span>
          )}
        </div>
      ) : null}
    </div>
  );
}

export function ToolActivity({
  tools,
  expanded,
  onToggle,
  runId,
  showShortcutHint = false,
}: {
  tools: RunTool[];
  expanded?: boolean;
  onToggle?: () => void;
  runId?: string;
  showShortcutHint?: boolean;
}) {
  const [localExpanded, setLocalExpanded] = useState(false);
  const [expandedItems, setExpandedItems] = useState<Record<string, boolean>>({});
  const listId = useId();
  useEffect(() => {
    setExpandedItems({});
  }, [runId]);
  if (tools.length === 0) return null;
  const isControlled = typeof expanded === "boolean";
  const isExpanded = isControlled ? expanded : localExpanded;
  const handleToggle = () => {
    if (onToggle) onToggle();
    if (!isControlled) setLocalExpanded((value) => !value);
  };
  const toggleItem = (key: string) => {
    setExpandedItems((previous) => ({ ...previous, [key]: !previous[key] }));
  };
  let latestTool = tools[tools.length - 1];
  for (let index = tools.length - 1; index >= 0; index -= 1) {
    if (tools[index].status === "started") {
      latestTool = tools[index];
      break;
    }
  }
  const latestName = formatToolName(latestTool);
  const latestPreview = latestTool.summary ? summarizeToolPreview(latestTool.summary) : "";
  const countLabel = `${tools.length} ${tools.length === 1 ? "tool call" : "tool calls"}`;
  return (
    <div
      className="run-tool-disclosure"
      data-testid="run-tool-disclosure"
      data-expanded={isExpanded ? "true" : "false"}
      data-tool-run-id={runId}
    >
      <button
        type="button"
        className="run-tool-trigger"
        data-testid="run-tool-toggle"
        aria-expanded={isExpanded}
        aria-controls={isExpanded ? listId : undefined}
        title={isExpanded ? "Collapse tool calls (Ctrl+T)" : "Expand tool calls (Ctrl+T)"}
        onClick={handleToggle}
      >
        <span className="run-tool-chevron" aria-hidden="true">
          {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        </span>
        <span className="run-tool-count">{countLabel}</span>
        <span className="run-tool-sep" aria-hidden="true">&middot;</span>
        <span className="run-tool-latest-name">{latestName}</span>
        {latestPreview ? (
          <>
            <span className="run-tool-sep" aria-hidden="true">&middot;</span>
            <code className="run-tool-trigger-preview">{latestPreview}</code>
          </>
        ) : null}
        {showShortcutHint ? <kbd className="run-tool-shortcut" aria-hidden="true">Ctrl+T</kbd> : null}
      </button>
      {isExpanded ? (
        <div id={listId} className="run-tool-list" role="region" aria-label="Run activity" data-testid="run-tool-list">
          {tools.map((tool, index) => {
            const itemKey = tool.call_id ? `id:${tool.call_id}` : `idx:${index}:${tool.name}`;
            return (
              <ToolActivityItem
                key={`${tool.call_id ?? tool.name}-${index}`}
                tool={tool}
                expanded={Boolean(expandedItems[itemKey])}
                onToggle={() => toggleItem(itemKey)}
              />
            );
          })}
        </div>
      ) : null}
    </div>
  );
}

function conversationOf(detail: { messages?: ThreadMessage[] }): ThreadMessage[] {
  return (detail.messages ?? []).filter((message) => message.kind !== "side");
}

export function ThreadsView({
  broker,
  thread,
  onRefresh,
  onRunTerminal,
  onOpenWorkers,
  onOpenBrowser,
  onRunChange,
  onNeedsSetup,
  orchestratedWorkers = 0,
}: {
  broker: BrokerClient;
  thread: Thread | null;
  onRefresh: () => void;
  onRunTerminal: () => void;
  onOpenWorkers: () => void;
  onOpenBrowser?: () => void;
  onRunChange?: (run: AgentRun) => void;
  onNeedsSetup?: () => boolean;
  orchestratedWorkers?: number;
}) {
  const store = useWorkspaceStore();
  const capabilities = store.capabilities;
  const selection = store.selection;
  const selectedHarness = useMemo(
    () => capabilities?.harnesses.find((item) => item.id === selection?.harness_id),
    [capabilities, selection],
  );
  const availableProfiles = useMemo(
    () => profilesForHarness(selectedHarness),
    [selectedHarness],
  );
  const selectedProfile = useMemo(
    () => activeProfileForHarness(selectedHarness, selection?.profile_id),
    [selectedHarness, selection?.profile_id],
  );
  const profileModels = useMemo(
    () => modelsForProfile(selectedHarness, selectedProfile?.id ?? selection?.profile_id),
    [selectedHarness, selectedProfile?.id, selection?.profile_id],
  );
  const selectedModel = useMemo(
    () => profileModels.find((item) => item.id === selection?.model_id) ?? selectedHarness?.models.find((item) => item.id === selection?.model_id),
    [profileModels, selectedHarness, selection],
  );
  const canRun = Boolean(selectedHarness?.supports.agent_run);
  const severalAgents = Boolean(thread?.several_agents);
  const subagentSurface = store.preferences.subagent_surface === "inline" ? "inline" : "side-panel";
  const [messages, setMessages] = useState<ThreadMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [timeline, setTimeline] = useState<any[]>([]);
  const [loading, setLoading] = useState(Boolean(thread));
  const [sending, setSending] = useState(false);
  const [queueing, setQueueing] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [pinning, setPinning] = useState(false);
  const [severalBusy, setSeveralBusy] = useState(false);
  const [attaching, setAttaching] = useState(false);
  const [activeRun, setActiveRun] = useState<AgentRun | null>(null);
  const [lastRun, setLastRun] = useState<AgentRun | null>(null);
  const [runRecords, setRunRecords] = useState<AgentRun[]>([]);
  const [, setClockTick] = useState(0);
  const [runDraft, setRunDraft] = useState<RunDraft | null>(null);
  const [expandedToolRuns, setExpandedToolRuns] = useState<Record<string, boolean>>({});
  const [timelineLimit, setTimelineLimit] = useState(20);
  const conversationRef = useRef<HTMLDivElement>(null);
  const [earlierIndex, setEarlierIndex] = useState<number | null>(null);
  const [loadingEarlier, setLoadingEarlier] = useState(false);
  const earlierShownRef = useRef(false);
  const readingPositionRef = useRef<number | null>(null);
  const openThreadRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const composerCardRef = useRef<HTMLDivElement>(null);
  const runDraftRef = useRef<RunDraft | null>(null);
  const [queueState, setQueueState] = useState<ThreadQueueState | null>(null);
  const [queueBusy, setQueueBusy] = useState<string | null>(null);
  const [sharingTabId, setSharingTabId] = useState<string | null>(null);
  const [draftStatus, setDraftStatus] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [draftRestored, setDraftRestored] = useState(false);
  const [mentionOpen, setMentionOpen] = useState(false);
  const [mentionQuery, setMentionQuery] = useState("");
  const [mentionAnchor, setMentionAnchor] = useState<ActiveTabMention | null>(null);
  const [mentionIndex, setMentionIndex] = useState(0);
  const [mentionLoading, setMentionLoading] = useState(false);
  const draftRestoredRef = useRef(false);
  const lastSavedDraftRef = useRef("");
  const draftRef = useRef("");
  const loadSeqRef = useRef(0);
  const queueSeqRef = useRef(0);
  const selectionSeqRef = useRef(0);

  useEffect(() => {
    runDraftRef.current = runDraft;
  }, [runDraft]);

  useEffect(() => {
    draftRef.current = draft;
  }, [draft]);

  const commitRunDraft = useCallback((next: RunDraft | null | ((previous: RunDraft | null) => RunDraft | null)) => {
    const previous = runDraftRef.current;
    const resolved = typeof next === "function" ? next(previous) : next;
    runDraftRef.current = resolved;
    setRunDraft(resolved);
  }, []);

  const applyRunRecord = useCallback((record: AgentRun) => {
    const merged = mergeRunDraft(runDraftRef.current, record);
    commitRunDraft(merged);
    setLastRun((previous) => mergeRunRecord(previous, record));
    setActiveRun((previous) => {
      if (!ACTIVE_RUN_STATUSES.has(merged.status)) {
        return previous?.run_id === record.run_id ? null : previous;
      }
      if (previous && previous.run_id === record.run_id && previous.updated_at_ms > record.updated_at_ms) return previous;
      return record;
    });
    setRunRecords((previous) => [record, ...previous.filter((item) => item.run_id !== record.run_id)].slice(0, 200));
  }, [commitRunDraft]);

  const refreshRun = useCallback(
    async (runId: string): Promise<AgentRun | null> => {
      try {
        const result = await broker.request("run.get", { run_id: runId });
        const record = result.run as AgentRun;
        applyRunRecord(record);
        return record;
      } catch {
        return null;
      }
    },
    [applyRunRecord, broker],
  );

  const load = useCallback(async () => {
    const seq = ++loadSeqRef.current;
    const queueSeq = ++queueSeqRef.current;
    if (!thread) {
      setLoading(false);
      setMessages([]);
      setTimeline([]);
      setActiveRun(null);
      setLastRun(null);
      commitRunDraft(null);
      setRunRecords([]);
      setQueueState(null);
      setDraftStatus("idle");
      setDraftRestored(false);
      draftRestoredRef.current = false;
      lastSavedDraftRef.current = "";
      return;
    }
    setLoading(true);
    try {
      const [detail, runs, audit, queueResult] = await Promise.all([
        broker.request("thread.get", { thread_id: thread.thread_id, side: false }),
        broker.request("run.list", { thread_id: thread.thread_id, limit: 200 }).catch(() => ({ runs: [] })),
        broker.request("audit.list", { limit: 300 }).catch(() => ({ events: [] })),
        broker.request("thread.queue.list", { thread_id: thread.thread_id }).catch(() => ({ queue: null })),
      ]);
      const records = ((runs.runs ?? []) as AgentRun[]).filter((run) => run.surface !== "side");
      const latest = records[0] ?? null;
      let latestFull: AgentRun | null = null;
      if (latest) {
        try {
          const result = await broker.request("run.get", { run_id: latest.run_id });
          latestFull = result.run as AgentRun;
        } catch {
          latestFull = null;
        }
      }
      if (seq !== loadSeqRef.current) return;
      const newest = conversationOf(detail);
      setMessages((shown) => {
        const start = shown.findIndex((message) => message.message_id === newest[0]?.message_id);
        return [...shown.slice(0, Math.max(start, 0)), ...newest];
      });
      setEarlierIndex((index) => (earlierShownRef.current ? index : detail.next_before_index ?? null));
      const detailQueue = (detail.queue ?? null) as ThreadQueueState | null;
      const listedQueue = (queueResult?.queue ?? null) as ThreadQueueState | null;
      const nextQueue = listedQueue ?? detailQueue;
      if (queueSeq === queueSeqRef.current) setQueueState(nextQueue);
      if (!draftRestoredRef.current) {
        draftRestoredRef.current = true;
        const serverDraft = nextQueue?.draft ?? detailQueue?.draft ?? null;
        const serverContent = typeof serverDraft?.content === "string" ? serverDraft.content : "";
        if (!draftRef.current && serverContent) {
          lastSavedDraftRef.current = serverContent;
          setDraft(serverContent);
          setDraftStatus("saved");
        } else if (serverContent) {
          lastSavedDraftRef.current = serverContent;
        }
        setDraftRestored(true);
      }
      if (latestFull) {
        const full = latestFull;
        const merged = mergeRunDraft(runDraftRef.current, full);
        setRunRecords([full, ...records.filter((record) => record.run_id !== full.run_id)].slice(0, 200));
        setLastRun((previous) => mergeRunRecord(previous, full));
        setActiveRun((previous) => {
          if (!ACTIVE_RUN_STATUSES.has(merged.status)) return previous?.run_id === full.run_id ? null : previous;
          if (previous && previous.run_id === full.run_id && previous.updated_at_ms > full.updated_at_ms) return previous;
          return full;
        });
        commitRunDraft(merged);
      } else {
        setRunRecords(records);
        setLastRun((previous) => (latest ? mergeRunRecord(previous, latest) : null));
        setActiveRun((previous) => {
          if (!latest) return previous?.run_id ? null : previous;
          if (!ACTIVE_RUN_STATUSES.has(latest.status)) return previous?.run_id === latest.run_id ? null : previous;
          return latest;
        });
        if (!latest) commitRunDraft(null);
      }
      setTimeline(
        (audit.events ?? []).filter(
          (event: any) =>
            event.payload?.thread_id === thread.thread_id ||
            event.payload?.thread?.thread_id === thread.thread_id ||
            event.payload?.message?.thread_id === thread.thread_id,
        ),
      );
    } catch (error) {
      if (seq === loadSeqRef.current) toast.error(userErrorMessage(error, "Could not load the thread"));
    } finally {
      if (seq === loadSeqRef.current) setLoading(false);
    }
  }, [broker, thread?.thread_id, commitRunDraft]);

  const showEarlier = async () => {
    if (!thread || loadingEarlier) return;
    const threadId = thread.thread_id;
    setLoadingEarlier(true);
    try {
      const page = await broker.request("thread.get", { thread_id: threadId, side: false, before_index: earlierIndex });
      if (openThreadRef.current !== threadId) return;
      const element = conversationRef.current;
      if (element) readingPositionRef.current = element.scrollHeight - element.scrollTop;
      earlierShownRef.current = true;
      setMessages((shown) => [...conversationOf(page), ...shown]);
      setEarlierIndex(page.next_before_index ?? null);
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not load earlier messages"));
    } finally {
      setLoadingEarlier(false);
    }
  };

  useEffect(() => {
    openThreadRef.current = thread?.thread_id ?? null;
    earlierShownRef.current = false;
    setEarlierIndex(null);
    setMessages([]);
    commitRunDraft(null);
    setExpandedToolRuns({});
    setActiveRun(null);
    setLastRun(null);
    setRunRecords([]);
    void load();
  }, [thread?.thread_id, load, commitRunDraft]);

  const connected = store.status === "connected";
  const queuePausedWithPending = Boolean(queueState?.paused && queueState.queue.length > 0);

  const refreshQueue = useCallback(async () => {
    if (!thread) return;
    const seq = ++queueSeqRef.current;
    try {
      const result = await broker.request("thread.queue.list", { thread_id: thread.thread_id });
      if (seq === queueSeqRef.current) setQueueState((result.queue ?? null) as ThreadQueueState | null);
    } catch {
      // Keep the last queue view when the queue endpoint is unavailable.
    }
  }, [broker, thread?.thread_id]);

  /** Empties the message box at once, so that text typed during the send stays. */
  const takeDraft = () => {
    setDraft("");
    lastSavedDraftRef.current = "";
    setDraftStatus("idle");
    // Drafts are optional, so a broker without them is fine.
    void broker.request("thread.draft.discard", { thread_id: thread?.thread_id }).catch(() => undefined);
    return draft.trim();
  };

  /** Puts text back that could not be sent, unless something new was typed. */
  const returnDraft = (text: string) => {
    if (openThreadRef.current === thread?.thread_id) setDraft((current) => (current.trim() ? current : text));
  };

  const cancelQueued = async (queueId: string) => {
    if (!thread || queueBusy) return;
    setQueueBusy(`cancel:${queueId}`);
    try {
      await broker.request("thread.queue.cancel", { thread_id: thread.thread_id, queue_id: queueId });
      await refreshQueue();
      onRefresh();
      toast.success("Queued message cancelled");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not cancel queued message"));
    } finally {
      setQueueBusy(null);
    }
  };

  const resumeQueue = async () => {
    if (!thread || queueBusy) return;
    setQueueBusy("resume");
    try {
      const result = (await broker.request("thread.queue.resume", { thread_id: thread.thread_id })) as { resumed?: boolean; run?: AgentRun | null };
      await load();
      onRefresh();
      if (result?.run) applyRunRecord(result.run);
      toast.success(result?.resumed ? "Queue resumed" : "Nothing to resume");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not resume queue"));
    } finally {
      setQueueBusy(null);
    }
  };

  useEffect(() => {
    if (!thread || !connected || !draftRestored) return;
    if (draft === lastSavedDraftRef.current) return;
    const content = draft;
    if (!content.trim()) {
      const timer = window.setTimeout(() => {
        void (async () => {
          try {
            await broker.request("thread.draft.discard", { thread_id: thread.thread_id });
          } catch {
            // Keep the composer usable when drafts are unavailable.
          } finally {
            lastSavedDraftRef.current = "";
            setDraftStatus("idle");
          }
        })();
      }, 400);
      return () => window.clearTimeout(timer);
    }
    const timer = window.setTimeout(() => {
      void (async () => {
        setDraftStatus("saving");
        try {
          await broker.request("thread.draft.save", {
            thread_id: thread.thread_id,
            content,
            harness_id: selection?.harness_id ?? null,
            model_id: selection?.model_id ?? null,
            effort_id: selection?.effort_id ?? null,
            permission_mode: selection?.permission_mode ?? null,
          });
          lastSavedDraftRef.current = content;
          setDraftStatus("saved");
        } catch {
          setDraftStatus("error");
        }
      })();
    }, 500);
    return () => window.clearTimeout(timer);
  }, [draft, thread?.thread_id, connected, broker, draftRestored, selection?.harness_id, selection?.model_id, selection?.effort_id, selection?.permission_mode]);

  useEffect(() => {
    if (connected && thread) void load();
  }, [connected, thread?.thread_id, load]);

  useEffect(() => {
    if (!thread || !capabilities || !connected) return;
    const next = selectionForThread(thread, capabilities, useWorkspaceStore.getState().selection);
    if (!next) return;
    const current = useWorkspaceStore.getState().selection;
    if (current && current.harness_id === next.harness_id && current.model_id === next.model_id && current.effort_id === next.effort_id && current.permission_mode === next.permission_mode) return;
    useWorkspaceStore.getState().setSelection(next);
    void broker.request("selection.set", next).catch(() => undefined);
  }, [broker, capabilities, store.status, thread?.thread_id]);

  useEffect(() => {
    if (!thread) return;
    return broker.onEvent((event) => {
      const payload = event.payload as Record<string, unknown>;
      if (String(payload.thread_id ?? "") !== thread.thread_id) return;
      if (payload.surface === "side") return;
      if (event.event === "thread.message") {
        void load();
        return;
      }
      if ([
        "thread.queued",
        "thread.queue.cancelled",
        "thread.queue.resumed",
        "thread.queue.failed",
        "thread.steered",
        "thread.draft.saved",
        "thread.draft.discarded",
      ].includes(event.event)) {
        void refreshQueue();
        return;
      }
      const runId = String(payload.run_id ?? "");
      if (!runId) return;
      if (event.event === "run.started") {
        void refreshRun(runId);
        void load();
        return;
      }
      if (event.event === "run.requested") {
        void refreshRun(runId);
        return;
      }
      if (event.event === "run.delta") {
        const text = String(payload.text ?? "");
        const offset = Number(payload.offset ?? 0);
        const current = runDraftRef.current;
        if (!current || current.run_id !== runId || offset > current.nextOffset) {
          void refreshRun(runId);
          return;
        }
        if (offset < current.nextOffset) return;
        commitRunDraft((previous) => {
          if (!previous || previous.run_id !== runId || previous.nextOffset !== offset) return previous;
          const remaining = Math.max(0, MAX_RUN_ASSISTANT_CHARS - codePointLength(previous.text));
          const points = Array.from(text);
          const accepted = points.slice(0, remaining).join("");
          return {
            ...previous,
            text: previous.text + accepted,
            nextOffset: previous.nextOffset + codePointLength(accepted),
            output_truncated: previous.output_truncated || points.length > remaining,
            status: ACTIVE_RUN_STATUSES.has(previous.status) ? "streaming" : previous.status,
          };
        });
        return;
      }
      if (event.event === "run.session") {
        const sessionId = typeof payload.session_id === "string" ? payload.session_id : null;
        commitRunDraft((previous) => previous && previous.run_id === runId ? { ...previous, harness_session_id: sessionId ?? previous.harness_session_id } : previous);
        return;
      }
      if (event.event === "run.tool") {
        const incoming = payload.tool as RunTool;
        if (!incoming) return;
        commitRunDraft((previous) => previous && previous.run_id === runId ? { ...previous, tools: mergeTool(previous.tools, incoming), status: ACTIVE_RUN_STATUSES.has(previous.status) ? "streaming" : previous.status } : previous);
        return;
      }
      if (event.event === "run.subagent") {
        const incoming = payload.subagent as RunSubagent | undefined;
        if (!incoming) return;
        commitRunDraft((previous) => previous && previous.run_id === runId ? { ...previous, subagents: mergeSubagent(previous.subagents, incoming), status: ACTIVE_RUN_STATUSES.has(previous.status) ? "streaming" : previous.status } : previous);
        return;
      }
      if (event.event === "run.usage") {
        const usage = (payload.usage ?? {}) as Record<string, unknown>;
        commitRunDraft((previous) => previous && previous.run_id === runId ? { ...previous, usage: { ...previous.usage, ...usage } } : previous);
        return;
      }
      if (event.event === "run.error") {
        const message = String(payload.message ?? "Agent run failed");
        commitRunDraft((previous) => previous && previous.run_id === runId ? { ...previous, error: message } : previous);
        return;
      }
      if (["run.completed", "run.failed", "run.stopped"].includes(event.event)) {
        void (async () => {
          const record = await refreshRun(runId);
          setActiveRun(null);
          await load();
          onRefresh();
          if (record?.status === "failed") toast.error(record.error || "Agent run failed");
        })();
      }
    });
  }, [broker, commitRunDraft, load, onRefresh, refreshQueue, refreshRun, thread?.thread_id]);

  useEffect(() => {
    const element = conversationRef.current;
    if (!element) return;
    // Earlier messages appear above. The reader stays at the same message.
    element.scrollTop = element.scrollHeight - (readingPositionRef.current ?? 0);
    readingPositionRef.current = null;
  }, [messages.length, runDraft?.text, runDraft?.tools.length, loading]);

  useEffect(() => {
    if (!store.composerRequest) return;
    const { id, text } = store.composerRequest;
    setDraft((previous) => (previous.trim() ? `${previous.trimEnd()} ${text}` : text));
    useWorkspaceStore.getState().consumeComposerRequest(id);
    composerRef.current?.focus();
    window.requestAnimationFrame(() => {
      const input = composerRef.current;
      if (!input) return;
      input.focus();
      const end = input.value.length;
      input.setSelectionRange(end, end);
    });
  }, [store.composerRequest?.id]);

  useEffect(() => {
    setMentionOpen(false);
    setMentionQuery("");
    setMentionAnchor(null);
    setMentionIndex(0);
  }, [thread?.thread_id]);

  const refreshMentionTabs = useCallback(async () => {
    setMentionLoading(true);
    try {
      const result = await listDecoratedTabs(useWorkspaceStore.getState().scope);
      useWorkspaceStore.getState().setTabs(result.tabs, result.windows);
    } catch {
      // Keep the last tab snapshot if Chrome tab access fails.
    } finally {
      setMentionLoading(false);
    }
  }, []);

  const closeMentionPicker = () => {
    setMentionOpen(false);
    setMentionAnchor(null);
    setMentionQuery("");
    setMentionIndex(0);
  };

  const selectTabMention = (tab: Parameters<typeof tabMentionLabel>[0]) => {
    const input = composerRef.current;
    const caret = input?.selectionStart ?? draft.length;
    const active = findActiveTabMention(draft, caret) ?? mentionAnchor;
    if (!active) return;
    const inserted = insertTabMention(draft, active, tab.tab_id);
    setDraft(inserted.text);
    closeMentionPicker();
    input?.focus();
    window.requestAnimationFrame(() => {
      const nextInput = composerRef.current;
      if (!nextInput) return;
      nextInput.focus();
      nextInput.setSelectionRange(inserted.caret, inserted.caret);
    });
  };

  const openMentionFromButton = () => {
    if (mentionOpen) {
      closeMentionPicker();
      return;
    }
    const input = composerRef.current;
    const caret = input?.selectionStart ?? input?.value.length ?? draft.length;
    const active = findActiveTabMention(draft, caret);
    input?.focus();
    if (!active) {
      const nextDraft = `${draft.slice(0, caret)}@${draft.slice(caret)}`;
      const nextCaret = caret + 1;
      setDraft(nextDraft);
      setMentionAnchor({ start: caret, end: nextCaret, query: "" });
      setMentionQuery("");
      window.requestAnimationFrame(() => {
        const nextInput = composerRef.current;
        if (!nextInput) return;
        nextInput.focus();
        nextInput.setSelectionRange(nextCaret, nextCaret);
      });
    } else {
      setMentionAnchor(active);
      setMentionQuery(active.query);
    }
    setMentionIndex(0);
    setMentionOpen(true);
    void refreshMentionTabs();
  };

  useEffect(() => {
    if (!mentionOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!composerCardRef.current?.contains(event.target as Node)) closeMentionPicker();
    };
    window.addEventListener("pointerdown", onPointerDown);
    return () => window.removeEventListener("pointerdown", onPointerDown);
  }, [mentionOpen]);

  const mentionFiltered = useMemo(() => filterTabMentions(store.tabs, mentionQuery), [store.tabs, mentionQuery]);
  const mentionIndexClamped = Math.min(Math.max(mentionIndex, 0), Math.max(mentionFiltered.length - 1, 0));
  const mentionedTabIds = useMemo(() => parseTabMentionIds(draft), [draft]);
  const tabsById = useMemo(() => new Map(store.tabs.map((tab) => [tab.tab_id, tab])), [store.tabs]);

  useEffect(() => {
    if (!thread) {
      useWorkspaceStore.getState().setRunSnapshot(null);
      return;
    }
    const source = runDraft ?? (lastRun ? draftFromRun(lastRun) : null);
    useWorkspaceStore.getState().setRunSnapshot(source ? {
      run_id: source.run_id,
      thread_id: thread.thread_id,
      status: source.status,
      harness_id: thread.harness_id,
      model_id: thread.model_id,
      permission_mode: thread.permission_mode,
      started_at_ms: source.started_at_ms,
      finished_at_ms: source.finished_at_ms,
      subagents: source.subagents,
      subagents_truncated: source.subagents_truncated,
    } : null);
  }, [thread?.thread_id, runDraft?.run_id, runDraft?.status, runDraft?.subagents, runDraft?.subagents_truncated, lastRun?.run_id, lastRun?.status, lastRun?.subagents]);

  useEffect(() => {
    if (!activeRun) return;
    const timer = window.setInterval(() => setClockTick((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [activeRun?.run_id]);

  const applySelection = async (next: Selection) => {
    if (!thread) return;
    const seq = ++selectionSeqRef.current;
    useWorkspaceStore.getState().setSelection(next);
    try {
      await broker.request("selection.set", next);
      if (seq !== selectionSeqRef.current) return;
      await broker.request("thread.update", {
        thread_id: thread.thread_id,
        patch: {
          harness_id: next.harness_id,
          ...(next.profile_id ? { profile_id: next.profile_id } : {}),
          model_id: next.model_id,
          effort_id: next.effort_id,
          permission_mode: next.permission_mode,
        },
      });
      if (seq !== selectionSeqRef.current) return;
      onRefresh();
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not update the thread execution policy"));
    }
  };

  const selectHarness = async (harnessId: string) => {
    const harness = capabilities?.harnesses.find((item) => item.id === harnessId);
    if (!harness) return;
    await applySelection(defaultSelectionForHarness(harness));
  };

  const selectProfile = async (profileId: string) => {
    if (!selectedHarness) return;
    await applySelection(selectionForProfile(selectedHarness, profileId, selection?.permission_mode));
  };

  const selectModel = async (modelId: string) => {
    if (!selectedHarness || !selection) return;
    const model = profileModels.find((item) => item.id === modelId) ?? selectedHarness.models.find((item) => item.id === modelId);
    if (!model) return;
    const nextEffort =
      (selectedProfile?.default_effort && model.efforts.find((item) => item.id === selectedProfile.default_effort)?.id) ??
      model.efforts[0].id;
    await applySelection({ ...selection, model_id: model.id, effort_id: nextEffort, provider_id: model.provider });
  };

  const toggleSeveralAgents = async () => {
    if (!thread || severalBusy) return;
    setSeveralBusy(true);
    try {
      await update({ several_agents: !thread.several_agents });
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not change the Several agents switch"));
    } finally {
      setSeveralBusy(false);
    }
  };

  const submit = async () => {
    if (onNeedsSetup?.()) return;
    if (!thread || !draft.trim() || sending || activeRun || queuePausedWithPending) return;
    closeMentionPicker();
    const prompt = takeDraft();
    setSending(true);
    try {
      if (canRun && selection) {
        const state = useWorkspaceStore.getState();
        const mentionContext = await buildTabMentionContext(prompt, state.tabs, {
          agentBrowserAccess: state.preferences.agent_browser_access !== false,
          snapshot: capturePageSnapshot,
        });
        const run = (await broker.request("run.start", {
          thread_id: thread.thread_id,
          prompt,
          ...selection,
          several_agents: Boolean(thread.several_agents),
          timeout_seconds: 0,
          provenance: {
            kind: "user",
            surface: "thread-composer",
            ...buildTabMentionProvenance(prompt, useWorkspaceStore.getState().tabs),
          },
          ...(mentionContext.length > 0 ? { mention_context: mentionContext } : {}),
        })) as AgentRun;
        applyRunRecord(run);
        onRunChange?.(run);
        await load();
      } else {
        await broker.request("thread.message", { thread_id: thread.thread_id, role: "user", kind: "chat", content: prompt });
        await load();
      }
      onRefresh();
    } catch (error) {
      returnDraft(prompt);
      toast.error(userErrorMessage(error, "Could not start the run"));
    } finally {
      setSending(false);
    }
  };

  const followUp = async () => {
    if (!thread || !draft.trim() || queuePausedWithPending || queueing) return;
    closeMentionPicker();
    const prompt = takeDraft();
    setQueueing(true);
    try {
      const state = useWorkspaceStore.getState();
      const mentionContext = await buildTabMentionContext(prompt, state.tabs, {
        agentBrowserAccess: state.preferences.agent_browser_access !== false,
        snapshot: capturePageSnapshot,
      });
      await broker.request("thread.queue.add", {
        thread_id: thread.thread_id,
        prompt,
        harness_id: selection?.harness_id,
        model_id: selection?.model_id,
        effort_id: selection?.effort_id,
        permission_mode: selection?.permission_mode ?? "supervised",
        ...(mentionContext.length > 0
          ? {
              provenance: {
                kind: "user",
                surface: "thread-composer",
                ...buildTabMentionProvenance(prompt, state.tabs),
              },
              mention_context: mentionContext,
            }
          : {}),
      });
      await refreshQueue();
      onRefresh();
      toast.success("Follow-up queued (FIFO)");
    } catch (err) {
      returnDraft(prompt);
      toast.error(userErrorMessage(err, "Could not queue follow-up"));
    } finally {
      setQueueing(false);
    }
  };

  const stopRun = async () => {
    const target = activeRun ?? lastRun;
    if (!target || stopping) return;
    setStopping(true);
    try {
      const stopped = (await broker.request("run.stop", { run_id: target.run_id })) as AgentRun;
      applyRunRecord(stopped);
      setActiveRun(null);
      onRunChange?.(stopped);
      const receipt = stopped.receipt ?? {};
      if (receipt.process_group_alive || receipt.leader_alive) toast.error("Process tree is still alive");
      else toast.success("Run stopped and the process group is gone");
      await load();
      onRefresh();
    } catch (error) {
      toast.error(userErrorMessage(error, "Stop failed"));
    } finally {
      setStopping(false);
    }
  };

  const shareMentionedTab = async (tab: BrowserTab) => {
    const key = String(tab.tab_id);
    if (sharingTabId) return;
    setSharingTabId(key);
    try {
      await useWorkspaceStore.getState().toggleScope(tab);
      toast.success(`Shared ${tabMentionLabel(tab)} with the workspace`);
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not share tab"));
    } finally {
      setSharingTabId(null);
    }
  };

  useEffect(() => {
    if (!activeRun) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || stopping) return;
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest('[role="dialog"]') || document.querySelector('[role="dialog"]')) return;
      event.preventDefault();
      void stopRun();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeRun?.run_id, stopping, stopRun]);

  const draftRunVisible = Boolean(runDraft && !messages.some((message) => message.role === "assistant" && message.metadata?.run_id === runDraft.run_id));
  const runFootnotes = useMemo(() => {
    const map = new Map(runRecords.map((record) => [record.run_id, record]));
    if (lastRun) map.set(lastRun.run_id, lastRun);
    return map;
  }, [runRecords, lastRun]);

  const ctrlTTargetRunId = useMemo(() => {
    if (draftRunVisible && runDraft && runDraft.tools.length > 0) return runDraft.run_id;
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = messages[index];
      if (message.role !== "assistant" || message.kind === "attachment") continue;
      const runId = typeof message.metadata?.run_id === "string" ? message.metadata.run_id : null;
      if (!runId) continue;
      const run = runFootnotes.get(runId);
      if (run && Array.isArray(run.tools) && run.tools.length > 0) return run.run_id;
    }
    return null;
  }, [draftRunVisible, runDraft, messages, runFootnotes]);

  const toggleToolActivity = useCallback((runId: string) => {
    setExpandedToolRuns((previous) => ({ ...previous, [runId]: !previous[runId] }));
  }, []);

  useEffect(() => {
    if (!thread) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || !event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      if (event.key.toLowerCase() !== "t" && event.code !== "KeyT") return;
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest('[role="dialog"]') || document.querySelector('[role="dialog"]')) return;
      const focusedRunId = target?.closest<HTMLElement>("[data-tool-run-id]")?.dataset.toolRunId;
      const targetRunId = focusedRunId || ctrlTTargetRunId;
      if (!targetRunId) return;
      event.preventDefault();
      toggleToolActivity(targetRunId);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [thread?.thread_id, ctrlTTargetRunId, toggleToolActivity]);

  const attachFile = async (file: File) => {
    if (!thread || attaching) return;
    setAttaching(true);
    try {
      if (file.size > 256 * 1024) throw new Error("Attachments are limited to 256 KiB.");
      const content = `Attachment ${file.name}:\n${await file.text()}`;
      if (Array.from(content).length > MAX_ATTACHMENT_CONTENT_CHARS) throw new Error(`Attachment content exceeds ${MAX_ATTACHMENT_CONTENT_CHARS} characters.`);
      await broker.request("thread.message", {
        thread_id: thread.thread_id,
        role: "user",
        kind: "attachment",
        content,
        metadata: { filename: file.name, bytes: file.size, type: file.type },
      });
      await load();
      onRefresh();
      toast.success(`Attached ${file.name}`);
    } catch (error) {
      toast.error(userErrorMessage(error, "Attachment failed"));
    } finally {
      setAttaching(false);
    }
  };

  const update = async (patch: Record<string, unknown>) => {
    if (!thread) return;
    await broker.request("thread.update", { thread_id: thread.thread_id, patch });
    onRefresh();
  };

  const togglePin = async () => {
    if (!thread || pinning) return;
    setPinning(true);
    try {
      await update({ pinned: !thread.pinned });
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not update this thread"));
    } finally {
      setPinning(false);
    }
  };

  if (!thread) {
    return (
      <div className="thread-empty">
        <h1 className="sr-only">Threads and Tasks</h1>
        <EmptyState title="Select a thread to open its conversation" />
      </div>
    );
  }

  const activeStatus = activeRun
    ? RUN_STATUS_LABEL[activeRun.status] ?? activeRun.status
    : lastRun
      ? RUN_STATUS_LABEL[lastRun.status] ?? lastRun.status
      : null;
  const threadStatus = thread.status.charAt(0).toUpperCase() + thread.status.slice(1);
  const visibleWorkers = runDraft?.subagents ?? lastRun?.subagents ?? [];
  const runningWorkers = activeSubagents(visibleWorkers);
  const totalRunningWorkers = runningWorkers.length + orchestratedWorkers;
  const tabRunSource = runDraft ?? (lastRun ? draftFromRun(lastRun) : null);
  const tabRunActive = Boolean(tabRunSource && ACTIVE_RUN_STATUSES.has(tabRunSource.status));

  return (
    <div className="thread-view thread-workspace" data-testid="thread-workspace">
      <h1 className="sr-only">{thread.title || "Thread conversation"}</h1>
      <header className="thread-topline">
        <div className="thread-breadcrumb">
          <span title={thread.project || "No project"}>{projectDisplayLabel(thread.project)}</span>
          <span aria-hidden="true">/</span>
          <strong title={thread.title}>{thread.title}</strong>
          {thread.branch ? <span className="thread-branch"><GitBranch size={12} aria-hidden="true" /> {thread.branch}</span> : null}
          {thread.pr_url ? <ExternalLink broker={broker} className="thread-pr" href={thread.pr_url}>Pull request</ExternalLink> : null}
        </div>
        <div className="thread-actions">
          <span className={`run-state run-state-${activeRun?.status ?? lastRun?.status ?? thread.status}`} data-testid="run-state" data-status={activeRun?.status ?? lastRun?.status ?? thread.status}>
            {activeStatus ? <LoaderCircle size={13} className={activeRun ? "spin" : ""} aria-hidden="true" /> : null}
            {activeStatus ?? threadStatus}
          </span>
          <Button data-testid="thread-pin" size="sm" variant="ghost" loading={pinning} onClick={() => void togglePin()}>
            {thread.pinned ? <PinOff size={14} /> : <Pin size={14} />}
            {thread.pinned ? "Unpin" : "Pin"}
          </Button>
          <Button size="sm" variant="ghost" onClick={onRunTerminal}><Terminal size={14} /> Terminal</Button>
        </div>
      </header>

      <div className="thread-conversation" ref={conversationRef} aria-live="polite" aria-label="Conversation">
        <div className="thread-conversation-inner">
          {loading && messages.length === 0 && !runDraft ? <Skeleton rows={5} label="Loading messages" /> : null}
          {!loading && messages.length === 0 && !runDraft ? (
            <div className="conversation-empty">
              <span className="conversation-empty-mark" aria-hidden="true"><Activity size={20} /></span>
              <h2>Start from this thread</h2>
              <p>Choose a local harness, model, effort, and permission mode. The broker owns the process, streams the reply, and keeps the receipt.</p>
            </div>
          ) : null}
          {earlierIndex !== null ? <ShowMore label="Show earlier messages" loading={loadingEarlier} onClick={() => void showEarlier()} /> : null}
          {messages.map((message) => {
            const run = typeof message.metadata?.run_id === "string" ? runFootnotes.get(message.metadata.run_id) : undefined;
            if (message.kind === "attachment") {
              return (
                <article key={message.message_id} className="chat-turn chat-attachment">
                  <div className="attachment-card"><FileText size={15} /><span>{String(message.metadata?.filename ?? "Attachment")}</span></div>
                  <details><summary>Show attachment text</summary><pre>{message.content}</pre></details>
                </article>
              );
            }
            if (message.role === "user") {
              const rich = isRichText(message.content);
              return (
                <article key={message.message_id} className="chat-turn chat-user">
                  <div className={rich ? "user-bubble user-bubble-rich" : "user-bubble"}>
                    {rich ? <RichText text={message.content} broker={broker} variant="user" /> : message.content}
                  </div>
                </article>
              );
            }
            const assistantName = selectedHarness?.name ?? "OpenBrowser";
            const assistantModel = message.metadata?.model_id ? String(message.metadata.model_id) : selectedModel?.name ?? "model";
            return (
              <article key={message.message_id} className="chat-turn chat-assistant">
                <div className="assistant-body">
                  <div className="assistant-meta">
                    <span className="turn-status">
                      {run ? <Check size={13} aria-hidden="true" /> : null}
                      {run ? turnStatusLabel(run) : <strong>{assistantName}</strong>}
                    </span>
                    <span className="assistant-identity">{assistantName} / {assistantModel}</span>
                  </div>
                  {run && Array.isArray(run.tools) && run.tools.length > 0 ? (
                    <ToolActivity
                      tools={run.tools}
                      runId={run.run_id}
                      expanded={Boolean(expandedToolRuns[run.run_id])}
                      onToggle={() => toggleToolActivity(run.run_id)}
                      showShortcutHint={ctrlTTargetRunId === run.run_id}
                    />
                  ) : null}
                  <AssistantText text={message.content} broker={broker} />
                  {run ? (
                    <div className="run-footnote">
                      {usageLabel(run.usage ?? {}) ? <span>{usageLabel(run.usage ?? {})}</span> : null}
                      {run.timed_out ? <span>Timed out</span> : null}
                      {run.output_truncated ? <span>Reply truncated</span> : null}
                      {run.subagents?.length ? <span>{run.subagents.length} {run.subagents.length === 1 ? "worker" : "workers"}</span> : null}
                      {run.harness_session_id ? <code>{run.harness_session_id}</code> : null}
                    </div>
                  ) : null}
                </div>
              </article>
            );
          })}
          {draftRunVisible && runDraft ? (
            <article className="chat-turn chat-assistant chat-live">
              <div className="assistant-body">
                <div className="assistant-meta">
                  <span className="working-label">
                    {ACTIVE_RUN_STATUSES.has(runDraft.status) ? <LoaderCircle size={13} className="spin" aria-hidden="true" /> : <Clock3 size={13} aria-hidden="true" />}
                    {runDraft.timed_out
                      ? `Timed out${durationFor(runDraft) ? ` after ${durationFor(runDraft)}` : ""}`
                      : turnStatusLabel(runDraft)}
                  </span>
                  {ACTIVE_RUN_STATUSES.has(runDraft.status) ? <span className="working-hint">Esc to stop</span> : null}
                  <span className="assistant-identity">{[selectedHarness?.name, selectedModel?.name].filter(Boolean).join(" / ")}</span>
                </div>
                {runDraft.subagents.length > 0 ? (
                  subagentSurface === "inline" ? (
                    <div className="run-worker-list" aria-label="Workers started by this run" data-subagent-surface="inline">
                      {runDraft.subagents.map((worker) => (
                        <div className="run-worker-line" key={worker.agent_id} data-testid={`run-worker-${worker.agent_id}`} data-status={worker.status}>
                          <span className={`run-worker-state run-worker-${worker.status}`} aria-hidden="true">
                            {isActiveSubagent(worker) ? <LoaderCircle size={13} className="spin" /> : worker.status === "failed" ? <CircleAlert size={13} /> : <Check size={13} />}
                          </span>
                          <span className="run-worker-copy">
                            <strong>{`Started ${worker.name}`}</strong>
                            <span>{` on ${selectedHarness?.name ?? "harness"}${worker.task ? ` / ${worker.task}` : worker.summary ? ` / ${worker.summary}` : ""}`}</span>
                          </span>
                          <span className="run-worker-status">{subagentStatusLabel(worker.status)}</span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="run-worker-summary"
                      data-testid="run-workers-open-inspector"
                      data-subagent-surface="side-panel"
                      title="Subagents open in the Subagents inspector"
                      onClick={onOpenWorkers}
                    >
                      <Users size={13} aria-hidden="true" />
                      <span>{runDraft.subagents.length} {runDraft.subagents.length === 1 ? "worker" : "workers"} started</span>
                      <span className="run-worker-summary-action">Open Subagents</span>
                    </button>
                  )
                ) : null}
                <ToolActivity
                  tools={runDraft.tools}
                  runId={runDraft.run_id}
                  expanded={Boolean(expandedToolRuns[runDraft.run_id])}
                  onToggle={() => toggleToolActivity(runDraft.run_id)}
                  showShortcutHint={ctrlTTargetRunId === runDraft.run_id}
                />
                {runDraft.text ? <AssistantText text={runDraft.text} broker={broker} /> : ACTIVE_RUN_STATUSES.has(runDraft.status) ? <div className="thinking-line"><span /><span /><span /></div> : null}
                {runDraft.error ? <p className="run-error" role="alert"><CircleAlert size={14} /> {runDraft.error}</p> : null}
                {ACTIVE_RUN_STATUSES.has(runDraft.status) ? (
                  <div className="button-row run-controls">
                    <Button data-testid="stop-run" size="sm" variant="danger" onClick={() => void stopRun()} loading={stopping}><Square size={13} /> Stop run</Button>
                  </div>
                ) : null}
              </div>
            </article>
          ) : null}
          <TabActivityPanel
            tabs={store.tabs}
            actions={store.browserActions}
            threadId={thread.thread_id}
            activeRunId={tabRunSource?.run_id ?? null}
            runActive={tabRunActive}
            onOpenBrowser={onOpenBrowser}
          />
          {timeline.length > 0 ? (
            <details className="thread-activity">
              <summary>Activity <span>{timeline.length}</span></summary>
              <div className="timeline">
                {timeline.slice(0, timelineLimit).map((event) => <p key={`${event.seq}-${event.event}`}>#{event.seq} {eventLabel(event.event)}</p>)}
              </div>
              {timelineLimit < timeline.length ? <ShowMore onClick={() => setTimelineLimit((value) => value + 20)} /> : null}
            </details>
          ) : null}
        </div>
      </div>

      <div className="composer-dock">
        {totalRunningWorkers > 0 ? (
          <button className="running-workers-pill" data-testid="running-workers-pill" type="button" onClick={onOpenWorkers} aria-label={`Show ${totalRunningWorkers} running ${totalRunningWorkers === 1 ? "worker" : "workers"}`}>
            <Users size={13} aria-hidden="true" />
            <span>{totalRunningWorkers} running</span>
            <ChevronUp size={13} aria-hidden="true" />
          </button>
        ) : null}
      {queueState && (queueState.queue.length > 0 || queueState.paused) ? (
        <section className="thread-queue-panel" data-testid="thread-queue-panel" data-paused={queueState.paused ? "true" : "false"} aria-label="Thread queue">
          <div className="thread-queue-head">
            <strong>Queue</strong>
            <span className="thread-queue-count">{queueState.queue.length} {queueState.queue.length === 1 ? "message" : "messages"}</span>
            {queueState.paused ? <span className="thread-queue-paused">Paused after stop</span> : null}
            {queueState.paused && queueState.queue.length > 0 ? (
              <Button data-testid="thread-queue-resume" size="sm" variant="secondary" loading={queueBusy === "resume"} disabled={Boolean(queueBusy)} onClick={() => void resumeQueue()}>
                Resume
              </Button>
            ) : null}
          </div>
          {queueState.paused ? (
            <p className="thread-queue-note">Resume or cancel queued messages before sending a new message.</p>
          ) : null}
          {queueState.queue.length > 0 ? (
            <ol className="thread-queue-list">
              {queueState.queue.map((item) => (
                <li key={item.queue_id} className="thread-queue-item" data-testid="thread-queue-item" data-status={item.status}>
                  <span className="thread-queue-order">{item.order_seq}</span>
                  <span className="thread-queue-prompt" title={item.prompt}>{item.prompt}</span>
                  <span className="thread-queue-mode">{item.permission_mode}</span>
                  <Button
                    data-testid="thread-queue-cancel"
                    size="icon"
                    variant="ghost"
                    aria-label={`Cancel queued message ${item.order_seq}`}
                    title="Cancel queued message"
                    loading={queueBusy === `cancel:${item.queue_id}`}
                    disabled={Boolean(queueBusy)}
                    onClick={() => void cancelQueued(item.queue_id)}
                  >
                    <X size={13} />
                  </Button>
                </li>
              ))}
            </ol>
          ) : null}
        </section>
      ) : null}
      <div className="composer composer-card" ref={composerCardRef}>
        {mentionOpen ? (
          <div className="composer-mention-popover">
            <TabMentionPicker
              id="composer-tab-mention-picker"
              tabs={store.tabs}
              query={mentionQuery}
              loading={mentionLoading}
              activeIndex={mentionIndex}
              onActiveIndexChange={setMentionIndex}
              onSelect={selectTabMention}
            />
          </div>
        ) : null}
        <label className="sr-only" htmlFor="thread-composer">Message</label>
        <textarea
          ref={composerRef}
          id="thread-composer"
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={mentionOpen}
          aria-controls={mentionOpen ? "composer-tab-mention-picker" : undefined}
          aria-activedescendant={mentionOpen && mentionFiltered[mentionIndexClamped] ? `composer-tab-mention-picker-option-${mentionFiltered[mentionIndexClamped].tab_id}` : undefined}
          value={draft}
          onChange={(event) => {
            const next = event.target.value;
            draftRef.current = next;
            setDraft(next);
            const caret = event.target.selectionStart ?? next.length;
            const active = findActiveTabMention(next, caret);
            if (active) {
              const wasOpen = mentionOpen;
              setMentionAnchor(active);
              setMentionQuery(active.query);
              setMentionIndex(0);
              setMentionOpen(true);
              if (!wasOpen) void refreshMentionTabs();
            } else {
              setMentionOpen(false);
              setMentionAnchor(null);
              setMentionQuery("");
            }
          }}
          onClick={(event) => {
            const next = event.currentTarget.value;
            const active = findActiveTabMention(next, event.currentTarget.selectionStart ?? next.length);
            if (active) {
              setMentionAnchor(active);
              setMentionQuery(active.query);
              setMentionOpen(true);
            } else if (mentionOpen) {
              closeMentionPicker();
            }
          }}
          onKeyDown={(event) => {
            if (mentionOpen) {
              if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                closeMentionPicker();
                return;
              }
              if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                event.preventDefault();
                if (mentionFiltered.length > 0) {
                  const delta = event.key === "ArrowDown" ? 1 : -1;
                  setMentionIndex((mentionIndexClamped + delta + mentionFiltered.length) % mentionFiltered.length);
                }
                return;
              }
              if ((event.key === "Enter" || event.key === "Tab") && !event.shiftKey) {
                event.preventDefault();
                const selected = mentionFiltered[mentionIndexClamped];
                if (selected) selectTabMention(selected);
                else closeMentionPicker();
                return;
              }
            }
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              if (activeRun) {
                void followUp();
              } else {
                void submit();
              }
            }
          }}
          placeholder="Ask anything, @ to mention a tab, / for commands"
          rows={3}
          disabled={sending}
        />
        {mentionedTabIds.length > 0 ? (
          <div className="composer-mention-chips" data-testid="composer-tab-mentions" aria-label="Mentioned browser tabs">
            {mentionedTabIds.map((tabId) => {
              const tab = tabsById.get(tabId);
              const sharing = sharingTabId === String(tabId);
              const label = tab ? tabMentionLabel(tab) : "Tab not open";
              const disabled = store.preferences.agent_browser_access === false;
              const status = !tab ? "missing" : disabled ? "disabled" : tab.in_scope ? "shared" : "not-shared";
              const statusLabel = status === "shared"
                ? "Shared"
                : status === "not-shared"
                  ? "Not shared"
                  : status === "disabled"
                    ? "Access off"
                    : "Not open";
              const statusTitle = status === "shared"
                ? "The next run attaches a bounded snapshot of this tab"
                : status === "not-shared"
                  ? "Click Share to include this tab before sending, or send without its page content"
                  : status === "disabled"
                    ? "Agent browser access is disabled in Settings"
                    : "This tab is not open in this browser";
              return (
                <span className="composer-mention-item" key={tabId} data-testid={`composer-tab-mention-item-${tabId}`}>
                  <button
                    type="button"
                    className={`composer-mention-chip composer-mention-chip-${status}`}
                    data-testid={`composer-tab-mention-chip-${tabId}`}
                    aria-label={`Remove tab mention ${tabId}: ${label}`}
                    title={`Tab ${tabId}: ${label}. ${statusTitle}.`}
                    onClick={() => {
                      setDraft((current) => removeTabMention(current, tabId));
                      window.requestAnimationFrame(() => composerRef.current?.focus());
                    }}
                  >
                    <AtSign size={12} aria-hidden="true" />
                    <span>{label}</span>
                    <span className="composer-mention-status" title={statusTitle}>{statusLabel}</span>
                    <X size={11} aria-hidden="true" />
                  </button>
                  {status === "not-shared" && tab ? (
                    <button
                      type="button"
                      className="composer-mention-share"
                      data-testid={`composer-tab-mention-share-${tabId}`}
                      title={statusTitle}
                      disabled={sharingTabId !== null}
                      onClick={() => void shareMentionedTab(tab)}
                    >
                      {sharing ? <span className="spinner" aria-hidden="true" /> : <ShieldCheck size={11} aria-hidden="true" />}
                      {sharing ? "Sharing" : "Share"}
                    </button>
                  ) : null}
                </span>
              );
            })}
          </div>
        ) : null}
        <div className="composer-footer">
          <div className="composer-policy">
            <input
              ref={fileInputRef}
              type="file"
              className="sr-only"
              aria-label="Attach a file to this thread"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void attachFile(file);
                event.target.value = "";
              }}
            />
            <Button
              id="at"
              className="composer-attach"
              size="icon"
              variant="ghost"
              aria-label="Mention a browser tab"
              title="Mention a browser tab (@)"
              aria-expanded={mentionOpen}
              data-testid="composer-mention-trigger"
              onClick={openMentionFromButton}
            >
              <AtSign size={15} />
            </Button>
            <Button className="composer-attach" size="icon" variant="ghost" aria-label="Attach file" title="Attach file" data-testid="composer-attach" loading={attaching} onClick={() => fileInputRef.current?.click()}><Paperclip size={15} /></Button>
            {capabilities ? (
              <>
                <Select aria-label="Harness" data-testid="thread-harness-select" value={selection?.harness_id ?? ""} onChange={(event) => void selectHarness(event.target.value)}>
                  {capabilities.harnesses.map((harness) => <option key={harness.id} value={harness.id}>{harness.name}</option>)}
                </Select>
                {availableProfiles.length > 0 ? (
                  <Select
                    aria-label="Profile"
                    data-testid="thread-profile-select"
                    title={
                      selectedProfile?.env_key
                        ? `Profile ${selectedProfile.name} (${selectedProfile.env_key}: ${selectedProfile.env_key_detected ? "detected" : "not detected"})`
                        : selectedProfile?.name ?? "Profile"
                    }
                    value={selectedProfile?.id ?? selection?.profile_id ?? "default"}
                    onChange={(event) => void selectProfile(event.target.value)}
                  >
                    {availableProfiles.map((profile) => <option key={profile.id} value={profile.id}>{profile.name}</option>)}
                  </Select>
                ) : null}
                <Select aria-label="Model" data-testid="thread-model-select" value={selection?.model_id ?? ""} onChange={(event) => void selectModel(event.target.value)}>
                  {profileModels.map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}
                </Select>
                <Select aria-label="Effort" data-testid="thread-effort-select" value={selection?.effort_id ?? ""} onChange={(event) => selection && void applySelection({ ...selection, effort_id: event.target.value })}>
                  {selectedModel?.efforts.map((effort) => <option key={effort.id} value={effort.id}>{effort.name}</option>)}
                </Select>
                <Select aria-label="Permission mode" data-testid="thread-permission-select" value={selection?.permission_mode ?? ""} onChange={(event) => selection && void applySelection({ ...selection, permission_mode: event.target.value })}>
                  {selectedHarness?.permission_modes.map((mode) => <option key={mode.id} value={mode.id}>{mode.name}</option>)}
                </Select>
              </>
            ) : null}
            {selectedHarness?.supports?.subagents ? (
              <Button
                id="many"
                type="button"
                size="sm"
                variant={severalAgents ? "secondary" : "ghost"}
                className="composer-several-agents"
                data-testid="thread-several-agents"
                aria-pressed={severalAgents}
                title="Let the agent split this message between helpers"
                loading={severalBusy}
                onClick={() => void toggleSeveralAgents()}
              >
                <Users size={14} aria-hidden="true" />
                Several agents
              </Button>
            ) : null}
          </div>
          <div className="composer-submit">
            {draftStatus !== "idle" && draft.trim() ? (
              <span className="draft-status" data-testid="thread-draft-status" data-status={draftStatus}>
                {draftStatus === "saving" ? <span className="spinner" aria-hidden="true" /> : null}
                {draftStatus === "saving" ? "Saving" : draftStatus === "saved" ? "Draft saved" : "Draft save failed"}
              </span>
            ) : null}
            {usageLabel(runDraft?.usage ?? {}) ? <span className="usage-chip" data-testid="composer-usage"><Wrench size={13} /> {usageLabel(runDraft?.usage ?? {})}</span> : null}
            {activeRun && (draft.trim() || queueing) ? (
              <Button
                data-testid="queue-followup"
                data-followup-mode="queue"
                size="sm"
                variant="secondary"
                title="Queue this follow-up after the active run"
                loading={queueing}
                onClick={() => void followUp()}
              >
                <ListPlus size={14} aria-hidden="true" />
                Queue
              </Button>
            ) : null}
            {activeRun ? <Button data-testid="stop-run-composer" size="sm" variant="danger" onClick={() => void stopRun()} loading={stopping}><Square size={13} /> Stop</Button> : null}
            {activeRun ? null : (
              <Button
                data-testid="send-message"
                size="icon"
                variant="primary"
                aria-label={canRun ? "Send message" : "Save note"}
                title={canRun ? "Send message" : "Save note"}
                loading={sending}
                disabled={!draft.trim() || queuePausedWithPending}
                onClick={() => void submit()}
              >
                <ArrowUp size={17} />
              </Button>
            )}
          </div>
        </div>
        {!canRun ? <p className="composer-note">Notes only. Choose a local harness to run an agent.</p> : null}
        {canRun && activeRun ? <p className="composer-note">Press Esc to stop the run. Runs have no automatic timeout by default.</p> : null}
        {canRun && queuePausedWithPending ? <p className="composer-note" data-testid="queue-paused-note">Queued messages are paused after stop. Resume or cancel them before sending a new message.</p> : null}
        {canRun && selectedHarness?.experimental ? <p className="composer-note">Experimental adapter: CLI help and parser are verified; an authenticated end-to-end run is not yet verified.</p> : null}
        {canRun && !activeRun && !selectedHarness?.experimental && !queuePausedWithPending ? <p className="composer-note">Shared tabs attach a bounded page snapshot to the message that uses them, including queued follow-ups. Unshared tabs attach their id and scope only. Attachments stay in the thread. Runs have no automatic timeout by default.</p> : null}
      </div>
      <div className="composer-context" aria-label="Workspace context">
        {store.host?.name ? (
          <>
            <span title={store.host.name}><Server size={11} aria-hidden="true" /> {store.host.name}</span>
            <span className="context-sep" aria-hidden="true">/</span>
          </>
        ) : null}
        <span title={thread.project || "No project"}><FolderGit2 size={11} aria-hidden="true" /> {projectDisplayLabel(thread.project)}</span>
        {thread.branch ? (
          <>
            <span className="context-sep" aria-hidden="true">/</span>
            <span title={thread.branch}><GitBranch size={11} aria-hidden="true" /> {thread.branch}</span>
          </>
        ) : null}
      </div>
      </div>
    </div>
  );
}

export function ProjectsView({
  broker,
  onOpenProject,
  onSelectProject,
  onNeedsSetup,
  revision = 0,
}: {
  broker: BrokerClient;
  onOpenProject: (project: Project, tab: "files" | "diff" | "pull-request", worktree?: Worktree | null) => void;
  onSelectProject?: (project: Project, worktree?: Worktree | null) => void;
  onNeedsSetup?: () => boolean;
  revision?: number;
}) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [projectInput, setProjectInput] = useState("");
  const [preview, setPreview] = useState<Record<string, any> | null>(null);
  const [validating, setValidating] = useState(false);
  const [picking, setPicking] = useState(false);
  const [creating, setCreating] = useState(false);
  const [chooseError, setChooseError] = useState("");
  const [worktreeName, setWorktreeName] = useState("");
  const [worktreeBranch, setWorktreeBranch] = useState("");
  const [worktreeTarget, setWorktreeTarget] = useState("");
  const [busyWorktreeId, setBusyWorktreeId] = useState<string | null>(null);
  const [worktreeBusy, setWorktreeBusy] = useState<string | null>(null);
  const previewSeqRef = useRef(0);
  const loadSeqRef = useRef(0);

  const load = async () => {
    const sequence = ++loadSeqRef.current;
    setLoading(true);
    try {
      const result = await broker.request("project.list");
      if (sequence !== loadSeqRef.current) return;
      setProjects(Array.isArray(result?.projects) ? result.projects : []);
      setError("");
    } catch (err) {
      if (sequence !== loadSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Could not list projects");
    } finally {
      if (sequence === loadSeqRef.current) setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected") void load();
    else setLoading(false);
  }, [broker.status, revision]);

  // Auto-validate typed project name or path by default (no manual Validate source step).
  useEffect(() => {
    const trimmed = projectInput.trim();
    if (!trimmed || broker.status !== "connected") {
      setPreview(null);
      setChooseError("");
      setValidating(false);
      return;
    }
    const seq = ++previewSeqRef.current;
    setValidating(true);
    setChooseError("");
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const res = await broker.request("project.add_source.preview", {
            source_kind: "auto",
            target: trimmed,
          });
          if (seq !== previewSeqRef.current) return;
          setPreview(res);
          if (res?.valid === false && typeof res.reason === "string" && res.reason.trim()) {
            setChooseError(res.reason);
          } else {
            setChooseError("");
          }
        } catch (err) {
          if (seq !== previewSeqRef.current) return;
          setPreview(null);
          setChooseError(userErrorMessage(err, "Could not check project path"));
        } finally {
          if (seq === previewSeqRef.current) setValidating(false);
        }
      })();
    }, 160);
    return () => window.clearTimeout(timer);
  }, [projectInput, broker, broker.status]);

  const pickLocalFolder = async () => {
    if (broker.status !== "connected") {
      if (onNeedsSetup?.()) return;
      setChooseError("Connect the runtime first to open the file manager.");
      return;
    }
    setPicking(true);
    setChooseError("");
    try {
      const picked = await broker.request(
        "project.pick_folder",
        {
          initial_dir: projectInput.trim() || undefined,
          prompt: "Choose a local project folder",
        },
        PICK_FOLDER_TIMEOUT_MS,
      );
      if (picked?.cancelled || !picked?.path) return;
      const pickedPath = String(picked.path);
      setProjectInput(pickedPath);
      const committed = await broker.request("project.add_source.commit", {
        source_kind: "local_folder",
        target: pickedPath,
        name: typeof picked.name === "string" ? picked.name : undefined,
        confirmed: true,
      });
      await load();
      const added = committed?.project as Project | undefined;
      toast.success(`Opened ${added?.name ?? picked.name ?? "project"}`);
      setProjectInput("");
      setPreview(null);
      if (added) onSelectProject?.(added);
    } catch (err) {
      setChooseError(userErrorMessage(err, "Could not select local folder"));
    } finally {
      setPicking(false);
    }
  };

  const submitProject = async () => {
    const trimmed = projectInput.trim();
    if (!trimmed) return;
    if (broker.status !== "connected") {
      if (onNeedsSetup?.()) return;
      setChooseError("Connect the runtime first.");
      return;
    }
    setCreating(true);
    setChooseError("");
    try {
      let resolved = preview;
      if (!resolved || resolved.target !== trimmed) {
        resolved = await broker.request("project.add_source.preview", {
          source_kind: "auto",
          target: trimmed,
        });
        setPreview(resolved);
      }
      if (resolved && resolved.valid === false) {
        setChooseError(String(resolved.reason || "Invalid project path"));
        return;
      }
      const kind = String(resolved?.source_kind ?? "auto");
      const commitTarget =
        kind === "git_url" || kind === "github_repo"
          ? trimmed
          : String(resolved?.resolved_path ?? trimmed);
      const commitPayload = {
        source_kind: kind,
        target: commitTarget,
        name: typeof resolved?.name === "string" ? resolved.name : undefined,
        confirmed: true,
      };
      const committed =
        kind === "git_url" || kind === "github_repo"
          ? await broker.request("project.add_source.commit", commitPayload, GIT_NETWORK_TIMEOUT_MS)
          : await broker.request("project.add_source.commit", commitPayload);
      await load();
      const added = committed?.project as Project | undefined;
      toast.success(resolved?.will_create ? `Created ${added?.name ?? "project"}` : `Opened ${added?.name ?? "project"}`);
      setProjectInput("");
      setPreview(null);
      if (added) onSelectProject?.(added);
    } catch (err) {
      setChooseError(userErrorMessage(err, "Could not open or create project"));
    } finally {
      setCreating(false);
    }
  };

  const selectedProject = projects.find((project) => (project.id || project.path) === worktreeTarget) ?? null;
  const removeWorktree = async (project: Project, worktree: Worktree) => {
    const confirmed = window.confirm(
      `Clean up worktree ${worktree.slug} (${worktree.branch})?\nUnique dirty work is archived first, the branch is preserved, and only ${worktree.path} is removed.`,
    );
    if (!confirmed) return;
    setBusyWorktreeId(worktree.id);
    try {
      const operationKey = `worktree.cleanup:${project.id || project.path}:${worktree.id}`;
      const result = await broker.requestWithOperation("worktree.cleanup", operationKey, {
        project_id: project.id || project.path,
        root: project.path,
        path: worktree.path,
      });
      await load();
      toast.success(result.archive ? `Archived and removed: ${result.archive}` : "Worktree removed");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Worktree cleanup failed");
    } finally {
      setBusyWorktreeId(null);
    }
  };
  const cleanupProjectWorktree = async (project: Project) => {
    if (!window.confirm(`Remove worktree ${project.name}? Dirty work is archived first.`)) return;
    setWorktreeBusy(`cleanup:${project.path}`);
    try {
      const root = worktreeTarget || projects.find((item) => item.is_default)?.path;
      const operationKey = `worktree.cleanup:${root}:${project.path}`;
      const result = await broker.requestWithOperation("worktree.cleanup", operationKey, { root, path: project.path });
      await load();
      toast.success(result.archive ? `Archived and removed: ${result.archive}` : "Worktree removed");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Worktree cleanup failed");
    } finally {
      setWorktreeBusy(null);
    }
  };
  const createWorktree = async () => {
    setWorktreeBusy("create");
    try {
      const payload: Record<string, unknown> = { name: worktreeName, branch: worktreeBranch || undefined, base: "HEAD" };
      if (selectedProject?.id) payload.project_id = selectedProject.id;
      if (selectedProject?.path) payload.root = selectedProject.path;
      if (!payload.project_id && !payload.root) payload.root = worktreeTarget;
      await broker.request("worktree.create", payload);
      setWorktreeName("");
      setWorktreeBranch("");
      await load();
      toast.success("Worktree created");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Worktree creation failed");
    } finally {
      setWorktreeBusy(null);
    }
  };
  const openWorktreeEditor = async (project: Project, worktree: Worktree) => {
    try {
      const info = await broker.request("project.environment", {
        project_id: project.id || project.path,
        worktree_id: worktree.id,
      });
      const editors: string[] = Array.isArray(info?.editors_available) ? info.editors_available : [];
      if (editors.length === 0) {
        toast.error("No allowlisted local editor detected on this host");
        return;
      }
      await broker.request("project.open_editor", {
        project_id: project.id || project.path,
        worktree_id: worktree.id,
        editor: editors[0],
      });
      toast.success(`Opened ${worktree.slug} in ${editors[0]}`);
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not open the editor"));
    }
  };
  const canSubmit = Boolean(projectInput.trim()) && !creating && !picking && preview?.valid !== false;
  return (
    <div className="view-stack" data-testid="choose-project-view">
      <header className="view-header">
        <h1>Choose a project</h1>
        <Button variant="secondary" onClick={load}>
          {loading ? <span className="spinner" aria-hidden="true" /> : null}
          Refresh
        </Button>
      </header>
      <Card>
        <div className="choose-project-card" data-testid="choose-project-card">
          <CardHeader title="Open or create a project" />
          <p className="muted">Type a project name or local path, or open your file manager to pick an existing folder.</p>
          <div className="choose-project-row">
            <Input
              aria-label="Project name or local folder path"
              data-testid="choose-project-input"
              value={projectInput}
              onChange={(event) => setProjectInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && canSubmit) {
                  event.preventDefault();
                  void submitProject();
                }
              }}
              placeholder="Type a project name or path (e.g. my-app or ~/Documents/repo)"
            />
            <Button
              variant="secondary"
              data-testid="choose-project-pick-folder"
              loading={picking}
              disabled={creating}
              onClick={() => void pickLocalFolder()}
            >
              <FolderOpen size={15} /> Select local folder
            </Button>
            <Button
              variant="primary"
              data-testid="choose-project-submit"
              loading={creating}
              disabled={!canSubmit}
              onClick={() => void submitProject()}
            >
              {preview?.source_kind === "local_folder" ? "Open project" : "Create project"}
            </Button>
          </div>
          {chooseError ? <p className="error-text" role="alert" data-testid="choose-project-error">{chooseError}</p> : null}
          {!chooseError && validating ? (
            <p className="muted choose-project-preview choose-project-validating" data-testid="choose-project-validating">
              <span className="spinner" aria-hidden="true" />
              Checking project path...
            </p>
          ) : null}
          {!chooseError && preview?.valid ? (
            <p className="muted choose-project-preview" data-testid="choose-project-preview">
              {preview.will_create
                ? `Will create new project folder: ${preview.resolved_path}`
                : `Ready to open folder: ${preview.resolved_path ?? preview.target}${preview.branch ? ` (${preview.branch})` : ""}`}
            </p>
          ) : null}
        </div>
      </Card>
      {error ? <p className="error-text">{error}</p> : null}
      {loading && projects.length === 0 ? <Skeleton rows={4} label="Loading projects" /> : null}
      {!loading && !error && projects.length === 0 ? <EmptyState title={broker.status === "connected" ? "No projects yet" : "Connect the runtime to load projects"} /> : null}
      <div className="card-grid">
        {projects.map((project) => {
          const worktrees = Array.isArray(project.worktrees) ? project.worktrees : [];
          const headShort = typeof project.head === "string" && project.head.trim() ? project.head.slice(0, 10) : "";
          return (
            <Card key={project.id || project.path}>
              <CardHeader title={project.name} />
              <p className="project-path">{project.path}</p>
              <div className="project-meta">
                {project.dirty ? <Badge tone="warning">{`${project.changed_files ?? 0} changed`}</Badge> : <span className="status-text status-success">Clean</span>}
                <span>{project.branch || "Detached"}</span>
                {headShort ? <span className="machine-text">{headShort}</span> : null}
              </div>
              {worktrees.length > 0 ? (
                <div className="worktree-list" data-testid={`worktrees-${project.name}`}>
                  {worktrees.map((worktree) => (
                    <WorktreeCard
                      key={worktree.id}
                      broker={broker}
                      project={project}
                      worktree={worktree}
                      busy={busyWorktreeId === worktree.id}
                      actions={{
                        onOpen: () => (onSelectProject ? onSelectProject(project, worktree) : onOpenProject(project, "diff", worktree)),
                        onOpenFiles: () => onOpenProject(project, "files", worktree),
                        onOpenDiff: () => onOpenProject(project, "diff", worktree),
                        onOpenPullRequest: () => onOpenProject(project, "pull-request", worktree),
                        onOpenEditor: () => void openWorktreeEditor(project, worktree),
                        onRefresh: () => void load(),
                        onCleanup: () => void removeWorktree(project, worktree),
                      }}
                    />
                  ))}
                </div>
              ) : null}
              <div className="button-row">
                {onSelectProject ? (
                  <Button size="sm" variant="secondary" data-testid={`open-project-${project.name}`} onClick={() => onSelectProject(project)}>
                    Open
                  </Button>
                ) : null}
                <Button size="sm" variant="secondary" onClick={() => onOpenProject(project, "files")}>Files</Button>
                <Button size="sm" variant="secondary" onClick={() => onOpenProject(project, "diff")}>Diff</Button>
                {!project.is_default && !project.id && worktrees.length === 0 ? (
                  <Button
                    data-testid={`cleanup-${project.name}`}
                    size="sm"
                    variant="danger"
                    loading={worktreeBusy === `cleanup:${project.path}`}
                    disabled={Boolean(worktreeBusy)}
                    onClick={() => void cleanupProjectWorktree(project)}
                  >
                    Cleanup
                  </Button>
                ) : null}
              </div>
            </Card>
          );
        })}
      </div>
      <Card>
        <CardHeader title="Create worktree" />
        <div className="form-grid">
          <Field label="Project" htmlFor="worktree-root"><Select id="worktree-root" value={worktreeTarget} onChange={(event) => setWorktreeTarget(event.target.value)}><option value="">Select project</option>{projects.map((project) => <option key={project.id || project.path} value={project.id || project.path}>{project.name}</option>)}</Select></Field>
          <Field label="Worktree name" htmlFor="worktree-name"><Input id="worktree-name" value={worktreeName} onChange={(event) => setWorktreeName(event.target.value)} /></Field>
          <Field label="Branch" htmlFor="worktree-branch"><Input id="worktree-branch" value={worktreeBranch} onChange={(event) => setWorktreeBranch(event.target.value)} placeholder="agent/my-task" /></Field>
        </div>
        <div className="button-row">
          <Button
            data-testid="create-worktree"
            variant="secondary"
            loading={worktreeBusy === "create"}
            disabled={!worktreeTarget || !worktreeName || Boolean(worktreeBusy)}
            onClick={() => void createWorktree()}
          >
            Create worktree
          </Button>
        </div>
      </Card>
      <section className="view-remote-hosts" aria-label="Remote hosts" data-testid="projects-remote-hosts">
        <header className="view-section-header">
          <div>
            <h2>Remote hosts</h2>
            <p className="muted">Pair a remote OpenBrowser broker, review its verified identity, and manage device access.</p>
          </div>
        </header>
        <HostsSettings broker={broker} compact />
      </section>
    </div>
  );
}

export function AutomationsView({ broker }: { broker: BrokerClient }) {
  const [automations, setAutomations] = useState<Automation[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ scope: "list" | "action"; message: string } | null>(null);
  const [creating, setCreating] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [argv, setArgv] = useState("");
  const [cwd, setCwd] = useState("");
  const [interval, setInterval] = useState("3600");
  const loadSequence = useRef(0);
  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const result = await broker.request("automation.list");
      if (sequence !== loadSequence.current) return;
      setAutomations(Array.isArray(result?.automations) ? result.automations : []);
      setError((current) => (current?.scope === "list" ? null : current));
    } catch (caught) {
      if (sequence !== loadSequence.current) return;
      setError({ scope: "list", message: userErrorMessage(caught, "Could not load automations.") });
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);
  useEffect(() => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [broker.status, load]);
  const create = async () => {
    setCreating(true);
    try {
      await broker.request("automation.create", {
        name,
        prompt,
        argv: argv.trim() ? argv.trim().split(" ") : null,
        cwd,
        interval_seconds: Number(interval),
        enabled: true,
      });
      setName("");
      setPrompt("");
      setArgv("");
      setError(null);
      await load();
      toast.success("Automation scheduled. Each run creates a thread and an approval request.");
    } catch (caught) {
      const message = userErrorMessage(caught, "Could not create the automation.");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setCreating(false);
    }
  };
  const toggle = async (automation: Automation) => {
    setBusyId(automation.automation_id);
    try {
      await broker.request("automation.update", {
        automation_id: automation.automation_id,
        patch: { enabled: !automation.enabled },
      });
      setError(null);
      await load();
    } catch (caught) {
      const message = userErrorMessage(caught, automation.enabled ? "Could not pause the automation." : "Could not resume the automation.");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setBusyId(null);
    }
  };
  const remove = async (automation: Automation) => {
    setBusyId(automation.automation_id);
    try {
      await broker.request("automation.delete", { automation_id: automation.automation_id });
      setError(null);
      await load();
      toast.success("Automation deleted");
    } catch (caught) {
      const message = userErrorMessage(caught, "Could not delete the automation.");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setBusyId(null);
    }
  };
  return (
    <div className="view-stack">
      <header className="view-header">
        <h1>Scheduled work and bots</h1>
        <Button variant="secondary" data-testid="automations-refresh" loading={loading} disabled={loading} onClick={() => void load()}>Refresh</Button>
      </header>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="automations-error">
          <span>{error.message}</span>
          {error.scope === "list" ? (
            <Button variant="secondary" size="sm" data-testid="automations-retry" loading={loading} onClick={() => void load()}>Retry</Button>
          ) : (
            <Button variant="secondary" size="sm" data-testid="automations-error-dismiss" onClick={() => setError(null)}>Dismiss</Button>
          )}
        </div>
      ) : null}
      <Card>
        <CardHeader title="Create automation" />
        <div className="form-grid">
          <Field label="Name" htmlFor="automation-name"><Input id="automation-name" value={name} onChange={(event) => setName(event.target.value)} /></Field>
          <Field label="Interval seconds" htmlFor="automation-interval"><Input id="automation-interval" type="number" min={5} value={interval} onChange={(event) => setInterval(event.target.value)} /></Field>
          <Field label="Working directory" htmlFor="automation-cwd"><Input id="automation-cwd" value={cwd} onChange={(event) => setCwd(event.target.value)} /></Field>
          <Field label="Command" htmlFor="automation-argv" help="Space-separated arguments for a simple command. Complex commands should use the terminal composer."><Input id="automation-argv" value={argv} onChange={(event) => setArgv(event.target.value)} /></Field>
        </div>
        <Field label="Prompt" htmlFor="automation-prompt"><textarea id="automation-prompt" rows={3} value={prompt} onChange={(event) => setPrompt(event.target.value)} /></Field>
        <div className="button-row"><Button variant="primary" onClick={() => void create()} disabled={!name.trim() || creating} loading={creating}>Create automation</Button></div>
      </Card>
      {loading && automations.length === 0 ? <Skeleton rows={4} label="Loading automations" /> : null}
      {!loading && !error && automations.length === 0 ? <EmptyState title={broker.status === "connected" ? "No automations" : "Connect the runtime to load automations"} /> : null}
      <div className="card-grid">
        {automations.map((automation) => (
          <Card key={automation.automation_id}>
            <CardHeader title={automation.name} />
            <InlineMeta className="muted">
              <span className="status-text">{automation.enabled ? "Enabled" : "Paused"}</span>
              <span>Every {automation.interval_seconds} seconds</span>
            </InlineMeta>
            {automation.prompt ? <p>{automation.prompt}</p> : null}
            {automation.argv ? <code>{automation.argv.join(" ")}</code> : null}
            <div className="button-row">
              <Button size="sm" variant="secondary" onClick={() => void toggle(automation)} loading={busyId === automation.automation_id}>{automation.enabled ? "Pause" : "Resume"}</Button>
              <Button size="sm" variant="danger" onClick={() => void remove(automation)} loading={busyId === automation.automation_id}>Delete</Button>
            </div>
          </Card>
        ))}
      </div>
    </div>
  );
}

export function ConnectorsView({ broker }: { broker: BrokerClient }) {
  const [connectors, setConnectors] = useState<Connector[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ scope: "list" | "action"; message: string } | null>(null);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [selected, setSelected] = useState<string>("github");
  const [secret, setSecret] = useState("");
  const [webhookUrl, setWebhookUrl] = useState("");
  const loadSequence = useRef(0);
  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const result = await broker.request("connector.list");
      if (sequence !== loadSequence.current) return;
      setConnectors(Array.isArray(result?.connectors) ? result.connectors : []);
      setError((current) => (current?.scope === "list" ? null : current));
    } catch (caught) {
      if (sequence !== loadSequence.current) return;
      setError({ scope: "list", message: userErrorMessage(caught, "Could not load connectors.") });
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);
  useEffect(() => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [broker.status, load]);
  const configure = async () => {
    setSaving(true);
    try {
      const payload: Record<string, unknown> = { connector_id: selected };
      if (selected === "webhooks") {
        payload.webhook_url = webhookUrl;
        payload.secret = secret;
      } else {
        payload.api_key = secret;
      }
      const result = await broker.request("connector.configure", payload);
      if (result.configured === false) {
        const message = `Your key was not saved. ${result.error ?? "The service could not check it"}. Try again.`;
        setError({ scope: "action", message });
        toast.error(message);
        return;
      }
      setSecret("");
      setError(null);
      await load();
      toast.success(result.verified ? "Connector saved and verified" : "Connector saved");
    } catch (caught) {
      const message = userErrorMessage(caught, "Connector configuration failed.");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setSaving(false);
    }
  };
  const testWebhook = async () => {
    setTesting(true);
    try {
      const result = await broker.requestWithOperation("connector.test_webhook", "connector.test_webhook:webhooks", {});
      if (!result.delivered) {
        const message = `The webhook answered with status ${result.status}.`;
        setError({ scope: "action", message });
        toast.error(message);
        return;
      }
      setError(null);
      toast.success("Webhook delivered");
    } catch (caught) {
      const message = userErrorMessage(caught, "Webhook test failed.");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setTesting(false);
    }
  };
  return (
    <div className="view-stack">
      <header className="view-header">
        <h1>Services and webhooks</h1>
        <Button variant="secondary" data-testid="connectors-refresh" loading={loading} disabled={loading} onClick={() => void load()}>Refresh</Button>
      </header>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="connectors-error">
          <span>{error.message}</span>
          {error.scope === "list" ? (
            <Button variant="secondary" size="sm" data-testid="connectors-retry" loading={loading} onClick={() => void load()}>Retry</Button>
          ) : (
            <Button variant="secondary" size="sm" data-testid="connectors-error-dismiss" onClick={() => setError(null)}>Dismiss</Button>
          )}
        </div>
      ) : null}
      {loading && connectors.length === 0 ? <Skeleton rows={4} label="Loading connectors" /> : null}
      {!loading && !error && connectors.length === 0 ? <EmptyState title={broker.status === "connected" ? "No connectors" : "Connect the runtime to load connectors"} /> : null}
      <div className="card-grid">
        {connectors.map((connector) => (
          <Card key={connector.id}>
            <CardHeader title={connector.name} />
            {connector.configured && !connector.verified ? <Badge tone="warning">Configured, not verified</Badge> : null}
            {connector.verified ? <span className="status-text status-success">Configured and verified</span> : null}
            {!connector.configured ? <span className="status-text">Not configured</span> : null}
          </Card>
        ))}
      </div>
      <Card>
        <CardHeader title="Configure connector" />
        <div className="form-grid">
          <Field label="Connector" htmlFor="connector-id"><Select id="connector-id" value={selected} onChange={(event) => setSelected(event.target.value)}>{connectors.map((connector) => <option key={connector.id} value={connector.id}>{connector.name}</option>)}</Select></Field>
          {selected === "webhooks" ? <Field label="Webhook URL" htmlFor="webhook-url"><Input id="webhook-url" value={webhookUrl} onChange={(event) => setWebhookUrl(event.target.value)} /></Field> : null}
          <Field label={selected === "webhooks" ? "Shared secret" : "API key or token"} htmlFor="connector-secret"><Input id="connector-secret" type="password" value={secret} onChange={(event) => setSecret(event.target.value)} autoComplete="off" /></Field>
        </div>
        <div className="button-row">
          <Button variant="primary" onClick={() => void configure()} disabled={(!secret && selected !== "webhooks") || saving} loading={saving}>Save connector</Button>
          {selected === "webhooks" ? <Button variant="secondary" onClick={() => void testWebhook()} loading={testing}>Send test</Button> : null}
        </div>
      </Card>
    </div>
  );
}

export function SkillsView({ broker }: { broker: BrokerClient }) {
  const [inventory, setInventory] = useState<SkillInventory | null>(null);
  const [receipt, setReceipt] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ scope: "list" | "action"; message: string } | null>(null);
  const [installing, setInstalling] = useState(false);
  const [skillLimit, setSkillLimit] = useState(20);
  const loadSequence = useRef(0);
  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const raw = await broker.request("skills.inventory");
      if (sequence !== loadSequence.current) return;
      if (raw && typeof raw === "object") {
        const rawSkills = Array.isArray(raw.skills) ? raw.skills : [];
        const normalizedSkills = rawSkills.map((item: any) => ({
          path: String(item.path ?? (item.name ? `${item.name}/SKILL.md` : item.source_path ?? "")),
          name: item.name ?? null,
          has_description: Boolean(item.has_description ?? item.frontmatter_valid ?? item.valid),
          valid: Boolean(item.valid ?? item.frontmatter_valid),
        }));
        const rawTargets = Array.isArray(raw.targets)
          ? raw.targets
          : Array.isArray(raw.target_roots)
            ? raw.target_roots.map((root: unknown) => ({
                root: String(root),
                target: `${String(root)}/openbrowser`,
                root_exists: true,
                exists: false,
                current: false,
              }))
            : [];
        const normalizedValid =
          typeof raw.valid === "boolean"
            ? raw.valid
            : normalizedSkills.length > 0 && normalizedSkills.every((skill: { valid: boolean }) => skill.valid);
        setInventory({
          source: String(raw.source ?? raw.source_root ?? ""),
          version: String(raw.version ?? "0.2.0"),
          sha256: String(raw.sha256 ?? ""),
          valid: normalizedValid,
          skills: normalizedSkills,
          targets: rawTargets,
        });
      } else {
        setInventory(null);
      }
      setError((current) => (current?.scope === "list" ? null : current));
    } catch (err) {
      if (sequence !== loadSequence.current) return;
      setError({ scope: "list", message: userErrorMessage(err, "Could not load skill inventory.") });
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);
  useEffect(() => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [broker.status, load]);
  const install = async () => {
    setInstalling(true);
    try {
      const result = await broker.request("skills.install");
      setReceipt(result);
      setError(null);
      await load();
      toast.success("Skill installation finished. Review target statuses in the receipt.");
    } catch (err) {
      const message = userErrorMessage(err, "Skill installation failed.");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setInstalling(false);
    }
  };
  const targets = Array.isArray(inventory?.targets) ? inventory.targets : [];
  const skills = Array.isArray(inventory?.skills) ? inventory.skills : [];
  return (
    <div className="view-stack">
      <header className="view-header">
        <h1>OpenBrowser CLI and MCP skills</h1>
        <div className="view-header-actions">
          <Button variant="secondary" data-testid="skills-refresh" loading={loading} disabled={loading} onClick={() => void load()}>Refresh</Button>
          <Button variant="primary" onClick={() => void install()} disabled={!inventory?.valid || installing} loading={installing}>Install or refresh</Button>
        </div>
      </header>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="skills-error">
          <span>{error.message}</span>
          {error.scope === "list" ? (
            <Button variant="secondary" size="sm" data-testid="skills-retry" loading={loading} onClick={() => void load()}>Retry</Button>
          ) : (
            <Button variant="secondary" size="sm" data-testid="skills-error-dismiss" onClick={() => setError(null)}>Dismiss</Button>
          )}
        </div>
      ) : null}
      {loading && !inventory ? <Skeleton rows={5} label="Loading skill inventory" /> : null}
      {!loading && !inventory && !error ? <EmptyState title={broker.status === "connected" ? "No skill inventory" : "Connect the runtime to load skill inventory"} /> : null}
      {inventory ? (
        <>
          <Card>
            <CardHeader title="Canonical source" />
            <InlineMeta>
              <span>Version {inventory.version}</span>
              <span className="machine-text">{inventory.source}</span>
              {inventory.sha256 ? <span className="machine-text">SHA-256 {inventory.sha256}</span> : null}
            </InlineMeta>
            {inventory.valid ? <span className="status-text status-success">Valid</span> : <Badge tone="danger">Invalid skill metadata</Badge>}
          </Card>
          <div className="card-grid">
            {targets.map((target) => (
              <Card key={target.root}>
                <CardHeader title={target.root} />
                <p className="project-path">{target.target}</p>
                {target.current ? <span className="status-text status-success">Current</span> : null}
                {target.conflict ? <Badge tone="danger">{target.conflict}</Badge> : null}
                {!target.current && !target.conflict && target.exists ? <Badge tone="warning">Stale</Badge> : null}
                {!target.current && !target.conflict && !target.exists ? <span className="status-text">Not installed</span> : null}
              </Card>
            ))}
          </div>
          <Card>
            <CardHeader title="Skill files" />
            <div className="skill-list">
              {skills.slice(0, skillLimit).map((skill) => (
                <InlineMeta key={skill.path}>
                  <span className={skill.valid ? "status-success" : "status-text status-danger"}>{skill.valid ? "Valid" : "Invalid"}</span>
                  <span className="machine-text">{skill.path}</span>
                </InlineMeta>
              ))}
            </div>
            {skillLimit < skills.length ? <ShowMore onClick={() => setSkillLimit((value) => value + 20)} /> : null}
          </Card>
        </>
      ) : null}
      {receipt ? (
        <Card>
          <CardHeader title="Install receipt" />
          {receipt.receipt_path ? <p className="project-path">{receipt.receipt_path}</p> : null}
          <pre className="receipt-inline">{JSON.stringify(receipt, null, 2)}</pre>
        </Card>
      ) : null}
    </div>
  );
}

export function SearchView({ broker, query, onQueryChange, onOpenThread }: { broker: BrokerClient; query: string; onQueryChange: (query: string) => void; onOpenThread: (threadId: string) => void }) {
  const [results, setResults] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [limits, setLimits] = useState({ threads: 5, projects: 5, skills: 5 });
  const searchSequence = useRef(0);
  const search = async () => {
    const sequence = ++searchSequence.current;
    setLoading(true);
    setError(null);
    try {
      const result = await broker.request("search.query", { query });
      if (sequence !== searchSequence.current) return;
      setResults(result);
    } catch (caught) {
      if (sequence !== searchSequence.current) return;
      setError(userErrorMessage(caught, "Could not search."));
    } finally {
      if (sequence === searchSequence.current) setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected" && query.trim()) void search();
  }, [broker.status]);
  const foundThreads = Array.isArray(results?.threads) ? results.threads : [];
  const foundProjects = Array.isArray(results?.projects) ? results.projects : [];
  const foundSkills = Array.isArray(results?.skills) ? results.skills : [];
  const empty = results && foundThreads.length === 0 && foundProjects.length === 0 && foundSkills.length === 0;
  return (
    <div className="view-stack">
      <header className="view-header"><h1>Search</h1></header>
      <div className="search-bar">
        <Input aria-label="Global search" value={query} onChange={(event) => onQueryChange(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") void search(); }} placeholder="Search threads, projects, and skills" />
        <Button variant="primary" data-testid="search-submit" loading={loading} onClick={() => void search()}>Search</Button>
      </div>
      {loading ? <Skeleton rows={5} label="Searching" /> : null}
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="search-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="search-retry" loading={loading} onClick={() => void search()}>Retry</Button>
        </div>
      ) : null}
      {!loading && !error && broker.status !== "connected" && !results ? <EmptyState title="Connect the runtime to search" /> : null}
      {!loading && !error && empty ? <EmptyState title="No results" /> : null}
      {!loading && results && !empty ? (
        <div className="view-stack">
          {foundThreads.length ? (
            <Card>
              <CardHeader title="Threads" />
              {foundThreads.slice(0, limits.threads).map((thread: Thread) => <button key={thread.thread_id} className="search-result" onClick={() => onOpenThread(thread.thread_id)}>{thread.title}<span title={thread.project || undefined}>{thread.branch || projectDisplayLabel(thread.project)}</span></button>)}
              {limits.threads < foundThreads.length ? <ShowMore onClick={() => setLimits((value) => ({ ...value, threads: value.threads + 5 }))} /> : null}
            </Card>
          ) : null}
          {foundProjects.length ? (
            <Card>
              <CardHeader title="Projects" />
              {foundProjects.slice(0, limits.projects).map((project: Project) => <InlineMeta key={project.path}><span>{project.name}</span><span className="machine-text">{project.path}</span></InlineMeta>)}
              {limits.projects < foundProjects.length ? <ShowMore onClick={() => setLimits((value) => ({ ...value, projects: value.projects + 5 }))} /> : null}
            </Card>
          ) : null}
          {foundSkills.length ? (
            <Card>
              <CardHeader title="Skills" />
              {foundSkills.slice(0, limits.skills).map((skill: any) => <p className="machine-text" key={skill.path || skill.name}>{skill.path || skill.name}</p>)}
              {limits.skills < foundSkills.length ? <ShowMore onClick={() => setLimits((value) => ({ ...value, skills: value.skills + 5 }))} /> : null}
            </Card>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

export function RuntimeConnectionCard({ broker }: { broker: BrokerClient }) {
  const [brokerUrl, setBrokerUrl] = useState(broker.connectedUrl ?? "ws://127.0.0.1:8765");
  const [pairingCode, setPairingCode] = useState("");
  const [busy, setBusy] = useState<null | "auto" | "manual" | "disconnect">(null);
  const editedUrlRef = useRef(false);
  useEffect(() => {
    if (!editedUrlRef.current && broker.status === "connected" && broker.connectedUrl) {
      setBrokerUrl(broker.connectedUrl);
    }
  }, [broker.status, broker.connectedUrl]);
  const autoConnect = async () => {
    setBusy("auto");
    try {
      const result = await broker.autoConnect(brokerUrl);
      if (result.connected) toast.success("Runtime connected");
      else toast.error(result.reason || "Could not auto-connect to runtime");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not auto-connect to runtime"));
    } finally {
      setBusy(null);
    }
  };
  const manualConnect = async () => {
    if (!pairingCode.trim()) return;
    setBusy("manual");
    try {
      await broker.connect(brokerUrl, pairingCode);
      setPairingCode("");
      toast.success("Runtime connected");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not connect to runtime"));
    } finally {
      setBusy(null);
    }
  };
  const disconnect = async () => {
    setBusy("disconnect");
    try {
      await broker.disconnect();
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not disconnect"));
    } finally {
      setBusy(null);
    }
  };
  const connected = broker.status === "connected";
  return (
    <Card>
      <CardHeader title="Runtime connection" />
      <p className="muted" data-testid="runtime-connection-state">
        Status: {broker.status}
        {connected && broker.connectedUrl ? ` at ${broker.connectedUrl}` : ""}
      </p>
      <div className="form-grid">
        <Field label="Runtime URL" htmlFor="runtime-broker-url">
          <Input
            id="runtime-broker-url"
            data-testid="broker-url"
            value={brokerUrl}
            onChange={(event) => {
              editedUrlRef.current = true;
              setBrokerUrl(event.target.value);
            }}
            autoComplete="off"
            spellCheck={false}
          />
        </Field>
        <Field label="Pairing code" htmlFor="runtime-pairing-code">
          <Input
            id="runtime-pairing-code"
            data-testid="pairing-code"
            type="password"
            value={pairingCode}
            onChange={(event) => setPairingCode(event.target.value)}
            autoComplete="off"
          />
        </Field>
      </div>
      <div className="button-row">
        <Button data-testid="auto-connect-button" variant="secondary" loading={busy === "auto"} onClick={() => void autoConnect()}>
          Auto-connect
        </Button>
        <Button
          data-testid="connect-button"
          variant={connected ? "secondary" : "primary"}
          loading={busy === "manual"}
          disabled={!pairingCode.trim()}
          onClick={() => void manualConnect()}
        >
          {connected ? "Reconnect with code" : "Connect with code"}
        </Button>
        {broker.status !== "disconnected" ? (
          <Button variant="ghost" loading={busy === "disconnect"} onClick={() => void disconnect()}>
            Disconnect
          </Button>
        ) : null}
      </div>
    </Card>
  );
}

export function SettingsView({ broker, theme, themePreference, setTheme }: { broker: BrokerClient; theme: ResolvedTheme; themePreference?: ThemePreference; setTheme: (theme: ThemePreference) => void }) {
  const [settings, setSettings] = useState<any>(null);
  const [audit, setAudit] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [auditBusy, setAuditBusy] = useState(false);
  const [auditLimit, setAuditLimit] = useState(50);
  const loadSequence = useRef(0);
  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true);
    setError(null);
    try {
      const result = await broker.request("settings.get");
      if (sequence !== loadSequence.current) return;
      setSettings(result);
    } catch (caught) {
      if (sequence !== loadSequence.current) return;
      setError(userErrorMessage(caught, "Could not load runtime settings."));
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);
  useEffect(() => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [broker.status, load]);
  return (
    <div className="view-stack">
      <header className="view-header"><h1>Workspace settings</h1></header>
      <RuntimeConnectionCard broker={broker} />
      <Card>
        <CardHeader title="Appearance" />
        <div className="button-row">
          {THEME_PREFERENCES.map((mode) => (
            <Button
              key={mode}
              data-testid={`settings-page-theme-${mode}`}
              aria-pressed={(themePreference ?? theme) === mode}
              variant={(themePreference ?? theme) === mode ? "primary" : "secondary"}
              onClick={() => setTheme(mode)}
            >
              {THEME_LABELS[mode]}
            </Button>
          ))}
        </div>
        <span className="muted" style={{ fontSize: 12 }}>System follows your operating system light or dark setting.</span>
      </Card>
      <Card>
        <CardHeader title="Runtime" action={<Button size="sm" variant="secondary" data-testid="settings-runtime-refresh" loading={loading} onClick={() => void load()}>Refresh</Button>} />
        {loading ? <Skeleton rows={5} label="Loading runtime settings" /> : null}
        {!loading && error ? (
          <div className="resource-state resource-state-error" role="alert" data-testid="settings-runtime-error">
            <span>{error}</span>
            <Button variant="secondary" size="sm" data-testid="settings-runtime-retry" loading={loading} onClick={() => void load()}>Retry</Button>
          </div>
        ) : null}
        {!loading && !error && settings === null ? <EmptyState title="Connect the runtime to load runtime settings" /> : null}
        {!loading && !error && settings !== null ? <pre className="receipt-inline">{JSON.stringify(settings, null, 2)}</pre> : null}
      </Card>
      <Card>
        <CardHeader
          title="Audit log"
          action={
            <Button
              size="sm"
              variant="secondary"
              loading={auditBusy}
              onClick={async () => {
                setAuditBusy(true);
                try {
                  setAudit((await broker.request("audit.list", { limit: 100 })).events);
                } catch (error) {
                  toast.error(userErrorMessage(error, "Could not load the audit log"));
                } finally {
                  setAuditBusy(false);
                }
              }}
            >
              Load audit
            </Button>
          }
        />
        <div className="log">{audit.slice(0, auditLimit).map((event) => <p key={event.seq}>#{event.seq} {eventLabel(event.event)}</p>)}</div>
        {auditLimit < audit.length ? <ShowMore onClick={() => setAuditLimit((value) => value + 50)} /> : null}
      </Card>
    </div>
  );
}

export function ImportsView({ broker }: { broker: BrokerClient }) {
  const [harnesses, setHarnesses] = useState<ImportedHarness[]>([]);
  const [sessions, setSessions] = useState<ImportedSession[]>([]);
  const [status, setStatus] = useState<ImportStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [autoBusy, setAutoBusy] = useState(false);
  const [harnessBusy, setHarnessBusy] = useState<string | null>(null);
  const [purgeBusy, setPurgeBusy] = useState(false);
  const [sessionsBusy, setSessionsBusy] = useState(false);
  const [sessionLimit, setSessionLimit] = useState(10);
  const [sessionHasMore, setSessionHasMore] = useState(false);
  const [sessionNextOffset, setSessionNextOffset] = useState(0);
  const [opened, setOpened] = useState<{ key: string; loading?: boolean; messages?: { role: string; content: string }[]; hasEarlier?: boolean; error?: string } | null>(null);

  const load = async () => {
    setLoading(true);
    try {
      const [inventory, current, imported] = await Promise.all([
        broker.request("imports.discover"),
        broker.request("imports.status"),
        broker.request("imports.sessions", { limit: 100 }),
      ]);
      setHarnesses(Array.isArray(inventory?.harnesses) ? inventory.harnesses : []);
      setStatus(current);
      setSessions(imported.sessions ?? []);
      setSessionHasMore(Boolean(imported.has_more));
      setSessionNextOffset(Number(imported.next_offset ?? 0));
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not load your sessions."));
    } finally {
      setLoading(false);
    }
  };

  const showMoreSessions = async () => {
    if (sessionsBusy) return;
    setSessionsBusy(true);
    try {
      if (sessionLimit >= sessions.length && sessionHasMore) {
        const next = await broker.request("imports.sessions", { limit: 100, offset: sessionNextOffset });
        setSessions((current) => {
          const seen = new Set(current.map(importedSessionKey));
          return [...current, ...(next.sessions ?? []).filter((session: ImportedSession) => !seen.has(importedSessionKey(session)))];
        });
        setSessionHasMore(Boolean(next.has_more));
        setSessionNextOffset(Number(next.next_offset ?? sessionNextOffset));
      }
      setSessionLimit((value) => value + 10);
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not load more sessions"));
    } finally {
      setSessionsBusy(false);
    }
  };

  useEffect(() => {
    if (broker.status === "connected") void load();
    else setLoading(false);
  }, [broker.status]);

  const runImport = async (selected?: string[]) => {
    setRunning(true);
    try {
      const result = await broker.request("imports.run", { ...(selected ? { harnesses: selected } : {}), reimport: true });
      const found = Number(result.newly_imported ?? 0);
      if (result.error) toast.error(result.error);
      else if (found) toast.success(`Found ${found} new ${found === 1 ? "session" : "sessions"}`);
      else toast.success("Your sessions are up to date");
      await load();
    } catch (error) {
      toast.error(userErrorMessage(error, "Import failed"));
    } finally {
      setRunning(false);
    }
  };

  const toggleAuto = async (enabled: boolean) => {
    if (autoBusy) return;
    setAutoBusy(true);
    try {
      await broker.request("imports.auto.set", { enabled });
      setStatus((current) => (current ? { ...current, auto_import: enabled } : current));
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not change automatic import"));
    } finally {
      setAutoBusy(false);
    }
  };

  const toggleHarness = async (harness: ImportedHarness) => {
    if (harnessBusy) return;
    setHarnessBusy(harness.id);
    try {
      await broker.request("imports.harness.set", { harness_id: harness.id, enabled: !harness.enabled });
      await load();
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not change this agent"));
    } finally {
      setHarnessBusy(null);
    }
  };

  const purge = async () => {
    if (purgeBusy) return;
    if (!window.confirm("Remove all sessions from this list? The files of your agents stay as they are.")) return;
    setPurgeBusy(true);
    try {
      const result = await broker.request("imports.purge", {});
      toast.success(`Removed ${result.deleted} ${result.deleted === 1 ? "session" : "sessions"}`);
      setOpened(null);
      await load();
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not remove the sessions"));
    } finally {
      setPurgeBusy(false);
    }
  };

  const toggleSession = async (session: ImportedSession) => {
    const key = importedSessionKey(session);
    if (opened?.key === key) {
      setOpened(null);
      return;
    }
    setOpened({ key, loading: true });
    const show = (result: Omit<NonNullable<typeof opened>, "key">) =>
      setOpened((current) => (current?.key === key ? { key, ...result } : current));
    try {
      const detail = await broker.request("agent_sessions.open", { source: session.source, session_id: session.session_id });
      show({ messages: detail.messages ?? [], hasEarlier: Boolean(detail.has_earlier) });
    } catch (error) {
      show({ error: userErrorMessage(error, "Could not open this session.") });
    }
  };

  const installed = harnesses.filter((harness) => harness.installed);
  const lastRun = status?.last_run?.sessions;
  return (
    <div className="view-stack">
      <header className="view-header">
        <h1>Imports</h1>
        <Button data-testid="import-now" variant="primary" loading={running} onClick={() => void runImport()}>Import now</Button>
      </header>
      <Card>
        <label className="toggle-row" title="Lists new sessions of your agents. Files that hold keys are skipped.">
          <input type="checkbox" checked={status?.auto_import ?? false} disabled={autoBusy} onChange={(event) => void toggleAuto(event.target.checked)} />
          Import local sessions automatically
          {autoBusy ? <span className="spinner" aria-hidden="true" /> : null}
        </label>
        {lastRun?.session_files_truncated ? <p className="muted">Only the newest sessions of each agent are listed.</p> : null}
        {lastRun?.session_scan_truncated ? <p className="muted">Some folders were not read. Older sessions can be missing.</p> : null}
        {status?.last_error ? <p className="error-text">{status.last_error}</p> : null}
        <div className="button-row">
          <Button size="sm" variant="danger" loading={purgeBusy} onClick={() => void purge()}>Remove imported sessions</Button>
        </div>
      </Card>
      {loading && harnesses.length === 0 ? <Skeleton rows={4} label="Loading imports" /> : null}
      {!loading && installed.length === 0 ? <EmptyState title={broker.status === "connected" ? "No supported agents found" : "Connect the runtime to load local sessions"} /> : null}
      <div className="card-grid">
        {installed.map((harness) => (
          <Card key={harness.id}>
            <CardHeader
              title={harness.name}
              action={<span className={harness.enabled ? "status-text status-success" : "status-text"}>{harness.suppressed ? "Removed" : harness.enabled ? "Detected" : "Disabled"}</span>}
            />
            <InlineMeta className="muted">
              <span>{counted(harness.session_files, "session")}</span>
              {harness.mcp_servers?.length ? <span>{counted(harness.mcp_servers.length, "MCP server")}</span> : null}
              {harness.skills?.length ? <span>{counted(harness.skills.length, "skill")}</span> : null}
            </InlineMeta>
            <div className="button-row">
              <Button size="sm" variant="secondary" loading={running} disabled={!harness.enabled} onClick={() => void runImport([harness.id])}>
                Import
              </Button>
              <Button size="sm" variant="ghost" loading={harnessBusy === harness.id} onClick={() => void toggleHarness(harness)}>
                {harness.enabled ? "Disable" : "Enable"}
              </Button>
            </div>
          </Card>
        ))}
      </div>
      <Card>
        <CardHeader title="Imported sessions" />
        {!loading && sessions.length === 0 ? <EmptyState title="No imported sessions" /> : null}
        <div className="timeline">
          {sessions.slice(0, sessionLimit).map((session) => {
            const key = importedSessionKey(session);
            const isOpen = opened?.key === key;
            return (
              <div key={key} data-testid={`imported-session-${session.session_id}`}>
                <button className="search-result" aria-expanded={isOpen} onClick={() => void toggleSession(session)}>
                  {session.title}
                  <span>{harnesses.find((harness) => harness.id === session.source)?.name ?? session.source}</span>
                  <span>{session.project}</span>
                  {typeof session.messages === "number" ? <span>{counted(session.messages, "message")}</span> : null}
                </button>
                {isOpen && opened.loading ? <LoadingState className="import-session-loading">Loading messages...</LoadingState> : null}
                {isOpen && opened.error ? <p className="error-text" role="alert">{opened.error}</p> : null}
                {isOpen && opened.messages ? <SessionMessages messages={opened.messages} hasEarlier={Boolean(opened.hasEarlier)} /> : null}
              </div>
            );
          })}
        </div>
        {sessionLimit < sessions.length || sessionHasMore ? <ShowMore onClick={() => void showMoreSessions()} loading={sessionsBusy} /> : null}
      </Card>
    </div>
  );
}

function importedSessionKey(session: ImportedSession): string {
  return `${session.source}:${session.session_id}`;
}

function counted(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}
