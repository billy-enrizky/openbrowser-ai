import type { BrowserTab } from "./chrome";
import { createTabAuditOperationId, tabAuditOrigin } from "./tab-audit";

export type TabActivityActor = "user" | "agent";
export type TabActivityAction = "focus" | "read" | "screenshot" | "create" | "close" | "rename" | "navigate" | "group" | "list" | "activity";
export type TabActivityOutcome = "ok" | "rejected" | "failed" | "pending";
export type TabActivityScope = "current_run" | "thread" | "recent";

export interface TabActivityItem {
  key: string;
  action: TabActivityAction;
  actor: TabActivityActor;
  outcome: TabActivityOutcome;
  error_code: string | null;
  tab_id: number | null;
  window_id: number | null;
  label: string;
  alias: string | null;
  origin: string | null;
  in_scope: boolean | null;
  run_id: string | null;
  thread_id: string | null;
  at_ms: number | null;
  scope: TabActivityScope;
}

export interface NormalizeTabActivityOptions {
  threadId: string | null;
  activeRunId: string | null;
  tabs: BrowserTab[];
}

export interface TabActivityCounts {
  total: number;
  tabs: number;
  agent: number;
  user: number;
  created: number;
  closed: number;
  blocked: number;
  failed: number;
}

export interface TabActivityTabStats {
  total: number;
  agent: number;
  user: number;
  latest: TabActivityItem;
}

export interface TabActivitySummary {
  items: TabActivityItem[];
  currentRun: TabActivityItem[];
  recent: TabActivityItem[];
  latestByTab: Map<number, TabActivityItem>;
  tabStats: Map<number, TabActivityTabStats>;
  createdByTab: Map<number, TabActivityActor>;
  counts: TabActivityCounts;
}

const MAX_LABEL_CHARS = 120;
const MAX_ID_CHARS = 128;
const UI_REQUEST_TOKEN_PARAM = "x-openbrowser-ui-token";
const MAX_PENDING_UI_TOKENS = 64;
const pendingUiRequestTokens = new Set<string>();

export function userBrowserRequestParams(params: Record<string, unknown>): Record<string, unknown> {
  const token = createTabAuditOperationId();
  if (pendingUiRequestTokens.size >= MAX_PENDING_UI_TOKENS) {
    const oldest = pendingUiRequestTokens.values().next().value;
    if (oldest) pendingUiRequestTokens.delete(oldest);
  }
  pendingUiRequestTokens.add(token);
  return { ...params, [UI_REQUEST_TOKEN_PARAM]: token };
}

export function releaseUserBrowserRequestToken(params: Record<string, unknown>): void {
  const token = params[UI_REQUEST_TOKEN_PARAM];
  if (typeof token === "string") pendingUiRequestTokens.delete(token);
}

export function consumeUserBrowserRequestToken(params: Record<string, unknown>): boolean {
  const token = params[UI_REQUEST_TOKEN_PARAM];
  if (typeof token !== "string") return false;
  return pendingUiRequestTokens.delete(token);
}

export function safeActivityId(value: unknown): string | null {
  if (typeof value !== "string" || value.length > MAX_ID_CHARS) return null;
  return /^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$/.test(value) ? value : null;
}

function isControlCode(code: number): boolean {
  return code <= 0x1f || code === 0x7f;
}

function sanitizeText(value: unknown, max = MAX_LABEL_CHARS): string | null {
  if (typeof value !== "string") return null;
  let clean = "";
  for (const character of value) {
    const code = character.codePointAt(0) ?? 0;
    if (isControlCode(code)) clean += " ";
    else if (!((code >= 0x202a && code <= 0x202e) || (code >= 0x2066 && code <= 0x2069))) clean += character;
  }
  const text = clean.trim();
  return text ? text.slice(0, max) : null;
}

function safeId(value: unknown): string | null {
  if (typeof value !== "string" || value.length > MAX_ID_CHARS) return null;
  return /^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$/.test(value) ? value : null;
}

function safeTabId(value: unknown): number | null {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : null;
}

function parseTime(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value) && value >= 0) return value;
  if (typeof value !== "string" || value.length > 64) return null;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

function normalizeAction(value: unknown): TabActivityAction {
  const raw = typeof value === "string" ? value.toLowerCase().replaceAll("_", ".") : "";
  if (raw === "focus" || raw === "tab.focus") return "focus";
  if (raw === "read" || raw === "read.metadata" || raw === "tab.read") return "read";
  if (raw === "screenshot" || raw === "tab.screenshot") return "screenshot";
  if (raw === "create" || raw === "created" || raw === "open.url" || raw === "open.search" || raw === "open.tab") return "create";
  if (raw === "close" || raw === "closed" || raw === "close.tab" || raw === "close.tabs.matching") return "close";
  if (raw === "rename" || raw === "renamed" || raw === "rename.tab") return "rename";
  if (raw === "navigate" || raw === "navigated" || raw === "navigate.tab") return "navigate";
  if (raw === "group" || raw === "group.tabs") return "group";
  if (raw === "list" || raw === "tabs.list") return "list";
  return "activity";
}

function normalizeActor(value: unknown): TabActivityActor {
  if (value === "agent" || value === "broker" || value === "assistant" || value === "harness") return "agent";
  return "user";
}

function normalizeOutcome(value: unknown): TabActivityOutcome {
  if (value === "rejected" || value === "blocked" || value === "denied") return "rejected";
  if (value === "failed" || value === "error") return "failed";
  if (value === "pending") return "pending";
  return "ok";
}

function normalizeScope(value: unknown): string | null {
  if (typeof value !== "string" || value.length > 64) return null;
  return /^[a-z][a-z0-9_]{1,63}$/.test(value) ? value : null;
}

function tabLabel(tab: BrowserTab | undefined, raw: Record<string, unknown>): { label: string; alias: string | null } {
  const alias = sanitizeText(raw.alias, 80) ?? sanitizeText(tab?.alias, 80);
  const explicit = sanitizeText(raw.tab_title, 100) ?? sanitizeText(raw.title, 100);
  const nativeTitle = sanitizeText(tab?.title, 100) ?? explicit;
  const tabId = safeTabId(raw.tab_id) ?? tab?.tab_id ?? null;
  const label = alias ?? nativeTitle ?? (tabId ? `Tab ${tabId}` : "Browser tab");
  return { label, alias };
}

export function normalizeTabActivity(
  actions: Array<Record<string, unknown>>,
  options: NormalizeTabActivityOptions,
): TabActivitySummary {
  const tabsById = new Map(options.tabs.map((tab) => [tab.tab_id, tab]));
  const items: TabActivityItem[] = [];
  actions.forEach((raw, index) => {
    if (!raw || typeof raw !== "object") return;
    const threadId = safeId(raw.thread_id);
    if (threadId && options.threadId && threadId !== options.threadId) return;
    if (threadId && !options.threadId) return;
    const tabId = safeTabId(raw.tab_id);
    const tab = tabId !== null ? tabsById.get(tabId) : undefined;
    const windowId = safeTabId(raw.window_id) ?? tab?.window_id ?? null;
    const inScope = typeof raw.in_scope === "boolean" ? raw.in_scope : tab?.in_scope ?? null;
    const origin = tabAuditOrigin(typeof raw.origin === "string" ? raw.origin : null)
      ?? tabAuditOrigin(tab?.scope_grant?.origin ?? null)
      ?? tabAuditOrigin(tab?.url ?? null);
    const runId = safeId(raw.run_id);
    const scope: TabActivityScope = runId && options.activeRunId && runId === options.activeRunId
      ? "current_run"
      : threadId && options.threadId && threadId === options.threadId
        ? "thread"
        : "recent";
    const { label, alias } = tabLabel(tab, raw);
    const action = normalizeAction(raw.action);
    const actor = normalizeActor(raw.requested_by ?? raw.actor ?? raw.source);
    const outcome = normalizeOutcome(raw.outcome);
    const at = parseTime(raw.at ?? raw.ts ?? raw.started_at_ms);
    const errorCode = normalizeScope(raw.error_code);
    items.push({
      key: `${actor}-${action}-${tabId ?? "none"}-${at ?? index}-${index}`,
      action,
      actor,
      outcome,
      error_code: errorCode,
      tab_id: tabId,
      window_id: windowId,
      label,
      alias,
      origin,
      in_scope: inScope,
      run_id: runId,
      thread_id: threadId,
      at_ms: at,
      scope,
    });
  });

  const ordered = items
    .map((item, index) => ({ item, index }))
    .sort((left, right) => {
      const leftTime = left.item.at_ms ?? -1;
      const rightTime = right.item.at_ms ?? -1;
      if (leftTime !== rightTime) return rightTime - leftTime;
      return right.index - left.index;
    })
    .map(({ item }) => item);

  const latestByTab = new Map<number, TabActivityItem>();
  const tabStats = new Map<number, TabActivityTabStats>();
  const createdByTab = new Map<number, TabActivityActor>();
  const touchedTabs = new Set<number>();
  let agent = 0;
  let user = 0;
  let created = 0;
  let closed = 0;
  let blocked = 0;
  let failed = 0;
  for (const item of ordered) {
    if (item.actor === "agent") agent += 1;
    else user += 1;
    if (item.outcome === "ok" && item.action === "create") created += 1;
    if (item.outcome === "ok" && item.action === "close") closed += 1;
    if (item.outcome === "rejected") blocked += 1;
    if (item.outcome === "failed") failed += 1;
    if (item.tab_id === null) continue;
    touchedTabs.add(item.tab_id);
    if (!latestByTab.has(item.tab_id)) latestByTab.set(item.tab_id, item);
    const current = tabStats.get(item.tab_id);
    if (current) {
      current.total += 1;
      if (item.actor === "agent") current.agent += 1;
      else current.user += 1;
    } else {
      tabStats.set(item.tab_id, {
        total: 1,
        agent: item.actor === "agent" ? 1 : 0,
        user: item.actor === "user" ? 1 : 0,
        latest: item,
      });
    }
    if (item.action === "create" && item.outcome === "ok" && !createdByTab.has(item.tab_id)) {
      createdByTab.set(item.tab_id, item.actor);
    }
  }

  return {
    items: ordered,
    currentRun: ordered.filter((item) => item.scope === "current_run"),
    recent: ordered.filter((item) => item.scope !== "current_run"),
    latestByTab,
    tabStats,
    createdByTab,
    counts: {
      total: ordered.length,
      tabs: touchedTabs.size,
      agent,
      user,
      created,
      closed,
      blocked,
      failed,
    },
  };
}

export function tabActivityActionLabel(item: Pick<TabActivityItem, "action" | "outcome">): string {
  if (item.outcome === "rejected") {
    switch (item.action) {
      case "focus": return "Blocked focus";
      case "read": return "Blocked metadata read";
      case "screenshot": return "Blocked screenshot";
      case "create": return "Blocked tab open";
      case "close": return "Blocked tab close";
      case "rename": return "Blocked rename";
      case "navigate": return "Blocked navigation";
      case "group": return "Blocked grouping";
      case "list": return "Blocked tab list";
      default: return "Blocked tab action";
    }
  }
  if (item.outcome === "failed") {
    switch (item.action) {
      case "focus": return "Focus failed";
      case "read": return "Metadata read failed";
      case "screenshot": return "Screenshot failed";
      case "create": return "Tab open failed";
      case "close": return "Tab close failed";
      case "rename": return "Rename failed";
      case "navigate": return "Navigation failed";
      case "group": return "Grouping failed";
      case "list": return "Tab list failed";
      default: return "Tab action failed";
    }
  }
  switch (item.action) {
    case "focus": return "Focused tab";
    case "read": return "Read tab metadata";
    case "screenshot": return "Captured tab screenshot";
    case "create": return "Opened tab";
    case "close": return "Closed tab";
    case "rename": return "Renamed workspace label";
    case "navigate": return "Navigated tab";
    case "group": return "Grouped tabs";
    case "list": return "Listed tabs";
    default: return "Tab activity";
  }
}

export function tabActivityActorLabel(actor: TabActivityActor): string {
  return actor === "agent" ? "Agent" : "You";
}

export function tabActivityTimeLabel(atMs: number | null): string {
  if (atMs === null) return "";
  const date = new Date(atMs);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}
