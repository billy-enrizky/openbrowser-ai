import type { BrokerClient } from "./protocol";
import { isWasmCoreReady, wasmSanitizeOriginSync } from "./wasm-core";

export type TabAuditIntent =
  | "open_url"
  | "open_search"
  | "navigate_tab"
  | "rename_tab"
  | "close_tab"
  | "close_tabs_matching"
  | "move_tab"
  | "group_tabs"
  | "pin_tab"
  | "mute_tab"
  | "reload_tab"
  | "discard_tab"
  | "duplicate_tab"
  | "restore_closed_tab";

export type TabAuditApproval = "user_confirmed" | "same_turn_empty_tab" | "declined";
export type TabAuditOutcome = "ok" | "declined" | "failed";
export type TabAuditUndo = "sessions_restore_available" | "unavailable_with_reason" | "not_applicable";
export type TabAuditErrorCode =
  | "user_declined"
  | "outside_scope"
  | "tab_changed"
  | "tab_not_found"
  | "window_not_found"
  | "permission_denied"
  | "group_unavailable"
  | "chrome_action_failed"
  | "result_unknown_after_interruption";

export interface TabAuditTarget {
  tab_id: number;
  window_id: number;
  origin: string | null;
}

export type TabAuditCommandSource =
  | { kind: "user_command"; turn_id: null }
  | { kind: "turn"; turn_id: string };

export interface TabAuditRecord {
  operation_id: string;
  intent: TabAuditIntent;
  browser_surface: "user_chrome";
  origin: string;
  targets: TabAuditTarget[];
  approval: TabAuditApproval;
  command_source: TabAuditCommandSource;
  started_at_ms: number;
  finished_at_ms: number;
  outcome: TabAuditOutcome;
  error_code: TabAuditErrorCode | null;
  undo: TabAuditUndo;
}

type LocalOutcome = TabAuditOutcome | "pending";

interface PendingTabAudit {
  operation_id: string;
  intent: TabAuditIntent;
  browser_surface: "user_chrome";
  origin: string;
  targets: TabAuditTarget[];
  approval: TabAuditApproval;
  command_source: TabAuditCommandSource;
  started_at_ms: number;
  finished_at_ms: number | null;
  outcome: LocalOutcome;
  error_code: TabAuditErrorCode | null;
  undo: TabAuditUndo;
}

export interface TabAuditActionOptions<T> {
  intent: TabAuditIntent;
  approval: Exclude<TabAuditApproval, "declined">;
  targets: TabAuditTarget[] | ((result: T) => TabAuditTarget[]);
  undo: TabAuditUndo;
  commandSource?: TabAuditCommandSource;
  operationId?: string;
}

export interface TabAuditFlushResult {
  flushed: number;
  pending: number;
}

export const TAB_AUDIT_PENDING_KEY = "openbrowser.tabAuditPending";
export const MAX_PENDING_TAB_AUDITS = 2000;

const INTENTS = new Set<TabAuditIntent>([
  "open_url",
  "open_search",
  "navigate_tab",
  "rename_tab",
  "close_tab",
  "close_tabs_matching",
  "move_tab",
  "group_tabs",
  "pin_tab",
  "mute_tab",
  "reload_tab",
  "discard_tab",
  "duplicate_tab",
  "restore_closed_tab",
]);
const APPROVALS = new Set<TabAuditApproval>(["user_confirmed", "same_turn_empty_tab", "declined"]);
const OUTCOMES = new Set<LocalOutcome>(["pending", "ok", "declined", "failed"]);
const UNDO_STATES = new Set<TabAuditUndo>([
  "sessions_restore_available",
  "unavailable_with_reason",
  "not_applicable",
]);
const ERROR_CODES = new Set<TabAuditErrorCode>([
  "user_declined",
  "outside_scope",
  "tab_changed",
  "tab_not_found",
  "window_not_found",
  "permission_denied",
  "group_unavailable",
  "chrome_action_failed",
  "result_unknown_after_interruption",
]);

let storageQueue: Promise<unknown> = Promise.resolve();
let flushQueue: Promise<unknown> = Promise.resolve();
const countListeners = new Set<(count: number) => void>();

function withStorageLock<T>(operation: () => Promise<T>): Promise<T> {
  const next = storageQueue.catch(() => undefined).then(operation);
  storageQueue = next.then(() => undefined, () => undefined);
  return next;
}

function isSafeInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value);
}

export function tabAuditOrigin(url: string | null | undefined): string | null {
  if (isWasmCoreReady()) {
    return wasmSanitizeOriginSync(url);
  }
  try {
    const parsed = new URL(url ?? "");
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return parsed.origin === "null" ? null : parsed.origin;
  } catch {
    return null;
  }
}

export function tabAuditTarget(input: {
  tab_id: number;
  window_id: number;
  url?: string | null;
  origin?: string | null;
}): TabAuditTarget {
  if (!Number.isSafeInteger(input.tab_id) || input.tab_id < 1) throw new Error("A valid tab id is required for tab audit.");
  if (!Number.isSafeInteger(input.window_id) || input.window_id < 1) {
    throw new Error("A valid window id is required for tab audit.");
  }
  const explicit = typeof input.origin === "string" ? input.origin : null;
  const origin = explicit ? tabAuditOrigin(explicit) : tabAuditOrigin(input.url);
  if (explicit && origin === null) {
    throw new Error("A tab audit target origin must be an HTTP or HTTPS origin.");
  }
  return { tab_id: input.tab_id, window_id: input.window_id, origin };
}

export function tabAuditTargetFromTab(tab: {
  tab_id: number;
  window_id: number;
  url?: string;
  scope_grant?: { origin?: string | null } | null;
}): TabAuditTarget {
  return tabAuditTarget({
    tab_id: tab.tab_id,
    window_id: tab.window_id,
    url: tab.url,
    origin: tab.scope_grant?.origin,
  });
}

export function tabAuditTargetFromChromeTab(tab: chrome.tabs.Tab): TabAuditTarget {
  const id = tab.id;
  const windowId = tab.windowId;
  if (id === undefined || windowId === undefined) {
    throw new Error("Chrome did not return a tab and window id for the tab action.");
  }
  const pending = (tab as chrome.tabs.Tab & { pendingUrl?: string }).pendingUrl;
  return tabAuditTarget({ tab_id: id, window_id: windowId, url: tab.url || pending || "" });
}

export function extensionOrigin(): string {
  if (typeof chrome === "undefined" || !chrome.runtime?.getURL) {
    throw new Error("The extension origin is unavailable.");
  }
  const origin = chrome.runtime.getURL("").replace(/\/+$/, "");
  if (!origin.startsWith("chrome-extension://")) throw new Error("The extension origin is invalid.");
  return origin;
}

export function createTabAuditOperationId(): string {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function classifyTabAuditError(error: unknown): TabAuditErrorCode {
  const message = error instanceof Error ? error.message : String(error);
  if (/outside/i.test(message)) return "outside_scope";
  if (/changed/i.test(message)) return "tab_changed";
  if (/tab .*not found|tab not found/i.test(message)) return "tab_not_found";
  if (/window .*not found|window not found/i.test(message)) return "window_not_found";
  if (/permission|denied/i.test(message)) return "permission_denied";
  if (/group/i.test(message)) return "group_unavailable";
  return "chrome_action_failed";
}

function sanitizedTarget(raw: unknown): TabAuditTarget | null {
  if (!raw || typeof raw !== "object") return null;
  const target = raw as Record<string, unknown>;
  if (!isSafeInteger(target.tab_id) || target.tab_id < 1) return null;
  if (!isSafeInteger(target.window_id) || target.window_id < 1) return null;
  const origin = target.origin === null ? null : typeof target.origin === "string" ? tabAuditOrigin(target.origin) : null;
  if (target.origin !== null && origin === null) return null;
  return { tab_id: target.tab_id, window_id: target.window_id, origin };
}

function sanitizedCommandSource(raw: unknown): TabAuditCommandSource | null {
  if (!raw || typeof raw !== "object") return null;
  const source = raw as Record<string, unknown>;
  if (source.kind === "user_command" && source.turn_id === null) return { kind: "user_command", turn_id: null };
  if (source.kind === "turn" && typeof source.turn_id === "string" && /^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$/.test(source.turn_id)) {
    return { kind: "turn", turn_id: source.turn_id };
  }
  return null;
}

function sanitizedPending(raw: unknown): PendingTabAudit | null {
  if (!raw || typeof raw !== "object") return null;
  const item = raw as Record<string, unknown>;
  if (typeof item.operation_id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$/.test(item.operation_id)) return null;
  if (!INTENTS.has(item.intent as TabAuditIntent)) return null;
  if (item.browser_surface !== "user_chrome") return null;
  if (typeof item.origin !== "string" || !item.origin.startsWith("chrome-extension://")) return null;
  if (!Array.isArray(item.targets) || item.targets.length > 32) return null;
  const targets: TabAuditTarget[] = [];
  for (const rawTarget of item.targets) {
    const target = sanitizedTarget(rawTarget);
    if (!target) return null;
    targets.push(target);
  }
  if (!APPROVALS.has(item.approval as TabAuditApproval)) return null;
  const commandSource = sanitizedCommandSource(item.command_source);
  if (!commandSource) return null;
  if (!isSafeInteger(item.started_at_ms) || item.started_at_ms < 0) return null;
  if (item.finished_at_ms !== null && (!isSafeInteger(item.finished_at_ms) || item.finished_at_ms < item.started_at_ms)) return null;
  if (!OUTCOMES.has(item.outcome as LocalOutcome)) return null;
  if (item.error_code !== null && !ERROR_CODES.has(item.error_code as TabAuditErrorCode)) return null;
  if (!UNDO_STATES.has(item.undo as TabAuditUndo)) return null;
  return {
    operation_id: item.operation_id,
    intent: item.intent as TabAuditIntent,
    browser_surface: "user_chrome",
    origin: item.origin,
    targets,
    approval: item.approval as TabAuditApproval,
    command_source: commandSource,
    started_at_ms: item.started_at_ms,
    finished_at_ms: item.finished_at_ms as number | null,
    outcome: item.outcome as LocalOutcome,
    error_code: item.error_code as TabAuditErrorCode | null,
    undo: item.undo as TabAuditUndo,
  };
}

async function readPendingUnlocked(): Promise<PendingTabAudit[]> {
  const stored = await chrome.storage.local.get(TAB_AUDIT_PENDING_KEY);
  const raw = stored[TAB_AUDIT_PENDING_KEY];
  if (!Array.isArray(raw)) return [];
  const clean: PendingTabAudit[] = [];
  for (const item of raw) {
    const entry = sanitizedPending(item);
    if (entry) clean.push(entry);
  }
  return clean;
}

function notifyPendingCount(count: number): void {
  for (const listener of countListeners) listener(count);
}

async function writePendingUnlocked(rows: PendingTabAudit[]): Promise<void> {
  await chrome.storage.local.set({ [TAB_AUDIT_PENDING_KEY]: rows });
  notifyPendingCount(rows.length);
}

export function subscribePendingTabAuditCount(listener: (count: number) => void): () => void {
  countListeners.add(listener);
  void pendingTabAuditCount().then((count) => {
    if (countListeners.has(listener)) listener(count);
  }).catch(() => undefined);
  return () => countListeners.delete(listener);
}

export function pendingTabAuditCount(): Promise<number> {
  return withStorageLock(async () => (await readPendingUnlocked()).length);
}

async function insertPending(entry: PendingTabAudit): Promise<void> {
  await withStorageLock(async () => {
    const rows = await readPendingUnlocked();
    const existing = rows.findIndex((item) => item.operation_id === entry.operation_id);
    if (existing >= 0) {
      rows[existing] = entry;
    } else {
      if (rows.length >= MAX_PENDING_TAB_AUDITS) {
        throw new Error("The tab action audit queue is full. Reconnect and flush pending audits before continuing.");
      }
      rows.push(entry);
    }
    await writePendingUnlocked(rows);
  });
}

async function replacePending(entry: PendingTabAudit): Promise<boolean> {
  return withStorageLock(async () => {
    const rows = await readPendingUnlocked();
    const index = rows.findIndex((item) => item.operation_id === entry.operation_id);
    if (index < 0) return false;
    rows[index] = entry;
    await writePendingUnlocked(rows);
    return true;
  });
}

async function removePending(operationId: string): Promise<void> {
  await withStorageLock(async () => {
    const rows = await readPendingUnlocked();
    const next = rows.filter((item) => item.operation_id !== operationId);
    if (next.length !== rows.length) await writePendingUnlocked(next);
  });
}

function brokerRecord(row: PendingTabAudit, finishedAt = Date.now()): TabAuditRecord {
  let outcome: TabAuditOutcome = row.outcome === "pending" ? "failed" : row.outcome;
  let errorCode: TabAuditErrorCode | null = row.outcome === "pending" ? "result_unknown_after_interruption" : row.error_code;
  if (row.outcome === "pending" && row.approval === "declined") {
    outcome = "declined";
    errorCode = "user_declined";
  }
  return {
    operation_id: row.operation_id,
    intent: row.intent,
    browser_surface: "user_chrome",
    origin: row.origin,
    targets: row.targets,
    approval: row.approval,
    command_source: row.command_source,
    started_at_ms: row.started_at_ms,
    finished_at_ms: row.finished_at_ms ?? Math.max(row.started_at_ms, finishedAt),
    outcome,
    error_code: errorCode,
    undo: row.undo,
  };
}

async function sendRecord(broker: BrokerClient, row: PendingTabAudit): Promise<void> {
  await broker.request("browser.tab.record", brokerRecord(row), 10_000);
}

export function flushPendingTabAudits(broker: BrokerClient): Promise<TabAuditFlushResult> {
  const next = flushQueue.catch(() => undefined).then(async (): Promise<TabAuditFlushResult> => {
    if (broker.status !== "connected") {
      return { flushed: 0, pending: await pendingTabAuditCount() };
    }
    const rows = await withStorageLock(readPendingUnlocked);
    let flushed = 0;
    for (const row of rows) {
      try {
        await sendRecord(broker, row);
      } catch {
        break;
      }
      await removePending(row.operation_id);
      flushed += 1;
    }
    return { flushed, pending: await pendingTabAuditCount() };
  });
  flushQueue = next.then(() => undefined, () => undefined);
  return next;
}

function initialRecord(options: {
  operationId: string;
  intent: TabAuditIntent;
  approval: TabAuditApproval;
  targets: TabAuditTarget[];
  undo: TabAuditUndo;
  commandSource: TabAuditCommandSource;
  startedAt: number;
}): PendingTabAudit {
  return {
    operation_id: options.operationId,
    intent: options.intent,
    browser_surface: "user_chrome",
    origin: extensionOrigin(),
    targets: options.targets.map((target) => ({
      tab_id: target.tab_id,
      window_id: target.window_id,
      origin: target.origin === null ? null : tabAuditOrigin(target.origin),
    })),
    approval: options.approval,
    command_source: options.commandSource,
    started_at_ms: options.startedAt,
    finished_at_ms: null,
    outcome: "pending",
    error_code: null,
    undo: options.undo,
  };
}

export async function performTabAction<T>(
  broker: BrokerClient,
  options: TabAuditActionOptions<T>,
  action: () => Promise<T>,
): Promise<T> {
  const startedAt = Date.now();
  const operationId = options.operationId ?? createTabAuditOperationId();
  const fixedTargets = typeof options.targets === "function" ? [] : options.targets;
  const pending = initialRecord({
    operationId,
    intent: options.intent,
    approval: options.approval,
    targets: fixedTargets,
    undo: options.undo,
    commandSource: options.commandSource ?? { kind: "user_command", turn_id: null },
    startedAt,
  });
  await insertPending(pending);

  let result: T;
  try {
    result = await action();
  } catch (error) {
    const failed: PendingTabAudit = {
      ...pending,
      outcome: "failed",
      error_code: classifyTabAuditError(error),
      finished_at_ms: Math.max(startedAt, Date.now()),
    };
    await replacePending(failed).catch(() => false);
    await flushPendingTabAudits(broker).catch(() => undefined);
    throw error;
  }

  let finalTargets = pending.targets;
  if (typeof options.targets === "function") {
    try {
      finalTargets = options.targets(result);
    } catch (error) {
      const failed: PendingTabAudit = {
        ...pending,
        outcome: "failed",
        error_code: classifyTabAuditError(error),
        finished_at_ms: Math.max(startedAt, Date.now()),
      };
      await replacePending(failed).catch(() => false);
      await flushPendingTabAudits(broker).catch(() => undefined);
      throw error;
    }
  }
  const completed: PendingTabAudit = {
    ...pending,
    targets: finalTargets,
    outcome: "ok",
    error_code: null,
    finished_at_ms: Math.max(startedAt, Date.now()),
  };
  let persisted = true;
  try {
    persisted = await replacePending(completed);
  } catch {
    persisted = false;
  }
  if (persisted) {
    await flushPendingTabAudits(broker).catch(() => undefined);
  } else {
    try {
      await sendRecord(broker, completed);
      await removePending(operationId);
    } catch {
      // The durable pending intent remains visible and will be replayed.
    }
  }
  return result;
}

export async function recordDeclinedTabAction(
  broker: BrokerClient,
  options: {
    intent: TabAuditIntent;
    targets: TabAuditTarget[];
    undo: TabAuditUndo;
    commandSource?: TabAuditCommandSource;
    operationId?: string;
  },
): Promise<void> {
  const now = Date.now();
  const pending = initialRecord({
    operationId: options.operationId ?? createTabAuditOperationId(),
    intent: options.intent,
    approval: "declined",
    targets: options.targets,
    undo: options.undo,
    commandSource: options.commandSource ?? { kind: "user_command", turn_id: null },
    startedAt: now,
  });
  const declined: PendingTabAudit = {
    ...pending,
    outcome: "declined",
    error_code: "user_declined",
    finished_at_ms: now,
  };
  await insertPending(declined);
  await flushPendingTabAudits(broker).catch(() => undefined);
}

export function tabAuditPendingSnapshot(): Promise<PendingTabAudit[]> {
  return withStorageLock(readPendingUnlocked);
}
