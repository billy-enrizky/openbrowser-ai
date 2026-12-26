import { create } from "zustand";
import type { BrokerStatus, Capabilities, HostInfo, Selection } from "../lib/protocol";
import { createCurrentTabScopeGrant, type BrowserScope, type BrowserTab, type BrowserWindow } from "../lib/chrome";
import type { RunSubagent } from "../lib/workspace-types";

export const THREAD_SIDEBAR_MIN = 220;
export const THREAD_SIDEBAR_DEFAULT = 320;
export const THREAD_SIDEBAR_MAX = 500;
export const INSPECTOR_MIN = 300;
export const INSPECTOR_DEFAULT = 420;
export const INSPECTOR_MAX = 720;
export const TERMINAL_OUTPUT_LIMIT = 120_000;
export const TERMINAL_OUTPUT_MAX_IDS = 16;

export function clampThreadSidebarWidth(value: number): number {
  if (!Number.isFinite(value)) return THREAD_SIDEBAR_DEFAULT;
  return Math.min(THREAD_SIDEBAR_MAX, Math.max(THREAD_SIDEBAR_MIN, Math.round(value)));
}

export function clampInspectorWidth(value: number): number {
  if (!Number.isFinite(value)) return INSPECTOR_DEFAULT;
  return Math.min(INSPECTOR_MAX, Math.max(INSPECTOR_MIN, Math.round(value)));
}

export interface TerminalRequest {
  request_id: string;
  command_hash: string;
  argv: string[];
  cwd: string;
  env_keys: string[];
  permission_mode: string;
  provenance: Record<string, unknown>;
  timeout_seconds: number;
  requires_approval: boolean;
}

export interface ActiveTerminal {
  terminal_id: string;
  pid: number;
  pgid: number;
  started_at_ms: number;
}

export interface StopReceipt {
  terminal_id: string;
  pid: number;
  pgid: number;
  exit_code: number | null;
  status: string;
  process_group_alive: boolean;
  leader_alive: boolean;
  output: string;
  peak_rss_bytes: number;
  ownership?: string;
  escaped_processes_alive?: boolean;
  audit_error?: string | null;
}

export interface LocalReceipt {
  generated_at: string;
  broker: unknown;
  selection: Selection | null;
  terminal_request: TerminalRequest | null;
  stop: StopReceipt | null;
  browser_actions: Array<Record<string, unknown>>;
  data_flow: { sent_to_model: boolean; notice: string };
}

export interface RunSnapshot {
  run_id: string;
  thread_id: string;
  status: string;
  harness_id: string;
  model_id: string;
  permission_mode: string;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  subagents: RunSubagent[];
  subagents_truncated: boolean;
}

export interface ComposerRequest {
  id: number;
  text: string;
}

let composerRequestId = 0;

interface WorkspaceState {
  status: BrokerStatus;
  statusDetail: string;
  host: HostInfo | null;
  capabilities: Capabilities | null;
  selection: Selection | null;
  tabs: BrowserTab[];
  windows: BrowserWindow[];
  scope: BrowserScope;
  terminalRequest: TerminalRequest | null;
  terminal: ActiveTerminal | null;
  stop: StopReceipt | null;
  debuggerTabId: number | null;
  output: string;
  terminalOutputs: Record<string, string>;
  log: string[];
  receipt: LocalReceipt | null;
  starDismissed: boolean;
  runSnapshot: RunSnapshot | null;
  preferences: Record<string, unknown>;
  composerRequest: ComposerRequest | null;
  pendingTabAuditCount: number;
  browserActions: Array<Record<string, unknown>>;
  setStatus: (status: BrokerStatus, detail?: string) => void;
  setCapabilities: (capabilities: Capabilities | null) => void;
  setSelection: (selection: Selection | null) => void;
  setTabs: (tabs: BrowserTab[], windows: BrowserWindow[]) => void;
  toggleScope: (tab: BrowserTab) => Promise<void>;
  setTerminalRequest: (request: TerminalRequest | null) => void;
  setTerminal: (terminal: ActiveTerminal | null) => void;
  setStop: (stop: StopReceipt | null) => void;
  setDebuggerTabId: (tabId: number | null) => void;
  appendOutput: (text: string) => void;
  appendTerminalOutput: (terminalId: string, text: string) => void;
  appendLog: (line: string) => void;
  setReceipt: (receipt: LocalReceipt | null) => void;
  setStarDismissed: (value: boolean) => void;
  setRunSnapshot: (snapshot: RunSnapshot | null) => void;
  setPreferences: (preferences: Record<string, unknown>) => void;
  setPendingTabAuditCount: (count: number) => void;
  appendBrowserAction: (action: Record<string, unknown>) => void;
  clearBrowserActions: () => void;
  requestComposer: (text: string) => void;
  consumeComposerRequest: (id: number) => void;
  resetRun: () => void;
}

export const useWorkspaceStore = create<WorkspaceState>((set) => ({
  status: "disconnected",
  statusDetail: "",
  host: null,
  capabilities: null,
  selection: null,
  tabs: [],
  windows: [],
  scope: new Map(),
  terminalRequest: null,
  terminal: null,
  stop: null,
  debuggerTabId: null,
  output: "",
  terminalOutputs: {},
  log: [],
  receipt: null,
  starDismissed: false,
  runSnapshot: null,
  preferences: {},
  composerRequest: null,
  pendingTabAuditCount: 0,
  browserActions: [],
  setStatus: (status, detail = "") => set({ status, statusDetail: detail }),
  setCapabilities: (capabilities) => set({ capabilities, host: capabilities?.host ?? null }),
  setSelection: (selection) => set({ selection }),
  setTabs: (tabs, windows) =>
    set(() => {
      const scope: BrowserScope = new Map();
      for (const tab of tabs) {
        if (tab.in_scope && tab.scope_grant) scope.set(tab.tab_id, tab.scope_grant);
      }
      return { tabs, windows, scope };
    }),
  toggleScope: async (tab) => {
    if (tab.in_scope) {
      if (typeof chrome !== "undefined" && chrome.runtime?.sendMessage) {
        await chrome.runtime.sendMessage({ type: "debugger.detach", tabId: tab.tab_id }).catch(() => undefined);
      }
      set((state) => {
        const scope = new Map(state.scope);
        scope.delete(tab.tab_id);
        return {
          scope,
          tabs: state.tabs.map((item) => (item.tab_id === tab.tab_id ? { ...item, in_scope: false, scope_grant: null } : item)),
        };
      });
      return;
    }
    const grant = await createCurrentTabScopeGrant(tab);
    set((state) => {
      const scope = new Map(state.scope);
      scope.set(tab.tab_id, grant);
      return {
        scope,
        tabs: state.tabs.map((item) => (item.tab_id === tab.tab_id ? { ...item, in_scope: true, scope_grant: grant } : item)),
      };
    });
  },
  setTerminalRequest: (terminalRequest) => set({ terminalRequest }),
  setTerminal: (terminal) => set({ terminal }),
  setStop: (stop) => set({ stop }),
  setDebuggerTabId: (debuggerTabId) => set({ debuggerTabId }),
  appendOutput: (text) => set((state) => ({ output: state.output + text })),
  appendTerminalOutput: (terminalId, text) => set((state) => {
    if (!terminalId || !text) return {};
    let next = (state.terminalOutputs[terminalId] ?? "") + text;
    if (next.length > TERMINAL_OUTPUT_LIMIT) next = next.slice(-TERMINAL_OUTPUT_LIMIT);
    const terminalOutputs = { ...state.terminalOutputs, [terminalId]: next };
    const ids = Object.keys(terminalOutputs);
    if (ids.length > TERMINAL_OUTPUT_MAX_IDS) {
      for (const stale of ids.slice(0, ids.length - TERMINAL_OUTPUT_MAX_IDS)) delete terminalOutputs[stale];
    }
    return { terminalOutputs };
  }),
  appendLog: (line) => set((state) => ({ log: [...state.log.slice(-499), line] })),
  setReceipt: (receipt) => set({ receipt }),
  setStarDismissed: (starDismissed) => set({ starDismissed }),
  setRunSnapshot: (runSnapshot) => set({ runSnapshot }),
  setPreferences: (preferences) => set({ preferences }),
  setPendingTabAuditCount: (pendingTabAuditCount) => set({ pendingTabAuditCount }),
  appendBrowserAction: (action) => set((state) => ({ browserActions: [...state.browserActions.slice(-99), action] })),
  clearBrowserActions: () => set({ browserActions: [] }),
  requestComposer: (text) => set({ composerRequest: { id: (composerRequestId += 1), text } }),
  consumeComposerRequest: (id) =>
    set((state) => (state.composerRequest?.id === id ? { composerRequest: null } : {})),
  resetRun: () => set({ terminalRequest: null, terminal: null, stop: null, debuggerTabId: null, output: "", receipt: null, browserActions: [] }),
}));
