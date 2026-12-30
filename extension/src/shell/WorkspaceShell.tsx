import { Activity, ChevronLeft, ChevronRight, Command, FolderPlus, Layers, Moon, PanelRight, Search, SlidersHorizontal, Sun } from "lucide-react";
import { Component, useCallback, useEffect, useMemo, useReducer, useRef, useState, type CSSProperties, type ErrorInfo, type ReactNode } from "react";
import { Toaster, toast } from "sonner";
import { CommandPalette, type CommandAction } from "../components/CommandPalette";
import { StarPrompt } from "../components/StarPrompt";
import { Button, LoadingState } from "../components/ui";
import { activeProfileForHarness, BrokerClient, MAX_ATTACHMENT_CONTENT_CHARS, modelsForProfile, openSidePanelForWindow, selectionForProfile, usageBreakdown, userErrorMessage, type Capabilities, type Selection, type UsageBreakdown } from "../lib/protocol";
import { captureTab, focusTab, listTabsAndWindows, readTab, type BrowserTab } from "../lib/chrome";
import { createAuditedTab } from "../lib/tab-actions";
import { flushPendingTabAudits, subscribePendingTabAuditCount, tabAuditOrigin } from "../lib/tab-audit";
import { consumeUserBrowserRequestToken, safeActivityId } from "../lib/tab-activity";
import { listDecoratedTabs } from "../lib/tab-aliases";
import { formatKeybinding, keybindingMatches, resolveKeybindings } from "../lib/keybindings";
import { isThemePreference, nextThemePreference, resolveTheme, type ResolvedTheme, type ThemePreference } from "../lib/theme";
import { initWasmCore } from "../lib/wasm-core";
import { clampInspectorWidth, clampThreadSidebarWidth, INSPECTOR_DEFAULT, THREAD_SIDEBAR_DEFAULT, useWorkspaceStore } from "../state/store";
import { approvalPending, eventLabel, terminalOutputText, type Orchestrator, type Project, type Thread, type Worktree } from "../lib/workspace-types";
import { workerCountsByThread } from "./OrchestratorPanel";
import { initialOverlayState, overlayBlocksShortcuts, overlayIsOpen, overlayReducer, type WorkspaceOverlay } from "./overlayState";
import { ActivityRail, type ViewId } from "./ActivityRail";
import { SetupPage, SetupReminder } from "../setup/SetupPage";
import { TOUR_STOPS, Tour } from "../setup/Tour";
import { useSetup } from "../setup/useSetup";
import { showsStarBanner } from "../setup/steps";
import { ArtifactsView } from "./ArtifactsView";
import { BoardsView } from "./BoardsView";
import { BotsView } from "./BotsView";
import { EnvironmentPopover } from "./EnvironmentPopover";
import { NotesView } from "./NotesView";
import { PluginsView } from "./PluginsView";
import { ParityWorkbenchPanel } from "./ParityViews";
import { NewThreadModal } from "./NewThreadModal";
import { ProjectSourceSheet } from "./ProjectSourceSheet";
import { SessionVaultView } from "./SessionVaultView";
import { SettingsModal } from "./SettingsModal";
import { ThreadList, type ThreadRowAction } from "./ThreadList";
import { useThreadList } from "./useThreadList";
import { INSPECTOR_TABS, RightInspector, type InspectorTab } from "./RightInspector";
import { AutomationsView, ConnectorsView, ImportsView, ProjectsView, SearchView, SettingsView, SkillsView, ThreadsView } from "./Views";

class ViewErrorBoundary extends Component<
  { label: string; children: ReactNode; resetKey?: string },
  { error: Error | null; resetKey?: string }
> {
  state: { error: Error | null; resetKey?: string } = { error: null };

  static getDerivedStateFromError(error: Error): { error: Error } {
    return { error };
  }

  static getDerivedStateFromProps(
    props: { resetKey?: string },
    state: { error: Error | null; resetKey?: string },
  ) {
    if (props.resetKey !== state.resetKey) return { error: null, resetKey: props.resetKey };
    return null;
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // Error is rendered in-view rather than white-screening the workspace.
  }

  render() {
    if (this.state.error) {
      return (
        <div className="view-stack" role="alert" data-testid="view-error-boundary">
          <div className="card">
            <h2>Could not render {this.props.label}</h2>
            <p className="muted">{this.state.error.message || "Unexpected rendering error."}</p>
            <div className="button-row">
              <Button variant="secondary" onClick={() => this.setState({ error: null })}>
                Retry view
              </Button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

const VIEW_IDS: ViewId[] = ["projects", "threads", "bots", "automations", "connectors", "artifacts", "skills", "plugins", "boards", "imports", "session-vault", "search", "notes", "settings"];

async function sha256DataUrl(dataUrl: string): Promise<string> {
  const encoded = dataUrl.split(",")[1] ?? "";
  const binary = atob(encoded);
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

function browserActivityTitle(tab: BrowserTab | undefined, explicit?: unknown): string {
  const candidate = typeof explicit === "string" && explicit.trim() ? explicit : tab?.alias || tab?.title || "Browser tab";
  let clean = "";
  for (const character of candidate) {
    const code = character.codePointAt(0) ?? 0;
    clean += code <= 0x1f || code === 0x7f ? " " : character;
  }
  return clean.trim().slice(0, 120) || "Browser tab";
}

function browserActivityBase(
  action: string,
  tab: BrowserTab | undefined,
  params: Record<string, unknown>,
  requestedBy: "user" | "agent",
): Record<string, unknown> {
  const tabId = Number(params.tab_id);
  const windowId = Number(params.window_id);
  return {
    action,
    tab_id: Number.isSafeInteger(tabId) && tabId > 0 ? tabId : tab?.tab_id ?? null,
    window_id: Number.isSafeInteger(windowId) && windowId > 0 ? windowId : tab?.window_id ?? null,
    tab_title: browserActivityTitle(tab),
    alias: tab?.alias ?? null,
    origin: tabAuditOrigin(tab?.scope_grant?.origin ?? tab?.url ?? null),
    in_scope: tab ? tab.in_scope : false,
    requested_by: requestedBy,
    run_id: safeActivityId(params.run_id),
    thread_id: safeActivityId(params.thread_id),
    sent_to_model: false,
    at: new Date().toISOString(),
  };
}

const ORCHESTRATOR_REFRESH_EVENTS = new Set([
  "orchestrator.started",
  "orchestrator.updated",
  "orchestrator.stopped",
  "worker.started",
  "worker.updated",
  "worker.error",
]);

const THREAD_REFRESH_EVENTS = new Set([
  "thread.created",
  "thread.updated",
  "thread.message",
  "thread.draft.saved",
  "thread.draft.discarded",
  "thread.queued",
  "thread.queue.cancelled",
  "thread.queue.resumed",
  "thread.queue.failed",
  "thread.steered",
  "run.started",
  "run.completed",
  "run.failed",
  "run.stopped",
]);

function inspectorSlug(tab: InspectorTab): string {
  return tab.toLowerCase().replaceAll(" ", "-");
}

function readWorkspaceUrl() {
  const params = new URLSearchParams(window.location.search);
  const view = params.get("view");
  const inspector = params.get("inspector");
  const inspectorTab = INSPECTOR_TABS.find((tab) => inspectorSlug(tab) === inspector) ?? "Browser";
  return {
    view: VIEW_IDS.includes(view as ViewId) ? view as ViewId : "threads",
    inspectorOpen: Boolean(inspector && INSPECTOR_TABS.some((tab) => inspectorSlug(tab) === inspector)),
    inspectorTab,
    threadId: params.get("thread"),
    threadQuery: params.get("threadQ") ?? "",
    searchQuery: params.get("q") ?? "",
  };
}

function writeWorkspaceUrl(updates: Record<string, string | null>, push = false) {
  const url = new URL(window.location.href);
  for (const [key, value] of Object.entries(updates)) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  window.history[push ? "pushState" : "replaceState"](null, "", url);
}

export function runStateEventThreadMatches(payload: Record<string, unknown>, activeThreadId: string | null): boolean {
  if (String(payload.surface ?? "") === "side") return false;
  const runThreadId = typeof payload.thread_id === "string" ? payload.thread_id : "";
  if (!activeThreadId || !runThreadId) return true;
  return runThreadId === activeThreadId;
}

export function statusTokenLabel(usage: UsageBreakdown | undefined): string {
  if (!usage) return "unavailable";
  if (usage.input !== undefined && usage.output !== undefined) {
    return `input ${usage.input.toLocaleString()}, output ${usage.output.toLocaleString()}`;
  }
  if (usage.total !== undefined) return `total ${usage.total.toLocaleString()} (input/output not reported)`;
  if (usage.input !== undefined) return `input ${usage.input.toLocaleString()} (output not reported)`;
  if (usage.output !== undefined) return `output ${usage.output.toLocaleString()} (input not reported)`;
  return "unavailable";
}

export function WorkspaceShell({ surface = "workspace", brokerNamespace, broker: externalBroker }: { surface?: "workspace" | "sidepanel"; brokerNamespace?: string; broker?: BrokerClient } = {}) {
  const brokerRef = useRef<BrokerClient | null>(externalBroker ?? null);
  if (!brokerRef.current) brokerRef.current = new BrokerClient(brokerNamespace ?? surface);
  const broker = brokerRef.current;
  const store = useWorkspaceStore();
  const setup = useSetup(broker);
  const [initialUrl] = useState(readWorkspaceUrl);
  const [status, setStatus] = useState(broker.status);
  const [activeView, setActiveView] = useState<ViewId>(initialUrl.view);
  const [orchestrators, setOrchestrators] = useState<Orchestrator[]>([]);
  const [approvalThreadIds, setApprovalThreadIds] = useState<Set<string>>(new Set());
  const [activeThreadId, setActiveThreadId] = useState<string | null>(initialUrl.threadId);
  const [threadListOpen, setThreadListOpen] = useState(() => (typeof window === "undefined" ? true : window.innerWidth >= 900));
  const [threadListWidth, setThreadListWidth] = useState(THREAD_SIDEBAR_DEFAULT);
  const [inspectorWidth, setInspectorWidth] = useState(INSPECTOR_DEFAULT);
  const [inspectorOpen, setInspectorOpen] = useState(initialUrl.inspectorOpen);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>(initialUrl.inspectorTab);
  const [threadQuery, setThreadQuery] = useState(initialUrl.threadQuery);
  const [searchQuery, setSearchQuery] = useState(initialUrl.searchQuery);
  const [reviewApprovalId, setReviewApprovalId] = useState<string | null>(null);
  const [threadAction, setThreadAction] = useState<ThreadRowAction | null>(null);
  const threadActionRef = useRef<ThreadRowAction | null>(null);

  const refreshApprovals = useCallback(async () => {
    try {
      const approvals = await broker.request("approval.list");
      setApprovalThreadIds(new Set((approvals.approvals ?? []).filter((item: any) => approvalPending(item) && item.thread_id).map((item: any) => String(item.thread_id))));
    } catch {
      setApprovalThreadIds(new Set());
    }
  }, [broker]);

  const { threads, loading: threadsLoading, error: threadsError, refresh: refreshThreads } = useThreadList(broker, threadQuery, refreshApprovals);

  const [project, setProject] = useState<Project | null>(null);
  const [inspectorWorktreeId, setInspectorWorktreeId] = useState("");
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectsRevision, setProjectsRevision] = useState(0);
  const [overlayState, dispatchOverlay] = useReducer(overlayReducer, undefined, initialOverlayState);
  const paletteOpen = overlayIsOpen(overlayState, "palette");
  const settingsModalOpen = overlayIsOpen(overlayState, "settings");
  const tourOpen = overlayIsOpen(overlayState, "tour");
  const projectSourceOpen = overlayIsOpen(overlayState, "project-source");
  const newThreadOpen = overlayIsOpen(overlayState, "new-thread");
  const openOverlay = useCallback(
    (overlay: Exclude<WorkspaceOverlay, "none">) => dispatchOverlay({ type: "open", overlay }),
    [],
  );
  const closeOverlay = useCallback(() => dispatchOverlay({ type: "close" }), []);
  const [workbenchOpen, setWorkbenchOpen] = useState(false);
  const [wasmEngine, setWasmEngine] = useState<string>("loading");
  const [themePreference, setThemePreference] = useState<ThemePreference>("system");
  const [prefersLight, setPrefersLight] = useState<boolean>(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
    return window.matchMedia("(prefers-color-scheme: light)").matches;
  });
  const theme: ResolvedTheme = resolveTheme(themePreference, prefersLight);
  const themeStoredRef = useRef(false);
  const setTheme = useCallback((next: ThemePreference) => setThemePreference(next), []);
  const [windowId, setWindowId] = useState<number | undefined>(undefined);
  const [runState, setRunState] = useState<{ status: string; runId?: string; usage?: UsageBreakdown }>({ status: "idle" });
  const [stoppingRun, setStoppingRun] = useState(false);
  const [firstAnswer, setFirstAnswer] = useState(false);
  const skillsPreinstalledRef = useRef(false);
  const prefsHydratedRef = useRef(false);

  const activeThread = useMemo(() => threads.find((thread) => thread.thread_id === activeThreadId) ?? null, [threads, activeThreadId]);
  const workerCounts = useMemo(() => workerCountsByThread(orchestrators), [orchestrators]);
  const activeThreadWorkers = activeThreadId ? workerCounts.get(activeThreadId) ?? 0 : 0;
  const preferences = store.preferences;
  const keybindings = useMemo(() => resolveKeybindings(preferences.keybindings), [preferences.keybindings]);
  const density = preferences.density === "compact" ? "compact" : "comfortable";
  const toastLeft = 48 + (threadListOpen ? threadListWidth : 0) + 16;

  const activeThreadIdRef = useRef<string | null>(activeThreadId);
  activeThreadIdRef.current = activeThreadId;

  const hydrateRunState = useCallback(async (threadId: string | null = activeThreadIdRef.current) => {
    try {
      const result = await broker.request("run.list", threadId ? { thread_id: threadId, limit: 1 } : { limit: 1 });
      if (threadId !== activeThreadIdRef.current) return;
      const latest = (result.runs ?? [])[0] as Record<string, unknown> | undefined;
      if (!latest) {
        setRunState({ status: "idle" });
        return;
      }
      if (String(latest.status ?? "") === "completed") setFirstAnswer(true);
      setRunState({
        status: String(latest.status ?? "idle"),
        runId: typeof latest.run_id === "string" ? latest.run_id : undefined,
        usage: usageBreakdown(latest.usage as Record<string, unknown> | undefined),
      });
    } catch {
      // Keep the current status when run hydration is unavailable.
    }
  }, [broker]);

  const loadCapabilities = useCallback(async () => {
    try {
      const previousCapabilities = useWorkspaceStore.getState().capabilities;
      const [capabilities, settings] = await Promise.all([
        broker.request("capabilities.get") as Promise<Capabilities>,
        broker.request("settings.get").catch(() => null),
      ]);
      useWorkspaceStore.getState().setCapabilities(capabilities);
      const prefs = settings?.preferences && typeof settings.preferences === "object"
        ? settings.preferences as Record<string, unknown>
        : useWorkspaceStore.getState().preferences;
      if (settings?.preferences) useWorkspaceStore.getState().setPreferences(prefs);
      if (!themeStoredRef.current && isThemePreference(prefs.theme)) setThemePreference(prefs.theme);
      const runnable = capabilities.harnesses.filter((harness) => harness.supports.agent_run);
      const current = useWorkspaceStore.getState().selection;
      const currentHarness = current ? capabilities.harnesses.find((harness) => harness.id === current.harness_id) : undefined;
      const hadRunnable = (previousCapabilities?.harnesses ?? []).some((harness) => harness.supports.agent_run);
      const upgradeFallback = Boolean(currentHarness) && !currentHarness?.supports.agent_run && !hadRunnable && runnable.length > 0;
      if ((!current || !currentHarness || upgradeFallback) && capabilities.harnesses.length) {
        const defaultHarness = capabilities.harnesses.find((harness) => harness.id === prefs.default_harness);
        const preferredHarness = upgradeFallback
          ? (defaultHarness?.supports.agent_run ? defaultHarness : runnable[0] ?? capabilities.harnesses[0])
          : defaultHarness ?? capabilities.harnesses[0];
        const preferredProfile = typeof prefs.default_profile === "string"
          ? activeProfileForHarness(preferredHarness, prefs.default_profile)
          : activeProfileForHarness(preferredHarness);
        const base: Selection = selectionForProfile(preferredHarness, preferredProfile?.id);
        const scopedModels = modelsForProfile(preferredHarness, base.profile_id);
        const model = scopedModels.find((item) => item.id === prefs.default_model)
          ?? scopedModels.find((item) => item.id === prefs.fallback_model)
          ?? scopedModels.find((item) => item.id === base.model_id)
          ?? scopedModels[0];
        const effort = model?.efforts.find((item) => item.id === prefs.default_effort)?.id ?? base.effort_id;
        const permission = preferredHarness.permission_modes.find((item) => item.id === prefs.default_permission_mode)?.id ?? base.permission_mode;
        const selection: Selection = {
          ...base,
          model_id: model?.id ?? base.model_id,
          effort_id: effort,
          permission_mode: permission,
          provider_id: model?.provider ?? base.provider_id,
        };
        useWorkspaceStore.getState().setSelection(selection);
        await broker.request("selection.set", selection);
      }
    } catch {
      // A disconnect during refresh is handled by the reconnect status path.
    }
  }, [broker]);

  useEffect(() => {
    if (setup.step !== "done" || status !== "connected") return;
    void loadCapabilities();
  }, [loadCapabilities, setup.step, status]);

  const refreshOrchestrators = useCallback(async () => {
    if (broker.status !== "connected") return;
    try {
      const result = await broker.request("orchestrator.list");
      setOrchestrators(Array.isArray(result.orchestrators) ? result.orchestrators : []);
    } catch {
      // Keep the current orchestration projection while reconnecting.
    }
  }, [broker]);

  const refreshProject = useCallback(async () => {
    if (broker.status !== "connected") return;
    try {
      const result = await broker.request("project.list");
      setProject((current) => {
        if (!current) return current;
        const found = (result.projects ?? []).find((item: Project) => item.path === current.path || (Boolean(current.id) && item.id === current.id));
        return found ?? current;
      });
    } catch {
      // Keep the current project while reconnecting.
    }
  }, [broker, broker.status]);

  const refreshProjects = useCallback(async () => {
    if (broker.status !== "connected") return;
    try {
      const result = await broker.request("project.list");
      setProjects(Array.isArray(result.projects) ? result.projects : []);
    } catch {
      // Keep the last project list while reconnecting.
    }
  }, [broker, broker.status]);

  useEffect(() => {
    void refreshProjects();
  }, [refreshProjects, projectsRevision]);

  const navigate = useCallback((view: ViewId) => {
    setActiveView(view);
    if (view === "projects") setProjectsRevision((n) => n + 1);
    writeWorkspaceUrl({ view }, true);
  }, []);

  const needsSetup = useCallback((): boolean => {
    if (setup.step === "done") return false;
    if (setup.later) void setup.resume();
    navigate("threads");
    return true;
  }, [navigate, setup]);

  const openInspector = useCallback((tab: InspectorTab) => {
    setInspectorTab(tab);
    setInspectorOpen(true);
    writeWorkspaceUrl({ inspector: inspectorSlug(tab) });
  }, []);

  const closeInspector = useCallback(() => {
    setInspectorOpen(false);
    writeWorkspaceUrl({ inspector: null });
  }, []);

  const toggleInspector = useCallback(() => {
    if (inspectorOpen) closeInspector();
    else openInspector(inspectorTab);
  }, [closeInspector, inspectorOpen, inspectorTab, openInspector]);

  const stopActiveTerminal = useCallback(async () => {
    if (stoppingRun) return;
    if (runState.runId && !["idle", "completed", "failed", "stopped"].includes(runState.status)) {
      setStoppingRun(true);
      try {
        const run = await broker.request("run.stop", { run_id: runState.runId });
        setRunState((current) => ({ ...current, status: run.status }));
        const receipt = run.receipt ?? {};
        if (receipt.process_group_alive || receipt.leader_alive) toast.error("Run process tree is still alive");
        else toast.success("Run stopped and the process group is gone");
      } catch (error) {
        toast.error(userErrorMessage(error, "Stop failed"));
      } finally {
        setStoppingRun(false);
      }
      return;
    }
    const terminal = useWorkspaceStore.getState().terminal;
    if (!terminal) {
      toast.error("No active run to stop");
      return;
    }
    setStoppingRun(true);
    try {
      const stop = await broker.request("terminal.stop", { terminal_id: terminal.terminal_id });
      useWorkspaceStore.getState().setStop(stop);
      useWorkspaceStore.getState().appendLog(`Stop verified. Process group alive: ${stop.process_group_alive}. Leader alive: ${stop.leader_alive}. Escaped processes alive: ${stop.escaped_processes_alive ?? false}. Ownership: ${stop.ownership ?? "unknown"}`);
      if (stop.process_group_alive || stop.leader_alive) toast.error("Process tree is still alive");
      else toast.success("Terminal stopped and process tree is gone");
    } catch (error) {
      toast.error(userErrorMessage(error, "Stop failed"));
    } finally {
      setStoppingRun(false);
    }
  }, [broker, runState.runId, runState.status, stoppingRun]);

  const reviewFirstPending = useCallback(async () => {
    try {
      const result = await broker.request("approval.list");
      const pending = (result.approvals ?? []).find((item: any) => approvalPending(item));
      if (!pending) {
        toast.error("No pending approval");
        return;
      }
      setReviewApprovalId(String(pending.request_id));
      openInspector("Approvals");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not load approvals"));
    }
  }, [broker, openInspector]);

  const createBrowserTab = useCallback(async () => {
    try {
      const tab = await createAuditedTab(broker);
      const result = await listTabsAndWindows(useWorkspaceStore.getState().scope);
      useWorkspaceStore.getState().setTabs(result.tabs, result.windows);
      toast.success(`Browser tab ${tab.id} created`);
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not create browser tab"));
    }
  }, [broker]);

  const ensureSkillsPreinstalled = useCallback(async () => {
    if (skillsPreinstalledRef.current) return;
    skillsPreinstalledRef.current = true;
    try {
      const inv = await broker.request("skills.inventory");
      if (!inv?.valid) return;
      const targets = Array.isArray(inv.targets) ? inv.targets : [];
      const needsInstall = targets.some((target: any) => !target.current && !target.conflict);
      if (needsInstall) {
        await broker.request("skills.install");
      }
    } catch {
      skillsPreinstalledRef.current = false;
    }
  }, [broker]);

  useEffect(() => {
    if (broker.status !== "connected" || typeof chrome === "undefined" || !chrome.tabs?.query) return;
    let cancelled = false;
    let timer: number | undefined;
    const refresh = async () => {
      try {
        const result = await listDecoratedTabs(useWorkspaceStore.getState().scope);
        if (!cancelled) useWorkspaceStore.getState().setTabs(result.tabs, result.windows);
      } catch {
        // Keep the last live tab snapshot while Chrome is busy or reconnecting.
      }
    };
    const schedule = () => {
      if (timer !== undefined) window.clearTimeout(timer);
      timer = window.setTimeout(() => void refresh(), 160);
    };
    void refresh();
    const registrations: Array<[chrome.events.Event<(...args: any[]) => void> | undefined, (...args: any[]) => void]> = [
      [chrome.tabs.onCreated, schedule],
      [chrome.tabs.onRemoved, schedule],
      [chrome.tabs.onMoved, schedule],
      [chrome.tabs.onActivated, schedule],
      [chrome.tabs.onUpdated, schedule],
      [chrome.tabs.onAttached, schedule],
      [chrome.tabs.onDetached, schedule],
      [chrome.windows?.onFocusChanged, schedule],
      [chrome.windows?.onCreated, schedule],
      [chrome.windows?.onRemoved, schedule],
    ];
    for (const [event, listener] of registrations) {
      if (event && typeof event.addListener === "function") event.addListener(listener);
    }
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
      for (const [event, listener] of registrations) {
        if (event && typeof event.removeListener === "function") event.removeListener(listener);
      }
    };
  }, [broker.status]);

  const handleBrowserRequest = useCallback(async (method: string, params: Record<string, unknown>): Promise<Record<string, unknown>> => {
    const requestedBy = consumeUserBrowserRequestToken(params) ? "user" : "agent";
    const scope = useWorkspaceStore.getState().scope;
    const fresh = await listTabsAndWindows(scope);
    useWorkspaceStore.getState().setTabs(fresh.tabs, fresh.windows);
    if (method === "tabs.list") return { tabs: fresh.tabs, windows: fresh.windows };
    const tabId = Number(params.tab_id);
    const tab = fresh.tabs.find((item) => item.tab_id === tabId);
    if (useWorkspaceStore.getState().preferences.agent_browser_access === false) {
      if (requestedBy === "agent") {
        useWorkspaceStore.getState().appendBrowserAction({
          ...browserActivityBase(method.replace(/^tab\./, ""), tab, params, requestedBy),
          outcome: "rejected",
          error_code: "permission_denied",
          tab_title: browserActivityTitle(tab),
        });
      }
      throw new Error("Agent browser access is disabled in Settings.");
    }
    if (!tab) {
      if (requestedBy === "agent") {
        useWorkspaceStore.getState().appendBrowserAction({
          ...browserActivityBase(method.replace(/^tab\./, ""), undefined, params, requestedBy),
          outcome: "rejected",
          error_code: "tab_not_found",
        });
      }
      throw new Error("The requested tab is not available.");
    }
    if (!tab.in_scope) {
      if (requestedBy === "agent") {
        useWorkspaceStore.getState().appendBrowserAction({
          ...browserActivityBase(method.replace(/^tab\./, ""), tab, params, requestedBy),
          outcome: "rejected",
          error_code: "outside_scope",
        });
      }
      throw new Error("The requested tab is outside the approved scope.");
    }
    if (method === "tab.focus") {
      await focusTab(tab);
      if (requestedBy === "agent") {
        useWorkspaceStore.getState().appendBrowserAction({
          ...browserActivityBase("focus", tab, params, requestedBy),
          outcome: "ok",
        });
      }
      return { tab_id: tab.tab_id, window_id: tab.window_id, focused: true };
    }
    if (method === "tab.read") {
      const result = await readTab(tab);
      if (requestedBy === "agent") {
        useWorkspaceStore.getState().appendBrowserAction({
          ...browserActivityBase("read", tab, params, requestedBy),
          tab_title: browserActivityTitle(tab, result.title),
          origin: tabAuditOrigin(result.url) ?? browserActivityBase("read", tab, params, requestedBy).origin,
          outcome: "ok",
        });
      }
      return { ...result };
    }
    if (method === "tab.screenshot") {
      useWorkspaceStore.getState().setDebuggerTabId(tab.tab_id);
      try {
        const dataUrl = await captureTab(tab);
        const hash = await sha256DataUrl(dataUrl);
        if (requestedBy === "agent") {
          useWorkspaceStore.getState().appendBrowserAction({
            ...browserActivityBase("screenshot", tab, params, requestedBy),
            sha256: hash,
            outcome: "ok",
          });
        }
        return { mime: "image/png", base64: dataUrl.split(",")[1] ?? "", sha256: hash };
      } finally {
        useWorkspaceStore.getState().setDebuggerTabId(null);
      }
    }
    throw new Error(`Unsupported browser method: ${method}`);
  }, []);

  useEffect(() => broker.setBrowserRequestHandler(handleBrowserRequest), [broker, handleBrowserRequest]);

  useEffect(() => subscribePendingTabAuditCount((count) => {
    useWorkspaceStore.getState().setPendingTabAuditCount(count);
  }), []);

  useEffect(() => {
    void initWasmCore()
      .then((info) => setWasmEngine(info.engine))
      .catch(() => setWasmEngine("unavailable"));
  }, []);

  useEffect(() => {
    const unsubscribe = broker.onStatus((next, detail) => {
      setStatus(next);
      useWorkspaceStore.getState().setStatus(next, detail);
      if (next === "connected") {
        void loadCapabilities();
        void refreshOrchestrators();
        void ensureSkillsPreinstalled();
        void flushPendingTabAudits(broker).catch(() => undefined);
      }
    });
    return unsubscribe;
  }, [broker, ensureSkillsPreinstalled, loadCapabilities, refreshOrchestrators]);

  useEffect(() => {
    if (status !== "connected") return;
    void hydrateRunState(activeThreadId);
  }, [activeThreadId, hydrateRunState, status]);

  useEffect(() => {
    const unsubscribe = broker.onEvent((event) => {
      if (event.event === "settings.updated" && event.payload && typeof event.payload === "object") {
        useWorkspaceStore.getState().setPreferences(event.payload as Record<string, unknown>);
        return;
      }
      if (event.event === "terminal.output") {
        const terminalId = String(event.payload.terminal_id ?? "");
        const text = terminalOutputText(event.payload);
        if (terminalId && text) useWorkspaceStore.getState().appendTerminalOutput(terminalId, text);
        const current = useWorkspaceStore.getState().terminal;
        if (current && current.terminal_id === terminalId) {
          useWorkspaceStore.getState().appendOutput(text);
        }
      }
      if (event.event === "approval.cancelled") {
        const requestId = String(event.payload.request_id ?? "");
        const current = useWorkspaceStore.getState().terminalRequest;
        if (current && current.request_id === requestId) {
          useWorkspaceStore.getState().setTerminalRequest(null);
        }
        void refreshApprovals();
      }
      if (THREAD_REFRESH_EVENTS.has(event.event)) {
        void refreshThreads();
      }
      if (ORCHESTRATOR_REFRESH_EVENTS.has(event.event)) {
        void refreshOrchestrators();
        void refreshThreads();
      }
      if (event.event === "run.completed") setFirstAnswer(true);
      const runEventMatchesThread = runStateEventThreadMatches(event.payload as Record<string, unknown>, activeThreadIdRef.current);
      if (event.event === "run.requested" || event.event === "run.started" || event.event === "run.completed" || event.event === "run.failed" || event.event === "run.stopped") {
        if (runEventMatchesThread) {
          setRunState((current) => ({
            status: String(event.payload.status ?? current.status),
            runId: typeof event.payload.run_id === "string" ? event.payload.run_id : current.runId,
            usage: usageBreakdown(event.payload.usage as Record<string, unknown> | undefined),
          }));
        }
      } else if (event.event === "run.usage") {
        if (runEventMatchesThread) {
          setRunState((current) => ({
            ...current,
            usage: usageBreakdown(event.payload.usage as Record<string, unknown> | undefined),
          }));
        }
      } else if (event.event === "terminal.started") {
        const provenance = event.payload.provenance as Record<string, unknown> | undefined;
        if (provenance?.kind !== "agent-run") {
          useWorkspaceStore.getState().setTerminal({
            terminal_id: String(event.payload.terminal_id ?? ""),
            pid: Number(event.payload.pid),
            pgid: Number(event.payload.pgid),
            started_at_ms: Number(event.ts),
          });
          setRunState({ status: "terminal-running" });
        }
      } else if (event.event === "terminal.stopped" || event.event === "terminal.exited") {
        setRunState((current) => current.status.startsWith("terminal") ? { status: "idle" } : current);
      }
      if (event.event !== "terminal.output") {
        useWorkspaceStore.getState().appendLog(eventLabel(event.event));
      }
    });
    return unsubscribe;
  }, [broker, refreshApprovals, refreshOrchestrators, refreshThreads]);

  useEffect(() => {
    if (!activeThread || broker.status !== "connected") return;
    const projectName = activeThread.project;
    if (!projectName) return;
    let cancelled = false;
    void broker.request("project.list").then((result) => {
      if (cancelled) return;
      const found = (result.projects ?? []).find((item: Project) => item.path === projectName || item.name === projectName);
      if (found) setProject(found);
    }).catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [activeThread?.thread_id, broker.status]);

  useEffect(() => {
    if (status === "connected") void refreshThreads();
  }, [refreshThreads, status, threadQuery]);

  useEffect(() => {
    void (async () => {
      try {
        const stored = await chrome.storage.local.get(["openbrowser.theme", "openbrowser.threadListOpen", "openbrowser.threadListWidth", "openbrowser.inspectorWidth", "openbrowser.starPromptDismissed"]);
        if (stored["openbrowser.starPromptDismissed"] === true) useWorkspaceStore.getState().setStarDismissed(true);
        if (isThemePreference(stored["openbrowser.theme"])) {
          themeStoredRef.current = true;
          setThemePreference(stored["openbrowser.theme"]);
        }
        prefsHydratedRef.current = true;
        // A narrow viewport (small window or side panel) draws the thread list as an overlay drawer,
        // so it always starts closed instead of covering the page with a wide-layout preference.
        if (typeof stored["openbrowser.threadListOpen"] === "boolean" && window.innerWidth >= 900) setThreadListOpen(stored["openbrowser.threadListOpen"]);
        else setThreadListOpen(window.innerWidth >= 900);
        if (typeof stored["openbrowser.threadListWidth"] === "number") {
          setThreadListWidth(clampThreadSidebarWidth(stored["openbrowser.threadListWidth"]));
        }
        if (typeof stored["openbrowser.inspectorWidth"] === "number") {
          setInspectorWidth(clampInspectorWidth(stored["openbrowser.inspectorWidth"]));
        }
        const result = await broker.autoConnect();
        if (result.connected) {
          await loadCapabilities();
          await refreshThreads();
          void ensureSkillsPreinstalled();
        }
      } catch {
        // Startup can race an intentional disconnect or reconnect.
      }
    })();
  }, [broker, ensureSkillsPreinstalled, loadCapabilities, refreshThreads]);

  useEffect(() => {
    if (typeof chrome === "undefined" || !chrome.runtime?.onMessage) return;
    const onMessage = (message: any) => {
      if (message?.type !== "workspace.autoconnect") return;
      if (broker.status === "connected" || broker.status === "connecting") return;
      void broker.autoConnect().then(async (result) => {
        if (result.connected) {
          await loadCapabilities();
          await refreshThreads();
        }
      });
    };
    chrome.runtime.onMessage.addListener(onMessage);
    return () => chrome.runtime.onMessage.removeListener(onMessage);
  }, [broker, loadCapabilities, refreshThreads]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const query = window.matchMedia("(prefers-color-scheme: light)");
    const update = () => setPrefersLight(query.matches);
    update();
    if (typeof query.addEventListener === "function") {
      query.addEventListener("change", update);
      return () => query.removeEventListener("change", update);
    }
    if (typeof query.addListener === "function") {
      query.addListener(update);
      return () => query.removeListener(update);
    }
    return undefined;
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    if (!prefsHydratedRef.current) return;
    void chrome.storage.local.set({ "openbrowser.theme": themePreference });
  }, [themePreference]);

  useEffect(() => {
    if (!prefsHydratedRef.current) return;
    void chrome.storage.local.set({ "openbrowser.threadListOpen": threadListOpen });
  }, [threadListOpen]);

  useEffect(() => {
    if (!prefsHydratedRef.current) return;
    void chrome.storage.local.set({ "openbrowser.threadListWidth": threadListWidth });
  }, [threadListWidth]);

  useEffect(() => {
    if (!prefsHydratedRef.current) return;
    void chrome.storage.local.set({ "openbrowser.inspectorWidth": inspectorWidth });
  }, [inspectorWidth]);

  useEffect(() => {
    const restore = () => {
      const next = readWorkspaceUrl();
      setActiveView(next.view);
      if (next.view === "projects") setProjectsRevision((n) => n + 1);
      setInspectorOpen(next.inspectorOpen);
      setInspectorTab(next.inspectorTab);
      setActiveThreadId(next.threadId);
      setThreadQuery(next.threadQuery);
      setSearchQuery(next.searchQuery);
    };
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, []);

  useEffect(() => {
    let active = true;
    const refreshWindow = () => {
      void chrome.windows
        .getCurrent()
        .then((current) => {
          if (active) setWindowId(current.id);
        })
        .catch(() => {
          if (active) setWindowId(undefined);
        });
    };
    refreshWindow();
    window.addEventListener("focus", refreshWindow);
    return () => {
      active = false;
      window.removeEventListener("focus", refreshWindow);
    };
  }, []);

  const createThread = async (
    targetProject?: Project | null,
    targetWorktree?: Worktree | null,
    options?: { fromSetup?: boolean },
  ) => {
    if (!options?.fromSetup && needsSetup()) return;
    if (broker.status !== "connected") {
      toast.error("Connect the runtime first");
      return;
    }
    const chosen = targetProject ?? project;
    const worktree = targetWorktree ?? null;
    const selection = useWorkspaceStore.getState().selection;
    const thread = await broker.request("thread.create", {
      title: chosen?.name
        ? `${worktree ? `${worktree.slug} · ` : ""}${chosen.name} thread`
        : "New thread",
      project: chosen?.path ?? "",
      branch: worktree?.branch ?? chosen?.branch ?? "",
      worktree: worktree?.path ?? (chosen && !chosen.id && !chosen.is_default ? chosen.path : ""),
      harness_id: selection?.harness_id ?? "",
      ...(selection?.profile_id ? { profile_id: selection.profile_id } : {}),
      model_id: selection?.model_id ?? "",
      effort_id: selection?.effort_id ?? "",
      permission_mode: selection?.permission_mode ?? "supervised",
    });
    setActiveThreadId(thread.thread_id);
    navigate("threads");
    setThreadListOpen(true);
    writeWorkspaceUrl({ thread: thread.thread_id });
    await refreshThreads();
  };

  const openNewThread = useCallback(() => {
    if (needsSetup()) return;
    if (broker.status !== "connected") {
      toast.error("Connect the runtime first");
      return;
    }
    openOverlay("new-thread");
  }, [broker, needsSetup, openOverlay]);

  const openProjectWorkspace = async (chosen: Project, worktree?: Worktree | null) => {
    setProject(chosen);
    setInspectorWorktreeId(worktree ? worktree.id : "");
    const existing = threads.find((item) => {
      if (worktree) return item.worktree === worktree.path;
      return item.project === chosen.path || (chosen.name && item.project === chosen.name);
    });
    if (existing) {
      setActiveThreadId(existing.thread_id);
      navigate("threads");
      setThreadListOpen(true);
      writeWorkspaceUrl({ thread: existing.thread_id });
      return;
    }
    await createThread(chosen, worktree ?? null);
  };

  const startFirstChat = async () => {
    await loadCapabilities();
    await setup.finish();
    let chosen: Project | null = project ?? projects[0] ?? null;
    if (!chosen && broker.status === "connected") {
      try {
        const listed = await broker.request("project.list");
        chosen = Array.isArray(listed.projects) && listed.projects.length ? (listed.projects[0] as Project) : null;
      } catch {
        chosen = null;
      }
    }
    if (chosen) setProject(chosen);
    await createThread(chosen, null, { fromSetup: true });
    if (!setup.tourSeen) openOverlay("tour");
  };

  const markTourSeen = setup.markTourSeen;
  const finishTour = useCallback(() => {
    closeOverlay();
    void markTourSeen();
  }, [closeOverlay, markTourSeen]);

  const showTourAgain = useCallback(() => {
    navigate("threads");
    openOverlay("tour");
  }, [navigate, openOverlay]);

  const dismissStar = useCallback(async () => {
    useWorkspaceStore.getState().setStarDismissed(true);
    try {
      await chrome.storage.local.set({ "openbrowser.starPromptDismissed": true });
    } catch {
      // The in-memory dismissal still applies for this session.
    }
  }, []);

  const beginThreadAction = useCallback((next: ThreadRowAction): boolean => {
    if (threadActionRef.current) return false;
    threadActionRef.current = next;
    setThreadAction(next);
    return true;
  }, []);

  const finishThreadAction = useCallback(() => {
    threadActionRef.current = null;
    setThreadAction(null);
  }, []);

  const togglePin = async (thread: Thread) => {
    if (!beginThreadAction({ kind: "pin", threadId: thread.thread_id })) return;
    try {
      await broker.request("thread.update", { thread_id: thread.thread_id, patch: { pinned: !thread.pinned } });
      await refreshThreads();
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not update the thread pin"));
    } finally {
      finishThreadAction();
    }
  };

  const searchThreads = (query: string) => {
    setThreadQuery(query);
    writeWorkspaceUrl({ threadQ: query.trim() ? query : null });
  };

  const updateSearchQuery = (query: string) => {
    setSearchQuery(query);
    writeWorkspaceUrl({ q: query.trim() ? query : null });
  };

  const dropFile = async (threadId: string, file: File) => {
    if (!beginThreadAction({ kind: "attach", threadId })) {
      toast.error("Wait for the current thread action to finish.");
      return;
    }
    try {
      if (file.size > 256 * 1024) throw new Error("Attachments are limited to 256 KiB.");
      const content = `Attachment ${file.name}:\n${await file.text()}`;
      if (Array.from(content).length > MAX_ATTACHMENT_CONTENT_CHARS) {
        throw new Error(`Attachment content exceeds ${MAX_ATTACHMENT_CONTENT_CHARS} characters.`);
      }
      await broker.request("thread.message", {
        thread_id: threadId,
        role: "user",
        kind: "attachment",
        content,
        metadata: { filename: file.name, bytes: file.size, type: file.type },
      });
      toast.success(`Attached ${file.name} to the thread`);
      await refreshThreads();
    } catch (error) {
      toast.error(userErrorMessage(error, "Attachment failed"));
    } finally {
      finishThreadAction();
    }
  };

  const openSidePanel = () => {
    void openSidePanelForWindow(windowId).catch((error) => {
      const message = userErrorMessage(error, "Could not open the side panel");
      useWorkspaceStore.getState().appendLog(`Side panel failed: ${message}`);
      toast.error(message);
    });
  };

  const commandActions: CommandAction[] = [
    { id: "new-thread", label: "New thread", shortcut: formatKeybinding(keybindings.newThread), run: openNewThread },
    { id: "new-terminal", label: "Open terminal inspector", shortcut: formatKeybinding(keybindings.newTerminal), run: () => openInspector("Terminal") },
    { id: "new-browser-tab", label: "New browser tab", shortcut: formatKeybinding(keybindings.newBrowserTab), run: createBrowserTab },
    { id: "approve", label: "Review first pending approval", shortcut: formatKeybinding(keybindings.reviewApproval), run: reviewFirstPending },
    { id: "stop", label: "Stop active terminal", shortcut: formatKeybinding(keybindings.stopActive), run: stopActiveTerminal },
    { id: "projects", label: "Go to Projects", run: () => navigate("projects") },
    { id: "threads", label: "Go to Threads and Tasks", run: () => navigate("threads") },
    { id: "bots", label: "Go to Bots", run: () => navigate("bots") },
    { id: "automations", label: "Go to Automations and Bots", run: () => navigate("automations") },
    { id: "connectors", label: "Go to Connectors", run: () => navigate("connectors") },
    { id: "artifacts", label: "Go to Artifacts", shortcut: formatKeybinding(keybindings.openArtifacts), run: () => navigate("artifacts") },
    { id: "skills", label: "Go to Skills, Extensions, Plugins", run: () => navigate("skills") },
    { id: "plugins", label: "Go to Plugins", shortcut: formatKeybinding(keybindings.openPlugins), run: () => navigate("plugins") },
    { id: "boards", label: "Go to Boards", shortcut: formatKeybinding(keybindings.openBoards), run: () => navigate("boards") },
    { id: "imports", label: "Go to Imports", run: () => navigate("imports") },
    { id: "session-vault", label: "Go to Session Vault", shortcut: formatKeybinding(keybindings.openSessionVault), run: () => navigate("session-vault") },
    { id: "search", label: "Search workspace", shortcut: formatKeybinding(keybindings.searchWorkspace), run: () => navigate("search") },
    { id: "notes", label: "Go to Notes and Snapshots", run: () => navigate("notes") },
    { id: "settings", label: "Open settings", shortcut: formatKeybinding(keybindings.openSettings), run: () => openOverlay("settings") },
    { id: "add-project-source", label: "Add project source", run: () => openOverlay("project-source") },
    { id: "parity-workbench", label: workbenchOpen ? "Hide parity workbench" : "Show parity workbench (Workers, Notes, Ports)", run: () => setWorkbenchOpen((v) => !v) },
    { id: "inspector", label: inspectorOpen ? "Hide inspector" : "Show inspector", run: toggleInspector },
    { id: "threads-panel", label: threadListOpen ? "Hide thread list" : "Show thread list", run: () => setThreadListOpen(!threadListOpen) },
    { id: "theme", label: theme === "dark" ? "Switch to light theme" : "Switch to dark theme", run: () => setTheme(nextThemePreference(theme)) },
    { id: "side-panel", label: "Open side panel", run: openSidePanel },
    ...projects.slice(0, 40).map((item) => ({
      id: `project-${item.id || item.path}`,
      label: `Open project: ${item.name || item.path}`,
      keywords: item.path,
      run: () => void openProjectWorkspace(item),
    })),
    ...threads.slice(0, 40).map((item) => ({
      id: `thread-${item.thread_id}`,
      label: `Open thread: ${item.title}`,
      run: () => {
        setActiveThreadId(item.thread_id);
        navigate("threads");
        writeWorkspaceUrl({ thread: item.thread_id });
      },
    })),
  ];

  useEffect(() => {
    const listener = (event: KeyboardEvent) => {
      if (keybindingMatches(event, keybindings.commandPalette)) {
        if (paletteOpen) {
          event.preventDefault();
          closeOverlay();
          return;
        }
        if (overlayBlocksShortcuts(overlayState)) return;
        event.preventDefault();
        openOverlay("palette");
        return;
      }
      if (overlayBlocksShortcuts(overlayState)) return;
      if (keybindingMatches(event, keybindings.newThread)) {
        event.preventDefault();
        openNewThread();
        return;
      }
      if (keybindingMatches(event, keybindings.searchWorkspace)) {
        event.preventDefault();
        navigate("search");
        return;
      }
      if (keybindingMatches(event, keybindings.openArtifacts)) {
        event.preventDefault();
        navigate("artifacts");
        return;
      }
      if (keybindingMatches(event, keybindings.openPlugins)) {
        event.preventDefault();
        navigate("plugins");
        return;
      }
      if (keybindingMatches(event, keybindings.openBoards)) {
        event.preventDefault();
        navigate("boards");
        return;
      }
      if (keybindingMatches(event, keybindings.openSessionVault)) {
        event.preventDefault();
        navigate("session-vault");
        return;
      }
      if (keybindingMatches(event, keybindings.openSettings)) {
        event.preventDefault();
        openOverlay("settings");
        return;
      }
      if (keybindingMatches(event, keybindings.newBrowserTab)) {
        event.preventDefault();
        void createBrowserTab();
        return;
      }
      if (keybindingMatches(event, keybindings.reviewApproval)) {
        event.preventDefault();
        void reviewFirstPending();
        return;
      }
      if (keybindingMatches(event, keybindings.stopActive)) {
        event.preventDefault();
        void stopActiveTerminal();
        return;
      }
      if (keybindingMatches(event, keybindings.newTerminal)) {
        event.preventDefault();
        openInspector("Terminal");
      }
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, [broker.status, keybindings, navigate, openInspector, project, overlayState, paletteOpen, closeOverlay, openOverlay, openNewThread, reviewFirstPending, stopActiveTerminal, createBrowserTab]);

  const finishSetup = useCallback(async () => {
    await loadCapabilities();
    await setup.finish();
  }, [loadCapabilities, setup.finish]);
  const setupPage = { ...setup, finish: finishSetup };
  const setupVisible = !setup.loading && setup.step !== "done" && !setup.later && activeView === "threads";
  const showReminder = setup.later && setup.step !== "done" && activeView === "threads" && !activeThread;
  const showStar = showsStarBanner({
    dismissed: store.starDismissed,
    step: setup.step,
    later: setup.later,
    firstAnswer,
  });

  return (
    <div className="ide-shell" data-wasm-engine={wasmEngine} data-density={density} style={{ "--ob-toast-left": `${toastLeft}px` } as CSSProperties}>
      <Toaster position="top-left" offset={{ top: 148, left: toastLeft }} mobileOffset={{ top: 132, left: 12, right: 12 }} richColors closeButton />
      <CommandPalette
        open={paletteOpen}
        onOpenChange={(open) => (open ? openOverlay("palette") : closeOverlay())}
        actions={commandActions}
        shortcut=""
      />
      <SettingsModal
        open={settingsModalOpen}
        onClose={closeOverlay}
        broker={broker}
        capabilities={store.capabilities}
        theme={theme}
        themePreference={themePreference}
        onThemeChange={setTheme}
        onPreferencesChange={(next) => useWorkspaceStore.getState().setPreferences(next)}
        onOpenProjectSource={() => openOverlay("project-source")}
        onOpenView={(view) => { closeOverlay(); navigate(view); }}
        onOpenInspector={(tab) => { closeOverlay(); openInspector(tab); }}
        onShowTour={showTourAgain}
      />
      <ProjectSourceSheet
        open={projectSourceOpen}
        onClose={closeOverlay}
        broker={broker}
        onProjectAdded={(added) => {
          setProjectsRevision((n) => n + 1);
          if (added) void openProjectWorkspace(added);
        }}
      />
      <NewThreadModal
        open={newThreadOpen}
        onClose={closeOverlay}
        broker={broker}
        initialProjectId={project ? project.id || project.path : null}
        onProjectsChanged={() => setProjectsRevision((n) => n + 1)}
        onStart={async (chosen, worktree) => {
          setProject(chosen);
          setInspectorWorktreeId(worktree ? worktree.id : "");
          await createThread(chosen, worktree);
        }}
      />
      {setup.loading ? (
        <div className="setup-loading" data-testid="setup-loading">
          <LoadingState>Loading OpenBrowser</LoadingState>
        </div>
      ) : setupVisible ? (
        <SetupPage setup={setupPage} onNavigate={navigate} onStartChat={() => void startFirstChat()} />
      ) : (
        <>
          {showStar ? <StarPrompt broker={broker} onDismiss={() => void dismissStar()} /> : null}
          <header className="topbar">
            <div className="brand">
          <span className="brand-mark" aria-hidden="true"><Activity size={15} strokeWidth={1.75} /></span>
          <div><p className="brand-name">OpenBrowser</p></div>
        </div>
        <div className="topbar-actions">
          {!threadListOpen && (
            <EnvironmentPopover
              broker={broker}
              projectId={project ? project.id || project.path : undefined}
              worktreeId={inspectorWorktreeId || undefined}
              onAddProjectScript={() => openOverlay("settings")}
            />
          )}
          <Button
            className="topbar-toggle"
            variant="ghost"
            size="icon"
            aria-label={threadListOpen ? "Hide thread list" : "Show thread list"}
            title={threadListOpen ? "Hide sidebar" : "Show sidebar"}
            aria-controls="workspace-thread-list"
            aria-expanded={threadListOpen}
            data-testid="toggle-thread-list"
            onClick={() => setThreadListOpen(!threadListOpen)}
          >
            {threadListOpen ? <ChevronLeft size={15} /> : <ChevronRight size={15} />}
          </Button>
          <Button variant="ghost" size="icon" aria-label="Add project source" title="Add project source" data-testid="topbar-add-project" onClick={() => openOverlay("project-source")}>
            <FolderPlus size={15} />
          </Button>
          <Button variant="ghost" size="icon" aria-label="Parity workbench" title="Workers, Notes, Ports" data-testid="topbar-workbench" onClick={() => setWorkbenchOpen((v) => !v)}>
            <Layers size={15} />
          </Button>
          <Button variant="ghost" size="icon" aria-label="Open settings" title="Settings (Ctrl ,)" data-testid="topbar-settings-modal" onClick={() => openOverlay("settings")}>
            <SlidersHorizontal size={15} />
          </Button>
          <Button className="topbar-command" variant="ghost" size="icon" aria-label="Commands" title="Commands (Ctrl K)" onClick={() => dispatchOverlay({ type: "toggle-palette" })}>
            <Command size={15} />
          </Button>
          <Button className="topbar-search" variant="ghost" size="icon" aria-label="Search" title="Search workspace" onClick={() => navigate("search")}>
            <Search size={15} />
          </Button>
          <Button variant="ghost" size="icon" aria-label="Toggle theme" title="Toggle theme" onClick={() => setTheme(nextThemePreference(theme))}>{theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}</Button>
          <Button variant="ghost" size="icon" aria-label={inspectorOpen ? "Hide inspector" : "Show inspector"} title={inspectorOpen ? "Hide inspector" : "Show inspector"} onClick={toggleInspector}><PanelRight size={15} /></Button>
          <Button data-testid="open-side-panel" className="topbar-side-panel" variant="ghost" size="icon" aria-label="Open side panel" title="Open side panel" onClick={openSidePanel}>
            <PanelRight size={15} />
            <span className="sr-only">Open side panel</span>
          </Button>
        </div>
      </header>
      <div
        className={`ide-body ${threadListOpen ? "threads-open" : "threads-closed"} ${inspectorOpen ? "inspector-open" : "inspector-closed"}`}
        style={{ "--ob-thread-width": `${threadListWidth}px`, "--ob-inspector-width": `${inspectorWidth}px` } as CSSProperties}
        data-thread-list={threadListOpen ? "open" : "closed"}
        data-inspector={inspectorOpen ? "open" : "closed"}
      >
        <ActivityRail active={activeView} onChange={navigate} />
        <ThreadList
          broker={broker}
          threads={threads}
          activeThreadId={activeThreadId}
          query={threadQuery}
          onSelect={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }}
          onCreate={openNewThread}
          onSearch={searchThreads}
          onTogglePin={togglePin}
          onDropFile={dropFile}
          approvalThreadIds={approvalThreadIds}
          hidden={!threadListOpen}
          width={threadListWidth}
          onWidthChange={setThreadListWidth}
          loading={threadsLoading}
          error={threadsError}
          onRetry={() => void refreshThreads()}
          capabilities={store.capabilities}
          workerCounts={workerCounts}
          busyAction={threadAction}
        />
        <main className={activeView === "threads" ? "ide-main thread-main" : "ide-main"}>
          <ViewErrorBoundary key={activeView} label={activeView}>
            {activeView === "projects" ? (
              <ProjectsView
                broker={broker}
                revision={projectsRevision}
                onNeedsSetup={needsSetup}
                onSelectProject={(chosen, worktree) => void openProjectWorkspace(chosen, worktree ?? null)}
                onOpenProject={(nextProject, tab, worktree) => {
                  setProject(nextProject);
                  setInspectorWorktreeId(worktree?.id ?? "");
                  openInspector(tab === "files" ? "Files" : tab === "diff" ? "Diff" : "Pull Request");
                }}
              />
            ) : null}
            {activeView === "threads" && showReminder ? <SetupReminder onResume={() => void setup.resume()} /> : null}
            {activeView === "threads" && !showReminder ? <ThreadsView key={activeThreadId ?? "none"} broker={broker} thread={activeThread} onNeedsSetup={needsSetup} onRefresh={refreshThreads} onRunTerminal={() => openInspector("Terminal")} onOpenWorkers={() => openInspector("Subagents")} onOpenBrowser={() => openInspector("Browser")} onRunChange={(run) => setRunState({ status: run.status, runId: run.run_id, usage: usageBreakdown(run.usage) })} orchestratedWorkers={activeThreadWorkers} /> : null}
            {activeView === "bots" ? <BotsView broker={broker} project={project} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} onOpenView={navigate} onOpenExplorer={() => openInspector("Files")} /> : null}
            {activeView === "automations" ? <AutomationsView broker={broker} /> : null}
            {activeView === "connectors" ? <ConnectorsView broker={broker} /> : null}
            {activeView === "artifacts" ? <ArtifactsView broker={broker} /> : null}
            {activeView === "skills" ? <SkillsView broker={broker} /> : null}
            {activeView === "plugins" ? <PluginsView broker={broker} shortcut={formatKeybinding(keybindings.openPlugins)} /> : null}
            {activeView === "boards" ? <BoardsView broker={broker} /> : null}
            {activeView === "imports" ? <ImportsView broker={broker} /> : null}
            {activeView === "session-vault" ? <SessionVaultView broker={broker} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} /> : null}
            {activeView === "search" ? <SearchView broker={broker} query={searchQuery} onQueryChange={updateSearchQuery} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} /> : null}
            {activeView === "notes" ? <NotesView broker={broker} onOpenSettings={() => openOverlay("settings")} /> : null}
            {activeView === "settings" ? <SettingsView broker={broker} theme={theme} themePreference={themePreference} setTheme={setTheme} /> : null}
            {workbenchOpen ? (
              <div style={{ padding: "12px 16px", borderTop: "1px solid var(--border)" }}>
                <ParityWorkbenchPanel broker={broker} />
              </div>
            ) : null}
          </ViewErrorBoundary>
        </main>
        <ViewErrorBoundary label="inspector" resetKey={inspectorTab}>
          <RightInspector broker={broker} tab={inspectorTab} onTabChange={openInspector} onClose={closeInspector} project={project} worktreeId={inspectorWorktreeId || undefined} thread={activeThread} focusRequestId={reviewApprovalId} width={inspectorWidth} onWidthChange={setInspectorWidth} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} onProjectChanged={refreshProject} hidden={!inspectorOpen} />
        </ViewErrorBoundary>
      </div>
      <footer className="statusbar" aria-label="Workspace status">
        <span className="statusbar-host">Host: {store.host?.name ?? "none"}</span>
        <span data-testid="connection-status" data-status={status}>Connection: {status}</span>
        <span className="statusbar-optional">Harness: {store.selection?.harness_id ?? "none"}</span>
        {store.selection?.profile_id ? <span className="statusbar-optional" data-testid="statusbar-profile">Profile: {store.selection.profile_id}</span> : null}
        <span className="statusbar-optional">Model: {store.selection?.model_id ?? "none"}</span>
        <span className="statusbar-optional">Effort: {store.selection?.effort_id ?? "default"}</span>
        <span className="statusbar-optional">Mode: {store.selection?.permission_mode ?? "none"}</span>
        <span className="statusbar-run" data-testid="run-status">Run: {store.terminal ? (store.stop ? "stopped" : "terminal-running") : runState.status}</span>
        <span className="statusbar-usage" data-testid="token-usage">Tokens: {statusTokenLabel(runState.usage)}</span>
        <span className="statusbar-optional">Memory: {store.host ? `${Math.round(store.host.broker_rss_bytes / 1024 / 1024)} MiB` : "unavailable"}</span>
        <span className="statusbar-spacer" aria-hidden="true" />
        <Button variant="ghost" size="sm" onClick={() => void stopActiveTerminal()} loading={stoppingRun} disabled={!store.terminal && (!runState.runId || ["idle", "completed", "failed", "stopped"].includes(runState.status))}>Stop</Button>
        <Button variant="ghost" size="sm" onClick={() => void broker.resume()} loading={status === "connecting" || status === "reconnecting"} disabled={status === "connected" || status === "disconnected"}>Reconnect</Button>
          </footer>
        </>
      )}
      {tourOpen ? <Tour stops={TOUR_STOPS} onDone={finishTour} /> : null}
    </div>
  );
}
