import { Activity, ChevronLeft, ChevronRight, Command, FolderPlus, Layers, Moon, PanelRight, Search, SlidersHorizontal, Sun } from "lucide-react";
import { Component, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ErrorInfo, type ReactNode } from "react";
import { Toaster, toast } from "sonner";
import { App } from "../App";
import { CommandPalette, type CommandAction } from "../components/CommandPalette";
import { Button } from "../components/ui";
import { activeProfileForHarness, BrokerClient, MAX_ATTACHMENT_CONTENT_CHARS, modelsForProfile, openSidePanelForWindow, selectionForProfile, usageTotal, userErrorMessage, type Capabilities, type Selection } from "../lib/protocol";
import { listTabsAndWindows } from "../lib/chrome";
import { createAuditedTab } from "../lib/tab-actions";
import { formatKeybinding, keybindingMatches, resolveKeybindings } from "../lib/keybindings";
import { initWasmCore } from "../lib/wasm-core";
import { clampInspectorWidth, clampThreadSidebarWidth, INSPECTOR_DEFAULT, THREAD_SIDEBAR_DEFAULT, useWorkspaceStore } from "../state/store";
import type { Orchestrator, Project, Thread } from "../lib/workspace-types";
import { workerCountsByThread } from "./OrchestratorPanel";
import { ActivityRail, type ViewId } from "./ActivityRail";
import { ArtifactsView } from "./ArtifactsView";
import { BoardsView } from "./BoardsView";
import { EnvironmentPopover } from "./EnvironmentPopover";
import { NotesView } from "./NotesView";
import { PluginsView } from "./PluginsView";
import { ParityWorkbenchPanel } from "./ParityViews";
import { ProjectSourceSheet } from "./ProjectSourceSheet";
import { SessionVaultView } from "./SessionVaultView";
import { SettingsModal } from "./SettingsModal";
import { ThreadList } from "./ThreadList";
import { INSPECTOR_TABS, RightInspector, type InspectorTab } from "./RightInspector";
import { AutomationsView, ConnectorsView, ImportsView, ProjectsView, SearchView, SettingsView, SkillsView, ThreadsView } from "./Views";

class ViewErrorBoundary extends Component<
  { label: string; children: ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error): { error: Error } {
    return { error };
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

const VIEW_IDS: ViewId[] = ["home", "threads", "projects", "automations", "connectors", "artifacts", "skills", "plugins", "boards", "imports", "session-vault", "search", "notes", "settings"];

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
    view: VIEW_IDS.includes(view as ViewId) ? view as ViewId : "home",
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

export function WorkspaceShell() {
  const brokerRef = useRef<BrokerClient | null>(null);
  if (!brokerRef.current) brokerRef.current = new BrokerClient("workspace");
  const broker = brokerRef.current;
  const store = useWorkspaceStore();
  const [initialUrl] = useState(readWorkspaceUrl);
  const [status, setStatus] = useState(broker.status);
  const [activeView, setActiveView] = useState<ViewId>(initialUrl.view);
  const [threads, setThreads] = useState<Thread[]>([]);
  const [orchestrators, setOrchestrators] = useState<Orchestrator[]>([]);
  const [threadsLoading, setThreadsLoading] = useState(false);
  const [threadsError, setThreadsError] = useState<string | null>(null);
  const [approvalThreadIds, setApprovalThreadIds] = useState<Set<string>>(new Set());
  const [activeThreadId, setActiveThreadId] = useState<string | null>(initialUrl.threadId);
  const [threadListOpen, setThreadListOpen] = useState(true);
  const [threadListWidth, setThreadListWidth] = useState(THREAD_SIDEBAR_DEFAULT);
  const [inspectorWidth, setInspectorWidth] = useState(INSPECTOR_DEFAULT);
  const [inspectorOpen, setInspectorOpen] = useState(initialUrl.inspectorOpen);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>(initialUrl.inspectorTab);
  const [threadQuery, setThreadQuery] = useState(initialUrl.threadQuery);
  const [searchQuery, setSearchQuery] = useState(initialUrl.searchQuery);
  const [restoring, setRestoring] = useState(true);
  const [reviewApprovalId, setReviewApprovalId] = useState<string | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [settingsModalOpen, setSettingsModalOpen] = useState(false);
  const [projectSourceOpen, setProjectSourceOpen] = useState(false);
  const [workbenchOpen, setWorkbenchOpen] = useState(false);
  const [wasmEngine, setWasmEngine] = useState<string>("loading");
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [windowId, setWindowId] = useState<number | undefined>(undefined);
  const [runState, setRunState] = useState<{ status: string; runId?: string; tokens?: number }>({ status: "idle" });

  const activeThread = useMemo(() => threads.find((thread) => thread.thread_id === activeThreadId) ?? null, [threads, activeThreadId]);
  const workerCounts = useMemo(() => workerCountsByThread(orchestrators), [orchestrators]);
  const activeThreadWorkers = activeThreadId ? workerCounts.get(activeThreadId) ?? 0 : 0;
  const preferences = store.preferences;
  const keybindings = useMemo(() => resolveKeybindings(preferences.keybindings), [preferences.keybindings]);
  const density = preferences.density === "compact" ? "compact" : "comfortable";
  const toastLeft = 48 + (threadListOpen ? threadListWidth : 0) + 16;

  const hydrateRunState = useCallback(async () => {
    try {
      const result = await broker.request("run.list", { limit: 1 });
      const latest = (result.runs ?? [])[0] as Record<string, unknown> | undefined;
      if (!latest) return;
      setRunState({
        status: String(latest.status ?? "idle"),
        runId: typeof latest.run_id === "string" ? latest.run_id : undefined,
        tokens: usageTotal(latest.usage as Record<string, unknown> | undefined),
      });
    } catch {
      // Keep the current status when run hydration is unavailable.
    }
  }, [broker]);

  const loadCapabilities = useCallback(async () => {
    try {
      const [capabilities, settings] = await Promise.all([
        broker.request("capabilities.get") as Promise<Capabilities>,
        broker.request("settings.get").catch(() => null),
      ]);
      useWorkspaceStore.getState().setCapabilities(capabilities);
      const prefs = settings?.preferences && typeof settings.preferences === "object"
        ? settings.preferences as Record<string, unknown>
        : useWorkspaceStore.getState().preferences;
      if (settings?.preferences) useWorkspaceStore.getState().setPreferences(prefs);
      if (!useWorkspaceStore.getState().selection && capabilities.harnesses.length) {
        const preferredHarness = capabilities.harnesses.find((harness) => harness.id === prefs.default_harness) ?? capabilities.harnesses[0];
        const preferredProfile = typeof prefs.default_profile === "string"
          ? activeProfileForHarness(preferredHarness, prefs.default_profile)
          : activeProfileForHarness(preferredHarness);
        const base: Selection = selectionForProfile(preferredHarness, preferredProfile?.id);
        const scopedModels = modelsForProfile(preferredHarness, base.profile_id);
        const model = scopedModels.find((item) => item.id === prefs.default_model)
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

  const refreshApprovals = useCallback(async () => {
    try {
      const approvals = await broker.request("approval.list");
      setApprovalThreadIds(new Set((approvals.approvals ?? []).filter((item: any) => !item.decision && item.thread_id).map((item: any) => String(item.thread_id))));
    } catch {
      setApprovalThreadIds(new Set());
    }
  }, [broker]);

  const loadThreads = useCallback(async (query: string) => {
    if (broker.status !== "connected") return;
    setThreadsLoading(true);
    try {
      const result = await broker.request(query.trim() ? "thread.search" : "thread.list", query.trim() ? { query } : {});
      setThreads(Array.isArray(result.threads) ? result.threads : []);
      setThreadsError(null);
      await refreshApprovals();
    } catch (error) {
      setThreadsError(userErrorMessage(error, "Could not load threads"));
    } finally {
      setThreadsLoading(false);
    }
  }, [broker, refreshApprovals]);

  const refreshThreads = useCallback(async () => {
    await loadThreads(threadQuery);
  }, [loadThreads, threadQuery]);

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

  const navigate = useCallback((view: ViewId) => {
    setActiveView(view);
    writeWorkspaceUrl({ view }, true);
  }, []);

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
    if (runState.runId && !["idle", "completed", "failed", "stopped"].includes(runState.status)) {
      try {
        const run = await broker.request("run.stop", { run_id: runState.runId });
        setRunState((current) => ({ ...current, status: run.status, tokens: current.tokens }));
        const receipt = run.receipt ?? {};
        if (receipt.process_group_alive || receipt.leader_alive) toast.error("Run process tree is still alive");
        else toast.success("Run stopped and the process group is gone");
      } catch (error) {
        toast.error(userErrorMessage(error, "Stop failed"));
      }
      return;
    }
    const terminal = useWorkspaceStore.getState().terminal;
    if (!terminal) {
      toast.error("No active run to stop");
      return;
    }
    try {
      const stop = await broker.request("terminal.stop", { terminal_id: terminal.terminal_id });
      useWorkspaceStore.getState().setStop(stop);
      useWorkspaceStore.getState().appendLog(`Stop verified. Process group alive: ${stop.process_group_alive}. Leader alive: ${stop.leader_alive}. Escaped processes alive: ${stop.escaped_processes_alive ?? false}. Ownership: ${stop.ownership ?? "unknown"}`);
      if (stop.process_group_alive || stop.leader_alive) toast.error("Process tree is still alive");
      else toast.success("Terminal stopped and process tree is gone");
    } catch (error) {
      toast.error(userErrorMessage(error, "Stop failed"));
    }
  }, [broker, runState.runId, runState.status]);

  const reviewFirstPending = useCallback(async () => {
    try {
      const result = await broker.request("approval.list");
      const pending = (result.approvals ?? []).find((item: any) => !item.decision);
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

  useEffect(() => {
    void initWasmCore()
      .then((info) => setWasmEngine(info.engine))
      .catch(() => setWasmEngine("unavailable"));
  }, []);

  useEffect(() => {
    const unsubscribe = broker.onStatus((next) => {
      setStatus(next);
      if (next === "connected") {
        void loadCapabilities();
        void hydrateRunState();
        void refreshOrchestrators();
      }
    });
    return unsubscribe;
  }, [broker, hydrateRunState, loadCapabilities]);

  useEffect(() => {
    const unsubscribe = broker.onEvent((event) => {
      if (event.event === "settings.updated" && event.payload && typeof event.payload === "object") {
        useWorkspaceStore.getState().setPreferences(event.payload as Record<string, unknown>);
        return;
      }
      if (event.event === "approval.cancelled") {
        void refreshApprovals();
      }
      if (THREAD_REFRESH_EVENTS.has(event.event)) {
        void refreshThreads();
      }
      if (ORCHESTRATOR_REFRESH_EVENTS.has(event.event)) {
        void refreshOrchestrators();
        void refreshThreads();
      }
      if (event.event === "run.requested" || event.event === "run.started" || event.event === "run.completed" || event.event === "run.failed" || event.event === "run.stopped") {
        setRunState((current) => ({
          status: String(event.payload.status ?? current.status),
          runId: typeof event.payload.run_id === "string" ? event.payload.run_id : current.runId,
          tokens: usageTotal(event.payload.usage as Record<string, unknown> | undefined),
        }));
      } else if (event.event === "run.usage") {
        setRunState((current) => ({
          ...current,
          tokens: usageTotal(event.payload.usage as Record<string, unknown> | undefined),
        }));
      } else if (event.event === "terminal.started") {
        setRunState({ status: "terminal-running" });
      } else if (event.event === "terminal.stopped" || event.event === "terminal.exited") {
        setRunState((current) => current.status.startsWith("terminal") ? { status: "idle" } : current);
      }
    });
    return unsubscribe;
  }, [broker, refreshApprovals, refreshThreads]);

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
    if (status === "connected") void loadThreads(threadQuery);
  }, [loadThreads, status, threadQuery]);

  useEffect(() => {
    void (async () => {
      try {
        const stored = await chrome.storage.local.get(["openbrowser.theme", "openbrowser.threadListOpen", "openbrowser.threadListWidth", "openbrowser.inspectorWidth"]);
        if (stored["openbrowser.theme"] === "light" || stored["openbrowser.theme"] === "dark") setTheme(stored["openbrowser.theme"]);
        else if (window.matchMedia("(prefers-color-scheme: light)").matches) setTheme("light");
        if (typeof stored["openbrowser.threadListOpen"] === "boolean") setThreadListOpen(stored["openbrowser.threadListOpen"]);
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
        }
      } catch {
        // Startup can race an intentional disconnect or reconnect.
      } finally {
        setRestoring(false);
      }
    })();
  }, [broker, loadCapabilities, refreshThreads]);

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
    document.documentElement.dataset.theme = theme;
    void chrome.storage.local.set({ "openbrowser.theme": theme });
  }, [theme]);

  useEffect(() => {
    void chrome.storage.local.set({ "openbrowser.threadListOpen": threadListOpen });
  }, [threadListOpen]);

  useEffect(() => {
    void chrome.storage.local.set({ "openbrowser.threadListWidth": threadListWidth });
  }, [threadListWidth]);

  useEffect(() => {
    void chrome.storage.local.set({ "openbrowser.inspectorWidth": inspectorWidth });
  }, [inspectorWidth]);

  useEffect(() => {
    const restore = () => {
      const next = readWorkspaceUrl();
      setActiveView(next.view);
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

  const createThread = async () => {
    if (broker.status !== "connected") {
      toast.error("Connect the runtime first");
      return;
    }
    const selection = useWorkspaceStore.getState().selection;
    const thread = await broker.request("thread.create", {
      title: "New thread",
      project: project?.path ?? "",
      branch: project?.branch ?? "",
      worktree: project && !project.id && !project.is_default ? project.path : "",
      harness_id: selection?.harness_id ?? "",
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

  const togglePin = async (thread: Thread) => {
    await broker.request("thread.update", { thread_id: thread.thread_id, patch: { pinned: !thread.pinned } });
    await refreshThreads();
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
    { id: "new-thread", label: "New thread", shortcut: formatKeybinding(keybindings.newThread), run: createThread },
    { id: "new-terminal", label: "New terminal request", shortcut: formatKeybinding(keybindings.newTerminal), run: () => navigate("home") },
    { id: "new-browser-tab", label: "New browser tab", shortcut: formatKeybinding(keybindings.newBrowserTab), run: createBrowserTab },
    { id: "approve", label: "Review first pending approval", shortcut: formatKeybinding(keybindings.reviewApproval), run: reviewFirstPending },
    { id: "stop", label: "Stop active terminal", shortcut: formatKeybinding(keybindings.stopActive), run: stopActiveTerminal },
    { id: "home", label: "Go to Home", run: () => navigate("home") },
    { id: "threads", label: "Go to Threads and Tasks", run: () => navigate("threads") },
    { id: "projects", label: "Go to Workspaces and Projects", run: () => navigate("projects") },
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
    { id: "settings", label: "Open settings", shortcut: formatKeybinding(keybindings.openSettings), run: () => setSettingsModalOpen(true) },
    { id: "add-project-source", label: "Add project source", run: () => setProjectSourceOpen(true) },
    { id: "parity-workbench", label: workbenchOpen ? "Hide parity workbench" : "Show parity workbench (Workers, Notes, Ports)", run: () => setWorkbenchOpen((v) => !v) },
    { id: "inspector", label: inspectorOpen ? "Hide inspector" : "Show inspector", run: toggleInspector },
    { id: "threads-panel", label: threadListOpen ? "Hide thread list" : "Show thread list", run: () => setThreadListOpen(!threadListOpen) },
    { id: "theme", label: theme === "dark" ? "Switch to light theme" : "Switch to dark theme", run: () => setTheme(theme === "dark" ? "light" : "dark") },
    { id: "side-panel", label: "Open side panel", run: openSidePanel },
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
      if (settingsModalOpen || projectSourceOpen) return;
      if (keybindingMatches(event, keybindings.newThread)) {
        event.preventDefault();
        void createThread();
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
        setSettingsModalOpen(true);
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
        navigate("home");
      }
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, [broker.status, keybindings, navigate, project, projectSourceOpen, reviewFirstPending, settingsModalOpen, stopActiveTerminal, createBrowserTab]);

  return (
    <div className="ide-shell" data-wasm-engine={wasmEngine} data-density={density} style={{ "--ob-toast-left": `${toastLeft}px` } as CSSProperties}>
      <Toaster position="top-left" offset={{ top: 148, left: toastLeft }} mobileOffset={{ top: 132, left: 12, right: 12 }} richColors closeButton />
      <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} actions={commandActions} shortcut={keybindings.commandPalette} />
      <SettingsModal
        open={settingsModalOpen}
        onClose={() => setSettingsModalOpen(false)}
        broker={broker}
        theme={theme}
        onThemeChange={setTheme}
        onPreferencesChange={(next) => useWorkspaceStore.getState().setPreferences(next)}
        onOpenProjectSource={() => { setSettingsModalOpen(false); setProjectSourceOpen(true); }}
        onOpenView={(view) => { setSettingsModalOpen(false); navigate(view); }}
        onOpenInspector={(tab) => { setSettingsModalOpen(false); openInspector(tab); }}
      />
      <ProjectSourceSheet open={projectSourceOpen} onClose={() => setProjectSourceOpen(false)} broker={broker} />
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true"><Activity size={15} strokeWidth={1.75} /></span>
          <div><p className="brand-name">OpenBrowser</p></div>
        </div>
        <div className="topbar-actions">
          {!threadListOpen && (
            <EnvironmentPopover
              broker={broker}
              onAddProjectScript={() => setSettingsModalOpen(true)}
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
          <Button variant="ghost" size="icon" aria-label="Add project source" title="Add project source" data-testid="topbar-add-project" onClick={() => setProjectSourceOpen(true)}>
            <FolderPlus size={15} />
          </Button>
          <Button variant="ghost" size="icon" aria-label="Parity workbench" title="Workers, Notes, Ports" data-testid="topbar-workbench" onClick={() => setWorkbenchOpen((v) => !v)}>
            <Layers size={15} />
          </Button>
          <Button variant="ghost" size="icon" aria-label="Open settings" title="Settings (Ctrl ,)" data-testid="topbar-settings-modal" onClick={() => setSettingsModalOpen(true)}>
            <SlidersHorizontal size={15} />
          </Button>
          <Button className="topbar-command" variant="ghost" size="icon" aria-label="Commands" title="Commands (Ctrl K)" onClick={() => setPaletteOpen(true)}>
            <Command size={15} />
          </Button>
          <Button className="topbar-search" variant="ghost" size="icon" aria-label="Search" title="Search workspace" onClick={() => navigate("search")}>
            <Search size={15} />
          </Button>
          <Button variant="ghost" size="icon" aria-label="Toggle theme" title="Toggle theme" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}</Button>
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
          threads={threads}
          activeThreadId={activeThreadId}
          query={threadQuery}
          onSelect={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }}
          onCreate={createThread}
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
        />
        <main className={activeView === "threads" ? "ide-main thread-main" : "ide-main"}>
          <ViewErrorBoundary key={activeView} label={activeView}>
            <div className={activeView === "home" ? "view-visible" : "view-hidden"}>
              <App surface="workspace" embedded broker={broker} manageConnection={false} activeThreadId={activeThreadId} restoring={restoring} />
            </div>
            {activeView === "threads" ? <ThreadsView key={activeThreadId ?? "none"} broker={broker} thread={activeThread} onRefresh={refreshThreads} onRunTerminal={() => navigate("home")} onOpenWorkers={() => openInspector("Subagents")} orchestratedWorkers={activeThreadWorkers} /> : null}
            {activeView === "projects" ? <ProjectsView broker={broker} onOpenProject={(nextProject, tab) => { setProject(nextProject); openInspector(tab === "files" ? "Files" : "Diff"); }} /> : null}
            {activeView === "automations" ? <AutomationsView broker={broker} /> : null}
            {activeView === "connectors" ? <ConnectorsView broker={broker} /> : null}
            {activeView === "artifacts" ? <ArtifactsView broker={broker} /> : null}
            {activeView === "skills" ? <SkillsView broker={broker} /> : null}
            {activeView === "plugins" ? <PluginsView broker={broker} shortcut={formatKeybinding(keybindings.openPlugins)} /> : null}
            {activeView === "boards" ? <BoardsView broker={broker} /> : null}
            {activeView === "imports" ? <ImportsView broker={broker} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} onRefreshThreads={refreshThreads} /> : null}
            {activeView === "session-vault" ? <SessionVaultView broker={broker} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} /> : null}
            {activeView === "search" ? <SearchView broker={broker} query={searchQuery} onQueryChange={updateSearchQuery} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} /> : null}
            {activeView === "notes" ? <NotesView broker={broker} onOpenSettings={() => setSettingsModalOpen(true)} /> : null}
            {activeView === "settings" ? <SettingsView broker={broker} theme={theme} setTheme={setTheme} /> : null}
            {workbenchOpen ? (
              <div style={{ padding: "12px 16px", borderTop: "1px solid var(--border)" }}>
                <ParityWorkbenchPanel broker={broker} />
              </div>
            ) : null}
          </ViewErrorBoundary>
        </main>
        <ViewErrorBoundary key={`inspector-${inspectorTab}`} label="inspector">
          <RightInspector broker={broker} tab={inspectorTab} onTabChange={openInspector} onClose={closeInspector} project={project} thread={activeThread} focusRequestId={reviewApprovalId} width={inspectorWidth} onWidthChange={setInspectorWidth} onOpenThread={(threadId) => { setActiveThreadId(threadId); navigate("threads"); writeWorkspaceUrl({ thread: threadId }); }} onProjectChanged={refreshProject} hidden={!inspectorOpen} />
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
        <span className="statusbar-usage" data-testid="token-usage">Tokens: {runState.tokens !== undefined ? runState.tokens : "unavailable"}</span>
        <span className="statusbar-optional">Memory: {store.host ? `${Math.round(store.host.broker_rss_bytes / 1024 / 1024)} MiB` : "unavailable"}</span>
        <span className="statusbar-spacer" aria-hidden="true" />
        <Button variant="ghost" size="sm" onClick={() => void stopActiveTerminal()} disabled={!store.terminal && (!runState.runId || ["idle", "completed", "failed", "stopped"].includes(runState.status))}>Stop</Button>
        <Button variant="ghost" size="sm" onClick={() => void broker.resume()} disabled={status === "connected" || status === "disconnected"}>Reconnect</Button>
      </footer>
    </div>
  );
}
