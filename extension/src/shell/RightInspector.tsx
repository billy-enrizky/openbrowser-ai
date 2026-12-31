import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from "react";
import { Menu } from "@base-ui/react/menu";
import { toast } from "sonner";
import { ArrowLeft, ArrowRight, ArrowUp, Check, ChevronLeft, ChevronRight, CircleAlert, Copy, Ellipsis, FilePlus2, FileText, Focus, Folder, GitBranch, GitCompareArrows, GitPullRequest, Globe, Link2, ListTree, LoaderCircle, type LucideIcon, MessageSquareText, MonitorSmartphone, Navigation, PanelTop, Pencil, Pin, PinOff, Plus, RefreshCw, RotateCw, ScrollText, Search, ShieldCheck, Sparkles, SquareTerminal, Trash2, Users, Volume2, VolumeX, Wrench, X } from "lucide-react";
import { Badge, Button, Card, CardHeader, EmptyState, Field, InlineMeta, Input, LoadingState, Select, ShowMore, Skeleton } from "../components/ui";
import { RichText } from "../components/RichText";
import { isRichText } from "../lib/rich-text";
import { ExternalLink } from "../components/ExternalLink";
import { currentWorkspaceTabId, focusUserTab, isWorkspaceTabUrl, listDebuggerGrants, readUserTab, type BrowserTab } from "../lib/chrome";
import { flushPendingTabAudits, tabAuditOrigin } from "../lib/tab-audit";
import { releaseUserBrowserRequestToken, userBrowserRequestParams } from "../lib/tab-activity";
import {
  closeAuditedTab,
  closeOtherAuditedTabs,
  createAuditedTab,
  discardAuditedTab,
  duplicateAuditedTab,
  groupAuditedTabs,
  moveAuditedTab,
  muteAuditedTab,
  navigateAuditedTab,
  openAuditedAddress,
  pinAuditedTab,
  reloadAuditedTab,
  renameAuditedTab,
} from "../lib/tab-actions";
import { listDecoratedTabs } from "../lib/tab-aliases";
import { tabMentionLabel } from "../lib/tab-mentions";
import { resolveBrowserAddress } from "../lib/browser-address";
import { BrokerError, GIT_NETWORK_TIMEOUT_MS, GITHUB_CLI_TIMEOUT_MS, userErrorMessage, utf8ByteLength, type BrokerClient } from "../lib/protocol";
import { clampInspectorWidth, INSPECTOR_MAX, INSPECTOR_MIN, useWorkspaceStore, type LocalReceipt, type RunSnapshot, type StopReceipt, type TerminalRequest } from "../state/store";
import { shellArgv } from "../lib/shell-command";
import { activeSubagents, isActiveSubagent, mergeSubagent, mergeSubagentList, subagentActionLabel, subagentDuration, subagentStatusLabel, subagentStepLabel, subagentStepStatusVisible } from "../lib/subagents";
import { approvalOutcome, approvalPending, eventLabel, type ApprovalRequest, type HostSession, type Project, type RunSubagent, type Thread, type ThreadMessage, type Worktree } from "../lib/workspace-types";
import { HostsSettings } from "./HostsSettings";
import { OrchestratorPanel } from "./OrchestratorPanel";

export type InspectorTab = "Browser" | "Terminal" | "Files" | "Diff" | "Pull Request" | "Subagents" | "Approvals" | "Logs" | "Devices and Hosts" | "Side Chat";

export const INSPECTOR_TABS: InspectorTab[] = ["Browser", "Terminal", "Files", "Diff", "Pull Request", "Subagents", "Approvals", "Logs", "Devices and Hosts", "Side Chat"];

export const INSPECTOR_TAB_ICONS: Record<InspectorTab, LucideIcon> = {
  Browser: Globe,
  Terminal: SquareTerminal,
  Files: FileText,
  Diff: GitCompareArrows,
  "Pull Request": GitPullRequest,
  Subagents: Users,
  Approvals: ShieldCheck,
  Logs: ScrollText,
  "Devices and Hosts": MonitorSmartphone,
  "Side Chat": MessageSquareText,
};

function inspectorTabId(tab: InspectorTab): string {
  return `inspector-tab-${tab.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
}

export function inspectorTabLabel(tab: InspectorTab): string {
  return tab === "Subagents" ? "Workers" : tab;
}

export function RightInspector({
  broker,
  tab,
  onTabChange,
  onClose,
  project,
  worktreeId,
  thread,
  focusRequestId,
  width,
  onWidthChange,
  onOpenThread,
  onProjectChanged,
  hidden = false,
}: {
  broker: BrokerClient;
  tab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  onClose: () => void;
  project: Project | null;
  worktreeId?: string;
  thread: Thread | null;
  focusRequestId?: string | null;
  width: number;
  onWidthChange: (width: number) => void;
  onOpenThread: (threadId: string) => void;
  onProjectChanged?: () => void;
  hidden?: boolean;
}) {
  const drag = useRef<{ pointerId: number; startX: number; startWidth: number; latest: number } | null>(null);
  const tabRefs = useRef<Partial<Record<InspectorTab, HTMLButtonElement | null>>>({});
  const [labelsExpanded, setLabelsExpanded] = useState(false);
  const moveTab = (event: KeyboardEvent<HTMLDivElement>) => {
    const current = INSPECTOR_TABS.indexOf(tab);
    if (current < 0) return;
    let next = current;
    if (event.key === "ArrowRight") next = (current + 1) % INSPECTOR_TABS.length;
    else if (event.key === "ArrowLeft") next = (current - 1 + INSPECTOR_TABS.length) % INSPECTOR_TABS.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = INSPECTOR_TABS.length - 1;
    else return;
    event.preventDefault();
    const nextTab = INSPECTOR_TABS[next];
    onTabChange(nextTab);
    tabRefs.current[nextTab]?.focus();
  };
  const resizeKey = (event: KeyboardEvent<HTMLDivElement>) => {
    let next: number | null = null;
    const step = event.shiftKey ? 64 : 16;
    if (event.key === "ArrowLeft") next = width + step;
    if (event.key === "ArrowRight") next = width - step;
    if (event.key === "Home") next = INSPECTOR_MIN;
    if (event.key === "End") next = INSPECTOR_MAX;
    if (next === null) return;
    event.preventDefault();
    onWidthChange(clampInspectorWidth(next));
  };
  const startResize = (event: PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { pointerId: event.pointerId, startX: event.clientX, startWidth: width, latest: width };
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
  };
  const moveResize = (event: PointerEvent<HTMLDivElement>) => {
    const active = drag.current;
    if (!active || active.pointerId !== event.pointerId) return;
    const next = clampInspectorWidth(active.startWidth + active.startX - event.clientX);
    active.latest = next;
    const body = event.currentTarget.closest(".ide-body");
    if (body instanceof HTMLElement) body.style.setProperty("--ob-inspector-width", `${next}px`);
  };
  const endResize = (event: PointerEvent<HTMLDivElement>) => {
    const active = drag.current;
    if (!active || active.pointerId !== event.pointerId) return;
    drag.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    document.body.style.cursor = "";
    document.body.style.userSelect = "";
    onWidthChange(active.latest);
  };
  return (
    <aside className="inspector" aria-label="Inspector" hidden={hidden}>
      <div
        className="inspector-resize-seam"
        role="separator"
        aria-label="Resize inspector"
        aria-orientation="vertical"
        aria-valuemin={INSPECTOR_MIN}
        aria-valuemax={INSPECTOR_MAX}
        aria-valuenow={width}
        aria-valuetext={`${width} pixels`}
        tabIndex={0}
        data-testid="inspector-resize"
        onKeyDown={resizeKey}
        onPointerDown={startResize}
        onPointerMove={moveResize}
        onPointerUp={endResize}
        onPointerCancel={endResize}
      />
      <div className={`inspector-tabbar ${labelsExpanded ? "labelled" : "icon-only"}`} data-labels={labelsExpanded ? "expanded" : "collapsed"}>
        <div className="inspector-tabs" role="tablist" aria-label="Inspector tabs" onKeyDown={moveTab}>
          {INSPECTOR_TABS.map((item) => {
            const Icon = INSPECTOR_TAB_ICONS[item];
            const active = tab === item;
            return (
              <button
                key={item}
                ref={(node) => {
                  tabRefs.current[item] = node;
                }}
                type="button"
                id={inspectorTabId(item)}
                role="tab"
                aria-selected={active}
                aria-label={inspectorTabLabel(item)}
                aria-controls="inspector-panel"
                title={inspectorTabLabel(item)}
                data-inspector-tab={item}
                className={active ? "active" : ""}
                tabIndex={active ? 0 : -1}
                onClick={() => onTabChange(item)}
              >
                <Icon size={14} strokeWidth={1.9} aria-hidden="true" />
                <span className="inspector-tab-label">{inspectorTabLabel(item)}</span>
              </button>
            );
          })}
        </div>
        <button
          type="button"
          className="inspector-labels-toggle"
          aria-label={labelsExpanded ? "Collapse inspector labels" : "Expand inspector labels"}
          aria-pressed={labelsExpanded}
          title={labelsExpanded ? "Collapse to icons" : "Expand labels"}
          data-testid="inspector-labels-toggle"
          onClick={() => setLabelsExpanded((value) => !value)}
        >
          {labelsExpanded ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
        </button>
        <button className="inspector-close" aria-label="Close inspector" onClick={onClose}><X size={15} /></button>
      </div>
      <div className="inspector-body" id="inspector-panel" role="tabpanel" aria-labelledby={inspectorTabId(tab)}>
        {tab === "Browser" ? <BrowserPanel broker={broker} /> : null}
        {tab === "Terminal" ? <TerminalPanel broker={broker} thread={thread} /> : null}
        {tab === "Files" ? <FilesPanel broker={broker} project={project} worktreeId={worktreeId} /> : null}
        {tab === "Diff" ? <DiffPanel broker={broker} project={project} initialWorktreeId={worktreeId} onProjectChanged={onProjectChanged} /> : null}
        {tab === "Pull Request" ? <PullRequestPanel broker={broker} project={project} initialWorktreeId={worktreeId} /> : null}
        {tab === "Subagents" ? <SubagentsPanel broker={broker} thread={thread} onOpenThread={onOpenThread} /> : null}
        {tab === "Approvals" ? <ApprovalsPanel broker={broker} focusRequestId={focusRequestId ?? null} /> : null}
        {tab === "Logs" ? <LogsPanel broker={broker} /> : null}
        {tab === "Devices and Hosts" ? <DevicesPanel broker={broker} /> : null}
        {tab === "Side Chat" ? <SideChatPanel broker={broker} thread={thread} /> : null}
      </div>
    </aside>
  );
}

function BrowserPanel({ broker }: { broker: BrokerClient }) {
  const store = useWorkspaceStore();
  const browserAccess = store.preferences.agent_browser_access !== false;
  const autoShowPreview = store.preferences.auto_show_preview !== false;
  const profileLabel = typeof store.preferences.browser_profile === "string" && store.preferences.browser_profile.trim()
    ? store.preferences.browser_profile.trim()
    : "Default";
  const [screenshot, setScreenshot] = useState<string | null>(null);
  const [previewVisible, setPreviewVisible] = useState(true);
  const [screenshotHash, setScreenshotHash] = useState<string | null>(null);
  const [readResult, setReadResult] = useState<{ title: string; url: string } | null>(null);
  const [address, setAddress] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [busyTab, setBusyTab] = useState<{ tabId: number; action: string } | null>(null);
  const [panelBusy, setPanelBusy] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [navigatingId, setNavigatingId] = useState<number | null>(null);
  const [navigateValue, setNavigateValue] = useState("");
  const [workspaceTabId, setWorkspaceTabId] = useState<number | null>(null);

  const refresh = async () => {
    setLoading(true);
    try {
      const [result, attachedIds, currentId] = await Promise.all([
        listDecoratedTabs(useWorkspaceStore.getState().scope),
        listDebuggerGrants(),
        currentWorkspaceTabId(),
      ]);
      useWorkspaceStore.getState().setTabs(result.tabs, result.windows);
      setWorkspaceTabId(currentId);
      if (attachedIds.length > 0) useWorkspaceStore.getState().setDebuggerTabId(attachedIds[0]);
      else useWorkspaceStore.getState().setDebuggerTabId(null);
    } catch {
      // Keep the last tab snapshot while reconnecting.
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (broker.status === "connected") void flushPendingTabAudits(broker).catch(() => undefined);
    void refresh();
  }, [broker.status]);

  useEffect(() => {
    if (typeof chrome === "undefined" || !chrome.tabs) return;
    let timer: number | undefined;
    const schedule = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => void refresh(), 160);
    };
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
      window.clearTimeout(timer);
      for (const [event, listener] of registrations) {
        if (event && typeof event.removeListener === "function") event.removeListener(listener);
      }
    };
  }, [broker.status]);

  const makeTabExecutor = (tab: BrowserTab, action: () => Promise<void>, failure: string) => async () => {
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "menu" });
    try {
      await action();
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, failure));
    } finally {
      setBusyTab(null);
    }
  };

  const createTabAction = async () => {
    setError("");
    setPanelBusy("create");
    try {
      const created = await createAuditedTab(broker);
      useWorkspaceStore.getState().appendBrowserAction({
        action: "create",
        tab_id: created.id ?? null,
        window_id: created.windowId ?? null,
        tab_title: created.title || "New tab",
        alias: null,
        origin: tabAuditOrigin(created.url ?? null),
        in_scope: false,
        requested_by: "user",
        sent_to_model: false,
        at: new Date().toISOString(),
      });
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not create tab"));
    } finally {
      setPanelBusy(null);
    }
  };

  const openAddress = async () => {
    const target = resolveBrowserAddress(address, store.preferences.search_engine);
    if (!target) return;
    setError("");
    setPanelBusy("open");
    try {
      const created = await openAuditedAddress(broker, target.intent, target.url);
      useWorkspaceStore.getState().appendBrowserAction({
        action: "create",
        tab_id: created.id ?? null,
        window_id: created.windowId ?? null,
        tab_title: created.title || "New tab",
        alias: null,
        origin: tabAuditOrigin(created.url ?? target.url),
        in_scope: false,
        requested_by: "user",
        sent_to_model: false,
        at: new Date().toISOString(),
      });
      setAddress("");
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not open address"));
    } finally {
      setPanelBusy(null);
    }
  };

  const groupTabAction = async () => {
    setError("");
    setPanelBusy("group");
    try {
      const grouped = await groupAuditedTabs(broker, useWorkspaceStore.getState().tabs);
      useWorkspaceStore.getState().appendBrowserAction({
        action: "group",
        tab_id: null,
        window_id: null,
        tab_title: `${grouped.length} scoped ${grouped.length === 1 ? "group" : "groups"}`,
        alias: null,
        origin: null,
        in_scope: true,
        requested_by: "user",
        sent_to_model: false,
        at: new Date().toISOString(),
      });
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not group tabs"));
    } finally {
      setPanelBusy(null);
    }
  };

  const closeTabAction = async (tab: BrowserTab) => {
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "close" });
    try {
      const result = await closeAuditedTab(broker, tab, `Close tab ${tab.tab_id}?`);
      if (result.closed) {
        useWorkspaceStore.getState().appendBrowserAction({
          action: "close",
          tab_id: tab.tab_id,
          window_id: tab.window_id,
          tab_title: tab.alias || tab.title,
          alias: tab.alias ?? null,
          origin: tab.scope_grant?.origin ?? tabAuditOrigin(tab.url),
          in_scope: tab.in_scope,
          requested_by: "user",
          sent_to_model: false,
          at: new Date().toISOString(),
        });
        await refresh();
      }
    } catch (err) {
      setError(userErrorMessage(err, "Could not close tab"));
    } finally {
      setBusyTab(null);
    }
  };

  const closeOtherTabsAction = async () => {
    setError("");
    setPanelBusy("close-others");
    try {
      const protectedIds = [
        ...(workspaceTabId === null ? [] : [workspaceTabId]),
        ...useWorkspaceStore.getState().tabs.filter((tab) => isWorkspaceTabUrl(tab.url)).map((tab) => tab.tab_id),
      ];
      const result = await closeOtherAuditedTabs(broker, useWorkspaceStore.getState().tabs, protectedIds);
      if (result.closed > 0) {
        useWorkspaceStore.getState().appendBrowserAction({
          action: "close",
          tab_id: null,
          window_id: null,
          tab_title: `${result.closed} other ${result.closed === 1 ? "tab" : "tabs"}`,
          alias: null,
          origin: null,
          requested_by: "user",
          sent_to_model: false,
          at: new Date().toISOString(),
        });
        toast.success(`Closed ${result.closed} ${result.closed === 1 ? "tab" : "tabs"}. The workspace tab stayed open.`);
        await refresh();
      }
    } catch (err) {
      setError(userErrorMessage(err, "Could not close other tabs"));
    } finally {
      setPanelBusy(null);
    }
  };

  const retryAudit = async () => {
    setError("");
    setPanelBusy("retry-audit");
    try {
      const result = await flushPendingTabAudits(broker);
      if (result.pending > 0) setError(`${result.pending} tab audit${result.pending === 1 ? "" : "s"} still pending.`);
    } catch (err) {
      setError(userErrorMessage(err, "Could not flush tab audits"));
    } finally {
      setPanelBusy(null);
    }
  };

  const toggleScope = async (tab: BrowserTab) => {
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "scope" });
    try {
      await useWorkspaceStore.getState().toggleScope(tab);
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not update tab scope"));
    } finally {
      setBusyTab(null);
    }
  };

  const focusTabAction = async (tab: BrowserTab) => {
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "focus" });
    try {
      await focusUserTab(tab);
      useWorkspaceStore.getState().appendBrowserAction({
        action: "focus",
        tab_id: tab.tab_id,
        window_id: tab.window_id,
        tab_title: tab.alias || tab.title,
        alias: tab.alias ?? null,
        origin: tab.scope_grant?.origin ?? tabAuditOrigin(tab.url),
        in_scope: tab.in_scope,
        requested_by: "user",
        sent_to_model: false,
        at: new Date().toISOString(),
      });
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not focus tab"));
    } finally {
      setBusyTab(null);
    }
  };

  const readTabMetadataAction = async (tab: BrowserTab) => {
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "read" });
    try {
      const result = await readUserTab(tab);
      setReadResult({ title: result.title, url: result.url });
      useWorkspaceStore.getState().appendBrowserAction({
        action: "read",
        tab_id: result.tab_id,
        window_id: result.window_id,
        tab_title: result.title || tab.alias || tab.title,
        alias: tab.alias ?? null,
        origin: tabAuditOrigin(result.url) ?? tab.scope_grant?.origin ?? tabAuditOrigin(tab.url),
        in_scope: tab.in_scope,
        requested_by: "user",
        sent_to_model: false,
        at: new Date().toISOString(),
      });
    } catch (err) {
      setError(userErrorMessage(err, "Could not read tab metadata"));
    } finally {
      setBusyTab(null);
    }
  };

  const captureTabAction = async (tab: BrowserTab) => {
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "capture" });
    useWorkspaceStore.getState().setDebuggerTabId(tab.tab_id);
    const request = userBrowserRequestParams({ tab_id: tab.tab_id, window_id: tab.window_id });
    try {
      const result = await broker.request("browser.tab.screenshot", request);
      setScreenshot(`data:${result.mime};base64,${result.base64}`);
      setPreviewVisible(autoShowPreview);
      setScreenshotHash(typeof result.sha256 === "string" ? result.sha256 : null);
      useWorkspaceStore.getState().appendBrowserAction({
        action: "screenshot",
        tab_id: tab.tab_id,
        window_id: tab.window_id,
        tab_title: tab.alias || tab.title,
        alias: tab.alias ?? null,
        origin: tab.scope_grant?.origin ?? tabAuditOrigin(tab.url),
        in_scope: tab.in_scope,
        requested_by: "user",
        sha256: typeof result.sha256 === "string" ? result.sha256 : null,
        sent_to_model: false,
        at: new Date().toISOString(),
      });
    } catch (err) {
      setError(userErrorMessage(err, "Browser capture failed"));
    } finally {
      releaseUserBrowserRequestToken(request);
      useWorkspaceStore.getState().setDebuggerTabId(null);
      setBusyTab(null);
    }
  };

  const renameTabAction = async (tab: BrowserTab) => {
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "rename" });
    try {
      const trimmed = renameValue.trim();
      await renameAuditedTab(broker, tab, renameValue);
      useWorkspaceStore.getState().appendBrowserAction({
        action: "rename",
        tab_id: tab.tab_id,
        window_id: tab.window_id,
        tab_title: tab.title,
        alias: trimmed || null,
        origin: tab.scope_grant?.origin ?? tabAuditOrigin(tab.url),
        in_scope: tab.in_scope,
        requested_by: "user",
        sent_to_model: false,
        at: new Date().toISOString(),
      });
      setRenamingId(null);
      setRenameValue("");
      await refresh();
      toast.success(trimmed ? "Workspace label saved" : "Workspace label cleared");
    } catch (err) {
      setError(userErrorMessage(err, "Could not rename tab"));
    } finally {
      setBusyTab(null);
    }
  };

  const navigateTabAction = async (tab: BrowserTab) => {
    const target = resolveBrowserAddress(navigateValue, store.preferences.search_engine);
    if (!target) return;
    setError("");
    setBusyTab({ tabId: tab.tab_id, action: "navigate" });
    try {
      const updated = await navigateAuditedTab(broker, tab, target.url);
      useWorkspaceStore.getState().appendBrowserAction({
        action: "navigate",
        tab_id: updated.id ?? tab.tab_id,
        window_id: updated.windowId ?? tab.window_id,
        tab_title: updated.title || tab.alias || tab.title,
        alias: tab.alias ?? null,
        origin: tabAuditOrigin(updated.url ?? target.url),
        in_scope: tab.in_scope,
        requested_by: "user",
        sent_to_model: false,
        at: new Date().toISOString(),
      });
      setNavigatingId(null);
      setNavigateValue("");
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not navigate tab"));
    } finally {
      setBusyTab(null);
    }
  };

  const windowOrder = useMemo(() => {
    const ids: number[] = [];
    const seen = new Set<number>();
    for (const window of store.windows) {
      if (!seen.has(window.window_id)) {
        seen.add(window.window_id);
        ids.push(window.window_id);
      }
    }
    for (const tab of store.tabs) {
      if (!seen.has(tab.window_id)) {
        seen.add(tab.window_id);
        ids.push(tab.window_id);
      }
    }
    return ids;
  }, [store.tabs, store.windows]);

  return (
    <div className="inspector-stack browser-panel">
      <form
        className="browser-address"
        data-testid="browser-address-form"
        onSubmit={(event) => {
          event.preventDefault();
          void openAddress();
        }}
      >
        <Input
          data-testid="browser-open-input"
          aria-label="Open URL or search"
          placeholder="Search or enter a URL"
          value={address}
          onChange={(event) => setAddress(event.target.value)}
        />
        <Button
          data-testid="browser-open-submit"
          size="sm"
          variant="secondary"
          type="submit"
          loading={panelBusy === "open"}
          disabled={!address.trim()}
        >
          Open
        </Button>
      </form>
      <div className="inspector-actions">
        <Button data-testid="inspector-create-tab" size="sm" variant="secondary" loading={panelBusy === "create"} onClick={() => void createTabAction()}>New tab</Button>
        <Button data-testid="inspector-group-tabs" size="sm" variant="secondary" loading={panelBusy === "group"} onClick={() => void groupTabAction()}>Group scope</Button>
        <Button size="sm" variant="secondary" loading={loading} onClick={() => void refresh()}><RefreshCw size={14} /> Refresh</Button>
        <Button data-testid="inspector-close-other-tabs" size="sm" variant="ghost" loading={panelBusy === "close-others"} onClick={() => void closeOtherTabsAction()}>
          <Trash2 size={14} /> Close other tabs
        </Button>
        {store.pendingTabAuditCount > 0 ? (
          <Button data-testid="inspector-retry-tab-audit" size="sm" variant="ghost" loading={panelBusy === "retry-audit"} onClick={() => void retryAudit()}>
            Retry audit ({store.pendingTabAuditCount})
          </Button>
        ) : null}
        {store.debuggerTabId !== null ? <Badge tone="warning">Debugger attached to tab {store.debuggerTabId}</Badge> : null}
      </div>
      {error ? <p className="error-text" role="alert">{error}</p> : null}
      <p className="muted" data-testid="browser-profile-label">Chrome profile: {profileLabel}. Every tab and window in this profile is listed. Mentioned tabs are read for that message; screenshots and agent browser actions still require an explicit scope grant.</p>
      {!browserAccess ? <p className="muted" data-testid="browser-access-disabled">Agent browser access is disabled in Settings. Direct tab management and metadata stay available.</p> : null}
      {store.tabs.length > 0 ? (
        <p className="muted browser-summary" data-testid="browser-tab-summary">
          {store.tabs.length} {store.tabs.length === 1 ? "tab" : "tabs"} across {windowOrder.length} {windowOrder.length === 1 ? "window" : "windows"} / {store.tabs.filter((tab) => tab.in_scope).length} in scope
        </p>
      ) : null}
      {loading && store.tabs.length === 0 ? <Skeleton rows={4} label="Loading browser tabs" /> : null}
      {!loading && store.tabs.length === 0 ? <EmptyState title="No tabs" /> : null}
      {windowOrder.map((windowId) => {
        const windowTabs = store.tabs.filter((tab) => tab.window_id === windowId);
        if (windowTabs.length === 0) return null;
        const windowInfo = store.windows.find((item) => item.window_id === windowId);
        return (
          <section className="browser-window-group" key={windowId} aria-label={`Window ${windowId}`} data-testid={`browser-window-${windowId}`}>
            <div className="browser-window-heading">
              <strong>Window {windowId}</strong>
              {windowInfo?.focused ? <span className="browser-tab-badge browser-tab-badge-focus">Focused</span> : null}
              {windowInfo?.type && windowInfo.type !== "normal" ? <span className="browser-tab-badge">{windowInfo.type}</span> : null}
              <span>{windowTabs.length} {windowTabs.length === 1 ? "tab" : "tabs"}</span>
            </div>
            {windowTabs.map((tab) => {
              const workspaceTab = isWorkspaceTabUrl(tab.url) || tab.tab_id === workspaceTabId;
              const label = tabMentionLabel(tab);
              const busy = busyTab?.tabId === tab.tab_id;
              const busyAction = busy ? busyTab?.action ?? null : null;
              const canMoveLeft = tab.index > 0;
              return (
                <article key={tab.tab_id} className="inspector-row browser-tab-card" data-testid={`inspector-tab-${tab.tab_id}`} data-workspace-tab={workspaceTab ? "true" : "false"}>
                  <div className="browser-tab-main">
                    <div className="browser-tab-copy">
                      <div className="browser-tab-title-row">
                        <p className="browser-tab-title">
                          {label}
                          {busy ? <span className="spinner" aria-hidden="true" /> : null}
                        </p>
                        {workspaceTab ? <span className="browser-tab-badge browser-tab-badge-workspace">Workspace</span> : null}
                        {tab.active ? <span className="browser-tab-badge browser-tab-badge-focus">Active</span> : null}
                        {tab.in_scope ? <span className="browser-tab-badge browser-tab-badge-scope">In scope</span> : null}
                        {tab.pinned ? <span className="browser-tab-badge">Pinned</span> : null}
                        {tab.muted ? <span className="browser-tab-badge">Muted</span> : null}
                        {tab.discarded ? <span className="browser-tab-badge">Discarded</span> : null}
                        {tab.group_id >= 0 ? <span className="browser-tab-badge">Group {tab.group_id}</span> : null}
                      </div>
                      {tab.alias ? <p className="muted browser-tab-native-title">Chrome title: {tab.title}</p> : null}
                      <p className="muted browser-tab-url">{tab.url || "No URL"}</p>
                      <p className="browser-tab-meta">Tab {tab.tab_id} / index {tab.index} / {tab.status || "unknown"}</p>
                    </div>
                    <div className="browser-tab-actions">
                      <Button
                        data-testid={`inspector-scope-${tab.tab_id}`}
                        size="sm"
                        variant="secondary"
                        loading={busyAction === "scope"}
                        disabled={busy}
                        onClick={() => void toggleScope(tab)}
                      >
                        {tab.in_scope ? "Exclude" : "Include"}
                      </Button>
                      <Button
                        data-testid={`inspector-focus-${tab.tab_id}`}
                        size="sm"
                        variant="ghost"
                        loading={busyAction === "focus"}
                        disabled={busy}
                        onClick={() => void focusTabAction(tab)}
                      >
                        <Focus size={13} /> Focus
                      </Button>
                      <Button
                        data-testid={`inspector-read-${tab.tab_id}`}
                        size="sm"
                        variant="ghost"
                        loading={busyAction === "read"}
                        disabled={busy}
                        onClick={() => void readTabMetadataAction(tab)}
                      >
                        Read
                      </Button>
                      <Button
                        data-testid={`inspector-capture-${tab.tab_id}`}
                        size="sm"
                        variant="ghost"
                        loading={busyAction === "capture"}
                        disabled={busy || !tab.in_scope || !browserAccess}
                        title={!tab.in_scope ? "Include this tab in scope before capturing it" : undefined}
                        onClick={() => void captureTabAction(tab)}
                      >
                        Capture
                      </Button>
                      <Menu.Root>
                        <Menu.Trigger
                          type="button"
                          className="button button-ghost button-sm browser-tab-menu-trigger"
                          aria-label={`More actions for ${label}`}
                          title="More tab actions"
                          data-testid={`inspector-menu-${tab.tab_id}`}
                          disabled={busy}
                        >
                          <Ellipsis size={14} />
                        </Menu.Trigger>
                        <Menu.Portal>
                          <Menu.Positioner sideOffset={6} align="end" className="worktree-menu-positioner">
                            <Menu.Popup className="worktree-menu" data-testid={`inspector-menu-popup-${tab.tab_id}`} aria-label="More tab actions">
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-rename-${tab.tab_id}`}
                                onClick={() => {
                                  setRenamingId(tab.tab_id);
                                  setRenameValue(tab.alias ?? "");
                                  setNavigatingId(null);
                                }}
                              >
                                <Pencil size={14} /> Rename workspace label
                              </Menu.Item>
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-navigate-${tab.tab_id}`}
                                disabled={workspaceTab}
                                onClick={() => {
                                  setNavigatingId(tab.tab_id);
                                  setNavigateValue("");
                                  setRenamingId(null);
                                }}
                              >
                                <Navigation size={14} /> Navigate this tab
                              </Menu.Item>
                              <Menu.Separator className="worktree-menu__separator" />
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-pin-${tab.tab_id}`}
                                onClick={() => void makeTabExecutor(tab, () => pinAuditedTab(broker, tab, !tab.pinned), "Could not update pin")()}
                              >
                                {tab.pinned ? <PinOff size={14} /> : <Pin size={14} />} {tab.pinned ? "Unpin tab" : "Pin tab"}
                              </Menu.Item>
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-mute-${tab.tab_id}`}
                                onClick={() => void makeTabExecutor(tab, () => muteAuditedTab(broker, tab, !tab.muted), "Could not update mute")()}
                              >
                                {tab.muted ? <Volume2 size={14} /> : <VolumeX size={14} />} {tab.muted ? "Unmute tab" : "Mute tab"}
                              </Menu.Item>
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-reload-${tab.tab_id}`}
                                onClick={() => void makeTabExecutor(tab, () => reloadAuditedTab(broker, tab), "Could not reload tab")()}
                              >
                                <RotateCw size={14} /> Reload tab
                              </Menu.Item>
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-duplicate-${tab.tab_id}`}
                                onClick={() => void makeTabExecutor(tab, async () => { await duplicateAuditedTab(broker, tab); }, "Could not duplicate tab")()}
                              >
                                <Copy size={14} /> Duplicate tab
                              </Menu.Item>
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-move-left-${tab.tab_id}`}
                                disabled={!canMoveLeft}
                                onClick={() => void makeTabExecutor(tab, () => moveAuditedTab(broker, tab, Math.max(0, tab.index - 1)), "Could not move tab")()}
                              >
                                <ArrowLeft size={14} /> Move tab left
                              </Menu.Item>
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-move-right-${tab.tab_id}`}
                                onClick={() => void makeTabExecutor(tab, () => moveAuditedTab(broker, tab, tab.index + 1), "Could not move tab")()}
                              >
                                <ArrowRight size={14} /> Move tab right
                              </Menu.Item>
                              <Menu.Separator className="worktree-menu__separator" />
                              <Menu.Item
                                className="worktree-menu__item"
                                data-testid={`inspector-discard-${tab.tab_id}`}
                                disabled={tab.active || tab.discarded || workspaceTab}
                                onClick={() => void makeTabExecutor(tab, () => discardAuditedTab(broker, tab), "Could not discard tab")()}
                              >
                                <PanelTop size={14} /> Discard tab
                              </Menu.Item>
                            </Menu.Popup>
                          </Menu.Positioner>
                        </Menu.Portal>
                      </Menu.Root>
                      <Button
                        data-testid={`inspector-close-${tab.tab_id}`}
                        size="sm"
                        variant="ghost"
                        className="browser-tab-close"
                        loading={busyAction === "close"}
                        disabled={busy || workspaceTab}
                        title={workspaceTab ? "The OpenBrowser workspace tab stays open" : undefined}
                        onClick={() => void closeTabAction(tab)}
                      >
                        Close
                      </Button>
                    </div>
                  </div>
                  {renamingId === tab.tab_id ? (
                    <form
                      className="browser-inline-form"
                      data-testid={`inspector-rename-form-${tab.tab_id}`}
                      onSubmit={(event) => {
                        event.preventDefault();
                        void renameTabAction(tab);
                      }}
                    >
                      <Input
                        data-testid={`inspector-rename-input-${tab.tab_id}`}
                        aria-label={`Rename workspace label for ${label}`}
                        placeholder="Workspace label (leave empty to clear)"
                        maxLength={80}
                        value={renameValue}
                        onChange={(event) => setRenameValue(event.target.value)}
                        autoFocus
                      />
                      <Button data-testid={`inspector-rename-save-${tab.tab_id}`} size="sm" variant="primary" type="submit" loading={busyAction === "rename"}>Save</Button>
                      <Button data-testid={`inspector-rename-cancel-${tab.tab_id}`} size="sm" variant="ghost" type="button" onClick={() => { setRenamingId(null); setRenameValue(""); }}>Cancel</Button>
                      <p className="browser-inline-note">Saved only in this workspace. Chrome does not allow extensions to change the native tab-strip title.</p>
                    </form>
                  ) : null}
                  {navigatingId === tab.tab_id ? (
                    <form
                      className="browser-inline-form"
                      data-testid={`inspector-navigate-form-${tab.tab_id}`}
                      onSubmit={(event) => {
                        event.preventDefault();
                        void navigateTabAction(tab);
                      }}
                    >
                      <Input
                        data-testid={`inspector-navigate-input-${tab.tab_id}`}
                        aria-label={`Navigate tab ${tab.tab_id}`}
                        placeholder="Search or enter an HTTP or HTTPS address"
                        value={navigateValue}
                        onChange={(event) => setNavigateValue(event.target.value)}
                        autoFocus
                      />
                      <Button data-testid={`inspector-navigate-submit-${tab.tab_id}`} size="sm" variant="primary" type="submit" disabled={!navigateValue.trim()} loading={busyAction === "navigate"}>Go</Button>
                      <Button data-testid={`inspector-navigate-cancel-${tab.tab_id}`} size="sm" variant="ghost" type="button" onClick={() => { setNavigatingId(null); setNavigateValue(""); }}>Cancel</Button>
                    </form>
                  ) : null}
                </article>
              );
            })}
          </section>
        );
      })}
      {readResult ? <div className="read-result" data-testid="inspector-read-result"><p>{readResult.title}</p><p className="tab-url">{readResult.url}</p></div> : null}
      {screenshot && previewVisible ? <img className="inspector-screenshot" src={screenshot} data-sha256={screenshotHash ?? ""} alt="Authorized tab capture" /> : null}
      {screenshot && !previewVisible ? <Button data-testid="browser-show-preview" size="sm" variant="secondary" onClick={() => setPreviewVisible(true)}>Show preview</Button> : null}
      <p className="data-flow">Page text stays in this browser until you send a message that mentions a tab with @tab:. Then, while agent browser access is on, a bounded snapshot of the mentioned tab's title, origin, and visible text crosses the authenticated loopback broker to the selected local harness for that run only, is redacted for known secret patterns, and is not saved in broker run records. Mention reads cover only that message; workspace scope, screenshots, and agent browser actions still require an explicit grant. Screenshots are captured locally, cross the authenticated loopback broker only for this workspace, and are not persisted in broker records or sent to models. Attachments are thread notes and are not sent to local harness runs.</p>
    </div>
  );
}

const DATA_FLOW_NOTICE =
  "Page text stays in this browser until you send a message that mentions a tab with @tab:. Then, while agent browser access is on, a bounded snapshot of the mentioned tab's title, origin, and visible text crosses the authenticated loopback broker to the selected local harness for that run only, is redacted for known secret patterns, and is not saved in broker run records. Mention reads cover only that message; workspace scope, screenshots, and agent browser actions still require an explicit grant. Screenshots are captured locally, cross the authenticated loopback broker only for this workspace, and are not persisted in broker records or sent to models. Attachments are thread notes and are not sent to local harness runs.";

async function sha256Hex(value: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

const TERMINAL_PANE_MIN = 0.2;
const TERMINAL_PANE_MAX = 0.8;
const TERMINAL_PANE_NARROW_WIDTH = 320;
const TERMINAL_PANE_STORAGE_KEY = "openbrowser.terminalPanes";

function clampTerminalPaneRatio(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Math.min(TERMINAL_PANE_MAX, Math.max(TERMINAL_PANE_MIN, Math.round(value * 100) / 100));
}

export function TerminalPanel({ broker, thread }: { broker: BrokerClient; thread: Thread | null }) {
  const store = useWorkspaceStore();
  const [terminals, setTerminals] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [limit, setLimit] = useState(5);
  const [command, setCommand] = useState("echo openbrowser-broker-ok; sleep 30");
  const [cwd, setCwd] = useState("");
  const [timeoutSeconds, setTimeoutSeconds] = useState(60);
  const [busy, setBusy] = useState<null | "request" | "approval" | "stop" | "receipt">(null);
  const [error, setError] = useState<{ scope: "list" | "action"; message: string } | null>(null);
  const [stoppingId, setStoppingId] = useState<string | null>(null);
  const [receiptHash, setReceiptHash] = useState<string | null>(null);
  const [split, setSplit] = useState(false);
  const [orientation, setOrientation] = useState<"rows" | "columns">("rows");
  const [ratio, setRatio] = useState(0.5);
  const [activePane, setActivePane] = useState<0 | 1>(0);
  const [paneTerminals, setPaneTerminals] = useState<Array<string | null>>([null, null]);
  const [paneWidth, setPaneWidth] = useState(0);
  const [panePrefsLoaded, setPanePrefsLoaded] = useState(false);
  const panesRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<{ rect: DOMRect } | null>(null);
  const lastRunTerminal = useRef<string | null>(null);
  const effectiveCwd = cwd.trim() || store.host?.default_cwd || "";

  const load = async () => {
    setLoading(true);
    try {
      const result = await broker.request("terminal.list");
      const loaded = Array.isArray(result.terminals) ? result.terminals : [];
      setTerminals(loaded);
      for (const terminal of loaded) {
        if (typeof terminal.output === "string" && terminal.output
          && useWorkspaceStore.getState().terminalOutputs[terminal.terminal_id] === undefined) {
          useWorkspaceStore.getState().appendTerminalOutput(String(terminal.terminal_id), terminal.output);
        }
      }
      setError((current) => (current?.scope === "list" ? null : current));
    } catch (caught) {
      setError({ scope: "list", message: userErrorMessage(caught, "Could not load terminals.") });
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    const unsubscribe = broker.onEvent((event) => {
      if ((event.event.startsWith("terminal.") && event.event !== "terminal.output") || event.event === "automation.fired") void load();
    });
    return unsubscribe;
  }, [broker.status, store.terminal?.terminal_id]);

  useEffect(() => {
    if (typeof chrome === "undefined" || !chrome.storage?.local) {
      setPanePrefsLoaded(true);
      return;
    }
    let cancelled = false;
    void chrome.storage.local.get([TERMINAL_PANE_STORAGE_KEY]).then((stored) => {
      if (cancelled) return;
      const prefs = stored[TERMINAL_PANE_STORAGE_KEY] as { split?: unknown; orientation?: unknown; ratio?: unknown } | undefined;
      if (prefs && typeof prefs === "object") {
        if (typeof prefs.split === "boolean") setSplit(prefs.split);
        if (prefs.orientation === "rows" || prefs.orientation === "columns") setOrientation(prefs.orientation);
        if (typeof prefs.ratio === "number") setRatio(clampTerminalPaneRatio(prefs.ratio));
      }
      setPanePrefsLoaded(true);
    }).catch(() => {
      if (!cancelled) setPanePrefsLoaded(true);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!panePrefsLoaded) return;
    if (typeof chrome === "undefined" || !chrome.storage?.local) return;
    void chrome.storage.local.set({ [TERMINAL_PANE_STORAGE_KEY]: { split, orientation, ratio } });
  }, [panePrefsLoaded, split, orientation, ratio]);

  useEffect(() => {
    const element = panesRef.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) setPaneWidth(entry.contentRect.width);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [split]);

  useEffect(() => {
    setPaneTerminals((current) => {
      const ids = terminals.map((terminal) => String(terminal.terminal_id));
      const activeId = store.terminal?.terminal_id ?? null;
      const next: Array<string | null> = [...current];
      if (!next[0]) next[0] = activeId ?? ids[ids.length - 1] ?? null;
      if (split && !next[1]) {
        next[1] = [activeId, ...[...ids].reverse()].find((id) => id && id !== next[0]) ?? null;
      }
      return next[0] === current[0] && next[1] === current[1] ? current : next;
    });
  }, [terminals, split, store.terminal?.terminal_id]);

  useEffect(() => {
    const activeId = store.terminal?.terminal_id ?? null;
    if (!activeId) {
      lastRunTerminal.current = null;
      return;
    }
    if (activeId === lastRunTerminal.current) return;
    lastRunTerminal.current = activeId;
    setPaneTerminals((current) => {
      const next: Array<string | null> = [...current];
      next[activePane] = activeId;
      return next;
    });
  }, [store.terminal?.terminal_id, activePane]);

  const requestTerminal = async () => {
    if (!store.selection) {
      const message = "Choose a harness and model first";
      setError({ scope: "action", message });
      toast.error(message);
      return;
    }
    const trimmed = command.trim();
    if (!trimmed) {
      const message = "Enter a command";
      setError({ scope: "action", message });
      toast.error(message);
      return;
    }
    setBusy("request");
    try {
      const request: TerminalRequest = await broker.request("terminal.request", {
        argv: shellArgv(store.host?.platform, trimmed),
        cwd: effectiveCwd,
        env_keys: [],
        provenance: { kind: "user", surface: "terminal-inspector" },
        timeout_seconds: timeoutSeconds,
        ...store.selection,
        thread_id: thread?.thread_id,
      });
      useWorkspaceStore.getState().setStop(null);
      useWorkspaceStore.getState().setTerminal(null);
      useWorkspaceStore.getState().clearBrowserActions();
      useWorkspaceStore.getState().setTerminalRequest(request);
      useWorkspaceStore.getState().appendLog(`Approval requested for ${request.argv.join(" ")}`);
      setError(null);
    } catch (caught) {
      const message = userErrorMessage(caught, "Terminal request failed");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const decideTerminal = async (decision: "approved" | "declined") => {
    const pending = useWorkspaceStore.getState().terminalRequest;
    if (!pending) return;
    setBusy("approval");
    try {
      await broker.request("approval.decide", {
        request_id: pending.request_id,
        command_hash: pending.command_hash,
        decision,
      });
      useWorkspaceStore.getState().appendLog(`Approval ${decision}`);
      if (decision === "approved") {
        const terminal = await broker.request("terminal.start", { request_id: pending.request_id });
        useWorkspaceStore.getState().setTerminal(terminal);
        setPaneTerminals((current) => {
          const next: Array<string | null> = [...current];
          next[activePane] = terminal.terminal_id;
          return next;
        });
        useWorkspaceStore.getState().appendLog(`Terminal started with process ${terminal.pid}`);
      } else {
        useWorkspaceStore.getState().setTerminalRequest(null);
      }
      setError(null);
    } catch (caught) {
      const message = userErrorMessage(caught, "Approval failed");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const stopRun = async () => {
    const terminal = useWorkspaceStore.getState().terminal;
    if (!terminal) return;
    setBusy("stop");
    try {
      const stop: StopReceipt = await broker.request("terminal.stop", { terminal_id: terminal.terminal_id });
      useWorkspaceStore.getState().setStop(stop);
      useWorkspaceStore.getState().appendLog(`Stop verified. Process group alive: ${stop.process_group_alive}. Leader alive: ${stop.leader_alive}. Escaped processes alive: ${stop.escaped_processes_alive ?? false}. Ownership: ${stop.ownership ?? "unknown"}`);
      if (stop.process_group_alive || stop.leader_alive) toast.error("Process tree is still alive");
      else toast.success("Terminal stopped and process tree is gone");
      setError(null);
    } catch (caught) {
      const message = userErrorMessage(caught, "Stop failed");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const stopRow = async (terminal: any) => {
    setStoppingId(terminal.terminal_id);
    try {
      await broker.request("terminal.stop", { terminal_id: terminal.terminal_id });
      setError(null);
      await load();
    } catch (caught) {
      setError({ scope: "action", message: userErrorMessage(caught, "Stop failed") });
    } finally {
      setStoppingId(null);
    }
  };

  const buildReceipt = async () => {
    setBusy("receipt");
    try {
      const brokerReceipt = await broker.request("receipt.get");
      const state = useWorkspaceStore.getState();
      const receipt: LocalReceipt = {
        generated_at: new Date().toISOString(),
        broker: brokerReceipt,
        selection: state.selection,
        terminal_request: state.terminalRequest,
        stop: state.stop,
        browser_actions: state.browserActions,
        data_flow: { sent_to_model: false, notice: DATA_FLOW_NOTICE },
      };
      const serialized = JSON.stringify(receipt, null, 2);
      useWorkspaceStore.getState().setReceipt(receipt);
      setReceiptHash(await sha256Hex(serialized));
      useWorkspaceStore.getState().appendLog("Receipt generated");
      setError(null);
    } catch (caught) {
      const message = userErrorMessage(caught, "Receipt failed");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const effectiveOrientation = orientation === "columns" && !(paneWidth > 0 && paneWidth < TERMINAL_PANE_NARROW_WIDTH) ? "columns" : "rows";
  const optionRecords: any[] = [...terminals];
  if (store.terminal && !optionRecords.some((terminal) => terminal.terminal_id === store.terminal?.terminal_id)) {
    optionRecords.unshift({ terminal_id: store.terminal.terminal_id, pid: store.terminal.pid, status: "active run" });
  }
  for (const selected of paneTerminals) {
    if (selected && !optionRecords.some((terminal) => terminal.terminal_id === selected)) {
      optionRecords.push({ terminal_id: selected, pid: null, status: "unlisted" });
    }
  }
  const optionLabel = (terminal: any) => {
    const name = terminal.pid ? `Process ${terminal.pid}` : `Terminal ${String(terminal.terminal_id).slice(0, 8)}`;
    return `${name} · ${terminal.status ?? "unknown"}`;
  };
  const paneOutput = (terminalId: string | null) => {
    if (!terminalId) return "";
    const buffered = store.terminalOutputs[terminalId];
    if (buffered !== undefined) return buffered;
    if (terminalId === store.terminal?.terminal_id) return store.output;
    return "";
  };
  const paneStatus = (terminalId: string | null) => {
    if (!terminalId) return "Idle";
    if (terminalId === store.terminal?.terminal_id && store.terminal) return `Process ${store.terminal.pid}`;
    const record = optionRecords.find((terminal) => terminal.terminal_id === terminalId);
    return record ? String(record.status ?? "unknown") : "unknown";
  };
  const selectPaneTerminal = (index: 0 | 1, terminalId: string | null) => {
    setPaneTerminals((current) => {
      const next: Array<string | null> = [...current];
      next[index] = terminalId;
      return next;
    });
  };
  const onSeparatorKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.shiftKey ? 0.1 : 0.05;
    const decrease = effectiveOrientation === "rows" ? "ArrowUp" : "ArrowLeft";
    const increase = effectiveOrientation === "rows" ? "ArrowDown" : "ArrowRight";
    if (event.key === decrease) setRatio((value) => clampTerminalPaneRatio(value - step));
    else if (event.key === increase) setRatio((value) => clampTerminalPaneRatio(value + step));
    else if (event.key === "Home") setRatio(TERMINAL_PANE_MIN);
    else if (event.key === "End") setRatio(TERMINAL_PANE_MAX);
    else return;
    event.preventDefault();
  };
  const ratioFromPointer = (clientX: number, clientY: number, rect: DOMRect) => {
    if (effectiveOrientation === "rows") return rect.height > 0 ? clampTerminalPaneRatio((clientY - rect.top) / rect.height) : null;
    return rect.width > 0 ? clampTerminalPaneRatio((clientX - rect.left) / rect.width) : null;
  };
  const onSeparatorPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    const container = panesRef.current;
    if (!container) return;
    dragRef.current = { rect: container.getBoundingClientRect() };
    if (typeof event.currentTarget.setPointerCapture === "function") event.currentTarget.setPointerCapture(event.pointerId);
    event.preventDefault();
  };
  const onSeparatorPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    const next = ratioFromPointer(event.clientX, event.clientY, drag.rect);
    if (next !== null) setRatio(next);
  };
  const onSeparatorPointerUp = (event: PointerEvent<HTMLDivElement>) => {
    dragRef.current = null;
    if (typeof event.currentTarget.hasPointerCapture === "function" && event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };
  const renderPane = (index: 0 | 1) => {
    const terminalId = paneTerminals[index];
    const title = `Pane ${index + 1}`;
    return (
      <div
        key={index}
        className="terminal-pane"
        data-testid={`terminal-pane-${index + 1}`}
        data-active={activePane === index ? "true" : "false"}
        onPointerDown={() => setActivePane(index)}
      >
        <div className="terminal-pane-head">
          <span className="terminal-pane-title">{title}</span>
          <Select
            className="terminal-pane-select"
            data-testid={`terminal-pane-select-${index + 1}`}
            aria-label={`${title} terminal`}
            value={terminalId ?? ""}
            onChange={(event) => selectPaneTerminal(index, event.target.value || null)}
            disabled={optionRecords.length === 0}
          >
            {terminalId === null ? <option value="">No terminal</option> : null}
            {optionRecords.map((terminal) => (
              <option key={terminal.terminal_id} value={terminal.terminal_id}>{optionLabel(terminal)}</option>
            ))}
          </Select>
          <span className="terminal-pane-status">{paneStatus(terminalId)}</span>
        </div>
        <pre
          className="terminal-pane-output"
          data-testid={`terminal-pane-output-${index + 1}`}
          aria-live="polite"
          aria-label={`${title} output`}
        >
          {paneOutput(terminalId) || "No output yet."}
        </pre>
      </div>
    );
  };

  return (
    <div className="inspector-stack">
      <div className="inspector-actions">
        <Button size="sm" variant="secondary" loading={loading} onClick={load} data-testid="terminal-refresh">Refresh</Button>
        {split ? (
          <>
            <Button
              size="sm"
              variant="secondary"
              data-testid="terminal-split-direction"
              onClick={() => setOrientation((value) => (value === "rows" ? "columns" : "rows"))}
            >
              {orientation === "rows" ? "Side by side" : "Stacked"}
            </Button>
            <Button size="sm" variant="secondary" data-testid="terminal-split" onClick={() => setSplit(false)}>Remove split</Button>
          </>
        ) : (
          <Button size="sm" variant="secondary" data-testid="terminal-split" onClick={() => setSplit(true)}>Split pane</Button>
        )}
      </div>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="terminal-error">
          <span>{error.message}</span>
          {error.scope === "list" ? (
            <Button variant="secondary" size="sm" data-testid="terminal-error-retry" loading={loading} onClick={() => void load()}>Retry</Button>
          ) : (
            <Button variant="secondary" size="sm" data-testid="terminal-error-dismiss" onClick={() => setError(null)}>Dismiss</Button>
          )}
        </div>
      ) : null}
      {loading && terminals.length === 0 ? <Skeleton rows={3} label="Loading terminals" /> : null}
      {!loading && !error && terminals.length === 0 ? <EmptyState title={broker.status === "connected" ? "No terminals" : "Connect the runtime to load terminals"} /> : null}
      {terminals.slice(0, limit).map((terminal) => (
        <Card key={terminal.terminal_id} data-testid="terminal-row">
          <CardHeader title={`Process ${terminal.pid}`} />
          <InlineMeta>
            <span className="status-text">{terminal.status}</span>
            <span className="machine-text">{terminal.cwd}</span>
            <code className="machine-text">{terminal.argv.join(" ")}</code>
          </InlineMeta>
          <Button size="sm" variant="danger" onClick={() => void stopRow(terminal)} loading={stoppingId === terminal.terminal_id} data-testid="terminal-stop">Stop</Button>
        </Card>
      ))}
      {limit < terminals.length ? <ShowMore onClick={() => setLimit((value) => value + 5)} /> : null}
      <Card data-testid="terminal-panes-card">
        <CardHeader title="Terminal panes" />
        <div
          ref={panesRef}
          className="terminal-panes"
          data-testid="terminal-panes"
          data-split={split ? "true" : "false"}
          data-orientation={effectiveOrientation}
          style={{ "--terminal-pane-ratio": `${Math.round((ratio / (1 - ratio)) * 1000) / 1000}fr` } as CSSProperties}
        >
          {renderPane(0)}
          {split ? (
            <div
              className="terminal-pane-separator"
              data-testid="terminal-pane-separator"
              role="separator"
              aria-orientation={effectiveOrientation === "rows" ? "horizontal" : "vertical"}
              aria-label="Resize terminal panes"
              aria-valuemin={20}
              aria-valuemax={80}
              aria-valuenow={Math.round(ratio * 100)}
              tabIndex={0}
              onKeyDown={onSeparatorKeyDown}
              onPointerDown={onSeparatorPointerDown}
              onPointerMove={onSeparatorPointerMove}
              onPointerUp={onSeparatorPointerUp}
              onPointerCancel={onSeparatorPointerUp}
              onDoubleClick={() => setRatio(0.5)}
            />
          ) : null}
          {split ? renderPane(1) : null}
        </div>
      </Card>
      <Card>
        <CardHeader title="Terminal approval" />
        <Field label="Command" htmlFor="inspector-terminal-command">
          <Input
            id="inspector-terminal-command"
            data-testid="terminal-command-input"
            value={command}
            onChange={(event) => setCommand(event.target.value)}
            spellCheck={false}
            autoComplete="off"
          />
        </Field>
        <Field label="Working directory" htmlFor="inspector-terminal-cwd">
          <Input
            id="inspector-terminal-cwd"
            data-testid="terminal-cwd-input"
            value={cwd}
            onChange={(event) => setCwd(event.target.value)}
            placeholder={store.host?.default_cwd ?? "Connect to resolve"}
            spellCheck={false}
            autoComplete="off"
          />
        </Field>
        <Field label="Timeout (seconds)" htmlFor="inspector-terminal-timeout">
          <Input
            id="inspector-terminal-timeout"
            data-testid="terminal-timeout-input"
            type="number"
            min={5}
            max={3600}
            value={timeoutSeconds}
            onChange={(event) => setTimeoutSeconds(Math.min(3600, Math.max(5, Number(event.target.value) || 60)))}
          />
        </Field>
        <div className="command-preview">
          <code>{shellArgv(store.host?.platform, command).join(" ")}</code>
          <dl>
            <div><dt>Working directory</dt><dd>{effectiveCwd || "Connect to resolve"}</dd></div>
            <div><dt>Environment</dt><dd>PATH, the account's basic OS variables (HOME on macOS and Linux; USERPROFILE and APPDATA on Windows), TERM=xterm-256color, NO_COLOR=1. No provider secrets.</dd></div>
            <div><dt>Provenance</dt><dd>User request</dd></div>
            <div><dt>Mode</dt><dd>{store.selection?.permission_mode ?? "not selected"}</dd></div>
          </dl>
        </div>
        {!store.terminal && !store.terminalRequest ? (
          <Button
            data-testid="request-terminal"
            variant="primary"
            onClick={() => void requestTerminal()}
            loading={busy === "request"}
            disabled={broker.status !== "connected" || !store.selection}
          >
            Request approval
          </Button>
        ) : null}
        {store.terminalRequest && !store.terminal && !store.stop ? (
          <div className="approval-card" role="group" aria-label="Terminal approval">
            <div className="approval-request">
              <p>Approval required</p>
              <code>{store.terminalRequest.command_hash}</code>
            </div>
            <div className="button-row">
              <Button data-testid="approve-terminal" variant="primary" onClick={() => void decideTerminal("approved")} loading={busy === "approval"}>
                Approve and run
              </Button>
              <Button data-testid="decline-terminal" variant="danger" onClick={() => void decideTerminal("declined")} loading={busy === "approval"}>Decline</Button>
            </div>
          </div>
        ) : null}
        {store.terminal && !store.stop ? (
          <div className="button-row">
            <Button data-testid="stop-terminal" variant="danger" onClick={() => void stopRun()} loading={busy === "stop"}>
              Stop run
            </Button>
          </div>
        ) : null}
        {store.stop ? (
          <div className={`proof ${store.stop.process_group_alive || store.stop.leader_alive ? "proof-fail" : "proof-pass"}`} role="status">
            <p>Exit code {String(store.stop.exit_code)}</p>
            <p>process group alive: {String(store.stop.process_group_alive)}</p>
            <p>leader alive: {String(store.stop.leader_alive)}</p>
            <p>escaped processes alive: {String(store.stop.escaped_processes_alive ?? false)}</p>
            <p>owned process group: {store.stop.ownership ?? "unknown"}</p>
            {store.stop.audit_error ? <p>Audit: {store.stop.audit_error}</p> : null}
            <InlineMeta>
              <span>PGID {store.stop.pgid}</span>
              <span>Peak RSS {store.stop.peak_rss_bytes} bytes</span>
            </InlineMeta>
            <div className="button-row">
              <Button data-testid="reset-terminal" size="sm" variant="secondary" onClick={() => useWorkspaceStore.getState().resetRun()}>
                New command
              </Button>
            </div>
          </div>
        ) : null}
      </Card>
      <Card>
        <CardHeader title="Receipt" />
        <Button data-testid="build-receipt" variant="primary" onClick={() => void buildReceipt()} loading={busy === "receipt"} disabled={broker.status !== "connected"}>
          Build receipt
        </Button>
        {store.receipt ? (
          <div className="receipt" data-testid="receipt">
            <div className="receipt-head">
              <span className="status-text status-success">Receipt ready</span>
              <span>SHA-256 {receiptHash}</span>
            </div>
            <pre data-testid="receipt-json">{JSON.stringify(store.receipt, null, 2)}</pre>
          </div>
        ) : null}
      </Card>
    </div>
  );
}

type FileEntry = { name: string; path: string; type: string; bytes?: number };

function formatBytes(bytes: number | undefined): string {
  if (!bytes || !Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function editorErrorMessage(error: unknown, fallback: string): string {
  if (error && typeof error === "object") {
    const record = error as { message?: unknown; error?: unknown };
    for (const candidate of [record.message, record.error]) {
      if (typeof candidate === "string" && candidate.trim()) return candidate.trim();
    }
  }
  if (typeof error === "string" && error.trim()) return error.trim();
  return userErrorMessage(error, fallback);
}

function isExternalEditConflict(error: unknown, message: string): boolean {
  const code = error && typeof error === "object" && "code" in error ? String((error as { code?: unknown }).code ?? "") : "";
  return /overwrite_external_edit|external[ _-]?edit|changed externally|changed on disk/i.test(`${message} ${code}`);
}

export function FilesPanel({ broker, project, worktreeId }: { broker: BrokerClient; project: Project | null; worktreeId?: string }) {
  const [path, setPath] = useState("");
  const [entries, setEntries] = useState<FileEntry[]>([]);
  const [file, setFile] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [filterOpen, setFilterOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [editContent, setEditContent] = useState("");
  const [creating, setCreating] = useState(false);
  const [newFile, setNewFile] = useState(false);
  const [newPath, setNewPath] = useState("");
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [approvalOpen, setApprovalOpen] = useState(false);
  const [conflict, setConflict] = useState("");
  const [saveError, setSaveError] = useState("");
  const [saving, setSaving] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [fileBusy, setFileBusy] = useState(false);
  const [pendingEntry, setPendingEntry] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [limit, setLimit] = useState(200);
  const filterRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const saveButtonRef = useRef<HTMLButtonElement>(null);
  const approveButtonRef = useRef<HTMLButtonElement>(null);
  const reloadButtonRef = useRef<HTMLButtonElement>(null);
  const newPathRef = useRef<HTMLInputElement>(null);
  const deleteButtonRef = useRef<HTMLButtonElement>(null);
  const approveDeleteRef = useRef<HTMLButtonElement>(null);

  const dirty = Boolean(file && editing && !file.binary && editContent !== String(file.content ?? ""));
  const hasChanges = newFile || dirty;

  const resetEditorState = () => {
    setEditing(false);
    setCreating(false);
    setNewFile(false);
    setApprovalOpen(false);
    setDeleteOpen(false);
    setConflict("");
    setSaveError("");
    setEditContent("");
  };

  const openSaveApproval = () => {
    if (!project || !file || file.hidden_keys || !hasChanges || saving || deleting || conflict) return;
    setDeleteOpen(false);
    setSaveError("");
    setApprovalOpen(true);
  };

  const refreshEntries = async () => {
    if (!project) return;
    try {
      const result = await broker.request("project.files", {
        project_id: project.id || project.path,
        root: project.path,
        ...(worktreeId ? { worktree_id: worktreeId } : {}),
        path,
      });
      setEntries(result.entries ?? []);
    } catch {
      // Keep the current listing if a background refresh fails.
    }
  };

  const cancelSaveApproval = () => {
    setApprovalOpen(false);
    saveButtonRef.current?.focus();
  };

  const approveFileSave = async () => {
    if (!project || !file || file.hidden_keys || !hasChanges || saving || deleting || conflict) return;
    setSaving(true);
    setSaveError("");
    try {
      if (newFile) {
        const created = await broker.request("project.create", {
          project_id: project.id || project.path,
          root: project.path,
          ...(worktreeId ? { worktree_id: worktreeId } : {}),
          path: file.path,
          content: editContent,
          approved: true,
        });
        setFile((current: any) => current ? {
          ...current,
          new: false,
          content: editContent,
          sha256: created?.sha256 ?? "",
          bytes: created?.bytes ?? utf8ByteLength(editContent),
        } : current);
        setNewFile(false);
        await refreshEntries();
        toast.success(`Created ${file.path}`);
      } else {
        const updated = await broker.request("project.write", {
          project_id: project.id || project.path,
          root: project.path,
          ...(worktreeId ? { worktree_id: worktreeId } : {}),
          path: file.path,
          content: editContent,
          base_sha256: file.sha256,
          approved: true,
        });
        setFile((current: any) => current ? {
          ...current,
          content: editContent,
          sha256: updated?.sha256 ?? current.sha256,
          bytes: updated?.bytes ?? utf8ByteLength(editContent),
        } : current);
        await refreshEntries();
        toast.success(`Saved ${file.path}`);
      }
      setEditing(false);
      setApprovalOpen(false);
      setConflict("");
      setSaveError("");
      setEditContent("");
    } catch (error) {
      const message = editorErrorMessage(error, newFile ? "Could not create file" : "Could not save file");
      setApprovalOpen(false);
      if (isExternalEditConflict(error, message)) {
        setConflict("This file changed externally. Your edits are preserved until you reload from disk.");
        setSaveError("");
      } else {
        setConflict("");
        setSaveError(message);
      }
    } finally {
      setSaving(false);
    }
  };

  const openDeleteApproval = () => {
    if (!project || !file || newFile || file.hidden_keys || editing || deleting || saving) return;
    setApprovalOpen(false);
    setSaveError("");
    setDeleteOpen(true);
  };

  const approveFileDelete = async () => {
    if (!project || !file || newFile || file.hidden_keys || deleting || saving) return;
    setDeleting(true);
    setSaveError("");
    try {
      await broker.request("project.delete", {
        project_id: project.id || project.path,
        root: project.path,
        ...(worktreeId ? { worktree_id: worktreeId } : {}),
        path: file.path,
        base_sha256: file.sha256,
        approved: true,
      });
      const deletedPath = file.path;
      setDeleteOpen(false);
      setFile(null);
      resetEditorState();
      await refreshEntries();
      toast.success(`Deleted ${deletedPath}`);
    } catch (error) {
      const message = editorErrorMessage(error, "Could not delete file");
      setDeleteOpen(false);
      if (isExternalEditConflict(error, message)) {
        setConflict("This file changed externally. Reload it before deleting.");
        setSaveError("");
      } else {
        setConflict("");
        setSaveError(message);
      }
    } finally {
      setDeleting(false);
    }
  };

  const beginCreateFile = () => {
    resetEditorState();
    setFile(null);
    setLoadError("");
    setCreating(true);
    setNewPath(path ? `${path}/` : "");
  };

  const startNewFile = () => {
    const clean = newPath.trim().replace(/\\/g, "/");
    if (!clean || clean.startsWith("/") || clean.split("/").some((segment) => segment === ".." || segment === "." || !segment.trim())) {
      setSaveError("Enter a relative file path without . or .. segments.");
      return;
    }
    setSaveError("");
    setCreating(false);
    setFile({
      path: clean,
      content: "",
      binary: false,
      sha256: "",
      bytes: 0,
      new: true,
    });
    setNewFile(true);
    setEditContent("");
    setEditing(true);
    window.requestAnimationFrame(() => textareaRef.current?.focus());
  };

  const reloadFileFromDisk = async () => {
    if (!project || !file) return;
    setReloading(true);
    setSaveError("");
    try {
      const latest = await broker.request("project.read", {
        project_id: project.id || project.path,
        root: project.path,
        ...(worktreeId ? { worktree_id: worktreeId } : {}),
        path: file.path,
      });
      setFile(latest);
      setEditContent(String(latest?.content ?? ""));
      if (latest?.hidden_keys) resetEditorState();
      setConflict("");
      setApprovalOpen(false);
      setSaveError("");
      textareaRef.current?.focus();
    } catch (error) {
      setSaveError(editorErrorMessage(error, "Could not reload file"));
    } finally {
      setReloading(false);
    }
  };

  const load = async (nextPath = path) => {
    if (!project) return;
    resetEditorState();
    setFile(null);
    setLoading(true);
    setLoadError("");
    try {
      const result = await broker.request("project.files", {
        project_id: project.id || project.path,
        root: project.path,
        ...(worktreeId ? { worktree_id: worktreeId } : {}),
        path: nextPath,
      });
      setEntries(result.entries ?? []);
      setPath(result.path ?? "");
      setLimit(200);
    } catch (error) {
      setLoadError(userErrorMessage(error, "Could not load files"));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (broker.status === "connected" && project) void load("");
  }, [broker.status, project?.path, worktreeId]);

  useEffect(() => {
    if (!filterOpen) setFilter("");
    else filterRef.current?.focus();
  }, [filterOpen]);

  useEffect(() => {
    if (approvalOpen) approveButtonRef.current?.focus();
  }, [approvalOpen]);

  useEffect(() => {
    if (creating) newPathRef.current?.focus();
  }, [creating]);

  useEffect(() => {
    if (deleteOpen) approveDeleteRef.current?.focus();
  }, [deleteOpen]);

  useEffect(() => {
    if (conflict) reloadButtonRef.current?.focus();
  }, [conflict]);

  if (!project) return <EmptyState title="No project selected" />;

  const openEntry = async (entry: FileEntry) => {
    if (entry.type === "directory") {
      if (loading) return;
      setPendingEntry(entry.path);
      try {
        await load(entry.path);
      } finally {
        setPendingEntry(null);
      }
      return;
    }
    if (entry.type !== "file" || fileBusy) return;
    resetEditorState();
    setLoadError("");
    setFileBusy(true);
    setPendingEntry(entry.path);
    try {
      const nextFile = await broker.request("project.read", { project_id: project.id || project.path, root: project.path, ...(worktreeId ? { worktree_id: worktreeId } : {}), path: entry.path });
      setFile(nextFile);
      setEditContent(String(nextFile?.content ?? ""));
    } catch (error) {
      setLoadError(editorErrorMessage(error, "Could not read the file"));
    } finally {
      setFileBusy(false);
      setPendingEntry(null);
    }
  };

  const worktree = worktreeId ? (project.worktrees ?? []).find((item) => item.id === worktreeId) ?? null : null;
  const segments = path ? path.split("/") : [];
  const crumbs = segments.map((name, index) => ({ name, path: segments.slice(0, index + 1).join("/") }));
  const needle = filter.trim().toLowerCase();
  const visible = needle ? entries.filter((entry) => entry.name.toLowerCase().includes(needle)) : entries;
  const footerNote = file?.hidden_keys
    ? "This file holds a key. OpenBrowser hides it, so the file cannot be changed here."
    : conflict
      ? "Reload from disk before saving or deleting again."
      : newFile
        ? "New file. Saving creates it after explicit approval."
        : editing
          ? "Editing. Saves require explicit approval."
          : "Select Edit, New file, or Delete. Changes require explicit approval.";

  return (
    <div className="explorer" data-testid="file-explorer">
      <div className="explorer-toolbar">
        <nav className="explorer-breadcrumb" aria-label="Current folder">
          <button type="button" className="explorer-crumb" title={worktree?.path ?? project.path} disabled={loading} onClick={() => void load("")}>
            {project.name}
          </button>
          {worktree ? (
            <span className="explorer-worktree-pill" data-testid="files-worktree-context" title={`${worktree.slug} / ${worktree.branch}`}>
              <GitBranch size={11} aria-hidden="true" /> {worktree.slug}
            </span>
          ) : null}
          {crumbs.map((crumb) => (
            <Fragment key={crumb.path}>
              <ChevronRight size={12} className="explorer-crumb-sep" aria-hidden="true" />
              <button type="button" className="explorer-crumb" disabled={loading} onClick={() => void load(crumb.path)}>
                {crumb.name}
              </button>
            </Fragment>
          ))}
        </nav>
        <button
          type="button"
          className="explorer-icon-button"
          aria-label="Filter files"
          aria-expanded={filterOpen}
          title="Filter files"
          onClick={() => setFilterOpen((open) => !open)}
        >
          <Search size={14} />
        </button>
        <button
          type="button"
          className="explorer-icon-button"
          aria-label="Refresh files"
          title="Refresh files"
          disabled={loading}
          aria-busy={loading}
          onClick={() => void load(path)}
        >
          {loading ? <span className="spinner" aria-hidden="true" /> : <RefreshCw size={14} />}
        </button>
        <button
          type="button"
          className="explorer-icon-button"
          aria-label="New file"
          title="New file"
          data-testid="file-new"
          disabled={loading || fileBusy || saving || deleting}
          onClick={beginCreateFile}
        >
          <FilePlus2 size={14} />
        </button>
      </div>
      {creating ? (
        <form
          className="explorer-create"
          data-testid="file-create-form"
          onSubmit={(event) => {
            event.preventDefault();
            startNewFile();
          }}
        >
          <input
            ref={newPathRef}
            aria-label="New file path"
            data-testid="file-new-path"
            placeholder={path ? `${path}/new-file.txt` : "path/to/new-file.txt"}
            value={newPath}
            onChange={(event) => {
              setNewPath(event.target.value);
              setSaveError("");
            }}
            onKeyDown={(event) => {
              if (event.key === "Escape") {
                event.preventDefault();
                setCreating(false);
                setNewPath("");
              }
            }}
          />
          <Button size="sm" variant="primary" type="submit" data-testid="file-new-open" disabled={!newPath.trim()}>
            Open editor
          </Button>
          <Button
            size="sm"
            variant="ghost"
            type="button"
            data-testid="file-new-cancel"
            onClick={() => {
              setCreating(false);
              setNewPath("");
            }}
          >
            Cancel
          </Button>
        </form>
      ) : null}
      {saveError && !file ? (
        <div className="explorer-error" role="alert" data-testid="file-create-error"><span>{saveError}</span></div>
      ) : null}
      {filterOpen ? (
        <div className="explorer-filter">
          <Search size={13} aria-hidden="true" />
          <input
            ref={filterRef}
            aria-label="Filter files"
            placeholder="Filter files"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Escape") {
                event.preventDefault();
                setFilterOpen(false);
              }
            }}
          />
        </div>
      ) : null}
      {fileBusy ? <LoadingState data-testid="file-loading">Loading file...</LoadingState> : null}
      {file ? (
        <div className="editor" data-testid="file-editor">
          <div className="editor-header">
            <button
              type="button"
              className="explorer-back"
              aria-label="Back to files"
              title="Back to files"
              onClick={() => {
                resetEditorState();
                setFile(null);
                setLoadError("");
              }}
            >
              <ChevronLeft size={14} />
            </button>
            <span className="machine-text editor-path">{file.path}</span>
            {file.sha256 ? (
              <span
                className="machine-text"
                data-testid="file-editor-digest"
                title={`SHA-256 ${file.sha256}`}
                style={{ maxWidth: 120, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
              >
                SHA-256 {file.sha256}
              </span>
            ) : null}
            <span className="machine-text" data-testid="file-editor-bytes">{file.binary ? "Binary" : formatBytes(file.bytes)}</span>
            {newFile ? (
              <Button
                size="sm"
                variant="secondary"
                data-testid="file-new-discard"
                disabled={saving}
                onClick={() => {
                  setFile(null);
                  resetEditorState();
                }}
              >
                Discard
              </Button>
            ) : !file.binary && !file.hidden_keys ? (
              <Button
                size="sm"
                variant="secondary"
                data-testid="file-edit-toggle"
                disabled={saving || deleting || reloading}
                onClick={() => {
                  if (editing) {
                    resetEditorState();
                    return;
                  }
                  setEditContent(String(file.content ?? ""));
                  setApprovalOpen(false);
                  setDeleteOpen(false);
                  setConflict("");
                  setSaveError("");
                  setEditing(true);
                }}
              >
                {editing ? "Cancel" : "Edit"}
              </Button>
            ) : null}
            {!newFile && !file.hidden_keys ? (
              <Button
                ref={deleteButtonRef}
                size="sm"
                variant="ghost"
                data-testid="file-delete"
                disabled={saving || deleting || reloading || editing}
                title={editing ? "Finish editing before deleting this file" : "Delete file"}
                onClick={openDeleteApproval}
              >
                <Trash2 size={13} aria-hidden="true" /> Delete
              </Button>
            ) : null}
          </div>
          {editing && !file.binary && !file.hidden_keys ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 8, padding: 8 }}>
              <textarea
                ref={textareaRef}
                aria-label="Edit file content"
                data-testid="file-editor-textarea"
                value={editContent}
                onChange={(e) => {
                  setEditContent(e.target.value);
                  setSaveError("");
                }}
                rows={12}
                style={{ fontFamily: "var(--font-mono)", fontSize: 12, padding: 8, borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
              />
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                {dirty ? <span className="status-text" role="status" data-testid="file-editor-dirty">Unsaved changes</span> : newFile ? <span className="status-text" role="status" data-testid="file-editor-new">New file</span> : null}
                <Button
                  ref={saveButtonRef}
                  size="sm"
                  variant="secondary"
                  data-testid="file-editor-save"
                  disabled={!hasChanges || saving || deleting || Boolean(conflict)}
                  loading={saving}
                  onClick={openSaveApproval}
                >
                  {newFile ? "Create with approval" : "Save with approval"}
                </Button>
              </div>
              {approvalOpen ? (
                <div
                  className="approval-card"
                  role="alert"
                  aria-label={newFile ? "File create approval" : "File save approval"}
                  data-testid="file-editor-approval"
                >
                  <div className="approval-request">
                    <p>Approve {newFile ? "create" : "save"} for <code>{file.path}</code></p>
                    <span>Project/workspace: <strong>{project.name}</strong> <code>{project.path}</code></span>
                    <span>Writing records an audit event.</span>
                  </div>
                  <div className="button-row">
                    <Button
                      ref={approveButtonRef}
                      size="sm"
                      variant="primary"
                      data-testid="file-editor-approve-save"
                      loading={saving}
                      onClick={() => void approveFileSave()}
                    >
                      {newFile ? "Approve and create" : "Approve and save"}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      data-testid="file-editor-cancel-save"
                      disabled={saving}
                      onClick={cancelSaveApproval}
                    >
                      Cancel
                    </Button>
                  </div>
                </div>
              ) : null}
              {conflict ? (
                <div className="explorer-error" role="alert" aria-label="File save conflict" data-testid="file-editor-conflict">
                  <span>{conflict}</span>
                  <Button
                    ref={reloadButtonRef}
                    size="sm"
                    variant="secondary"
                    data-testid="file-editor-reload"
                    loading={reloading}
                    onClick={() => void reloadFileFromDisk()}
                  >
                    Reload from disk
                  </Button>
                </div>
              ) : null}
              {saveError ? (
                <div className="explorer-error" role="alert" aria-label="File save error" data-testid="file-editor-error">
                  <span>{saveError}</span>
                </div>
              ) : null}
            </div>
          ) : (
            <pre data-testid="file-editor-preview">{file.binary ? "Binary preview is not available. Run a typed command to inspect it." : file.content}</pre>
          )}
          {deleteOpen ? (
            <div className="approval-card" role="alert" aria-label="File delete approval" data-testid="file-delete-approval">
              <div className="approval-request">
                <p>Approve delete for <code>{file.path}</code></p>
                <span>Project/workspace: <strong>{project.name}</strong> <code>{project.path}</code></span>
                <span>Deleting records an audit event and cannot be undone from the editor.</span>
              </div>
              <div className="button-row">
                <Button
                  ref={approveDeleteRef}
                  size="sm"
                  variant="danger"
                  data-testid="file-delete-approve"
                  loading={deleting}
                  onClick={() => void approveFileDelete()}
                >
                  Approve and delete
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  data-testid="file-delete-cancel"
                  disabled={deleting}
                  onClick={() => {
                    setDeleteOpen(false);
                    deleteButtonRef.current?.focus();
                  }}
                >
                  Cancel
                </Button>
              </div>
            </div>
          ) : null}
          <p className="explorer-note" data-testid={file.hidden_keys ? "file-editor-hidden-keys" : "file-editor-footer"}>{footerNote}</p>
        </div>
      ) : (
        <>
          {loadError ? (
            <div className="explorer-error" role="alert">
              <span>{loadError}</span>
              <Button size="sm" variant="secondary" loading={loading} onClick={() => void load(path)}>Try again</Button>
            </div>
          ) : null}
          {loading ? <Skeleton rows={6} label="Loading files" /> : null}
          {!loading && !loadError && entries.length === 0 ? (
            <EmptyState title="No files in this workspace" detail="This folder is empty." />
          ) : null}
          {!loading && !loadError && entries.length > 0 && visible.length === 0 ? (
            <EmptyState title="No matching files" detail="Try a shorter filter." />
          ) : null}
          {!loading && !loadError && visible.length > 0 ? (
            <div className="explorer-list">
              {visible.slice(0, limit).map((entry) => (
                <button
                  key={entry.path}
                  type="button"
                  className="file-row"
                  title={entry.path}
                  disabled={pendingEntry !== null || fileBusy}
                  aria-busy={pendingEntry === entry.path}
                  data-loading={pendingEntry === entry.path ? "true" : "false"}
                  onClick={() => void openEntry(entry)}
                >
                  <span className="file-row__icon" aria-hidden="true">
                    {entry.type === "directory" ? <Folder size={14} /> : entry.type === "symlink" ? <Link2 size={14} /> : <FileText size={14} />}
                  </span>
                  <span className="file-row__name">{entry.name}</span>
                  {pendingEntry === entry.path ? (
                    <span className="spinner file-row__spinner" aria-hidden="true" />
                  ) : entry.type === "directory" ? (
                    <ChevronRight size={13} className="file-row__chevron" aria-hidden="true" />
                  ) : (
                    <span className="file-row__size">{formatBytes(entry.bytes)}</span>
                  )}
                </button>
              ))}
              {limit < visible.length ? <ShowMore onClick={() => setLimit((value) => value + 200)} /> : null}
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}

export interface SplitDiffRow {
  kind: "meta" | "row";
  left: string;
  right: string;
  leftKind?: "remove" | "context" | "empty";
  rightKind?: "add" | "context" | "empty";
}

export function buildSplitDiffRows(diffText: string): SplitDiffRow[] {
  const rows: SplitDiffRow[] = [];
  let pendingRemovals: string[] = [];
  const flushRemovals = () => {
    for (const line of pendingRemovals) {
      rows.push({ kind: "row", left: line, right: "", leftKind: "remove", rightKind: "empty" });
    }
    pendingRemovals = [];
  };
  const lines = diffText.endsWith("\n") ? diffText.slice(0, -1).split("\n") : diffText.split("\n");
  for (const raw of lines) {
    if (raw.startsWith("diff --git") || raw.startsWith("index ") || raw.startsWith("--- ") || raw.startsWith("+++ ") || raw.startsWith("@@")) {
      flushRemovals();
      rows.push({ kind: "meta", left: raw, right: "" });
      continue;
    }
    if (raw.startsWith("-")) {
      pendingRemovals.push(raw.slice(1));
      continue;
    }
    if (raw.startsWith("+")) {
      const paired = pendingRemovals.shift();
      rows.push({
        kind: "row",
        left: paired ?? "",
        right: raw.slice(1),
        leftKind: paired === undefined ? "empty" : "remove",
        rightKind: "add",
      });
      continue;
    }
    flushRemovals();
    const text = raw.startsWith(" ") ? raw.slice(1) : raw;
    rows.push({ kind: "row", left: text, right: text, leftKind: "context", rightKind: "context" });
  }
  flushRemovals();
  return rows;
}

export function DiffPanel({ broker, project, initialWorktreeId, onProjectChanged }: { broker: BrokerClient; project: Project | null; initialWorktreeId?: string; onProjectChanged?: () => void }) {
  const store = useWorkspaceStore();
  const diffDefaults = store.preferences.diff_defaults as { layout?: unknown; word_wrap?: unknown } | undefined;
  const layout = diffDefaults?.layout === "split" ? "split" : "unified";
  const wordWrap = diffDefaults?.word_wrap !== false;
  const [diff, setDiff] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [commitMessage, setCommitMessage] = useState("");
  const [gitBusy, setGitBusy] = useState<string | null>(null);
  const [worktrees, setWorktrees] = useState<Worktree[]>(project?.worktrees ?? []);
  const [worktreeId, setWorktreeId] = useState("");
  const [prUrl, setPrUrl] = useState("");
  const loadSequence = useRef(0);

  useEffect(() => {
    const next = project?.worktrees ?? [];
    setWorktrees(next);
    setWorktreeId((current) => {
      if (initialWorktreeId && next.some((worktree) => worktree.id === initialWorktreeId)) return initialWorktreeId;
      if (current && next.some((worktree) => worktree.id === current)) return current;
      return next[0]?.id ?? "";
    });
    setPrUrl("");
  }, [project?.id, project?.path, initialWorktreeId]);

  const selectedWorktree = worktrees.find((worktree) => worktree.id === worktreeId) ?? null;

  const refreshWorktrees = async () => {
    if (!project) return;
    try {
      const listed = await broker.request("project.list");
      const found = (listed.projects ?? []).find((item: Project) => item.path === project.path || (Boolean(project.id) && item.id === project.id));
      if (found) setWorktrees(found.worktrees ?? []);
    } catch {
      // Preserve the current worktree list while reconnecting.
    }
    onProjectChanged?.();
  };

  const runGitAction = async (method: "git.stage" | "git.commit" | "git.push" | "git.pr.create", extra: Record<string, unknown> = {}) => {
    if (!project || !selectedWorktree) return;
    if (!window.confirm(`Approve ${method} on ${selectedWorktree.slug} (${selectedWorktree.branch})?`)) return;
    setGitBusy(method);
    try {
      const operationKey = `${method}:${project.id}:${selectedWorktree.id}:${selectedWorktree.head ?? ""}:${commitMessage.trim()}`;
      const payload = {
        project_id: project.id,
        worktree_id: selectedWorktree.id,
        root: project.path,
        path: selectedWorktree.path,
        branch: selectedWorktree.branch,
        approved: true,
        ...extra,
      };
      const result =
        method === "git.push"
          ? await broker.requestWithOperation(method, operationKey, payload, GIT_NETWORK_TIMEOUT_MS)
          : method === "git.pr.create"
            ? await broker.requestWithOperation(method, operationKey, payload, GITHUB_CLI_TIMEOUT_MS)
            : await broker.requestWithOperation(method, operationKey, payload);
      if (method === "git.pr.create" && result?.url) {
        setPrUrl(String(result.url));
        toast.success(`Pull request created: ${result.url}`);
      } else {
        toast.success(`${method} completed`);
      }
      if (method === "git.commit") setCommitMessage("");
      await refreshWorktrees();
      await load();
    } catch (error) {
      toast.error(userErrorMessage(error, `${method} failed`));
    } finally {
      setGitBusy(null);
    }
  };
  const load = async () => {
    if (!project) return;
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const next = await broker.request("project.diff", {
        project_id: project.id || project.path,
        root: project.path,
        worktree_id: worktreeId || undefined,
      });
      if (sequence === loadSequence.current) setDiff(next);
    } catch {
      // Preserve the last diff while reconnecting.
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected" && project) void load();
    else {
      loadSequence.current += 1;
      setLoading(false);
    }
  }, [broker.status, project?.id, worktreeId]);
  if (!project) return <EmptyState title="No project selected" />;
  const text = typeof diff?.diff === "string" ? diff.diff : "";
  const rows = layout === "split" ? buildSplitDiffRows(text) : [];
  const canWrite = Boolean(selectedWorktree && selectedWorktree.owned);
  return (
    <div className="inspector-stack">
      <div className="inspector-actions">
        <Button size="sm" variant="secondary" loading={loading} onClick={load}>Refresh diff</Button>
        <span className="status-text" data-testid="diff-layout-label">{layout === "split" ? "Split" : "Unified"}</span>
      </div>
      <Field label="Target worktree" htmlFor="diff-worktree">
        <Select
          id="diff-worktree"
          data-testid="diff-worktree-select"
          value={worktreeId}
          onChange={(event) => setWorktreeId(event.target.value)}
        >
          <option value="">Main checkout (read-only)</option>
          {worktrees.map((worktree) => (
            <option key={worktree.id} value={worktree.id}>
              {worktree.slug} / {worktree.branch}{worktree.pushed ? " (pushed)" : ""}{worktree.pr_url ? " (PR)" : ""}
            </option>
          ))}
        </Select>
      </Field>
      {!canWrite ? (
        <p className="muted" data-testid="git-write-empty">
          {worktrees.length === 0
            ? "No worktree yet. Create one in Workspaces and Projects to enable stage, commit, push, and pull request actions."
            : "Select an owned worktree to stage, commit, push, or create a pull request. The main checkout stays read-only."}
        </p>
      ) : null}
      {selectedWorktree ? (
        <div className="inspector-meta" data-testid="diff-target-meta">
          <InlineMeta>
            <span className="machine-text">{selectedWorktree.path}</span>
            {selectedWorktree.pushed ? <Badge tone="success">Pushed</Badge> : <Badge tone="warning">Not pushed</Badge>}
            {selectedWorktree.pr_url ? <ExternalLink broker={broker} href={selectedWorktree.pr_url}>Pull request</ExternalLink> : null}
          </InlineMeta>
        </div>
      ) : null}
      <div className="inspector-actions" data-testid="git-write-actions" style={{ flexWrap: "wrap", gap: 6 }}>
        <input
          aria-label="Commit message"
          placeholder="Commit message"
          value={commitMessage}
          onChange={(e) => setCommitMessage(e.target.value)}
          data-testid="git-commit-message"
          style={{ flex: "1 1 140px", minWidth: 120, padding: "4px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 12 }}
        />
        <Button size="sm" variant="secondary" loading={gitBusy === "git.stage"} disabled={Boolean(gitBusy) || !canWrite} data-testid="git-stage-btn" onClick={() => void runGitAction("git.stage", { paths: ["."] })}>Stage</Button>
        <Button size="sm" variant="secondary" loading={gitBusy === "git.commit"} disabled={Boolean(gitBusy) || !canWrite || !commitMessage.trim()} data-testid="git-commit-btn" onClick={() => void runGitAction("git.commit", { message: commitMessage.trim() })}>Commit</Button>
        <Button size="sm" variant="secondary" loading={gitBusy === "git.push"} disabled={Boolean(gitBusy) || !canWrite} data-testid="git-push-btn" onClick={() => void runGitAction("git.push")}>Push</Button>
        <Button size="sm" variant="secondary" loading={gitBusy === "git.pr.create"} disabled={Boolean(gitBusy) || !canWrite || !selectedWorktree?.pushed} title={canWrite && !selectedWorktree?.pushed ? "Push the worktree branch first" : undefined} data-testid="git-pr-btn" onClick={() => void runGitAction("git.pr.create", { title: commitMessage.trim() || selectedWorktree?.slug || project.branch })}>Create PR</Button>
      </div>
      {prUrl ? (
        <p className="status-text" data-testid="git-pr-url">Pull request: <ExternalLink broker={broker} href={prUrl}>{prUrl}</ExternalLink></p>
      ) : null}
      {loading ? <Skeleton rows={8} label="Loading diff" /> : !text ? <div className="diff-view" data-testid="diff-empty-view"><EmptyState title="No diff" /></div> : layout === "split" ? (
        <div className="diff-split" data-testid="diff-split-view" data-diff-layout="split" data-word-wrap={wordWrap ? "on" : "off"}>
          {rows.map((row, index) => row.kind === "meta" ? (
            <div key={index} className="diff-split-meta">{row.left}</div>
          ) : (
            <div key={index} className="diff-split-row">
              <code className={`diff-cell diff-cell-${row.leftKind ?? "empty"} ${wordWrap ? "diff-wrap" : "diff-nowrap"}`}>{row.left}</code>
              <code className={`diff-cell diff-cell-${row.rightKind ?? "empty"} ${wordWrap ? "diff-wrap" : "diff-nowrap"}`}>{row.right}</code>
            </div>
          ))}
        </div>
      ) : (
        <pre className={`diff-view ${wordWrap ? "diff-wrap" : "diff-nowrap"}`} data-testid="diff-unified-view" data-diff-layout="unified" data-word-wrap={wordWrap ? "on" : "off"}>{text}</pre>
      )}
    </div>
  );
}

type PrMeta = { state?: string; stale?: boolean; error?: string | null };

function rollupChecks(pullRequest: any): Array<{ name: string; status: string; conclusion: string; url: string }> {
  const rollup = Array.isArray(pullRequest?.statusCheckRollup) ? pullRequest.statusCheckRollup : [];
  return rollup.map((item: any) => ({
    name: String(item?.name ?? item?.context ?? "check"),
    status: String(item?.status ?? item?.state ?? "unknown"),
    conclusion: String(item?.conclusion ?? ""),
    url: String(item?.detailsUrl ?? item?.targetUrl ?? ""),
  }));
}

export function PullRequestPanel({ broker, project, initialWorktreeId }: { broker: BrokerClient; project: Project | null; initialWorktreeId?: string }) {
  const [result, setResult] = useState<any>(null);
  const [links, setLinks] = useState<any[]>([]);
  const [issues, setIssues] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [checks, setChecks] = useState<any[]>([]);
  const [meta, setMeta] = useState<Record<string, PrMeta>>({});
  const [worktreeId, setWorktreeId] = useState("");
  const [loading, setLoading] = useState(true);
  const loadSequence = useRef(0);
  const worktrees = project?.worktrees ?? [];

  useEffect(() => {
    const next = project?.worktrees ?? [];
    setWorktreeId((current) => {
      if (initialWorktreeId && next.some((worktree) => worktree.id === initialWorktreeId)) return initialWorktreeId;
      if (current && next.some((worktree) => worktree.id === current)) return current;
      const withPr = next.find((worktree) => worktree.pr_url);
      return withPr?.id ?? next[0]?.id ?? "";
    });
  }, [project?.id, project?.path, initialWorktreeId]);

  const load = async () => {
    if (!project) return;
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const base = { project_id: project.id || project.path, root: project.path, worktree_id: worktreeId || undefined };
      const [prRes, checksRes, linksRes, issuesRes, runsRes] = await Promise.all([
        broker.request("project.pull_request", base, GITHUB_CLI_TIMEOUT_MS).catch(() => null),
        broker.request("git.pr.checks", base, GITHUB_CLI_TIMEOUT_MS).catch(() => null),
        broker.request("links.list", base).catch(() => null),
        broker.request("issues.list", base, GITHUB_CLI_TIMEOUT_MS).catch(() => null),
        broker.request("workflow_runs.list", base, GITHUB_CLI_TIMEOUT_MS).catch(() => null),
      ]);
      if (sequence !== loadSequence.current) return;
      if (prRes) setResult(prRes);
      if (checksRes && Array.isArray(checksRes.checks)) {
        setChecks(checksRes.checks);
        setMeta((current) => ({ ...current, checks: { stale: checksRes.stale, state: checksRes.state, error: checksRes.error } }));
      }
      if (linksRes && Array.isArray(linksRes.items)) {
        setLinks(linksRes.items);
        setMeta((current) => ({ ...current, links: { stale: linksRes.stale, state: linksRes.state, error: linksRes.error } }));
      }
      if (issuesRes && Array.isArray(issuesRes.items)) {
        setIssues(issuesRes.items);
        setMeta((current) => ({ ...current, issues: { stale: issuesRes.stale, state: issuesRes.state, error: issuesRes.error } }));
      }
      if (runsRes && Array.isArray(runsRes.runs)) {
        setRuns(runsRes.runs);
        setMeta((current) => ({ ...current, runs: { stale: runsRes.stale, state: runsRes.state, error: runsRes.error } }));
      }
    } catch {
      // Preserve the last pull request while reconnecting.
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected" && project) void load();
    else {
      loadSequence.current += 1;
      setLoading(false);
    }
  }, [broker.status, project?.id, worktreeId]);
  if (!project) return <EmptyState title="No project selected" />;
  const shownChecks = checks.length > 0 ? checks : rollupChecks(result?.available ? result.pull_request : null);
  const metaNote = (key: string) => {
    const entry = meta[key];
    if (!entry?.error) return null;
    return <p className="muted" data-testid={`pr-${key}-note`}>{entry.stale ? "Stale: " : ""}{entry.error}</p>;
  };
  return (
    <div className="inspector-stack">
      <div className="inspector-actions"><Button size="sm" variant="secondary" loading={loading} onClick={load}>Refresh PR</Button></div>
      {worktrees.length > 0 ? (
        <Field label="Pull request target" htmlFor="pr-worktree">
          <Select id="pr-worktree" data-testid="pr-worktree-select" value={worktreeId} onChange={(event) => setWorktreeId(event.target.value)}>
            {worktrees.map((worktree) => (
              <option key={worktree.id} value={worktree.id}>
                {worktree.slug} / {worktree.branch}{worktree.pr_url ? " (PR)" : ""}
              </option>
            ))}
          </Select>
        </Field>
      ) : null}
      {loading ? <Skeleton rows={6} label="Loading pull request" /> : result?.available ? (
        <Card data-testid="pr-card">
          <CardHeader title={`#${result.pull_request.number} ${result.pull_request.title}`} />
          <InlineMeta>
            <span className="status-text">{result.pull_request.state}</span>
            <span>{result.pull_request.headRefName}</span>
            <span>{result.pull_request.baseRefName}</span>
          </InlineMeta>
          <ExternalLink broker={broker} href={result.pull_request.url}>Open pull request</ExternalLink>
        </Card>
      ) : (
        <div data-testid="pr-empty">
          <EmptyState title="No pull request" />
          {result?.reason ? <p className="muted" data-testid="pr-reason">{result.reason}</p> : null}
        </div>
      )}
      <Card data-testid="pr-checks-card">
        <CardHeader title={`Checks (${shownChecks.length})`} />
        {metaNote("checks")}
        {shownChecks.length === 0 ? <p className="muted">No checks reported.</p> : shownChecks.map((check: any, index: number) => (
          <div key={check.id ?? index} className="inspector-row">
            <span>{String(check.name ?? check.context ?? "check")}</span>
            <span className="status-text">{String(check.conclusion || check.status || "unknown")}</span>
            {check.url || check.detailsUrl || check.targetUrl ? (
              <ExternalLink broker={broker} href={String(check.url ?? check.detailsUrl ?? check.targetUrl)}>Details</ExternalLink>
            ) : null}
          </div>
        ))}
      </Card>
      <Card data-testid="pr-links-card">
        <CardHeader title={`Linked threads (${links.length})`} />
        {metaNote("links")}
        {links.length === 0 ? <p className="muted">No linked threads.</p> : links.map((item: any, index: number) => (
          <div key={item.id ?? index} className="muted">{String(item.title ?? item.id ?? "Linked thread")} ({String(item.status ?? "unknown")})</div>
        ))}
      </Card>
      <Card data-testid="pr-issues-card">
        <CardHeader title={`Linked issues (${issues.length})`} />
        {metaNote("issues")}
        {issues.length === 0 ? <p className="muted">No linked issues.</p> : issues.map((issue: any, index: number) => (
          <div key={issue.id ?? index} className="muted">
            {issue.url ? <ExternalLink broker={broker} href={String(issue.url)}>#{String(issue.number ?? index + 1)} {String(issue.title ?? "")}</ExternalLink> : <span>#{String(issue.number ?? index + 1)} {String(issue.title ?? "")}</span>} ({String(issue.state ?? "unknown")})
          </div>
        ))}
      </Card>
      <Card data-testid="pr-runs-card">
        <CardHeader title={`Workflow runs (${runs.length})`} />
        {metaNote("runs")}
        {runs.length === 0 ? <p className="muted">No workflow runs.</p> : runs.map((run: any, index: number) => (
          <div key={run.id ?? index} className="muted">
            {run.url ? <ExternalLink broker={broker} href={String(run.url)}>{String(run.name ?? run.id ?? "Workflow run")}</ExternalLink> : String(run.name ?? run.id ?? "Workflow run")} ({String(run.conclusion || run.status || "unknown")})
          </div>
        ))}
      </Card>
    </div>
  );
}

function mergeLoadedSnapshot(previous: RunSnapshot | null, incoming: RunSnapshot | null): RunSnapshot | null {
  if (!incoming) return previous;
  if (!previous || previous.run_id !== incoming.run_id) return incoming;
  const terminal = new Set(["completed", "failed", "stopped"]);
  const keepTerminal = terminal.has(previous.status) && !terminal.has(incoming.status);
  return {
    ...incoming,
    status: keepTerminal ? previous.status : incoming.status,
    started_at_ms: incoming.started_at_ms ?? previous.started_at_ms,
    finished_at_ms: incoming.finished_at_ms ?? previous.finished_at_ms,
    subagents: incoming.subagents.length > 0 ? mergeSubagentList(previous.subagents, incoming.subagents) : [],
    subagents_truncated: incoming.subagents.length > 0 ? Boolean(previous.subagents_truncated || incoming.subagents_truncated) : Boolean(incoming.subagents_truncated),
  };
}

function SubagentsPanel({ broker, thread, onOpenThread }: { broker: BrokerClient; thread: Thread | null; onOpenThread: (threadId: string) => void }) {
  const store = useWorkspaceStore();
  const shared = store.runSnapshot;
  const [launchSignal, setLaunchSignal] = useState(0);
  const [loaded, setLoaded] = useState<RunSnapshot | null>(null);
  const [loading, setLoading] = useState(Boolean(thread));
  const [error, setError] = useState<string | null>(null);
  const [, setClockTick] = useState(0);
  const [workAgentId, setWorkAgentId] = useState<string | null>(null);
  const workTriggerRef = useRef<HTMLElement | null>(null);
  const activeThreadRef = useRef<string | null>(thread?.thread_id ?? null);
  activeThreadRef.current = thread?.thread_id ?? null;

  const fetchSnapshot = useCallback(async (threadId: string): Promise<RunSnapshot | null> => {
    const listed = await broker.request("run.list", { thread_id: threadId, limit: 1 });
    const latest = (listed.runs ?? [])[0];
    if (!latest) return null;
    const result = await broker.request("run.get", { run_id: latest.run_id });
    const record = result.run;
    if (!record) return null;
    return {
      run_id: record.run_id,
      thread_id: threadId,
      status: record.status,
      harness_id: record.harness_id,
      model_id: record.model_id,
      permission_mode: record.permission_mode,
      started_at_ms: record.started_at_ms ?? null,
      finished_at_ms: record.finished_at_ms ?? null,
      subagents: Array.isArray(record.subagents) ? record.subagents : [],
      subagents_truncated: Boolean(record.subagents_truncated),
    };
  }, [broker]);

  const load = useCallback(async (threadId: string | null) => {
    if (!threadId) {
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const snapshot = await fetchSnapshot(threadId);
      if (activeThreadRef.current !== threadId) return;
      setLoaded((previous) => mergeLoadedSnapshot(previous, snapshot));
      setError(null);
    } catch (caught) {
      if (activeThreadRef.current !== threadId) return;
      setError(userErrorMessage(caught, "Could not load workers."));
    } finally {
      if (activeThreadRef.current === threadId) setLoading(false);
    }
  }, [fetchSnapshot]);

  const refreshWork = useCallback(async () => {
    if (!thread) throw new Error("Select a thread to read subagent work.");
    const snapshot = await fetchSnapshot(thread.thread_id);
    if (activeThreadRef.current === thread.thread_id) {
      setLoaded((previous) => mergeLoadedSnapshot(previous, snapshot));
      setError(null);
    }
  }, [fetchSnapshot, thread]);

  const closeWork = useCallback(() => {
    setWorkAgentId(null);
    window.setTimeout(() => workTriggerRef.current?.focus(), 0);
  }, []);

  useEffect(() => {
    setLoaded(null);
    setError(null);
    setLoading(Boolean(thread));
    if (!thread || broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load(thread.thread_id);
  }, [broker, broker.status, thread?.thread_id, load]);

  useEffect(() => {
    if (!thread) return;
    return broker.onEvent((event) => {
      const payload = event.payload as Record<string, unknown>;
      if (String(payload.thread_id ?? "") !== thread.thread_id) return;
      const runId = String(payload.run_id ?? "");
      if (event.event === "run.requested" || event.event === "run.started") {
        if (!runId) return;
        setLoaded((previous) => previous?.run_id === runId ? previous : {
          run_id: runId,
          thread_id: thread.thread_id,
          status: String(payload.status ?? "running"),
          harness_id: String(payload.harness_id ?? thread.harness_id),
          model_id: String(payload.model_id ?? thread.model_id),
          permission_mode: String(payload.permission_mode ?? thread.permission_mode),
          started_at_ms: typeof payload.started_at_ms === "number" ? payload.started_at_ms : null,
          finished_at_ms: null,
          subagents: [],
          subagents_truncated: false,
        });
        setLoading(false);
        return;
      }
      if (event.event === "run.subagent") {
        const incoming = payload.subagent as RunSubagent | undefined;
        if (!incoming) return;
        setLoaded((previous) => {
          const base: RunSnapshot = previous && (!runId || previous.run_id === runId) ? previous : {
            run_id: runId,
            thread_id: thread.thread_id,
            status: "running",
            harness_id: thread.harness_id,
            model_id: thread.model_id,
            permission_mode: thread.permission_mode,
            started_at_ms: null,
            finished_at_ms: null,
            subagents: [],
            subagents_truncated: false,
          };
          return { ...base, subagents: mergeSubagent(base.subagents, incoming) };
        });
        setLoading(false);
        return;
      }
      if (event.event === "run.completed" || event.event === "run.failed" || event.event === "run.stopped") {
        if (!runId) return;
        const incoming = Array.isArray(payload.subagents) ? payload.subagents as RunSubagent[] : null;
        setLoaded((previous) => {
          const base: RunSnapshot = previous && previous.run_id === runId ? previous : {
            run_id: runId,
            thread_id: thread.thread_id,
            status: String(payload.status ?? "completed"),
            harness_id: String(payload.harness_id ?? thread.harness_id),
            model_id: String(payload.model_id ?? thread.model_id),
            permission_mode: String(payload.permission_mode ?? thread.permission_mode),
            started_at_ms: typeof payload.started_at_ms === "number" ? payload.started_at_ms : null,
            finished_at_ms: null,
            subagents: [],
            subagents_truncated: false,
          };
          return {
            ...base,
            status: String(payload.status ?? base.status),
            finished_at_ms: typeof payload.finished_at_ms === "number" ? payload.finished_at_ms : base.finished_at_ms,
            subagents: incoming ? mergeSubagentList(base.subagents, incoming) : base.subagents,
            subagents_truncated: Boolean(base.subagents_truncated || payload.subagents_truncated),
          };
        });
        setLoading(false);
      }
    });
  }, [broker, thread?.thread_id]);

  const snapshot = shared && thread && shared.thread_id === thread.thread_id ? shared : loaded;
  const workers = snapshot?.subagents ?? [];
  const running = activeSubagents(workers);
  useEffect(() => {
    if (!running.length) return;
    const timer = window.setInterval(() => setClockTick((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [running.length]);

  if (!thread) return <EmptyState title="Select a thread to see its workers" />;
  if (loading && !snapshot) return <Skeleton rows={4} label="Loading workers" />;

  const askParent = (text: string) => {
    onOpenThread(thread.thread_id);
    useWorkspaceStore.getState().requestComposer(text);
  };
  const capabilities = store.capabilities;
  const harnessName = (harnessId: string) => capabilities?.harnesses.find((item) => item.id === harnessId)?.name ?? (harnessId || "harness");

  return (
    <div className="worker-panel" data-testid="subagents-panel">
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="subagent-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="subagent-retry" loading={loading} onClick={() => void load(thread.thread_id)}>Retry</Button>
        </div>
      ) : null}
      <OrchestratorPanel
        broker={broker}
        thread={thread}
        onOpenThread={onOpenThread}
        launchSignal={launchSignal}
      />
      <div className="inspector-actions">
        <Button size="sm" variant="secondary" data-testid="subagents-refresh" loading={loading} onClick={() => void load(thread.thread_id)}>Refresh</Button>
      </div>
      <div className="worker-panel-section-head">
        <strong>Harness-native workers</strong>
        <span>Observed from the selected run stream</span>
      </div>
      <div className="worker-panel-head">
        <div>
          <strong>{workers.length ? `${workers.length} ${workers.length === 1 ? "worker" : "workers"}` : "Workers"}</strong>
          <span>{workers.length ? `${running.length} running / ${snapshot?.status ?? thread.status}` : "Harness-native parallel workers"}</span>
        </div>
        <Button data-testid="start-worker" size="sm" variant="secondary" onClick={() => setLaunchSignal((value) => value + 1)}><Plus size={14} /> Worker</Button>
      </div>
      {snapshot?.subagents_truncated ? <p className="worker-truncated">Older worker records were trimmed to keep this run bounded.</p> : null}
      {workers.length === 0 && !error && broker.status !== "connected" ? (
        <div className="resource-empty" role="status" data-testid="subagents-empty">Connect the runtime to load workers.</div>
      ) : null}
      {workers.length === 0 && !error && broker.status === "connected" ? (
        <div className="worker-empty">
          <span className="worker-empty-icon" aria-hidden="true"><Users size={18} /></span>
          <p className="empty-title">No workers yet</p>
          <p className="muted">When the selected harness starts a parallel worker, its task, status, elapsed time, and result appear here. Every worker inherits the parent's {thread.permission_mode} permission ceiling and ends with the parent run.</p>
          <Button size="sm" variant="secondary" onClick={() => askParent("Start a worker to ")}><Plus size={14} /> Ask parent to start a worker</Button>
        </div>
      ) : null}
      {workers.length > 0 ? (
        <div className="worker-cards" role="list" aria-label="Workers for this thread">
          {workers.map((worker) => {
            const active = isActiveSubagent(worker);
            return (
              <article key={worker.agent_id} className={`worker-card worker-card-${worker.status}`} role="listitem" data-testid={`subagent-card-${worker.agent_id}`} data-status={worker.status}>
                <div className="worker-card-tabrow">
                  <span className="worker-tab active" data-testid={`subagent-tab-${worker.agent_id}`}>
                    <span className={`worker-dot worker-dot-${worker.status}`} aria-hidden="true" />
                    <span className="worker-tab-name">{worker.name}</span>
                  </span>
                  <button className="worker-add" type="button" aria-label="Start another worker" title="Start another worker" onClick={() => askParent("Start a worker to ")}><Plus size={13} /></button>
                </div>
                <div className="worker-card-meta">
                  <span className="worker-badge">Worker</span>
                  <span>Closes when the parent run ends</span>
                  <span className={`worker-status worker-status-${worker.status}`}>{subagentStatusLabel(worker.status)}</span>
                </div>
                <div className="worker-task">
                  <Sparkles size={14} aria-hidden="true" />
                  <span><strong>Task</strong> {worker.task || "Waiting for the worker prompt"}</span>
                </div>
                <div className="worker-elapsed">
                  {active ? <LoaderCircle size={13} className="spin" aria-hidden="true" /> : worker.status === "failed" ? <CircleAlert size={13} aria-hidden="true" /> : <Check size={13} aria-hidden="true" />}
                  <span>{active ? `Working for ${subagentDuration(worker)}` : `Worked for ${subagentDuration(worker)}`}</span>
                  <span className="worker-model">{harnessName(worker.harness_id)}{worker.model_id ? ` / ${worker.model_id}` : ""}</span>
                </div>
                {worker.summary ? <p className="worker-summary">{worker.summary}</p> : active ? <p className="worker-summary worker-summary-idle">Waiting for the worker's next update...</p> : null}
                <div className="worker-card-foot">
                  <Wrench size={13} aria-hidden="true" />
                  <span>{subagentActionLabel(worker.action)} / Permission capped at {worker.permission_mode ?? snapshot?.permission_mode ?? thread.permission_mode}</span>
                </div>
                <button
                  className="worker-work"
                  type="button"
                  data-testid={`subagent-work-${worker.agent_id}`}
                  onClick={(event) => {
                    workTriggerRef.current = event.currentTarget;
                    setWorkAgentId(worker.agent_id);
                  }}
                >
                  <ListTree size={13} aria-hidden="true" />
                  <span>Subagent work</span>
                </button>
                <button className="worker-compose" type="button" data-testid={`subagent-ask-${worker.agent_id}`} aria-label={`Draft a follow-up to ${worker.name} in the parent composer`} onClick={() => askParent(`@${worker.name} `)}>
                  <span>Ask parent to follow up with {worker.name}</span>
                  <ArrowUp size={14} aria-hidden="true" />
                </button>
              </article>
            );
          })}
        </div>
      ) : null}
      <p className="worker-policy">Workers are observed from the harness stream. Follow-up text opens the parent composer so the parent harness decides how to delegate it; this panel never executes worker output or widens permissions.</p>
      {workAgentId ? (
        <SubagentWorkDialog
          worker={workers.find((item) => item.agent_id === workAgentId) ?? null}
          harnessName={harnessName}
          onClose={closeWork}
          onRefresh={refreshWork}
        />
      ) : null}
    </div>
  );
}

function SubagentWorkDialog({
  worker,
  harnessName,
  onClose,
  onRefresh,
}: {
  worker: RunSubagent | null;
  harnessName: (harnessId: string) => string;
  onClose: () => void;
  onRefresh: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    closeRef.current?.focus();
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopImmediatePropagation();
      onClose();
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onClose]);

  const refresh = async () => {
    setBusy(true);
    try {
      await onRefresh();
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "Failed to read the subagent's work."));
    } finally {
      setBusy(false);
    }
  };

  const steps = worker?.steps ?? null;

  return (
    <div
      className="subagent-work-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="subagent-work-title"
      aria-describedby="subagent-work-description"
      data-testid="subagent-work-dialog"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      onKeyDown={(event) => {
        if (event.key !== "Tab") return;
        const focusable = Array.from(event.currentTarget.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input, select, textarea, [tabindex]:not([tabindex="-1"])',
        ));
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }}
    >
      <div className="subagent-work-sheet">
        <div className="subagent-work-head">
          <div>
            <h2 id="subagent-work-title">Subagent work</h2>
            <p id="subagent-work-description">Read only. These subagents cannot take messages.</p>
          </div>
          <button ref={closeRef} type="button" className="subagent-work-close" aria-label="Close subagent work" data-testid="subagent-work-close" onClick={onClose}>
            <X size={16} aria-hidden="true" />
          </button>
        </div>
        <div className="subagent-work-body">
          {error ? <p className="subagent-work-error" role="alert" data-testid="subagent-work-error">{error}</p> : null}
          {!worker ? (
            <p className="subagent-work-muted" data-testid="subagent-work-missing">The provider has no record of which subagents this call started.</p>
          ) : (
            <section aria-label={worker.name || "Subagent"} className="subagent-work-child">
              <h3>{worker.name || "Subagent"}</h3>
              {worker.task ? <p className="subagent-work-prompt">{worker.task}</p> : null}
              <p className="subagent-work-meta">
                <span>{harnessName(worker.harness_id)}{worker.model_id ? ` / ${worker.model_id}` : ""}</span>
                <span className={`worker-status worker-status-${worker.status}`}>{subagentStatusLabel(worker.status)}</span>
              </p>
              {worker.steps_truncated ? <p className="subagent-work-muted" data-testid="subagent-work-truncated">Earlier steps are not shown.</p> : null}
              {!steps || steps.length === 0 ? (
                <p className="subagent-work-muted" data-testid="subagent-work-empty">No transcript yet.</p>
              ) : (
                <ol className="subagent-work-steps" data-testid="subagent-work-steps">
                  {steps.map((step) => (
                    <li key={step.index} className="subagent-work-step">
                      <span className="subagent-work-step-label">
                        {subagentStepLabel(step.type)}
                        {subagentStepStatusVisible(step.status) && step.status !== null ? ` \u00b7 ${subagentStepLabel(step.status)}` : ""}
                      </span>
                      {step.tool_calls.length ? (
                        <code className="subagent-work-tools">
                          {step.tool_calls.map((call) => `${call.name} ${call.input}`).join("\n")}
                        </code>
                      ) : null}
                      {step.text !== null ? <pre className="subagent-work-text">{step.text}</pre> : null}
                    </li>
                  ))}
                </ol>
              )}
            </section>
          )}
        </div>
        <div className="subagent-work-foot">
          <Button size="sm" variant="secondary" data-testid="subagent-work-refresh" loading={busy} disabled={busy} onClick={() => void refresh()}>
            Refresh
          </Button>
        </div>
      </div>
    </div>
  );
}

function approvalOutcomeLabel(outcome: string): string {
  if (outcome === "approved") return "Approved";
  if (outcome === "declined") return "Declined";
  if (outcome === "cancelled") return "Cancelled";
  if (outcome === "consumed") return "Consumed";
  return "Pending";
}

function ApprovalsPanel({ broker, focusRequestId }: { broker: BrokerClient; focusRequestId: string | null }) {
  const [approvals, setApprovals] = useState<ApprovalRequest[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const requestRefs = useRef(new Map<string, HTMLDivElement>());
  const load = async () => {
    setLoading(true);
    try {
      const result = await broker.request("approval.list");
      setApprovals(Array.isArray(result.approvals) ? result.approvals : []);
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not load approvals."));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    const unsubscribe = broker.onEvent((event) => {
      if (event.event.startsWith("approval.") || event.event === "automation.fired") void load();
    });
    return unsubscribe;
  }, [broker.status]);
  useEffect(() => {
    if (!focusRequestId) return;
    const element = requestRefs.current.get(focusRequestId);
    if (!element) return;
    element.scrollIntoView({ block: "nearest" });
    element.focus({ preventScroll: true });
  }, [focusRequestId, approvals]);
  const decide = async (request: ApprovalRequest, decision: "approved" | "declined") => {
    setBusyId(request.request_id);
    try {
      await broker.request("approval.decide", { request_id: request.request_id, command_hash: request.command_hash, decision });
      if (decision === "approved") {
        await broker.request("terminal.start", { request_id: request.request_id, command_hash: request.command_hash });
      }
      setError(null);
      await load();
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not decide the approval."));
    } finally {
      setBusyId(null);
    }
  };
  const pending = approvals.filter((item) => approvalPending(item));
  const history = approvals.filter((item) => !approvalPending(item));
  return (
    <div className="inspector-stack">
      <div className="inspector-actions"><Button size="sm" variant="secondary" loading={loading} onClick={load} data-testid="approvals-refresh">Refresh</Button></div>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="approval-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="approval-error-retry" loading={loading} onClick={() => void load()}>Retry</Button>
        </div>
      ) : null}
      {loading && approvals.length === 0 ? <Skeleton rows={3} label="Loading approvals" /> : null}
      {!loading && !error && pending.length === 0 ? <EmptyState title="No pending approvals" /> : null}
      {pending.map((request) => (
        <div
          key={request.request_id}
          ref={(node) => {
            if (node) requestRefs.current.set(request.request_id, node);
            else requestRefs.current.delete(request.request_id);
          }}
          tabIndex={-1}
          data-approval-request={request.request_id}
          data-testid={`approval-pending-${request.request_id}`}
        >
          <Card>
            <CardHeader title={<code>{request.argv.join(" ")}</code>} />
            <InlineMeta>
              <span>Working directory {request.cwd}</span>
              <span>Environment {request.env_keys.join(", ") || "none"}</span>
              <span>Mode {request.permission_mode}</span>
              <span>Provenance {JSON.stringify(request.provenance)}</span>
            </InlineMeta>
            <p className="machine-text">Hash {request.command_hash}</p>
            <div className="button-row">
              <Button size="sm" variant="primary" onClick={() => void decide(request, "approved")} loading={busyId === request.request_id} data-testid={`approval-approve-${request.request_id}`}>Approve</Button>
              <Button size="sm" variant="danger" onClick={() => void decide(request, "declined")} loading={busyId === request.request_id} data-testid={`approval-decline-${request.request_id}`}>Decline</Button>
            </div>
          </Card>
        </div>
      ))}
      {history.length > 0 ? (
        <section className="approval-history" data-testid="approval-history" aria-label="Approval history">
          <h3 className="approval-history-heading">History</h3>
          {history.map((request) => {
            const outcome = approvalOutcome(request);
            return (
              <div key={request.request_id} className="approval-history-row" data-testid={`approval-history-${request.request_id}`}>
                <code>{request.argv.join(" ")}</code>
                <span className="approval-history-meta">
                  <Badge tone={outcome === "declined" || outcome === "cancelled" ? "danger" : "success"}>{approvalOutcomeLabel(outcome)}</Badge>
                  <span className="machine-text">{request.cwd}</span>
                </span>
              </div>
            );
          })}
        </section>
      ) : null}
    </div>
  );
}

function LogsPanel({ broker }: { broker: BrokerClient }) {
  const store = useWorkspaceStore();
  const [events, setEvents] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [limit, setLimit] = useState(50);
  const load = async () => {
    setLoading(true);
    try {
      const result = await broker.request("audit.list", { limit: 200 });
      setEvents(Array.isArray(result.events) ? result.events : []);
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not load logs."));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    return broker.onEvent((event) => {
      if (event.event.startsWith("browser.tab.")) void load();
    });
  }, [broker.status]);
  const rows = [
    ...store.log.map((line, index) => ({ key: `local-${index}`, text: line })),
    ...events.map((event) => ({ key: `event-${event.seq}`, text: `#${event.seq} ${eventLabel(event.event)}` })),
  ];
  const visibleRows = rows.slice(-limit);
  const emptyMessage = broker.status === "connected"
    ? "No activity yet. Local actions and runtime audit events appear here as you work."
    : "Connect the runtime to load logs.";
  return (
    <div className="inspector-stack">
      <div className="inspector-actions"><Button size="sm" variant="secondary" loading={loading} onClick={load} data-testid="logs-refresh">Refresh</Button></div>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="logs-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="logs-retry" loading={loading} onClick={() => void load()}>Retry</Button>
        </div>
      ) : null}
      {loading && rows.length === 0 ? <Skeleton rows={6} label="Loading logs" /> : null}
      {!loading && !error && rows.length === 0 ? <div className="resource-empty" role="status" data-testid="logs-empty">{emptyMessage}</div> : null}
      <div className="log" data-testid="logs-list">{visibleRows.map((row) => <p key={row.key}>{row.text}</p>)}</div>
      {limit < rows.length ? <ShowMore onClick={() => setLimit((value) => value + 50)} /> : null}
    </div>
  );
}

function DevicesPanel({ broker }: { broker: BrokerClient }) {
  const store = useWorkspaceStore();
  const [sessions, setSessions] = useState<HostSession[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ scope: "list" | "action"; message: string } | null>(null);
  const [revokingId, setRevokingId] = useState<string | null>(null);
  const loadSequence = useRef(0);
  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const result = await broker.request("sessions.list");
      if (sequence !== loadSequence.current) return;
      setSessions(Array.isArray(result?.sessions) ? result.sessions : []);
      setError((current) => (current?.scope === "list" ? null : current));
    } catch (caught) {
      if (sequence !== loadSequence.current) return;
      setError({ scope: "list", message: userErrorMessage(caught, "Could not load sessions.") });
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
  const revoke = async (session: HostSession) => {
    setRevokingId(session.client_id);
    try {
      await broker.request("sessions.revoke", { client_id: session.client_id });
      setError(null);
      await load();
      toast.success("Session revoked");
    } catch (caught) {
      const message = userErrorMessage(caught, "Could not revoke the session.");
      setError({ scope: "action", message });
      toast.error(message);
    } finally {
      setRevokingId(null);
    }
  };
  return (
    <div className="inspector-stack">
      <Card>
        <CardHeader title={store.host?.name ?? "Unknown host"} />
        <InlineMeta>
          <span>{store.host?.platform ?? "Unknown platform"}</span>
          <span className="machine-text">{store.host?.id ?? ""}</span>
        </InlineMeta>
      </Card>
      <div className="inspector-actions"><Button size="sm" variant="secondary" data-testid="sessions-refresh" loading={loading} onClick={() => void load()}>Refresh sessions</Button></div>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="sessions-error">
          <span>{error.message}</span>
          {error.scope === "list" ? (
            <Button variant="secondary" size="sm" data-testid="sessions-retry" loading={loading} onClick={() => void load()}>Retry</Button>
          ) : (
            <Button variant="secondary" size="sm" data-testid="sessions-error-dismiss" onClick={() => setError(null)}>Dismiss</Button>
          )}
        </div>
      ) : null}
      {loading && sessions.length === 0 ? <Skeleton rows={3} label="Loading sessions" /> : null}
      {!loading && !error && sessions.length === 0 ? <EmptyState title={broker.status === "connected" ? "No sessions" : "Connect the runtime to load sessions"} /> : null}
      {sessions.map((session) => (
        <Card key={session.client_id}>
          <CardHeader title={session.client_id} />
          <InlineMeta>
            {session.connected ? <span className="status-text status-success">Connected</span> : <Badge tone="warning">Offline</Badge>}
          </InlineMeta>
          <Button size="sm" variant="danger" onClick={() => void revoke(session)} loading={revokingId === session.client_id}>Revoke</Button>
        </Card>
      ))}
      <section aria-label="Remote hosts" data-testid="inspector-remote-hosts">
        <CardHeader title="Remote hosts" />
        <HostsSettings broker={broker} compact />
      </section>
    </div>
  );
}

function sideChatRunUnsupported(error: unknown): boolean {
  return (
    error instanceof BrokerError &&
    error.code === "invalid_request" &&
    /unsupported message type|unknown method|method not found|not supported/i.test(error.message)
  );
}

interface SideChatRun {
  run_id: string;
  text: string;
  nextOffset: number;
}

function SideChatPanel({ broker, thread }: { broker: BrokerClient; thread: Thread | null }) {
  const [messages, setMessages] = useState<ThreadMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(Boolean(thread));
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [limit, setLimit] = useState(20);
  const [sideRun, setSideRun] = useState<SideChatRun | null>(null);
  const [stopping, setStopping] = useState(false);
  const threadId = thread?.thread_id ?? null;
  const activeThread = useRef<string | null>(threadId);
  activeThread.current = threadId;
  const loadedThread = useRef<string | null>(null);
  // A quick reply can end before the broker confirms its start.
  const endedRun = useRef<string | null>(null);
  const load = async () => {
    if (!threadId) {
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const detail = await broker.request("thread.get", { thread_id: threadId, side: true });
      if (activeThread.current !== threadId) return;
      setMessages((detail.messages ?? []).filter((message: ThreadMessage) => message.kind === "side"));
      setError(null);
    } catch (caught) {
      if (activeThread.current !== threadId) return;
      setError(userErrorMessage(caught, "Could not load side chat."));
    } finally {
      if (activeThread.current === threadId) setLoading(false);
    }
  };
  useEffect(() => {
    if (loadedThread.current !== threadId) {
      loadedThread.current = threadId;
      setMessages([]);
      setDraft("");
      setError(null);
      setLimit(20);
      setSideRun(null);
      setStopping(false);
      setLoading(Boolean(threadId));
    }
    if (!threadId || broker.status !== "connected") {
      setLoading(false);
      return;
    }
    void load();
    return broker.onEvent((event) => {
      if (event.event === "thread.message") {
        const payload = event.payload as { thread_id?: string; message?: ThreadMessage };
        const message = payload.message;
        if (payload.thread_id !== threadId || !message || message.kind !== "side") return;
        setMessages((current) => current.some((item) => item.message_id === message.message_id) ? current : [...current, message]);
        return;
      }
      const payload = event.payload as Record<string, unknown>;
      if (payload.thread_id !== threadId || payload.surface !== "side") return;
      const runId = String(payload.run_id ?? "");
      if (!runId) return;
      if (event.event === "run.started" || event.event === "run.requested") {
        setSideRun((current) => (current && current.run_id === runId ? current : { run_id: runId, text: "", nextOffset: 0 }));
        return;
      }
      if (event.event === "run.delta") {
        const text = String(payload.text ?? "");
        const offset = Number(payload.offset ?? 0);
        setSideRun((current) => {
          if (!current || current.run_id !== runId) return { run_id: runId, text, nextOffset: offset + Array.from(text).length };
          if (offset !== current.nextOffset) return current;
          return { ...current, text: current.text + text, nextOffset: current.nextOffset + Array.from(text).length };
        });
        return;
      }
      if (["run.completed", "run.failed", "run.stopped"].includes(event.event)) {
        endedRun.current = runId;
        setSideRun(null);
        setStopping(false);
        void load();
        return;
      }
      if (event.event === "run.error") {
        endedRun.current = runId;
        setSideRun(null);
        setStopping(false);
        setError(String(payload.message ?? "Could not finish the side chat reply."));
        void load();
      }
    });
  }, [threadId, broker.status]);
  const send = async () => {
    if (!threadId || sending || !draft.trim() || sideRun) return;
    const prompt = draft;
    setSending(true);
    try {
      let runId: string | null = null;
      try {
        const started = (await broker.request("thread.side.start", { thread_id: threadId, prompt })) as { run_id?: string } | null;
        runId = typeof started?.run_id === "string" ? started.run_id : null;
      } catch (caught) {
        if (!sideChatRunUnsupported(caught)) throw caught;
        await broker.request("thread.message", { thread_id: threadId, role: "user", kind: "side", content: prompt });
      }
      if (activeThread.current !== threadId) return;
      setDraft("");
      setError(null);
      const started = runId;
      if (started && endedRun.current !== started) {
        setSideRun((current) => (current?.run_id === started ? current : { run_id: started, text: "", nextOffset: 0 }));
      }
      await load();
    } catch (caught) {
      if (activeThread.current === threadId) setError(userErrorMessage(caught, "Could not send side chat message."));
    } finally {
      setSending(false);
    }
  };
  const stopSideRun = async () => {
    if (!sideRun || stopping) return;
    setStopping(true);
    try {
      const stopped = (await broker.request("run.stop", { run_id: sideRun.run_id })) as { status?: string } | null;
      const status = String(stopped?.status ?? "");
      if (["completed", "failed", "stopped"].includes(status)) {
        setSideRun(null);
        setStopping(false);
        void load();
      }
    } catch (caught) {
      if (activeThread.current === threadId) setError(userErrorMessage(caught, "Could not stop the side chat reply."));
      setStopping(false);
    }
  };
  if (!thread) return <EmptyState title="No thread selected" />;
  const disconnected = broker.status !== "connected";
  return (
    <div className="inspector-stack">
      {loading && messages.length === 0 ? <Skeleton rows={3} label="Loading side chat" /> : null}
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="side-chat-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="side-chat-retry" loading={loading} onClick={() => void load()}>Retry</Button>
        </div>
      ) : null}
      {!loading && !error && !disconnected && messages.length === 0 && !sideRun ? (
        <div data-testid="side-chat-empty">
          <EmptyState title="No side messages yet" detail="Side chat keeps scratch discussion attached to this thread." />
        </div>
      ) : null}
      {!loading && !error && disconnected && messages.length === 0 ? (
        <div className="resource-empty" role="status" data-testid="side-chat-disconnected">Connect the runtime to load side chat.</div>
      ) : null}
      {limit < messages.length ? <ShowMore label="Show earlier messages" onClick={() => setLimit((value) => value + 20)} /> : null}
      {messages.length > 0 ? (
        <div className="message-list" data-testid="side-chat-list">
          {messages.slice(-limit).map((message) => {
            const rich = isRichText(message.content);
            const className = `message${message.role === "assistant" ? " message-assistant" : ""}${rich ? " message-rich" : ""}`;
            return (
              <article key={message.message_id} className={className} data-role={message.role} data-rich={rich ? "true" : "false"}>
                {rich ? <RichText text={message.content} broker={broker} variant="panel" /> : <p>{message.content}</p>}
              </article>
            );
          })}
        </div>
      ) : null}
      {sideRun ? (
        <div className="message-list" data-testid="side-chat-streaming">
          <article
            className={`message message-assistant${isRichText(sideRun.text) ? " message-rich" : ""}`}
            data-role="assistant"
            data-rich={isRichText(sideRun.text) ? "true" : "false"}
          >
            {sideRun.text && isRichText(sideRun.text) ? <RichText text={sideRun.text} broker={broker} variant="panel" /> : <p>{sideRun.text || "Waiting for the reply"}</p>}
          </article>
        </div>
      ) : null}
      {sideRun ? (
        <Button variant="secondary" size="sm" data-testid="side-chat-stop" onClick={() => void stopSideRun()} loading={stopping}>Stop side chat</Button>
      ) : null}
      <label htmlFor="side-chat">Side chat message</label>
      <textarea id="side-chat" rows={3} value={draft} disabled={sending} onChange={(event) => setDraft(event.target.value)} />
      <Button data-testid="side-chat-send" variant="primary" onClick={() => void send()} disabled={!draft.trim() || Boolean(sideRun)} loading={sending}>Send side chat</Button>
    </div>
  );
}
