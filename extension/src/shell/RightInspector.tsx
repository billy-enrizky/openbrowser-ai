import { Fragment, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { toast } from "sonner";
import { ArrowUp, Check, ChevronLeft, ChevronRight, CircleAlert, FileText, Folder, Link2, LoaderCircle, Plus, RefreshCw, Search, Sparkles, Users, Wrench, X } from "lucide-react";
import { Badge, Button, Card, CardHeader, EmptyState, InlineMeta, ShowMore, Skeleton } from "../components/ui";
import { listDebuggerGrants, listTabsAndWindows, type BrowserTab } from "../lib/chrome";
import { flushPendingTabAudits } from "../lib/tab-audit";
import { closeAuditedTab, createAuditedTab, groupAuditedTabs } from "../lib/tab-actions";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import { clampInspectorWidth, INSPECTOR_MAX, INSPECTOR_MIN, useWorkspaceStore, type RunSnapshot } from "../state/store";
import { activeSubagents, isActiveSubagent, mergeSubagent, subagentActionLabel, subagentDuration, subagentStatusLabel } from "../lib/subagents";
import { eventLabel, type ApprovalRequest, type HostSession, type Project, type RunSubagent, type Thread } from "../lib/workspace-types";

export type InspectorTab = "Browser" | "Terminal" | "Files" | "Diff" | "Pull Request" | "Subagents" | "Approvals" | "Logs" | "Devices and Hosts" | "Side Chat";

export const INSPECTOR_TABS: InspectorTab[] = ["Browser", "Terminal", "Files", "Diff", "Pull Request", "Subagents", "Approvals", "Logs", "Devices and Hosts", "Side Chat"];

export function RightInspector({
  broker,
  tab,
  onTabChange,
  onClose,
  project,
  thread,
  focusRequestId,
  width,
  onWidthChange,
  onOpenThread,
  hidden = false,
}: {
  broker: BrokerClient;
  tab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  onClose: () => void;
  project: Project | null;
  thread: Thread | null;
  focusRequestId?: string | null;
  width: number;
  onWidthChange: (width: number) => void;
  onOpenThread: (threadId: string) => void;
  hidden?: boolean;
}) {
  const drag = useRef<{ pointerId: number; startX: number; startWidth: number; latest: number } | null>(null);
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
      <div className="inspector-tabbar">
        <div className="inspector-tabs" role="tablist" aria-label="Inspector tabs">
          {INSPECTOR_TABS.map((item) => (
            <button key={item} role="tab" aria-selected={tab === item} className={tab === item ? "active" : ""} onClick={() => onTabChange(item)}>
              {item}
            </button>
          ))}
        </div>
        <button className="inspector-close" aria-label="Close inspector" onClick={onClose}><X size={15} /></button>
      </div>
      <div className="inspector-body" role="tabpanel">
        {tab === "Browser" ? <BrowserPanel broker={broker} /> : null}
        {tab === "Terminal" ? <TerminalPanel broker={broker} /> : null}
        {tab === "Files" ? <FilesPanel broker={broker} project={project} /> : null}
        {tab === "Diff" ? <DiffPanel broker={broker} project={project} /> : null}
        {tab === "Pull Request" ? <PullRequestPanel broker={broker} project={project} /> : null}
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
  const [screenshot, setScreenshot] = useState<string | null>(null);
  const [previewVisible, setPreviewVisible] = useState(true);
  const [screenshotHash, setScreenshotHash] = useState<string | null>(null);
  const [readResult, setReadResult] = useState<{ title: string; url: string } | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [limit, setLimit] = useState(8);
  const refresh = async () => {
    setLoading(true);
    try {
      const [result, attachedIds] = await Promise.all([
        listTabsAndWindows(useWorkspaceStore.getState().scope),
        listDebuggerGrants(),
      ]);
      useWorkspaceStore.getState().setTabs(result.tabs, result.windows);
      if (attachedIds.length > 0) useWorkspaceStore.getState().setDebuggerTabId(attachedIds[0]);
      else useWorkspaceStore.getState().setDebuggerTabId(null);
    } catch {
      // Keep the last tab snapshot while reconnecting.
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected") {
      void flushPendingTabAudits(broker).catch(() => undefined);
      void refresh();
    } else setLoading(false);
  }, [broker.status]);
  const createTabAction = async () => {
    setError("");
    try {
      await createAuditedTab(broker);
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not create tab"));
    }
  };
  const groupTabAction = async () => {
    setError("");
    try {
      await groupAuditedTabs(broker, useWorkspaceStore.getState().tabs);
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not group tabs"));
    }
  };
  const closeTabAction = async (tab: BrowserTab) => {
    setError("");
    try {
      const result = await closeAuditedTab(broker, tab, `Close tab ${tab.tab_id}?`);
      if (result.closed) await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not close tab"));
    }
  };
  const retryAudit = async () => {
    setError("");
    try {
      const result = await flushPendingTabAudits(broker);
      if (result.pending > 0) setError(`${result.pending} tab audit${result.pending === 1 ? "" : "s"} still pending.`);
    } catch (err) {
      setError(userErrorMessage(err, "Could not flush tab audits"));
    }
  };
  const toggleScope = async (tab: BrowserTab) => {
    setError("");
    try {
      await useWorkspaceStore.getState().toggleScope(tab);
      await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Could not update tab scope"));
    }
  };
  const viaBroker = async (method: "focus" | "read" | "screenshot", tab: BrowserTab) => {
    setError("");
    if (method === "screenshot") useWorkspaceStore.getState().setDebuggerTabId(tab.tab_id);
    try {
      const result = await broker.request(`browser.tab.${method}`, { tab_id: tab.tab_id, window_id: tab.window_id });
      if (method === "read") setReadResult({ title: result.title, url: result.url });
      if (method === "screenshot") {
        setScreenshot(`data:${result.mime};base64,${result.base64}`);
        setPreviewVisible(autoShowPreview);
        setScreenshotHash(typeof result.sha256 === "string" ? result.sha256 : null);
      }
      if (method === "focus") await refresh();
    } catch (err) {
      setError(userErrorMessage(err, "Browser request failed"));
    } finally {
      if (method === "screenshot") useWorkspaceStore.getState().setDebuggerTabId(null);
    }
  };
  return (
    <div className="inspector-stack">
      <div className="inspector-actions">
        <Button data-testid="inspector-create-tab" size="sm" variant="secondary" onClick={() => void createTabAction()}>New tab</Button>
        <Button data-testid="inspector-group-tabs" size="sm" variant="secondary" onClick={() => void groupTabAction()}>Group scope</Button>
        <Button size="sm" variant="secondary" onClick={refresh}><RefreshCw size={14} /> Refresh</Button>
        {store.pendingTabAuditCount > 0 ? (
          <Button data-testid="inspector-retry-tab-audit" size="sm" variant="ghost" onClick={() => void retryAudit()}>
            Retry audit ({store.pendingTabAuditCount})
          </Button>
        ) : null}
        {store.debuggerTabId !== null ? <Badge tone="warning">Debugger attached to tab {store.debuggerTabId}</Badge> : null}
      </div>
      {error ? <p className="error-text" role="alert">{error}</p> : null}
      {!browserAccess ? <p className="muted" data-testid="browser-access-disabled">Agent browser access is disabled in Settings. Tab metadata stays visible.</p> : null}
      {loading && store.tabs.length === 0 ? <Skeleton rows={4} label="Loading browser tabs" /> : null}
      {!loading && store.tabs.length === 0 ? <EmptyState title="No tabs" /> : null}
      {store.tabs.slice(0, limit).map((tab) => (
        <div key={tab.tab_id} className="inspector-row" data-testid={`inspector-tab-${tab.tab_id}`}>
          <div><p>{tab.title}</p><p className="muted">{tab.url}</p></div>
          <div className="button-row">
            <Button data-testid={`inspector-scope-${tab.tab_id}`} size="sm" variant="secondary" onClick={() => void toggleScope(tab)}>{tab.in_scope ? "Exclude" : "Include"}</Button>
            <Button size="sm" variant="ghost" disabled={!tab.in_scope || !browserAccess} onClick={() => viaBroker("focus", tab)}>Focus</Button>
            <Button data-testid={`inspector-read-${tab.tab_id}`} size="sm" variant="ghost" disabled={!tab.in_scope || !browserAccess} onClick={() => viaBroker("read", tab)}>Read</Button>
            <Button data-testid={`inspector-capture-${tab.tab_id}`} size="sm" variant="ghost" disabled={!tab.in_scope || !browserAccess} onClick={() => viaBroker("screenshot", tab)}>Capture</Button>
            <Button data-testid={`inspector-close-${tab.tab_id}`} size="sm" variant="ghost" disabled={!tab.in_scope || tab.url.startsWith("chrome-extension://")} onClick={() => void closeTabAction(tab)}>Close</Button>
          </div>
        </div>
      ))}
      {readResult ? <div className="read-result" data-testid="inspector-read-result"><p>{readResult.title}</p><p className="tab-url">{readResult.url}</p></div> : null}
      {screenshot && previewVisible ? <img className="inspector-screenshot" src={screenshot} data-sha256={screenshotHash ?? ""} alt="Authorized tab capture" /> : null}
      {screenshot && !previewVisible ? <Button data-testid="browser-show-preview" size="sm" variant="secondary" onClick={() => setPreviewVisible(true)}>Show preview</Button> : null}
      {limit < store.tabs.length ? <ShowMore onClick={() => setLimit((value) => value + 8)} /> : null}
      <p className="data-flow">Page text stays in this browser and is not sent to a model or local harness run. Screenshots are captured locally, cross the authenticated loopback broker only for this workspace, and are not persisted in broker records or sent to models. Attachments are thread notes and are not sent to local harness runs.</p>
    </div>
  );
}

function TerminalPanel({ broker }: { broker: BrokerClient }) {
  const store = useWorkspaceStore();
  const [terminals, setTerminals] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [limit, setLimit] = useState(5);
  const load = async () => {
    setLoading(true);
    try {
      setTerminals((await broker.request("terminal.list")).terminals);
    } catch {
      // Preserve the last terminal list while reconnecting.
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status !== "connected") return;
    void load();
    const unsubscribe = broker.onEvent((event) => {
      if (event.event.startsWith("terminal.") || event.event === "automation.fired") void load();
    });
    return unsubscribe;
  }, [broker.status, store.terminal?.terminal_id]);
  return (
    <div className="inspector-stack">
      <div className="inspector-actions"><Button size="sm" variant="secondary" onClick={load}>Refresh</Button></div>
      {loading && terminals.length === 0 ? <Skeleton rows={3} label="Loading terminals" /> : null}
      {!loading && terminals.length === 0 ? <EmptyState title="No terminals" /> : null}
      {terminals.slice(0, limit).map((terminal) => (
        <Card key={terminal.terminal_id}>
          <CardHeader title={`Process ${terminal.pid}`} />
          <InlineMeta>
            <span className="status-text">{terminal.status}</span>
            <span className="machine-text">{terminal.cwd}</span>
            <code className="machine-text">{terminal.argv.join(" ")}</code>
          </InlineMeta>
          <Button size="sm" variant="danger" onClick={async () => { await broker.request("terminal.stop", { terminal_id: terminal.terminal_id }); await load(); }}>Stop</Button>
        </Card>
      ))}
      {limit < terminals.length ? <ShowMore onClick={() => setLimit((value) => value + 5)} /> : null}
      <div className="terminal-output"><div className="terminal-toolbar">Current output</div><pre>{store.output || "No output."}</pre></div>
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

function FilesPanel({ broker, project }: { broker: BrokerClient; project: Project | null }) {
  const [path, setPath] = useState("");
  const [entries, setEntries] = useState<FileEntry[]>([]);
  const [file, setFile] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [filterOpen, setFilterOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [editContent, setEditContent] = useState("");
  const [saving, setSaving] = useState(false);

  const saveEditedFile = async () => {
    if (!project || !file) return;
    if (!window.confirm(`Write changes to ${file.path}?`)) return;
    setSaving(true);
    try {
      const updated = await broker.request("project.write", {
        project_id: project.path,
        root: project.path,
        path: file.path,
        content: editContent,
        base_sha256: file.sha256,
        approved: true,
      });
      setFile({ ...file, content: editContent, sha256: updated?.sha256 ?? file.sha256, bytes: updated?.bytes ?? editContent.length });
      setEditing(false);
      toast.success(`Saved ${file.path}`);
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not save file"));
    } finally {
      setSaving(false);
    }
  };
  const [filter, setFilter] = useState("");
  const [limit, setLimit] = useState(200);
  const filterRef = useRef<HTMLInputElement>(null);

  const load = async (nextPath = path) => {
    if (!project) return;
    setLoading(true);
    setLoadError("");
    try {
      const result = await broker.request("project.files", { root: project.path, path: nextPath });
      setEntries(result.entries ?? []);
      setPath(result.path ?? "");
      setFile(null);
      setLimit(200);
    } catch (error) {
      setLoadError(userErrorMessage(error, "Could not load files"));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (broker.status === "connected" && project) void load("");
  }, [broker.status, project?.path]);

  useEffect(() => {
    if (!filterOpen) setFilter("");
    else filterRef.current?.focus();
  }, [filterOpen]);

  if (!project) return <EmptyState title="No project selected" />;

  const segments = path ? path.split("/") : [];
  const crumbs = segments.map((name, index) => ({ name, path: segments.slice(0, index + 1).join("/") }));
  const needle = filter.trim().toLowerCase();
  const visible = needle ? entries.filter((entry) => entry.name.toLowerCase().includes(needle)) : entries;

  return (
    <div className="explorer" data-testid="file-explorer">
      <div className="explorer-toolbar">
        <nav className="explorer-breadcrumb" aria-label="Current folder">
          <button type="button" className="explorer-crumb" title={project.path} onClick={() => void load("")}>
            {project.name}
          </button>
          {crumbs.map((crumb) => (
            <Fragment key={crumb.path}>
              <ChevronRight size={12} className="explorer-crumb-sep" aria-hidden="true" />
              <button type="button" className="explorer-crumb" onClick={() => void load(crumb.path)}>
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
          onClick={() => void load(path)}
        >
          <RefreshCw size={14} className={loading ? "spin" : ""} />
        </button>
      </div>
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
      {file ? (
        <div className="editor">
          <div className="editor-header">
            <button type="button" className="explorer-back" aria-label="Back to files" title="Back to files" onClick={() => { setEditing(false); setFile(null); }}>
              <ChevronLeft size={14} />
            </button>
            <span className="machine-text editor-path">{file.path}</span>
            <span className="machine-text">{file.binary ? "Binary" : formatBytes(file.bytes)}</span>
            {!file.binary ? (
              <Button
                size="sm"
                variant="secondary"
                data-testid="file-edit-toggle"
                onClick={() => {
                  if (!editing) setEditContent(String(file.content ?? ""));
                  setEditing(!editing);
                }}
              >
                {editing ? "Cancel" : "Edit"}
              </Button>
            ) : null}
          </div>
          {editing && !file.binary ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <textarea
                aria-label="Edit file content"
                data-testid="file-editor-textarea"
                value={editContent}
                onChange={(e) => setEditContent(e.target.value)}
                rows={12}
                style={{ fontFamily: "var(--font-mono)", fontSize: 12, padding: 8, borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
              />
              <div>
                <Button size="sm" variant="secondary" data-testid="file-editor-save" loading={saving} onClick={() => void saveEditedFile()}>
                  Save with approval
                </Button>
              </div>
            </div>
          ) : (
            <pre>{file.binary ? "Binary preview is not available. Run a typed command to inspect it." : file.content}</pre>
          )}
          <p className="explorer-note">Read-only preview. Writes require an approved typed intent.</p>
        </div>
      ) : (
        <>
          {loadError ? (
            <div className="explorer-error" role="alert">
              <span>{loadError}</span>
              <Button size="sm" variant="secondary" onClick={() => void load(path)}>Try again</Button>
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
                  onClick={async () => {
                    if (entry.type === "directory") await load(entry.path);
                    else if (entry.type === "file") {
                      try {
                        setFile(await broker.request("project.read", { root: project.path, path: entry.path }));
                      } catch (error) {
                        setLoadError(userErrorMessage(error, "Could not read the file"));
                      }
                    }
                  }}
                >
                  <span className="file-row__icon" aria-hidden="true">
                    {entry.type === "directory" ? <Folder size={14} /> : entry.type === "symlink" ? <Link2 size={14} /> : <FileText size={14} />}
                  </span>
                  <span className="file-row__name">{entry.name}</span>
                  {entry.type === "directory" ? (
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

function DiffPanel({ broker, project }: { broker: BrokerClient; project: Project | null }) {
  const store = useWorkspaceStore();
  const diffDefaults = store.preferences.diff_defaults as { layout?: unknown; word_wrap?: unknown } | undefined;
  const layout = diffDefaults?.layout === "split" ? "split" : "unified";
  const wordWrap = diffDefaults?.word_wrap !== false;
  const [diff, setDiff] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [commitMessage, setCommitMessage] = useState("");
  const [gitBusy, setGitBusy] = useState(false);

  const runGitAction = async (method: "git.stage" | "git.commit" | "git.push" | "git.pr.create", extra: Record<string, unknown> = {}) => {
    if (!project) return;
    if (!window.confirm(`Approve ${method} on ${project.name} (${project.branch})?`)) return;
    setGitBusy(true);
    try {
      await broker.request(method, {
        project_id: project.path,
        root: project.path,
        branch: project.branch,
        approved: true,
        ...extra,
      });
      toast.success(`${method} completed`);
      if (method === "git.commit") setCommitMessage("");
      await load();
    } catch (error) {
      toast.error(userErrorMessage(error, `${method} failed`));
    } finally {
      setGitBusy(false);
    }
  };
  const load = async () => {
    if (!project) return;
    setLoading(true);
    try {
      setDiff(await broker.request("project.diff", { root: project.path }));
    } catch {
      // Preserve the last diff while reconnecting.
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected" && project) void load();
    else setLoading(false);
  }, [broker.status, project?.path]);
  if (!project) return <EmptyState title="No project selected" />;
  const text = typeof diff?.diff === "string" ? diff.diff : "";
  const rows = layout === "split" ? buildSplitDiffRows(text) : [];
  return (
    <div className="inspector-stack">
      <div className="inspector-actions">
        <Button size="sm" variant="secondary" onClick={load}>Refresh diff</Button>
        <span className="status-text" data-testid="diff-layout-label">{layout === "split" ? "Split" : "Unified"}</span>
      </div>
      <div className="inspector-actions" data-testid="git-write-actions" style={{ flexWrap: "wrap", gap: 6 }}>
        <input
          aria-label="Commit message"
          placeholder="Commit message"
          value={commitMessage}
          onChange={(e) => setCommitMessage(e.target.value)}
          data-testid="git-commit-message"
          style={{ flex: "1 1 140px", minWidth: 120, padding: "4px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 12 }}
        />
        <Button size="sm" variant="secondary" disabled={gitBusy} data-testid="git-stage-btn" onClick={() => void runGitAction("git.stage", { paths: ["."] })}>Stage</Button>
        <Button size="sm" variant="secondary" disabled={gitBusy || !commitMessage.trim()} data-testid="git-commit-btn" onClick={() => void runGitAction("git.commit", { message: commitMessage.trim() })}>Commit</Button>
        <Button size="sm" variant="secondary" disabled={gitBusy} data-testid="git-push-btn" onClick={() => void runGitAction("git.push")}>Push</Button>
        <Button size="sm" variant="secondary" disabled={gitBusy} data-testid="git-pr-btn" onClick={() => void runGitAction("git.pr.create", { title: commitMessage.trim() || project.branch })}>Create PR</Button>
      </div>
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

function PullRequestPanel({ broker, project }: { broker: BrokerClient; project: Project | null }) {
  const [result, setResult] = useState<any>(null);
  const [links, setLinks] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const load = async () => {
    if (!project) return;
    setLoading(true);
    try {
      const [prRes, linksRes, runsRes] = await Promise.all([
        broker.request("project.pull_request", { root: project.path }).catch(() => null),
        broker.request("links.list", { project_id: project.path }).catch(() => null),
        broker.request("workflow_runs.list", { project_id: project.path }).catch(() => null),
      ]);
      if (prRes) setResult(prRes);
      if (linksRes && Array.isArray(linksRes.items)) setLinks(linksRes.items);
      if (runsRes && Array.isArray(runsRes.runs)) setRuns(runsRes.runs);
    } catch {
      // Preserve the last pull request while reconnecting.
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected" && project) void load();
    else setLoading(false);
  }, [broker.status, project?.path]);
  if (!project) return <EmptyState title="No project selected" />;
  return (
    <div className="inspector-stack">
      <div className="inspector-actions"><Button size="sm" variant="secondary" onClick={load}>Refresh PR</Button></div>
      {loading ? <Skeleton rows={6} label="Loading pull request" /> : result?.available ? (
        <Card>
          <CardHeader title={`#${result.pull_request.number} ${result.pull_request.title}`} />
          <InlineMeta>
            <span className="status-text">{result.pull_request.state}</span>
            <span>{result.pull_request.headRefName}</span>
            <span>{result.pull_request.baseRefName}</span>
          </InlineMeta>
          <a href={result.pull_request.url} target="_blank" rel="noreferrer">Open pull request</a>
          <pre className="receipt-inline">{JSON.stringify(result.pull_request.statusCheckRollup ?? [], null, 2)}</pre>
        </Card>
      ) : (
        <div>
          <EmptyState title="No pull request" />
          {result?.reason ? <p className="muted">{result.reason}</p> : null}
        </div>
      )}
      {(links.length > 0 || runs.length > 0) ? (
        <Card data-testid="linked-items-card">
          <CardHeader title={`Linked items (${links.length}) and workflow runs (${runs.length})`} />
          {links.map((item: any, i: number) => (
            <div key={item.id ?? i} className="muted">{String(item.title ?? item.id ?? "Linked item")}</div>
          ))}
          {runs.map((run: any, i: number) => (
            <div key={run.id ?? i} className="muted">{String(run.name ?? run.id ?? "Workflow run")} ({String(run.status ?? "unknown")})</div>
          ))}
        </Card>
      ) : null}
    </div>
  );
}

function SubagentsPanel({ broker, thread, onOpenThread }: { broker: BrokerClient; thread: Thread | null; onOpenThread: (threadId: string) => void }) {
  const store = useWorkspaceStore();
  const shared = store.runSnapshot;
  const [loaded, setLoaded] = useState<RunSnapshot | null>(null);
  const [loading, setLoading] = useState(Boolean(thread));
  const [, setClockTick] = useState(0);

  useEffect(() => {
    setLoaded(null);
    setLoading(Boolean(thread));
    if (!thread || broker.status !== "connected") return;
    let cancelled = false;
    void (async () => {
      try {
        const listed = await broker.request("run.list", { thread_id: thread.thread_id, limit: 1 });
        const latest = (listed.runs ?? [])[0];
        if (!latest) return;
        const result = await broker.request("run.get", { run_id: latest.run_id });
        const record = result.run;
        if (cancelled) return;
        setLoaded({
          run_id: record.run_id,
          thread_id: thread.thread_id,
          status: record.status,
          harness_id: record.harness_id,
          model_id: record.model_id,
          permission_mode: record.permission_mode,
          started_at_ms: record.started_at_ms ?? null,
          finished_at_ms: record.finished_at_ms ?? null,
          subagents: Array.isArray(record.subagents) ? record.subagents : [],
          subagents_truncated: Boolean(record.subagents_truncated),
        });
      } catch {
        // Keep the shared snapshot when a reconnect interrupts the fetch.
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [broker, broker.status, thread?.thread_id]);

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
            subagents: incoming ?? base.subagents,
            subagents_truncated: Boolean(payload.subagents_truncated),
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
      <div className="worker-panel-head">
        <div>
          <strong>{workers.length ? `${workers.length} ${workers.length === 1 ? "worker" : "workers"}` : "Workers"}</strong>
          <span>{workers.length ? `${running.length} running / ${snapshot?.status ?? thread.status}` : "Harness-native parallel workers"}</span>
        </div>
        <Button data-testid="start-worker" size="sm" variant="secondary" onClick={() => askParent("Start a worker to ")}><Plus size={14} /> Worker</Button>
      </div>
      {snapshot?.subagents_truncated ? <p className="worker-truncated">Older worker records were trimmed to keep this run bounded.</p> : null}
      {workers.length === 0 ? (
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
    </div>
  );
}

function ApprovalsPanel({ broker, focusRequestId }: { broker: BrokerClient; focusRequestId: string | null }) {
  const [approvals, setApprovals] = useState<ApprovalRequest[]>([]);
  const [loading, setLoading] = useState(true);
  const requestRefs = useRef(new Map<string, HTMLDivElement>());
  const load = async () => {
    setLoading(true);
    try {
      setApprovals((await broker.request("approval.list")).approvals);
    } catch {
      // Preserve the last approval list while reconnecting.
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status !== "connected") return;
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
    await broker.request("approval.decide", { request_id: request.request_id, command_hash: request.command_hash, decision });
    await load();
  };
  return (
    <div className="inspector-stack">
      <div className="inspector-actions"><Button size="sm" variant="secondary" onClick={load}>Refresh</Button></div>
      {loading && approvals.length === 0 ? <Skeleton rows={3} label="Loading approvals" /> : null}
      {!loading && approvals.length === 0 ? <EmptyState title="No pending approvals" /> : null}
      {approvals.map((request) => (
        <div
          key={request.request_id}
          ref={(node) => {
            if (node) requestRefs.current.set(request.request_id, node);
            else requestRefs.current.delete(request.request_id);
          }}
          tabIndex={-1}
          data-approval-request={request.request_id}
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
            <div className="button-row"><Button size="sm" variant="primary" onClick={() => decide(request, "approved")}>Approve</Button><Button size="sm" variant="danger" onClick={() => decide(request, "declined")}>Decline</Button></div>
          </Card>
        </div>
      ))}
    </div>
  );
}

function LogsPanel({ broker }: { broker: BrokerClient }) {
  const store = useWorkspaceStore();
  const [events, setEvents] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [limit, setLimit] = useState(50);
  const load = async () => {
    setLoading(true);
    try {
      setEvents((await broker.request("audit.list", { limit: 200 })).events);
    } catch {
      // Preserve the last event list while reconnecting.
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
  return (
    <div className="inspector-stack">
      <div className="inspector-actions"><Button size="sm" variant="secondary" onClick={load}>Refresh</Button></div>
      {loading && rows.length === 0 ? <Skeleton rows={6} label="Loading logs" /> : null}
      <div className="log">{rows.slice(0, limit).map((row) => <p key={row.key}>{row.text}</p>)}</div>
      {limit < rows.length ? <ShowMore onClick={() => setLimit((value) => value + 50)} /> : null}
    </div>
  );
}

function DevicesPanel({ broker }: { broker: BrokerClient }) {
  const store = useWorkspaceStore();
  const [sessions, setSessions] = useState<HostSession[]>([]);
  const [loading, setLoading] = useState(true);
  const load = async () => {
    setLoading(true);
    try {
      setSessions((await broker.request("sessions.list")).sessions);
    } catch {
      // Preserve the last session list while reconnecting.
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status === "connected") void load();
    else setLoading(false);
  }, [broker.status]);
  return (
    <div className="inspector-stack">
      <Card>
        <CardHeader title={store.host?.name ?? "Unknown host"} />
        <InlineMeta>
          <span>{store.host?.platform ?? "Unknown platform"}</span>
          <span className="machine-text">{store.host?.id ?? ""}</span>
        </InlineMeta>
      </Card>
      <div className="inspector-actions"><Button size="sm" variant="secondary" onClick={load}>Refresh sessions</Button></div>
      {loading && sessions.length === 0 ? <Skeleton rows={3} label="Loading sessions" /> : null}
      {!loading && sessions.length === 0 ? <EmptyState title="No sessions" /> : null}
      {sessions.map((session) => (
        <Card key={session.client_id}>
          <CardHeader title={session.client_id} />
          <InlineMeta>
            <span>Owner {session.owner}</span>
            {session.connected ? <span className="status-text status-success">Connected</span> : <Badge tone="warning">Offline</Badge>}
          </InlineMeta>
          <Button size="sm" variant="danger" onClick={async () => { await broker.request("sessions.revoke", { client_id: session.client_id }); await load(); }}>Revoke</Button>
        </Card>
      ))}
    </div>
  );
}

function SideChatPanel({ broker, thread }: { broker: BrokerClient; thread: Thread | null }) {
  const [messages, setMessages] = useState<any[]>([]);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(Boolean(thread));
  const [limit, setLimit] = useState(20);
  const load = async () => {
    if (!thread) {
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const detail = await broker.request("thread.get", { thread_id: thread.thread_id });
      setMessages((detail.messages ?? []).filter((message: any) => message.kind === "side"));
    } catch {
      // Preserve the last side-chat messages while reconnecting.
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    void load();
  }, [thread?.thread_id]);
  if (!thread) return <EmptyState title="No thread selected" />;
  return (
    <div className="inspector-stack">
      {loading ? <Skeleton rows={3} label="Loading side chat" /> : null}
      <div className="message-list">{messages.slice(0, limit).map((message) => <article key={message.message_id} className="message"><p>{message.content}</p></article>)}</div>
      {limit < messages.length ? <ShowMore onClick={() => setLimit((value) => value + 20)} /> : null}
      <label htmlFor="side-chat">Side chat message</label>
      <textarea id="side-chat" rows={3} value={draft} onChange={(event) => setDraft(event.target.value)} />
      <Button variant="primary" onClick={async () => { await broker.request("thread.message", { thread_id: thread.thread_id, role: "user", kind: "side", content: draft }); setDraft(""); await load(); }} disabled={!draft.trim()}>Send side chat</Button>
    </div>
  );
}
