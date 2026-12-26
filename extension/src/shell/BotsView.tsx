import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { Button, EmptyState, ShowMore, Skeleton } from "../components/ui";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import { approvalPending, elapsed, eventLabel, type ApprovalRequest, type Automation, type Connector, type Project, type Thread } from "../lib/workspace-types";

type BotsTab = "home" | "chats" | "activity" | "connectors" | "files" | "people";

const TABS: Array<{ id: BotsTab; label: string }> = [
  { id: "home", label: "Home" },
  { id: "chats", label: "Chats" },
  { id: "activity", label: "Activity" },
  { id: "connectors", label: "Connectors" },
  { id: "files", label: "Files" },
  { id: "people", label: "People" },
];

const THREAD_STATUS_LABELS: Record<string, string> = {
  active: "Active",
  working: "Working",
  settled: "Settled",
  snoozed: "Snoozed",
  archived: "Archived",
};

const THREAD_STATUS_ORDER: Record<string, number> = {
  working: 0,
  active: 1,
  settled: 2,
  snoozed: 3,
  archived: 4,
};

interface AuditEvent {
  seq: number;
  event: string;
}

interface FileEntry {
  name: string;
  path: string;
  type: "file" | "directory";
  bytes?: number;
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function isAuditEvent(value: unknown): value is AuditEvent {
  return Boolean(
    value &&
      typeof value === "object" &&
      typeof (value as AuditEvent).seq === "number" &&
      typeof (value as AuditEvent).event === "string",
  );
}

function isFileEntry(value: unknown): value is FileEntry {
  return Boolean(
    value &&
      typeof value === "object" &&
      typeof (value as FileEntry).name === "string" &&
      ((value as FileEntry).type === "file" || (value as FileEntry).type === "directory"),
  );
}

function threadStatusLabel(status: string): string {
  return THREAD_STATUS_LABELS[status] ?? status.replaceAll("_", " ").replace(/^\w/, (character) => character.toUpperCase());
}

export function BotsView({
  broker,
  project,
  onOpenThread,
  onOpenView,
  onOpenExplorer,
}: {
  broker: BrokerClient;
  project: Project | null;
  onOpenThread: (threadId: string) => void;
  onOpenView: (view: "projects" | "threads" | "automations" | "connectors") => void;
  onOpenExplorer: () => void;
}) {
  const [tab, setTab] = useState<BotsTab>("home");
  const [threads, setThreads] = useState<Thread[] | null>(null);
  const [automations, setAutomations] = useState<Automation[] | null>(null);
  const [connectors, setConnectors] = useState<Connector[] | null>(null);
  const [events, setEvents] = useState<AuditEvent[] | null>(null);
  const [approvals, setApprovals] = useState<ApprovalRequest[] | null>(null);
  const [files, setFiles] = useState<FileEntry[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [chatLimit, setChatLimit] = useState(6);
  const [activityLimit, setActivityLimit] = useState(50);
  const [fileLimit, setFileLimit] = useState(12);
  const loadSequence = useRef(0);
  const projectPath = project?.path ?? "";
  const projectId = project?.id || projectPath;

  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true);
    const requests: Array<Promise<unknown>> = [
      broker.request("thread.list"),
      broker.request("automation.list"),
      broker.request("connector.list"),
      broker.request("audit.list", { limit: 200 }),
      broker.request("approval.list"),
    ];
    if (projectPath) {
      requests.push(broker.request("project.files", { project_id: projectId, root: projectPath, path: "" }));
    }
    const settled = await Promise.allSettled(requests);
    if (sequence !== loadSequence.current) return;
    const [threadResult, automationResult, connectorResult, auditResult, approvalResult, fileResult] = settled;
    if (threadResult?.status === "fulfilled") {
      const list = asRecord(threadResult.value).threads;
      setThreads(Array.isArray(list) ? (list as Thread[]) : []);
    }
    if (automationResult?.status === "fulfilled") {
      const list = asRecord(automationResult.value).automations;
      setAutomations(Array.isArray(list) ? (list as Automation[]) : []);
    }
    if (connectorResult?.status === "fulfilled") {
      const list = asRecord(connectorResult.value).connectors;
      setConnectors(Array.isArray(list) ? (list as Connector[]) : []);
    }
    if (auditResult?.status === "fulfilled") {
      const list = asRecord(auditResult.value).events;
      setEvents(Array.isArray(list) ? list.filter(isAuditEvent) : []);
    }
    if (approvalResult?.status === "fulfilled") {
      const list = asRecord(approvalResult.value).approvals;
      setApprovals(Array.isArray(list) ? (list as ApprovalRequest[]) : []);
    }
    if (fileResult?.status === "fulfilled") {
      const list = asRecord(fileResult.value).entries;
      setFiles(Array.isArray(list) ? list.filter(isFileEntry) : []);
    } else if (!projectPath) {
      setFiles(null);
    }
    const failure = settled.find((item): item is PromiseRejectedResult => item.status === "rejected");
    setError(failure ? userErrorMessage(failure.reason, "Could not load bots.") : null);
    setLoading(false);
  }, [broker, projectId, projectPath]);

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

  const hasLoaded =
    threads !== null || automations !== null || connectors !== null || events !== null || approvals !== null || files !== null;
  const sortedThreads = useMemo(() => {
    return [...(threads ?? [])].sort((left, right) => {
      const statusOrder = (THREAD_STATUS_ORDER[left.status] ?? 9) - (THREAD_STATUS_ORDER[right.status] ?? 9);
      if (statusOrder !== 0) return statusOrder;
      return (right.updated_at_ms ?? 0) - (left.updated_at_ms ?? 0);
    });
  }, [threads]);
  const sortedEvents = useMemo(() => [...(events ?? [])].sort((left, right) => right.seq - left.seq), [events]);
  const workingCount = sortedThreads.filter((thread) => thread.status === "working").length;
  const pendingApprovals = (approvals ?? []).filter(approvalPending).length;
  const enabledAutomations = (automations ?? []).filter((automation) => automation.enabled).length;
  const verifiedConnectors = (connectors ?? []).filter((connector) => connector.verified).length;

  const onTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex = index;
    if (event.key === "ArrowRight") nextIndex = (index + 1) % TABS.length;
    else if (event.key === "ArrowLeft") nextIndex = (index - 1 + TABS.length) % TABS.length;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = TABS.length - 1;
    else return;
    event.preventDefault();
    const target = TABS[nextIndex];
    if (!target) return;
    setTab(target.id);
    document.getElementById(`bots-tab-${target.id}`)?.focus();
  };

  return (
    <div className="view-stack" data-testid="bots-view">
      <header className="view-header">
        <h1>Bots</h1>
        <div className="view-header-actions">
          <Button variant="secondary" data-testid="bots-refresh" onClick={() => void load()} loading={loading}>
            Refresh
          </Button>
        </div>
      </header>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="bots-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="bots-retry" onClick={() => void load()} loading={loading}>
            Retry
          </Button>
        </div>
      ) : null}
      {!hasLoaded && loading ? <Skeleton rows={6} label="Loading bots" /> : null}
      {!hasLoaded && !loading && !error ? <EmptyState title="Connect the runtime to load bots" /> : null}
      {hasLoaded ? (
        <>
          <div className="bots-tabs" role="tablist" aria-label="Bot panels">
            {TABS.map((item, index) => (
              <button
                key={item.id}
                id={`bots-tab-${item.id}`}
                type="button"
                role="tab"
                className={`bots-tab ${tab === item.id ? "active" : ""}`}
                aria-selected={tab === item.id}
                aria-controls={`bots-panel-${item.id}`}
                tabIndex={tab === item.id ? 0 : -1}
                data-testid={`bots-tab-${item.id}`}
                onClick={() => setTab(item.id)}
                onKeyDown={(event) => onTabKeyDown(event, index)}
              >
                {item.label}
              </button>
            ))}
          </div>
          <section
            id={`bots-panel-${tab}`}
            role="tabpanel"
            aria-labelledby={`bots-tab-${tab}`}
            className="bots-panel"
            data-testid={`bots-panel-${tab}`}
          >
            {tab === "home" ? (
              <div className="bots-section">
                <div className="bots-section-header">
                  <h2>Bot home</h2>
                </div>
                <dl className="bots-facts" data-testid="bots-home">
                  <div className="bots-fact">
                    <dt>Chats</dt>
                    <dd>{threads === null ? "Unavailable" : threads.length}</dd>
                  </div>
                  <div className="bots-fact">
                    <dt>Working now</dt>
                    <dd>{threads === null ? "Unavailable" : workingCount}</dd>
                  </div>
                  <div className="bots-fact">
                    <dt>Waiting for approval</dt>
                    <dd>{approvals === null ? "Unavailable" : pendingApprovals}</dd>
                  </div>
                  <div className="bots-fact">
                    <dt>Automations enabled</dt>
                    <dd>{automations === null ? "Unavailable" : `${enabledAutomations} of ${automations.length}`}</dd>
                  </div>
                  <div className="bots-fact">
                    <dt>Connectors ready</dt>
                    <dd>{connectors === null ? "Unavailable" : `${verifiedConnectors} of ${connectors.length}`}</dd>
                  </div>
                </dl>
                <div className="button-row">
                  <Button size="sm" variant="secondary" onClick={() => onOpenView("threads")}>
                    Open threads
                  </Button>
                  <Button size="sm" variant="secondary" onClick={() => onOpenView("automations")}>
                    Open automations
                  </Button>
                  <Button size="sm" variant="secondary" onClick={() => onOpenView("connectors")}>
                    Manage connectors
                  </Button>
                </div>
              </div>
            ) : null}
            {tab === "chats" ? (
              <div className="bots-section" data-testid="bots-chats">
                <div className="bots-section-header">
                  <h2>Bot chats</h2>
                  <Button size="sm" variant="secondary" onClick={() => onOpenView("threads")}>
                    Open threads
                  </Button>
                </div>
                {threads === null ? <div className="resource-empty">Chats are unavailable. Retry above.</div> : null}
                {threads !== null && sortedThreads.length === 0 ? (
                  <EmptyState title="No chats yet" detail="Start a thread in Threads and Tasks. Bot chats appear here." />
                ) : null}
                {sortedThreads.length > 0 ? (
                  <>
                    <div className="bots-list">
                      {sortedThreads.slice(0, chatLimit).map((thread) => (
                        <div className="bots-row" key={thread.thread_id} data-testid="bots-chat-row">
                          <div className="bots-row-main">
                            <span className="bots-row-title">{thread.title || "Untitled thread"}</span>
                            <span className="bots-row-meta">
                              <span className="status-text">{threadStatusLabel(thread.status)}</span>
                              {Number.isFinite(thread.updated_at_ms) ? (
                                <span>Updated {elapsed(thread.updated_at_ms)} ago</span>
                              ) : null}
                            </span>
                          </div>
                          <div className="bots-row-side">
                            <Button size="sm" variant="secondary" onClick={() => onOpenThread(thread.thread_id)}>
                              Open
                            </Button>
                          </div>
                        </div>
                      ))}
                    </div>
                    {chatLimit < sortedThreads.length ? (
                      <ShowMore onClick={() => setChatLimit((value) => value + 6)} />
                    ) : null}
                  </>
                ) : null}
              </div>
            ) : null}
            {tab === "activity" ? (
              <div className="bots-section" data-testid="bots-activity">
                <div className="bots-section-header">
                  <h2>Recent activity</h2>
                </div>
                {events === null ? <div className="resource-empty">Activity is unavailable. Retry above.</div> : null}
                {events !== null && sortedEvents.length === 0 ? (
                  <div className="resource-empty">No activity yet. Runtime audit events appear here as you work.</div>
                ) : null}
                {sortedEvents.length > 0 ? (
                  <>
                    <div className="log bots-log">
                      {sortedEvents.slice(0, activityLimit).map((event) => (
                        <p key={event.seq}>
                          #{event.seq} {eventLabel(event.event)}
                        </p>
                      ))}
                    </div>
                    {activityLimit < sortedEvents.length ? (
                      <ShowMore onClick={() => setActivityLimit((value) => value + 50)} />
                    ) : null}
                  </>
                ) : null}
              </div>
            ) : null}
            {tab === "connectors" ? (
              <div className="bots-section" data-testid="bots-connectors">
                <div className="bots-section-header">
                  <h2>Connectors</h2>
                  <Button size="sm" variant="secondary" onClick={() => onOpenView("connectors")}>
                    Manage connectors
                  </Button>
                </div>
                {connectors === null ? <div className="resource-empty">Connectors are unavailable. Retry above.</div> : null}
                {connectors !== null && connectors.length === 0 ? (
                  <EmptyState title="No connectors" detail="Configure services and webhooks to connect bots to your tools." />
                ) : null}
                {connectors !== null && connectors.length > 0 ? (
                  <div className="bots-list">
                    {connectors.map((connector) => (
                      <div className="bots-row" key={connector.id} data-testid="bots-connector-row">
                        <div className="bots-row-main">
                          <span className="bots-row-title">{connector.name || connector.id}</span>
                        </div>
                        <div className="bots-row-side">
                          {connector.verified ? <span className="status-text status-success">Configured and verified</span> : null}
                          {!connector.verified && connector.configured ? (
                            <span className="status-text status-warning">Configured, not verified</span>
                          ) : null}
                          {!connector.configured ? <span className="status-text">Not configured</span> : null}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : null}
              </div>
            ) : null}
            {tab === "files" ? (
              <div className="bots-section" data-testid="bots-files">
                <div className="bots-section-header">
                  <h2>Files</h2>
                  {project ? (
                    <Button size="sm" variant="secondary" onClick={onOpenExplorer}>
                      Open explorer
                    </Button>
                  ) : (
                    <Button size="sm" variant="secondary" onClick={() => onOpenView("projects")}>
                      Choose project
                    </Button>
                  )}
                </div>
                {!project ? (
                  <EmptyState title="No project selected" detail="Choose a project to browse its files here." />
                ) : null}
                {project && files === null ? <div className="resource-empty">Files are unavailable. Retry above.</div> : null}
                {project && files !== null && files.length === 0 ? <EmptyState title="No files in this workspace" /> : null}
                {project && files !== null && files.length > 0 ? (
                  <>
                    <div className="bots-list">
                      {files.slice(0, fileLimit).map((entry) => (
                        <div className="bots-row" key={entry.path || entry.name} data-testid="bots-file-row">
                          <div className="bots-row-main">
                            <span className="bots-row-title">{entry.name}</span>
                          </div>
                          <div className="bots-row-side">
                            <span className="status-text">{entry.type === "directory" ? "Folder" : "File"}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                    {fileLimit < files.length ? <ShowMore onClick={() => setFileLimit((value) => value + 12)} /> : null}
                  </>
                ) : null}
              </div>
            ) : null}
            {tab === "people" ? (
              <div className="bots-section" data-testid="bots-people">
                <div className="bots-section-header">
                  <h2>People</h2>
                </div>
                <div className="resource-empty">
                  Not applicable in a single-user local runtime. Device and access-control schemas preserve host and environment
                  identity for future sharing without fabricating a multi-user identity model.
                </div>
              </div>
            ) : null}
          </section>
        </>
      ) : null}
    </div>
  );
}
