import { ChevronDown, ChevronRight, CircleAlert, FolderGit2, GitPullRequest, Pin, Plus, Search } from "lucide-react";
import { useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { flushSync } from "react-dom";
import { elapsed, type Thread } from "../lib/workspace-types";
import { projectDisplayLabel } from "../lib/project-label";
import type { BrokerClient, Capabilities } from "../lib/protocol";
import { Button, Input, ShowMore } from "../components/ui";
import { ExternalLink } from "../components/ExternalLink";
import { clampThreadSidebarWidth, THREAD_SIDEBAR_MAX, THREAD_SIDEBAR_MIN } from "../state/store";

export interface ThreadRowAction {
  kind: "pin" | "attach";
  threadId: string;
}

interface ProjectThreadGroup {
  id: string;
  label: string;
  project: string | null;
  archived: boolean;
  latest: number;
  threads: Thread[];
}

function threadStatusRank(thread: Thread): number {
  if (thread.pinned) return 0;
  if (thread.status === "working") return 1;
  if (thread.status === "active") return 2;
  if (thread.status === "snoozed") return 3;
  return 4;
}

function animateFold(update: () => void) {
  const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  const candidate = document as Document & { startViewTransition?: (callback: () => void) => unknown };
  if (reduced || !candidate.startViewTransition) {
    update();
    return;
  }
  candidate.startViewTransition(() => flushSync(update));
}

function capabilityLabels(thread: Thread, capabilities: Capabilities | null) {
  const harness = capabilities?.harnesses.find((item) => item.id === thread.harness_id);
  const model = harness?.models.find((item) => item.id === thread.model_id);
  const effort = model?.efforts.find((item) => item.id === thread.effort_id);
  return {
    harness: harness?.name ?? thread.harness_id,
    model: model?.name ?? thread.model_id,
    effort: effort?.name ?? thread.effort_id,
  };
}

export function ThreadList({
  broker,
  threads,
  activeThreadId,
  query,
  onSelect,
  onCreate,
  onSearch,
  onTogglePin,
  onDropFile,
  approvalThreadIds,
  hidden,
  width,
  onWidthChange,
  loading = false,
  error = null,
  onRetry,
  capabilities = null,
  workerCounts = null,
  busyAction = null,
}: {
  broker?: BrokerClient;
  threads: Thread[];
  activeThreadId: string | null;
  query: string;
  onSelect: (threadId: string) => void;
  onCreate: () => void;
  onSearch: (query: string) => void;
  onTogglePin: (thread: Thread) => void;
  onDropFile: (threadId: string, file: File) => void;
  approvalThreadIds: Set<string>;
  hidden: boolean;
  width: number;
  onWidthChange: (width: number) => void;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  capabilities?: Capabilities | null;
  workerCounts?: Map<string, number> | null;
  busyAction?: ThreadRowAction | null;
}) {
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [limits, setLimits] = useState<Record<string, number>>({});
  const drag = useRef<{ pointerId: number; startX: number; startWidth: number; latest: number } | null>(null);
  const visible = useMemo(() => threads, [threads]);
  const groupedThreads = useMemo<ProjectThreadGroup[]>(() => {
    const current = visible.filter((thread) => !(thread.archived || thread.status === "archived"));
    const archived = visible.filter((thread) => thread.archived || thread.status === "archived");
    const sortThreads = (items: Thread[]) =>
      items.slice().sort((a, b) => threadStatusRank(a) - threadStatusRank(b) || b.updated_at_ms - a.updated_at_ms);
    const byProject = new Map<string, Thread[]>();
    for (const thread of current) {
      const project = (thread.project ?? "").trim();
      const items = byProject.get(project) ?? [];
      items.push(thread);
      byProject.set(project, items);
    }
    const groups: ProjectThreadGroup[] = [...byProject.entries()].map(([project, items]) => ({
      id: `project:${project || "__none__"}`,
      label: projectDisplayLabel(project),
      project: project || null,
      archived: false,
      latest: Math.max(...items.map((thread) => thread.updated_at_ms)),
      threads: sortThreads(items),
    }));
    groups.sort((a, b) => {
      if (!a.project && b.project) return 1;
      if (a.project && !b.project) return -1;
      return b.latest - a.latest;
    });
    if (archived.length > 0) {
      groups.push({
        id: "archived",
        label: "Archived",
        project: null,
        archived: true,
        latest: Math.max(...archived.map((thread) => thread.updated_at_ms)),
        threads: archived.slice().sort((a, b) => b.updated_at_ms - a.updated_at_ms),
      });
    }
    return groups;
  }, [visible]);
  const searchText = query.trim();
  const showEmpty = !loading && !error && visible.length === 0;

  const resizeKey = (event: KeyboardEvent<HTMLDivElement>) => {
    let next: number | null = null;
    const step = event.shiftKey ? 64 : 16;
    if (event.key === "ArrowLeft") next = width - step;
    if (event.key === "ArrowRight") next = width + step;
    if (event.key === "Home") next = THREAD_SIDEBAR_MIN;
    if (event.key === "End") next = THREAD_SIDEBAR_MAX;
    if (next === null) return;
    event.preventDefault();
    onWidthChange(clampThreadSidebarWidth(next));
  };

  const startResize = (event: PointerEvent<HTMLDivElement>) => {
    if (hidden) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { pointerId: event.pointerId, startX: event.clientX, startWidth: width, latest: width };
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
  };

  const moveResize = (event: PointerEvent<HTMLDivElement>) => {
    const active = drag.current;
    if (!active || active.pointerId !== event.pointerId) return;
    const next = clampThreadSidebarWidth(active.startWidth + event.clientX - active.startX);
    active.latest = next;
    const body = event.currentTarget.closest(".ide-body");
    if (body instanceof HTMLElement) body.style.setProperty("--ob-thread-width", `${next}px`);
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
    <aside
      id="workspace-thread-list"
      className="thread-list"
      aria-label="Threads"
      aria-hidden={hidden || undefined}
      aria-busy={loading || Boolean(busyAction) || undefined}
      hidden={hidden}
      data-testid="thread-list"
      data-loading={loading ? "true" : "false"}
    >
      <div className="thread-list-header">
        <div className="thread-search">
          <Search size={14} aria-hidden="true" />
          <Input
            aria-label="Search threads"
            placeholder="Search"
            value={query}
            onChange={(event) => onSearch(event.target.value)}
          />
        </div>
        <div className="thread-list-header-actions">
          {loading && visible.length > 0 && !error ? (
            <span className="spinner thread-list-refresh-spinner" role="status" aria-label="Refreshing threads" data-testid="thread-list-refresh-spinner" />
          ) : null}
          <Button id="nt" variant="ghost" size="sm" onClick={onCreate}>
            <Plus size={14} aria-hidden="true" />
            New thread
          </Button>
        </div>
      </div>

      {error ? (
        <div className="thread-list-alert" role="alert" data-testid="thread-list-error">
          <CircleAlert size={14} aria-hidden="true" />
          <div className="thread-list-alert-body">
            <p>{error}</p>
            {onRetry ? (
              <Button variant="secondary" size="sm" data-testid="thread-list-retry" onClick={onRetry}>
                Retry
              </Button>
            ) : null}
          </div>
        </div>
      ) : null}

      {loading && !error && visible.length === 0 ? (
        <div className="thread-list-skeleton" data-testid="thread-list-skeleton" role="status" aria-live="polite" aria-label="Loading threads">
          <div className="thread-list-skeleton-head" aria-hidden="true">
            <span className="spinner" />
          </div>
          {[0, 1, 2, 3].map((index) => (
            <div className="thread-row-skeleton" key={index} aria-hidden="true">
              <span className="skeleton-line skeleton-title" />
              <span className="skeleton-line skeleton-meta" />
            </div>
          ))}
        </div>
      ) : null}

      {showEmpty ? (
        searchText ? (
          <div className="thread-list-empty" data-testid="thread-list-no-results">
            <p>No threads match &quot;{searchText}&quot;</p>
            <Button variant="ghost" size="sm" onClick={() => onSearch("")}>Clear search</Button>
          </div>
        ) : (
          <div className="thread-list-empty" data-testid="thread-list-empty">
            <p>No threads yet</p>
            <Button variant="ghost" size="sm" onClick={onCreate}>
              <Plus size={13} aria-hidden="true" />
              New thread
            </Button>
          </div>
        )
      ) : null}

      {groupedThreads.length > 0 ? (
        <div className="thread-groups" role="list" aria-label="Projects and threads">
          {groupedThreads.map((group) => {
            const items = group.threads;
            const isCollapsed = collapsed[group.id] ?? group.archived;
            const limit = limits[group.id] ?? 5;
            return (
              <section
                key={group.id}
                className="thread-group"
                aria-label={group.label}
                data-testid={group.archived ? "thread-archived-group" : "thread-project-group"}
                data-project={group.project ?? undefined}
              >
                <button
                  className="group-heading"
                  aria-expanded={!isCollapsed}
                  onClick={() => animateFold(() => setCollapsed((state) => ({ ...state, [group.id]: !isCollapsed })))}
                >
                  {isCollapsed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}
                  {group.project ? <FolderGit2 size={12} aria-hidden="true" /> : null}
                  <span className="group-label" title={group.project ?? undefined}>{group.label}</span>
                  <span className="group-count">{group.threads.length}</span>
                </button>
                {!isCollapsed ? (
                  <div className="thread-group-items">
                    {items.slice(0, limit).map((thread) => {
                      const needsApproval = approvalThreadIds.has(thread.thread_id);
                      const labels = capabilityLabels(thread, capabilities);
                      const queueCount = thread.pending_queue_count ?? 0;
                      const rowBusy = busyAction?.threadId === thread.thread_id ? busyAction.kind : null;
                      const pinning = rowBusy === "pin";
                      const attaching = rowBusy === "attach";
                      return (
                        <div
                          key={thread.thread_id}
                          role="listitem"
                          className={`thread-row ${activeThreadId === thread.thread_id ? "selected" : ""}`}
                          data-status={thread.status}
                          data-testid="thread-row"
                          data-thread-id={thread.thread_id}
                          data-queue-count={queueCount}
                          data-draft={thread.draft ? "true" : "false"}
                          data-busy={rowBusy ?? undefined}
                          aria-busy={rowBusy ? "true" : undefined}
                          aria-current={activeThreadId === thread.thread_id ? "true" : undefined}
                          tabIndex={0}
                          onClick={() => onSelect(thread.thread_id)}
                          onKeyDown={(event) => {
                            if (event.key === "Enter" || event.key === " ") {
                              event.preventDefault();
                              onSelect(thread.thread_id);
                            }
                            if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                              event.preventDefault();
                              const rows = Array.from(event.currentTarget.parentElement?.querySelectorAll<HTMLElement>(".thread-row") ?? []);
                              const index = rows.indexOf(event.currentTarget);
                              const next = event.key === "ArrowDown" ? rows[index + 1] : rows[index - 1];
                              next?.focus();
                            }
                            if (event.key === "Home" || event.key === "End") {
                              event.preventDefault();
                              const rows = Array.from(event.currentTarget.parentElement?.querySelectorAll<HTMLElement>(".thread-row") ?? []);
                              (event.key === "Home" ? rows[0] : rows[rows.length - 1])?.focus();
                            }
                          }}
                          onDragOver={(event) => event.preventDefault()}
                          onDrop={(event) => {
                            event.preventDefault();
                            if (busyAction) return;
                            const file = event.dataTransfer.files[0];
                            if (file) onDropFile(thread.thread_id, file);
                          }}
                        >
                          <div className="thread-row-main">
                            <div className="thread-row-title">
                              {needsApproval ? <CircleAlert className="thread-row-alert" size={13} aria-label="Approval needed" /> : null}
                              {attaching ? (
                                <span
                                  className="spinner thread-row-action-spinner"
                                  role="status"
                                  aria-label="Attaching file"
                                  data-testid={`thread-attach-spinner-${thread.thread_id}`}
                                />
                              ) : null}
                              <p className="thread-title">{thread.title}</p>
                            </div>
                            {thread.archived || thread.status === "archived" ? (
                              <div className="thread-meta">
                                <FolderGit2 size={11} aria-hidden="true" />
                                <span title={thread.project ?? undefined}>{projectDisplayLabel(thread.project)}</span>
                                {thread.branch ? <span className="thread-branch-text">{thread.branch}</span> : null}
                              </div>
                            ) : thread.branch ? (
                              <div className="thread-meta">
                                <span className="thread-branch-text">{thread.branch}</span>
                              </div>
                            ) : null}
                            {thread.worktree ? (
                              <div className="thread-meta thread-worktree-meta">
                                <span title={thread.worktree}>{thread.worktree}</span>
                              </div>
                            ) : null}
                            <div className="thread-meta thread-capabilities">
                              <span title={labels.harness}>{labels.harness}</span>
                              <span title={labels.model}>{labels.model}</span>
                              <span title={labels.effort}>{labels.effort}</span>
                            </div>
                            <div className="thread-row-badges">
                              <span className="thread-status-label" data-testid="thread-status-label">{thread.status}</span>
                              {thread.draft ? (
                                <span className="thread-badge thread-badge-draft" data-testid="thread-draft-badge">Draft</span>
                              ) : null}
                              {queueCount > 0 ? (
                                <span className="thread-badge thread-badge-queue" data-testid="thread-queue-badge">
                                  {queueCount} queued
                                </span>
                              ) : null}
                              {(workerCounts?.get(thread.thread_id) ?? 0) > 0 ? (
                                <span
                                  className="thread-badge thread-badge-worker"
                                  data-testid={`thread-worker-badge-${thread.thread_id}`}
                                  title="Orchestrated workers"
                                >
                                  {workerCounts?.get(thread.thread_id)} {workerCounts?.get(thread.thread_id) === 1 ? "worker" : "workers"}
                                </span>
                              ) : null}
                            </div>
                          </div>
                          <div className="thread-row-side">
                            <span className="thread-time">{elapsed(thread.updated_at_ms)}</span>
                            {thread.pr_url ? (
                              <ExternalLink
                                broker={broker}
                                className="thread-pr-link"
                                href={thread.pr_url}
                                aria-label="Pull request"
                                title="Pull request"
                              >
                                <GitPullRequest size={12} aria-hidden="true" />
                              </ExternalLink>
                            ) : null}
                            <span
                              className={`thread-status-indicator thread-status-${thread.status}`}
                              title={thread.status}
                              role="img"
                              aria-label={thread.status}
                            >
                              <span className="status-dot" aria-hidden="true" />
                            </span>
                            <button
                              type="button"
                              className="pin-button"
                              data-testid={`thread-pin-${thread.thread_id}`}
                              data-loading={pinning ? "true" : "false"}
                              aria-busy={pinning || undefined}
                              aria-label={pinning ? "Updating thread pin" : thread.pinned ? "Unpin thread" : "Pin thread"}
                              disabled={busyAction !== null}
                              onClick={(event) => { event.stopPropagation(); onTogglePin(thread); }}
                            >
                              {pinning ? <span className="spinner" aria-hidden="true" /> : <Pin size={13} fill={thread.pinned ? "currentColor" : "none"} />}
                            </button>
                          </div>
                        </div>
                      );
                    })}
                    {limit < items.length ? <ShowMore onClick={() => setLimits((state) => ({ ...state, [group.id]: limit + 5 }))} /> : null}
                  </div>
                ) : null}
              </section>
            );
          })}
        </div>
      ) : null}

      <div
        className="thread-resize-seam"
        role="separator"
        aria-label="Resize thread sidebar"
        aria-orientation="vertical"
        aria-controls="workspace-thread-list"
        aria-valuemin={THREAD_SIDEBAR_MIN}
        aria-valuemax={THREAD_SIDEBAR_MAX}
        aria-valuenow={width}
        aria-valuetext={`${width} pixels`}
        tabIndex={0}
        data-testid="thread-list-resize"
        onKeyDown={resizeKey}
        onPointerDown={startResize}
        onPointerMove={moveResize}
        onPointerUp={endResize}
        onPointerCancel={endResize}
      />
    </aside>
  );
}
