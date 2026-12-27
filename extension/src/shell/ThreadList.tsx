import { AtSign, ChevronDown, ChevronRight, CircleAlert, FolderGit2, GitPullRequest, Pin, Plus, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { flushSync } from "react-dom";
import { elapsed, type Thread } from "../lib/workspace-types";
import type { BrokerClient, Capabilities } from "../lib/protocol";
import { Button, Input, ShowMore } from "../components/ui";
import { ExternalLink } from "../components/ExternalLink";
import { clampThreadSidebarWidth, THREAD_SIDEBAR_MAX, THREAD_SIDEBAR_MIN } from "../state/store";
import { useWorkspaceStore } from "../state/store";
import { listDecoratedTabs } from "../lib/tab-aliases";
import type { BrowserTab } from "../lib/chrome";
import { tabMentionToken } from "../lib/tab-mentions";
import { TabMentionPicker } from "./TabMentionPicker";

const GROUPS: Array<{ id: string; label: string; test: (thread: Thread) => boolean }> = [
  { id: "pinned", label: "Pinned", test: (thread) => thread.pinned && !thread.archived },
  { id: "active", label: "Active", test: (thread) => !thread.pinned && thread.status === "active" && !thread.archived },
  { id: "working", label: "Working", test: (thread) => !thread.pinned && thread.status === "working" && !thread.archived },
  { id: "settled", label: "Settled", test: (thread) => !thread.pinned && thread.status === "settled" && !thread.archived },
  { id: "snoozed", label: "Snoozed", test: (thread) => !thread.pinned && thread.status === "snoozed" && !thread.archived },
  { id: "archived", label: "Archived", test: (thread) => thread.archived || thread.status === "archived" },
];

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
}) {
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({ archived: true });
  const [limits, setLimits] = useState<Record<string, number>>({});
  const [mentionOpen, setMentionOpen] = useState(false);
  const [mentionQuery, setMentionQuery] = useState("");
  const [mentionLoading, setMentionLoading] = useState(false);
  const mentionRootRef = useRef<HTMLDivElement>(null);
  const tabs = useWorkspaceStore((state) => state.tabs);
  const drag = useRef<{ pointerId: number; startX: number; startWidth: number; latest: number } | null>(null);
  const visible = useMemo(() => threads, [threads]);
  const searchText = query.trim();
  const showEmpty = !loading && !error && visible.length === 0;

  useEffect(() => {
    if (!mentionOpen) return;
    const onPointerDown = (event: globalThis.PointerEvent) => {
      if (!mentionRootRef.current?.contains(event.target as Node)) setMentionOpen(false);
    };
    window.addEventListener("pointerdown", onPointerDown);
    return () => window.removeEventListener("pointerdown", onPointerDown);
  }, [mentionOpen]);

  const refreshMentionTabs = async () => {
    setMentionLoading(true);
    try {
      const result = await listDecoratedTabs(useWorkspaceStore.getState().scope);
      useWorkspaceStore.getState().setTabs(result.tabs, result.windows);
    } catch {
      // Keep the last tab snapshot when Chrome tab access fails.
    } finally {
      setMentionLoading(false);
    }
  };

  const toggleMentionPicker = () => {
    if (!activeThreadId) return;
    if (mentionOpen) {
      setMentionOpen(false);
      setMentionQuery("");
      return;
    }
    setMentionQuery("");
    setMentionOpen(true);
    void refreshMentionTabs();
  };

  const selectTabMention = (tab: BrowserTab) => {
    useWorkspaceStore.getState().requestComposer(`${tabMentionToken(tab.tab_id)} `);
    setMentionOpen(false);
    setMentionQuery("");
  };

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
      aria-busy={loading || undefined}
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
        <Button variant="ghost" size="sm" onClick={onCreate}>
          <Plus size={14} aria-hidden="true" />
          New thread
        </Button>
      </div>

      <div className="thread-list-mention" ref={mentionRootRef}>
        <button
          type="button"
          className="thread-mention-trigger"
          data-testid="thread-list-tab-mention"
          aria-expanded={mentionOpen}
          aria-haspopup="dialog"
          aria-controls={mentionOpen ? "thread-list-tab-mention-picker" : undefined}
          disabled={!activeThreadId}
          title={activeThreadId ? "Mention a browser tab in the active thread" : "Open a thread to mention a tab"}
          onClick={toggleMentionPicker}
        >
          <AtSign size={13} aria-hidden="true" />
          <span>Mention a tab</span>
        </button>
        {mentionOpen ? (
          <div className="thread-mention-popover">
            <TabMentionPicker
              id="thread-list-tab-mention-picker"
              tabs={tabs}
              query={mentionQuery}
              onQueryChange={setMentionQuery}
              loading={mentionLoading}
              showSearch
              onSelect={selectTabMention}
              onClose={() => {
                setMentionOpen(false);
                setMentionQuery("");
              }}
            />
          </div>
        ) : null}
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
        <div className="thread-list-skeleton" data-testid="thread-list-skeleton" aria-label="Loading threads">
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

      {visible.length > 0 ? (
        <div className="thread-groups" role="list" aria-label="Thread groups">
          {GROUPS.map((group) => {
            const items = visible.filter(group.test);
            if (items.length === 0) return null;
            const isCollapsed = collapsed[group.id];
            const limit = limits[group.id] ?? 5;
            return (
              <section key={group.id} className="thread-group" aria-label={group.label}>
                <button
                  className="group-heading"
                  aria-expanded={!isCollapsed}
                  onClick={() => animateFold(() => setCollapsed((state) => ({ ...state, [group.id]: !state[group.id] })))}
                >
                  {isCollapsed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}
                  <span>{group.label}</span>
                </button>
                {!isCollapsed ? (
                  <div className="thread-group-items">
                    {items.slice(0, limit).map((thread) => {
                      const needsApproval = approvalThreadIds.has(thread.thread_id);
                      const labels = capabilityLabels(thread, capabilities);
                      const queueCount = thread.pending_queue_count ?? 0;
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
                            const file = event.dataTransfer.files[0];
                            if (file) onDropFile(thread.thread_id, file);
                          }}
                        >
                          <div className="thread-row-main">
                            <div className="thread-row-title">
                              {needsApproval ? <CircleAlert className="thread-row-alert" size={13} aria-label="Approval needed" /> : null}
                              <p className="thread-title">{thread.title}</p>
                            </div>
                            <div className="thread-meta">
                              <FolderGit2 size={11} aria-hidden="true" />
                              <span>{thread.project || "No project"}</span>
                              {thread.branch ? <span className="thread-branch-text">{thread.branch}</span> : null}
                            </div>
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
                              className="pin-button"
                              aria-label={thread.pinned ? "Unpin thread" : "Pin thread"}
                              onClick={(event) => { event.stopPropagation(); onTogglePin(thread); }}
                            >
                              <Pin size={13} fill={thread.pinned ? "currentColor" : "none"} />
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
