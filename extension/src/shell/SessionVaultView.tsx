import { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { Button, LoadingState } from "../components/ui";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";
import { SessionMessages } from "./SessionMessages";

const ACTIVE_RUN_STATUSES = new Set(["starting", "running", "streaming", "stopping"]);
const ACTIVE_RUN_STATES = new Set(["planning", "launching", "running", "stopping"]);
const GROUP_OPTIONS: ReadonlyArray<{ id: string; label: string }> = [
  { id: "none", label: "No grouping" },
  { id: "project", label: "Group by project" },
  { id: "source", label: "Group by source" },
];

interface VaultThreadRow {
  thread_id: string;
  title?: string;
  status?: string;
  project?: string | null;
  branch?: string | null;
  worktree?: string | null;
  harness_id?: string | null;
  model_id?: string | null;
  message_count?: number;
  updated_at_ms?: number;
}

interface VaultSessionRow {
  source: string;
  session_id: string;
  thread_id?: string | null;
  title?: string;
  project?: string;
  branch?: string;
  model?: string;
  messages?: number | null;
  size?: number;
  preview?: string;
  first_prompt?: string;
  updated_at_ms?: number;
}

interface VaultRunRow {
  run_id: string;
  thread_id?: string;
  status?: string;
  state?: string;
  harness_id?: string;
  model_id?: string;
  started_at_ms?: number;
  created_at_ms?: number;
}

interface VaultDetail {
  kind: "session" | "thread";
  data: Record<string, unknown>;
}

interface RetentionState {
  max_age_days: number;
  max_count: number;
}

function isActiveRun(run: VaultRunRow): boolean {
  return ACTIVE_RUN_STATUSES.has(String(run.status ?? "")) || ACTIVE_RUN_STATES.has(String(run.state ?? ""));
}

function matchesQuery(query: string, ...values: unknown[]): boolean {
  const needle = query.trim().toLowerCase();
  if (!needle) return true;
  return values.some((value) => String(value ?? "").toLowerCase().includes(needle));
}

function rowNumber(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? Math.trunc(value) : 0;
}

function groupRows<T>(rows: T[], mode: string, keyOf: (row: T) => string): Array<{ id: string; label: string; rows: T[] }> {
  if (mode === "none") return [{ id: "all", label: "All", rows }];
  const map = new Map<string, T[]>();
  for (const row of rows) {
    const key = keyOf(row) || "Ungrouped";
    const list = map.get(key) ?? [];
    list.push(row);
    map.set(key, list);
  }
  return [...map.entries()]
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([id, grouped]) => ({ id, label: id, rows: grouped }));
}

function safeId(value: string): string {
  return value.replace(/\s+/g, "-");
}

export function SessionVaultView({
  broker,
  onOpenThread,
}: {
  broker: BrokerClient;
  onOpenThread?: (threadId: string) => void;
}) {
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [vault, setVault] = useState<Record<string, unknown> | null>(null);
  const [query, setQuery] = useState("");
  const [sourceFilter, setSourceFilter] = useState("all");
  const [groupBy, setGroupBy] = useState("none");

  const [detail, setDetail] = useState<VaultDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailTarget, setDetailTarget] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [confirmDeleteKey, setConfirmDeleteKey] = useState<string | null>(null);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);

  const [retention, setRetention] = useState<RetentionState>({ max_age_days: 0, max_count: 0 });
  const [retentionBusy, setRetentionBusy] = useState(false);
  const [pruneConfirm, setPruneConfirm] = useState(false);
  const [pruning, setPruning] = useState(false);
  const [pruneReceipt, setPruneReceipt] = useState<Record<string, unknown> | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const connected = broker.status === "connected";

  const load = useCallback(async () => {
    if (!connected) return;
    setLoading(true);
    setLoadError(null);
    try {
      const res = await broker.request("agent_sessions.list", { limit: 500 });
      const record = (res ?? {}) as Record<string, unknown>;
      setVault(record);
      const retentionRaw = (record.retention ?? {}) as Record<string, unknown>;
      setRetention({
        max_age_days: rowNumber(retentionRaw.max_age_days),
        max_count: rowNumber(retentionRaw.max_count),
      });
    } catch (err) {
      setLoadError(userErrorMessage(err, "Failed to load the session vault"));
    } finally {
      setLoading(false);
    }
  }, [broker, connected]);

  useEffect(() => {
    void load();
  }, [load]);

  const threads = useMemo(() => (Array.isArray(vault?.threads) ? (vault.threads as VaultThreadRow[]) : []), [vault]);
  const sessions = useMemo(
    () => (Array.isArray(vault?.imported_sessions) ? (vault.imported_sessions as VaultSessionRow[]) : []),
    [vault],
  );
  const runs = useMemo(() => (Array.isArray(vault?.runs) ? (vault.runs as VaultRunRow[]) : []), [vault]);
  const tombstoneCount = rowNumber(vault?.tombstone_count);
  const hasMore = vault?.has_more === true;

  const loadMore = useCallback(async () => {
    if (!connected || loadingMore) return;
    const offset = rowNumber(vault?.next_offset) || sessions.length;
    setLoadingMore(true);
    setActionError(null);
    try {
      const res = await broker.request("agent_sessions.list", { limit: 500, offset });
      const record = (res ?? {}) as Record<string, unknown>;
      setVault((current) => {
        const before = Array.isArray(current?.imported_sessions)
          ? (current.imported_sessions as VaultSessionRow[])
          : [];
        const next = Array.isArray(record.imported_sessions)
          ? (record.imported_sessions as VaultSessionRow[])
          : [];
        const seen = new Set(before.map((session) => `${String(session.source ?? "")}:${String(session.session_id ?? "")}`));
        const added = next.filter((session) => {
          const key = `${String(session.source ?? "")}:${String(session.session_id ?? "")}`;
          if (seen.has(key)) return false;
          seen.add(key);
          return true;
        });
        return { ...current, ...record, imported_sessions: [...before, ...added] };
      });
    } catch (err) {
      const message = userErrorMessage(err, "Failed to load more sessions");
      setActionError(message);
      toast.error(message);
    } finally {
      setLoadingMore(false);
    }
  }, [broker, connected, loadingMore, sessions.length, vault?.next_offset]);

  const sourceOptions = useMemo(
    () => [...new Set(sessions.map((session) => String(session.source ?? "")).filter(Boolean))].sort((a, b) => a.localeCompare(b)),
    [sessions],
  );

  const filteredThreads = useMemo(
    () =>
      threads.filter((thread) =>
        matchesQuery(query, thread.title, thread.thread_id, thread.project, thread.branch, thread.status, thread.harness_id, thread.model_id),
      ),
    [threads, query],
  );
  const filteredSessions = useMemo(
    () =>
      sessions.filter((session) => {
        if (sourceFilter !== "all" && String(session.source ?? "") !== sourceFilter) return false;
        return matchesQuery(
          query,
          session.title,
          session.source,
          session.session_id,
          session.thread_id,
          session.project,
          session.branch,
          session.model,
          session.preview,
        );
      }),
    [query, sessions, sourceFilter],
  );
  const filteredRuns = useMemo(
    () =>
      runs.filter((run) => matchesQuery(query, run.run_id, run.thread_id, run.harness_id, run.model_id, run.status)),
    [query, runs],
  );

  const searchActive = query.trim().length > 0 || sourceFilter !== "all";
  const noResults =
    searchActive && filteredThreads.length === 0 && filteredSessions.length === 0 && filteredRuns.length === 0;

  const threadGroups = useMemo(
    () => groupRows(filteredThreads, groupBy === "project" ? "project" : "none", (thread) => (thread.project ?? "").trim()),
    [filteredThreads, groupBy],
  );
  const sessionGroups = useMemo(
    () =>
      groupRows(filteredSessions, groupBy, (session) =>
        groupBy === "source" ? String(session.source ?? "") : String(session.project ?? "").trim(),
      ),
    [filteredSessions, groupBy],
  );

  const openThreadDetail = async (threadId: string) => {
    if (detailLoading) return;
    setDetailTarget(`thread:${threadId}`);
    setDetailLoading(true);
    setDetailError(null);
    try {
      const res = await broker.request("agent_sessions.open", { thread_id: threadId, limit: 50 });
      setDetail({ kind: "thread", data: (res ?? {}) as Record<string, unknown> });
    } catch (err) {
      setDetailError(userErrorMessage(err, "Could not open the thread detail"));
    } finally {
      setDetailTarget(null);
      setDetailLoading(false);
    }
  };

  const openSessionDetail = async (session: VaultSessionRow) => {
    if (detailLoading) return;
    setDetailTarget(`session:${session.source}:${session.session_id}`);
    setDetailLoading(true);
    setDetailError(null);
    try {
      const res = await broker.request("agent_sessions.open", { source: session.source, session_id: session.session_id });
      setDetail({ kind: "session", data: (res ?? {}) as Record<string, unknown> });
    } catch (err) {
      setDetailError(userErrorMessage(err, "Could not open the session detail"));
    } finally {
      setDetailTarget(null);
      setDetailLoading(false);
    }
  };

  const deleteSession = async (session: VaultSessionRow) => {
    const key = `session-${session.source}-${session.session_id}`;
    setDeletingKey(key);
    setActionError(null);
    try {
      const receipt = (await broker.request("agent_sessions.delete", {
        kind: "session",
        source: session.source,
        session_id: session.session_id,
        approved: true,
      })) as Record<string, unknown>;
      setConfirmDeleteKey(null);
      toast.success(
        receipt?.source_files_changed === false
          ? "Removed from the vault. The source transcript was not changed."
          : "Removed from the vault.",
      );
      if (detail?.kind === "session" && (detail.data?.session as Record<string, unknown> | undefined)?.session_id === session.session_id) {
        setDetail(null);
      }
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Could not remove the session");
      setActionError(message);
      toast.error(message);
    } finally {
      setDeletingKey(null);
    }
  };

  const deleteRun = async (run: VaultRunRow) => {
    const key = `run-${run.run_id}`;
    setDeletingKey(key);
    setActionError(null);
    try {
      await broker.request("agent_sessions.delete", { kind: "run", run_id: run.run_id, approved: true });
      setConfirmDeleteKey(null);
      toast.success("Run record removed from the vault.");
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Could not remove the run record");
      setActionError(message);
      toast.error(message);
    } finally {
      setDeletingKey(null);
    }
  };

  const saveRetention = async () => {
    if (!connected) {
      toast.error("Connect to the broker to change retention");
      return;
    }
    setRetentionBusy(true);
    setActionError(null);
    try {
      const res = await broker.request("agent_sessions.retention.set", {
        max_age_days: Math.max(0, Math.trunc(Number(retention.max_age_days) || 0)),
        max_count: Math.max(0, Math.trunc(Number(retention.max_count) || 0)),
      });
      const next = (res?.retention ?? {}) as Record<string, unknown>;
      setRetention({ max_age_days: rowNumber(next.max_age_days), max_count: rowNumber(next.max_count) });
      toast.success("Session vault retention saved");
    } catch (err) {
      const message = userErrorMessage(err, "Could not save retention");
      setActionError(message);
      toast.error(message);
    } finally {
      setRetentionBusy(false);
    }
  };

  const pruneVault = async () => {
    if (!connected) {
      toast.error("Connect to the broker to prune the vault");
      return;
    }
    setPruning(true);
    setActionError(null);
    try {
      const receipt = (await broker.request("agent_sessions.prune", { approved: true })) as Record<string, unknown>;
      setPruneReceipt(receipt);
      setPruneConfirm(false);
      const skippedActive = rowNumber(receipt?.skipped_active_count);
      toast.success(
        skippedActive > 0
          ? `Pruned ${rowNumber(receipt?.removed_count)} vault records. Kept ${skippedActive} active-run records. Source transcripts were not changed.`
          : `Pruned ${rowNumber(receipt?.removed_count)} vault records. Source transcripts were not changed.`,
      );
      if (detail) setDetail(null);
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Could not prune the vault");
      setActionError(message);
      toast.error(message);
    } finally {
      setPruning(false);
    }
  };

  const detailSession = detail?.kind === "session" ? (detail.data.session as Record<string, unknown> | undefined) : undefined;

  return (
    <section className="resource-page" data-testid="vault-view">
      <header className="resource-page-header">
        <div className="resource-page-heading">
          <h1>Session Vault</h1>
          <p className="resource-page-description">
            Search imported harness sessions, threads, and run records. Removal and retention pruning apply only to this broker vault and never change harness transcript files.
          </p>
        </div>
        <div className="resource-page-count" aria-live="polite">
          {filteredThreads.length + filteredSessions.length + filteredRuns.length} records
        </div>
      </header>

      {!connected ? (
        <div className="resource-state" role="status" data-testid="vault-disconnected">
          Connect to the broker to load the session vault.
        </div>
      ) : null}

      {loading ? (
        <LoadingState className="resource-state" data-testid="vault-loading">Loading sessions...</LoadingState>
      ) : loadError ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="vault-error">
          <span>{loadError}</span>
          <Button variant="secondary" size="sm" data-testid="vault-retry" loading={loading} onClick={() => void load()}>
            Retry
          </Button>
        </div>
      ) : (
        <>
          {actionError ? (
            <div className="resource-state resource-state-error" role="alert" data-testid="vault-action-error">
              {actionError}
            </div>
          ) : null}

          <section className="resource-section" aria-labelledby="vault-search-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="vault-search-heading">Search and group</h2>
                <span className="resource-section-meta" data-testid="vault-counts">
                  Threads: {filteredThreads.length} | Imported sessions: {filteredSessions.length} | Runs: {filteredRuns.length} | Tombstones: {tombstoneCount}
                </span>
              </div>
              <div className="resource-row-actions">
                <input
                  className="resource-input resource-search"
                  aria-label="Search session vault"
                  data-testid="vault-search"
                  placeholder="Search threads, imported sessions, and runs"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                />
                <select
                  className="resource-input"
                  aria-label="Filter sessions by source"
                  data-testid="vault-source-filter"
                  value={sourceFilter}
                  onChange={(event) => setSourceFilter(event.target.value)}
                >
                  <option value="all">All sources</option>
                  {sourceOptions.map((source) => (
                    <option key={source} value={source}>
                      {source}
                    </option>
                  ))}
                </select>
                <select
                  className="resource-input"
                  aria-label="Group session vault"
                  data-testid="vault-group-by"
                  value={groupBy}
                  onChange={(event) => setGroupBy(event.target.value)}
                >
                  {GROUP_OPTIONS.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.label}
                    </option>
                  ))}
                </select>
                <Button variant="secondary" size="sm" data-testid="vault-refresh" loading={loading} disabled={!connected || loading} onClick={() => void load()}>
                  Refresh
                </Button>
              </div>
            </div>
            <p className="resource-section-meta" data-testid="vault-source-immutable-note">
              Source transcripts are immutable. Removing a session records a tombstone so a reimport cannot bring it back.
            </p>
          </section>

          {detail || detailLoading || detailError ? (
            <section className="resource-section" aria-labelledby="vault-detail-heading" data-testid="vault-detail">
              <div className="resource-section-header">
                <div className="resource-section-title-group">
                  <h2 id="vault-detail-heading">{detail?.kind === "thread" ? "Thread detail" : "Session detail"}</h2>
                  <span className="resource-section-meta">
                    {detail?.kind === "thread"
                      ? "Bounded recent messages from the broker thread store."
                      : "The newest messages, with keys removed."}
                  </span>
                </div>
                <Button variant="ghost" size="sm" data-testid="vault-detail-close" onClick={() => setDetail(null)}>
                  Close
                </Button>
              </div>
              {detailLoading ? (
                <LoadingState className="resource-state">Loading detail...</LoadingState>
              ) : detailError ? (
                <div className="resource-state resource-state-error" role="alert" data-testid="vault-detail-error">
                  {detailError}
                </div>
              ) : detail?.kind === "session" ? (
                <div className="resource-row-copy">
                  <strong>{String(detailSession?.title ?? "") || String(detailSession?.session_id ?? "")}</strong>
                  <div className="resource-row-meta">
                    {[detailSession?.source, detailSession?.project, detailSession?.branch, detailSession?.model].filter(Boolean).join(" - ")}
                  </div>
                  <div className="resource-row-meta">
                    {typeof detailSession?.messages === "number" ? `${detailSession.messages} messages - ` : ""}{rowNumber(detailSession?.size)} bytes
                    {detail.data?.source_files_changed === false ? " - source files unchanged" : ""}
                  </div>
                  {Array.isArray(detail.data?.messages) ? (
                    <SessionMessages messages={detail.data.messages} hasEarlier={detail.data.has_earlier === true} />
                  ) : null}
                </div>
              ) : detail?.kind === "thread" ? (
                <div data-testid="vault-thread-messages">
                  <div className="resource-row-meta">
                    {String(detail.data?.title ?? "")} [{String(detail.data?.status ?? "")}] - {rowNumber(detail.data?.message_count)} messages
                    {detail.data?.messages_truncated === true ? " (showing recent messages)" : ""}
                  </div>
                  {Array.isArray(detail.data?.messages) && detail.data.messages.length > 0 ? (
                    (detail.data.messages as Array<Record<string, unknown>>).map((message, index) => (
                      <div key={String(message.message_id ?? index)} className="resource-row" data-testid={`vault-message-${index}`}>
                        <div className="resource-row-meta">
                          {String(message.role ?? "message")} - {String(message.kind ?? "chat")}
                        </div>
                        <div>{String(message.content ?? "")}</div>
                      </div>
                    ))
                  ) : (
                    <div className="resource-empty">This thread has no messages yet.</div>
                  )}
                </div>
              ) : null}
            </section>
          ) : null}

          {noResults ? (
            <div className="resource-empty" role="status" data-testid="vault-no-results">
              No matching sessions for &quot;{query.trim() || sourceFilter}&quot;.
            </div>
          ) : null}

          <section className="resource-section" aria-labelledby="vault-threads-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="vault-threads-heading">Threads</h2>
                <span className="resource-section-meta">Broker threads with pinned, active, working, settled, snoozed, or archived state.</span>
              </div>
            </div>
            {filteredThreads.length === 0 ? (
              <div className="resource-empty" role="status">No threads match the current search.</div>
            ) : (
              threadGroups.map((group) => (
                <div key={group.id} data-testid={`vault-thread-group-${safeId(group.id)}`} data-vault-group={group.id}>
                  {groupBy === "project" ? <h3 style={{ fontSize: 12, margin: "8px 0 4px" }}>{group.label} ({group.rows.length})</h3> : null}
                  {group.rows.map((thread) => (
                    <div
                      key={thread.thread_id}
                      className="resource-row"
                      data-testid={`vault-thread-${thread.thread_id}`}
                    >
                      <span className="resource-row-copy">
                        <strong>{thread.title || thread.thread_id}</strong>
                        <span className="resource-row-meta">
                          {" "}
                          [{thread.status ?? "unknown"}] {thread.project ?? ""} {thread.branch ? `(${thread.branch})` : ""}
                          {thread.message_count ? ` - ${thread.message_count} messages` : ""}
                        </span>
                      </span>
                      <span className="resource-row-actions">
                        <Button
                          variant="secondary"
                          size="sm"
                          data-testid={`vault-thread-detail-${thread.thread_id}`}
                          loading={detailTarget === `thread:${thread.thread_id}`}
                          disabled={detailLoading}
                          onClick={() => void openThreadDetail(thread.thread_id)}
                        >
                          Details
                        </Button>
                        {onOpenThread ? (
                          <Button
                            variant="primary"
                            size="sm"
                            data-testid={`vault-open-${thread.thread_id}`}
                            onClick={() => onOpenThread(thread.thread_id)}
                          >
                            Open thread
                          </Button>
                        ) : null}
                      </span>
                    </div>
                  ))}
                </div>
              ))
            )}
          </section>

          <section className="resource-section" aria-labelledby="vault-sessions-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="vault-sessions-heading">Imported sessions</h2>
                <span className="resource-section-meta">
                  Redacted projection from Codex, Claude Code, Antigravity, Cursor, Gemini, and OpenCode. Local paths are never shown.
                </span>
              </div>
            </div>
            {filteredSessions.length === 0 ? (
              <div className="resource-empty" role="status">No imported sessions match the current search.</div>
            ) : (
              sessionGroups.map((group) => (
                <div key={group.id} data-testid={`vault-session-group-${safeId(group.id)}`} data-vault-group={group.id}>
                  {groupBy !== "none" ? <h3 style={{ fontSize: 12, margin: "8px 0 4px" }}>{group.label} ({group.rows.length})</h3> : null}
                  {group.rows.map((session) => {
                    const key = `session-${session.source}-${session.session_id}`;
                    const busy = deletingKey === key;
                    return (
                      <div
                        key={`${session.source}-${session.session_id}`}
                        className="resource-row"
                        data-testid={`vault-session-${session.session_id}`}
                      >
                        <span className="resource-row-copy">
                          <strong>{session.title || session.session_id}</strong>
                          <span className="resource-row-meta">
                            {" "}
                            [{session.source}]{typeof session.messages === "number" ? ` ${session.messages} messages` : ""}
                            {session.project ? ` ${session.project}` : ""}
                            {session.branch ? ` (${session.branch})` : ""}
                            {session.model ? ` - ${session.model}` : ""}
                          </span>
                        </span>
                        <span className="resource-row-actions">
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid={`vault-session-open-${session.session_id}`}
                            loading={detailTarget === `session:${session.source}:${session.session_id}`}
                            disabled={detailLoading}
                            onClick={() => void openSessionDetail(session)}
                          >
                            Details
                          </Button>
                          {session.thread_id && onOpenThread ? (
                            <Button
                              variant="secondary"
                              size="sm"
                              data-testid={`vault-session-open-thread-${session.session_id}`}
                              onClick={() => onOpenThread(String(session.thread_id))}
                            >
                              Open thread
                            </Button>
                          ) : null}
                          {confirmDeleteKey === key ? (
                            <>
                              <Button
                                variant="danger"
                                size="sm"
                                data-testid={`vault-session-delete-confirm-${session.session_id}`}
                                loading={busy}
                                onClick={() => void deleteSession(session)}
                              >
                                Confirm remove
                              </Button>
                              <Button variant="ghost" size="sm" onClick={() => setConfirmDeleteKey(null)}>
                                Cancel
                              </Button>
                            </>
                          ) : (
                            <Button
                              variant="secondary"
                              size="sm"
                              data-testid={`vault-session-delete-${session.session_id}`}
                              onClick={() => setConfirmDeleteKey(key)}
                            >
                              Remove
                            </Button>
                          )}
                        </span>
                      </div>
                    );
                  })}
                </div>
              ))
            )}
            {hasMore ? (
              <div className="resource-row-actions">
                <Button
                  variant="secondary"
                  size="sm"
                  data-testid="vault-show-more"
                  loading={loadingMore}
                  disabled={!connected || loadingMore}
                  onClick={() => void loadMore()}
                >
                  Show more
                </Button>
              </div>
            ) : null}
          </section>

          <section className="resource-section" aria-labelledby="vault-runs-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="vault-runs-heading">Runs</h2>
                <span className="resource-section-meta">Active runs cannot be removed. Stop the run first, then remove the record.</span>
              </div>
            </div>
            {filteredRuns.length === 0 ? (
              <div className="resource-empty" role="status">No runs match the current search.</div>
            ) : (
              filteredRuns.map((run) => {
                const key = `run-${run.run_id}`;
                const active = isActiveRun(run);
                const busy = deletingKey === key;
                return (
                  <div key={run.run_id} className="resource-row" data-testid={`vault-run-${run.run_id}`}>
                    <span className="resource-row-copy">
                      <strong>{run.run_id}</strong>
                      <span className="resource-row-meta">
                        {" "}
                        [{run.status ?? run.state ?? "unknown"}] {run.harness_id ?? ""}
                        {run.model_id ? `/${run.model_id}` : ""}
                        {run.thread_id ? ` - thread ${run.thread_id}` : ""}
                      </span>
                    </span>
                    <span className="resource-row-actions">
                      {active ? (
                        <Button variant="secondary" size="sm" data-testid={`vault-run-delete-${run.run_id}`} disabled title="Stop the active run before removing it">
                          Active run
                        </Button>
                      ) : confirmDeleteKey === key ? (
                        <>
                          <Button
                            variant="danger"
                            size="sm"
                            data-testid={`vault-run-delete-confirm-${run.run_id}`}
                            loading={busy}
                            onClick={() => void deleteRun(run)}
                          >
                            Confirm remove
                          </Button>
                          <Button variant="ghost" size="sm" onClick={() => setConfirmDeleteKey(null)}>
                            Cancel
                          </Button>
                        </>
                      ) : (
                        <Button
                          variant="secondary"
                          size="sm"
                          data-testid={`vault-run-delete-${run.run_id}`}
                          onClick={() => setConfirmDeleteKey(key)}
                        >
                          Remove
                        </Button>
                      )}
                    </span>
                  </div>
                );
              })
            )}
          </section>

          <section className="resource-section" aria-labelledby="vault-retention-heading" data-testid="vault-retention">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="vault-retention-heading">Retention</h2>
                <span className="resource-section-meta">
                  Optional limits. Zero disables a limit. Pruning keeps the newest sessions and removes expired or excess vault records only.
                </span>
              </div>
            </div>
            <div className="resource-form-grid">
              <label className="resource-field">
                <span>Max sessions (0 = unlimited)</span>
                <input
                  className="resource-input"
                  type="number"
                  min={0}
                  max={10000}
                  data-testid="vault-retention-max-count"
                  aria-label="Retention max sessions"
                  value={retention.max_count}
                  onChange={(event) =>
                    setRetention((current) => ({ ...current, max_count: Math.max(0, Math.trunc(Number(event.target.value) || 0)) }))
                  }
                />
              </label>
              <label className="resource-field">
                <span>Max age in days (0 = unlimited)</span>
                <input
                  className="resource-input"
                  type="number"
                  min={0}
                  max={3650}
                  data-testid="vault-retention-max-age"
                  aria-label="Retention max age days"
                  value={retention.max_age_days}
                  onChange={(event) =>
                    setRetention((current) => ({ ...current, max_age_days: Math.max(0, Math.trunc(Number(event.target.value) || 0)) }))
                  }
                />
              </label>
            </div>
            <div className="resource-row-actions">
              <Button
                variant="primary"
                size="sm"
                data-testid="vault-retention-save"
                loading={retentionBusy}
                disabled={!connected || retentionBusy}
                onClick={() => void saveRetention()}
              >
                Save retention
              </Button>
              {pruneConfirm ? (
                <>
                  <Button
                    variant="danger"
                    size="sm"
                    data-testid="vault-retention-prune-confirm"
                    loading={pruning}
                    onClick={() => void pruneVault()}
                  >
                    Confirm prune
                  </Button>
                  <Button variant="ghost" size="sm" onClick={() => setPruneConfirm(false)}>
                    Cancel
                  </Button>
                </>
              ) : (
                <Button
                  variant="secondary"
                  size="sm"
                  data-testid="vault-retention-prune"
                  disabled={!connected || (retention.max_age_days === 0 && retention.max_count === 0)}
                  title={
                    retention.max_age_days === 0 && retention.max_count === 0
                      ? "Set max sessions or max age before pruning"
                      : undefined
                  }
                  onClick={() => setPruneConfirm(true)}
                >
                  Prune now
                </Button>
              )}
            </div>
            {pruneReceipt ? (
              <div className="resource-row-copy" role="status" data-testid="vault-prune-receipt">
                Receipt {String(pruneReceipt.receipt_id ?? "")}: removed {rowNumber(pruneReceipt.removed_count)}, remaining{" "}
                {rowNumber(pruneReceipt.remaining)}, active-run records kept:{" "}
                {rowNumber(pruneReceipt.skipped_active_count)}, source files changed:{" "}
                {pruneReceipt.source_files_changed === false ? "no" : "unreported"}
              </div>
            ) : null}
          </section>
        </>
      )}
    </section>
  );
}
