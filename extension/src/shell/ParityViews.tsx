import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";
import { LoadingState } from "../components/ui";
import { OrchestratorPanel } from "./OrchestratorPanel";

type ParityTab = "orchestrator" | "notes" | "ports";

/**
 * EX32 Orchestrator & Parallel Workers, EX33 Notes & Snapshots, and local Ports panels.
 * Boards, Session Vault, Artifacts, and Plugins live in their own rail views.
 */
export function ParityWorkbenchPanel({ broker }: { broker: BrokerClient }) {
  const [tab, setTab] = useState<ParityTab>("orchestrator");
  const [loading, setLoading] = useState(false);
  const [notes, setNotes] = useState<any[]>([]);
  const [snapshots, setSnapshots] = useState<any[]>([]);
  const [projects, setProjects] = useState<any[]>([]);
  const [snapshotProjectId, setSnapshotProjectId] = useState("");
  const [noteTitle, setNoteTitle] = useState("");
  const [noteBody, setNoteBody] = useState("");
  const [snapshotsEnabled, setSnapshotsEnabled] = useState(false);
  const [restoreConfirmId, setRestoreConfirmId] = useState<string | null>(null);
  const [snapshotDeleteConfirmId, setSnapshotDeleteConfirmId] = useState<string | null>(null);
  const [deleteNoteConfirmId, setDeleteNoteConfirmId] = useState<string | null>(null);
  const [ports, setPorts] = useState<any[]>([]);
  const [portsMeta, setPortsMeta] = useState<{ fetched_at_ms?: number; stale?: boolean; state?: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const actionBusyRef = useRef<string | null>(null);
  const connected = broker.status === "connected";

  const beginAction = (action: string): boolean => {
    if (actionBusyRef.current) return false;
    actionBusyRef.current = action;
    setActionBusy(action);
    return true;
  };

  const endAction = () => {
    actionBusyRef.current = null;
    setActionBusy(null);
  };

  const refresh = useCallback(async () => {
    if (!connected) return;
    setError(null);
    setLoading(true);
    try {
      if (tab === "orchestrator") {
        // OrchestratorPanel owns its own orchestrator.list and live worker subscription.
      } else if (tab === "notes") {
        const [n, s, p, settings] = await Promise.all([
          broker.request("notes.list"),
          broker.request("snapshots.list"),
          broker.request("project.list"),
          broker.request("settings.get").catch(() => null),
        ]);
        setNotes(n.notes ?? []);
        setSnapshots(s.snapshots ?? []);
        const preferences = settings?.preferences && typeof settings.preferences === "object"
          ? settings.preferences as Record<string, unknown>
          : null;
        if (preferences) setSnapshotsEnabled(Boolean(preferences.snapshots_enabled));
        const projectList = p.projects ?? [];
        setProjects(projectList);
        setSnapshotProjectId((current) =>
          current && projectList.some((proj: any) => proj.id === current) ? current : (projectList[0]?.id ?? ""),
        );
      } else if (tab === "ports") {
        const res = await broker.request("ports.list");
        setPorts(res.ports ?? []);
        setPortsMeta({
          fetched_at_ms: res.fetched_at_ms,
          stale: res.stale,
          state: res.state,
        });
      }
    } catch (err) {
      setError(userErrorMessage(err, "Failed to load panel"));
    } finally {
      setLoading(false);
    }
  }, [broker, connected, tab]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (typeof broker.onEvent !== "function") return;
    return broker.onEvent((event) => {
      if (event.event !== "settings.updated") return;
      const payload = event.payload && typeof event.payload === "object"
        ? event.payload as Record<string, unknown>
        : {};
      const preferences = payload.preferences && typeof payload.preferences === "object"
        ? payload.preferences as Record<string, unknown>
        : payload;
      if (typeof preferences.snapshots_enabled === "boolean") {
        setSnapshotsEnabled(preferences.snapshots_enabled);
        if (!preferences.snapshots_enabled) setRestoreConfirmId(null);
      }
    });
  }, [broker]);

  const saveNote = async () => {
    if (!beginAction("note-save")) return;
    try {
      const result = await broker.request("notes.save", {
        ...(snapshotProjectId ? { project_id: snapshotProjectId } : {}),
        title: noteTitle || "Workspace note",
        body: noteBody,
      });
      setNoteTitle("");
      setNoteBody("");
      const saved = result?.note;
      if (saved?.note_id) {
        setNotes((current) => [saved, ...current.filter((note: any) => note.note_id !== saved.note_id)]);
      } else {
        await refresh();
      }
      toast.success("Note saved");
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not save note"));
    } finally {
      endAction();
    }
  };

  const deleteNote = async (noteId: string) => {
    const note = notes.find((item: any) => String(item.note_id) === noteId);
    const targetProjectId = typeof note?.project_id === "string" && note.project_id
      ? note.project_id
      : snapshotProjectId;
    if (!targetProjectId) {
      toast.error("Select a project before deleting a note");
      return;
    }
    if (!beginAction(`note-delete:${noteId}`)) return;
    try {
      await broker.request("notes.delete", {
        note_id: noteId,
        project_id: targetProjectId,
        approved: true,
      });
      setNotes((current) => current.filter((item: any) => String(item.note_id) !== noteId));
      setDeleteNoteConfirmId(null);
      toast.success("Note deleted");
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not delete note"));
    } finally {
      endAction();
    }
  };

  const createSnapshot = async () => {
    if (!snapshotsEnabled) {
      toast.error("Enable snapshots in Settings before creating one");
      return;
    }
    if (!snapshotProjectId) {
      toast.error("Select a project before creating a snapshot");
      return;
    }
    if (!beginAction("snapshot-create")) return;
    try {
      const result = await broker.request("snapshots.create", {
        project_id: snapshotProjectId,
        label: `Snapshot ${new Date().toISOString()}`,
      });
      const created = result?.snapshot;
      const pruned = new Set(
        Array.isArray(result?.pruned_snapshot_ids) ? result.pruned_snapshot_ids.map((id: unknown) => String(id)) : [],
      );
      if (created?.snapshot_id) {
        setSnapshots((current) => [
          created,
          ...current.filter((snapshot: any) => snapshot.snapshot_id !== created.snapshot_id && !pruned.has(String(snapshot.snapshot_id))),
        ]);
      } else {
        await refresh();
      }
      toast.success("Verified snapshot created");
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot failed"));
    } finally {
      endAction();
    }
  };

  const restoreSnapshot = async (snapshotId: string) => {
    if (!snapshotsEnabled) {
      toast.error("Enable snapshots in Settings before restoring one");
      return;
    }
    const snapshot = snapshots.find((item: any) => String(item.snapshot_id) === snapshotId);
    const targetProjectId = typeof snapshot?.project_id === "string" && snapshot.project_id
      ? snapshot.project_id
      : snapshotProjectId;
    if (!targetProjectId) {
      toast.error("Select a project before restoring a snapshot");
      return;
    }
    if (!beginAction(`snapshot-restore:${snapshotId}`)) return;
    try {
      const res = await broker.request("snapshots.restore", {
        snapshot_id: snapshotId,
        project_id: targetProjectId,
        approved: true,
      });
      toast.success(`Restored ${Number(res.restored_files ?? 0)} files from the snapshot`);
      setRestoreConfirmId(null);
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot restore failed"));
    } finally {
      endAction();
    }
  };

  const deleteSnapshot = async (snapshotId: string) => {
    const snapshot = snapshots.find((item: any) => String(item.snapshot_id) === snapshotId);
    const targetProjectId = typeof snapshot?.project_id === "string" && snapshot.project_id
      ? snapshot.project_id
      : snapshotProjectId;
    if (!targetProjectId) {
      toast.error("Select a project before deleting a snapshot");
      return;
    }
    if (!beginAction(`snapshot-delete:${snapshotId}`)) return;
    try {
      await broker.request("snapshots.delete", {
        snapshot_id: snapshotId,
        project_id: targetProjectId,
        approved: true,
      });
      setSnapshots((current) => current.filter((item: any) => String(item.snapshot_id) !== snapshotId));
      setSnapshotDeleteConfirmId(null);
      toast.success("Snapshot deleted");
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot delete failed"));
    } finally {
      endAction();
    }
  };

  const busy = loading;

  return (
    <section data-testid="parity-workbench" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div role="tablist" aria-label="Workspace parity tools" style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {(
          [
            ["orchestrator", "Workers"],
            ["notes", "Notes & Snapshots"],
            ["ports", "Ports"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            data-testid={`parity-tab-${id}`}
            onClick={() => setTab(id)}
            style={{
              padding: "4px 10px",
              borderRadius: 6,
              border: "1px solid var(--border)",
              background: tab === id ? "var(--surface-raised, rgba(128,128,128,0.18))" : "transparent",
              color: "inherit",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {error && (
        <div role="alert" style={{ color: "#ef4444", fontSize: 12 }}>
          {error}
        </div>
      )}
      {!connected && (
        <div style={{ fontSize: 12, opacity: 0.75 }}>
          Connect to the broker to load and edit workbench state.
        </div>
      )}
      {loading && (
        <LoadingState data-testid="parity-loading" style={{ fontSize: 12, opacity: 0.75 }}>Loading workbench data...</LoadingState>
      )}

      {tab === "orchestrator" && (
        <div data-testid="parity-orchestrator-pane">
          <OrchestratorPanel broker={broker} thread={null} onOpenThread={() => undefined} />
        </div>
      )}

      {tab === "notes" && (
        <div
          data-testid="parity-notes-pane"
          className="parity-notes-pane"
          aria-busy={actionBusy !== null ? true : undefined}
        >
          <div className="parity-notes-composer">
            <input
              data-testid="parity-note-title"
              aria-label="Note title"
              placeholder="Note title"
              value={noteTitle}
              onChange={(e) => setNoteTitle(e.target.value)}
            />
            <input
              data-testid="parity-note-body"
              aria-label="Note body"
              placeholder="Note body"
              value={noteBody}
              onChange={(e) => setNoteBody(e.target.value)}
            />
            <button
              type="button"
              data-testid="parity-note-save"
              disabled={actionBusy !== null}
              aria-busy={actionBusy === "note-save" ? true : undefined}
              onClick={() => void saveNote()}
            >
              {actionBusy === "note-save" ? <span className="spinner" aria-hidden="true" /> : null}
              Save note
            </button>
          </div>
          <div className="parity-notes-composer">
            <select
              aria-label="Snapshot project"
              data-testid="snapshot-project-select"
              value={snapshotProjectId}
              disabled={actionBusy !== null}
              onChange={(e) => {
                if (actionBusyRef.current) return;
                setSnapshotProjectId(e.target.value);
                setRestoreConfirmId(null);
                setSnapshotDeleteConfirmId(null);
                setDeleteNoteConfirmId(null);
              }}
            >
              {projects.length === 0 ? (
                <option value="">No projects</option>
              ) : (
                projects.map((p: any) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))
              )}
            </select>
            <button
              type="button"
              data-testid="parity-snapshot-create"
              disabled={!snapshotsEnabled || !snapshotProjectId || actionBusy !== null}
              title={!snapshotsEnabled ? "Enable snapshots in Settings to create one" : undefined}
              onClick={() => void createSnapshot()}
            >
              {actionBusy === "snapshot-create" ? <span className="spinner" aria-hidden="true" /> : null}
              Create snapshot
            </button>
          </div>
          {!snapshotsEnabled ? (
            <div className="parity-notice" data-testid="parity-snapshots-disabled" role="status">
              Snapshots are disabled. Enable them in Settings to create or restore snapshots. Existing snapshots can still be deleted.
            </div>
          ) : null}
          <div className="parity-notes-counts">
            <span>Notes ({notes.length})</span>
            <span>Verified snapshots ({snapshots.length})</span>
          </div>
          {notes.map((n: any) => (
            <div key={n.note_id} data-testid={`parity-note-row-${n.note_id}`} className="parity-note-row">
              <span className="parity-row-copy">
                <strong>{n.title}</strong>{n.body ? <>: {n.body}</> : null}
              </span>
              <span className="parity-inline-actions">
                {deleteNoteConfirmId === n.note_id ? (
                  <>
                    <button
                      type="button"
                      data-testid={`parity-note-delete-confirm-${n.note_id}`}
                      disabled={actionBusy !== null}
                      aria-busy={actionBusy === `note-delete:${String(n.note_id)}` ? true : undefined}
                      onClick={() => void deleteNote(String(n.note_id))}
                    >
                      {actionBusy === `note-delete:${String(n.note_id)}` ? <span className="spinner" aria-hidden="true" /> : null}
                      Confirm delete
                    </button>
                    <button type="button" disabled={actionBusy !== null} onClick={() => setDeleteNoteConfirmId(null)}>
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    data-testid={`parity-note-delete-${n.note_id}`}
                    disabled={actionBusy !== null}
                    onClick={() => {
                      setDeleteNoteConfirmId(n.note_id);
                      setRestoreConfirmId(null);
                      setSnapshotDeleteConfirmId(null);
                    }}
                  >
                    Delete
                  </button>
                )}
              </span>
            </div>
          ))}
          {snapshots.map((s: any) => (
            <div
              key={s.snapshot_id}
              data-testid={`snapshot-row-${s.snapshot_id}`}
              className="parity-snapshot-row"
            >
              <span className="parity-row-copy">
                <strong>{s.label}</strong> ({s.file_count ?? (Array.isArray(s.files) ? s.files.length : s.files && typeof s.files === "object" ? Object.keys(s.files).length : 0)} files, digest{" "}
                {String(s.digest_sha256).slice(0, 12)})
              </span>
              <span className="parity-inline-actions">
                {snapshotsEnabled && restoreConfirmId === s.snapshot_id ? (
                  <>
                    <button
                      type="button"
                      data-testid={`snapshot-restore-confirm-${s.snapshot_id}`}
                      disabled={actionBusy !== null}
                      aria-busy={actionBusy === `snapshot-restore:${s.snapshot_id}` ? true : undefined}
                      onClick={() => void restoreSnapshot(s.snapshot_id)}
                    >
                      {actionBusy === `snapshot-restore:${s.snapshot_id}` ? <span className="spinner" aria-hidden="true" /> : null}
                      Confirm restore
                    </button>
                    <button type="button" disabled={actionBusy !== null} onClick={() => setRestoreConfirmId(null)}>
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    data-testid={`snapshot-restore-${s.snapshot_id}`}
                    disabled={!snapshotsEnabled || actionBusy !== null}
                    title={!snapshotsEnabled ? "Enable snapshots in Settings to restore" : undefined}
                    onClick={() => {
                      setRestoreConfirmId(s.snapshot_id);
                      setSnapshotDeleteConfirmId(null);
                    }}
                  >
                    Restore
                  </button>
                )}
                {snapshotDeleteConfirmId === s.snapshot_id ? (
                  <>
                    <button
                      type="button"
                      data-testid={`snapshot-delete-confirm-${s.snapshot_id}`}
                      disabled={actionBusy !== null}
                      aria-busy={actionBusy === `snapshot-delete:${s.snapshot_id}` ? true : undefined}
                      onClick={() => void deleteSnapshot(s.snapshot_id)}
                    >
                      {actionBusy === `snapshot-delete:${s.snapshot_id}` ? <span className="spinner" aria-hidden="true" /> : null}
                      Confirm delete
                    </button>
                    <button type="button" disabled={actionBusy !== null} onClick={() => setSnapshotDeleteConfirmId(null)}>
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    data-testid={`snapshot-delete-${s.snapshot_id}`}
                    disabled={actionBusy !== null}
                    onClick={() => {
                      setSnapshotDeleteConfirmId(s.snapshot_id);
                      setRestoreConfirmId(null);
                    }}
                  >
                    Delete
                  </button>
                )}
              </span>
            </div>
          ))}
        </div>
      )}

      {tab === "ports" && (
        <div data-testid="parity-ports-pane" style={{ fontSize: 12, display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <button
              type="button"
              data-testid="ports-refresh"
              disabled={!connected || busy}
              onClick={() => void refresh()}
              style={{ fontSize: 12, padding: "4px 10px", cursor: "pointer" }}
            >
              {busy ? <span className="spinner" aria-hidden="true" /> : null}
              Refresh ports
            </button>
            <span data-testid="ports-meta" style={{ fontSize: 11, opacity: 0.7 }}>
              {portsMeta?.stale ? "Stale local listener snapshot" : "Fresh local listener snapshot"}
              {portsMeta?.fetched_at_ms ? ` at ${new Date(portsMeta.fetched_at_ms).toLocaleTimeString()}` : ""}
            </span>
          </div>
          {ports.length === 0 ? (
            <div style={{ opacity: 0.7 }}>No local listening TCP ports reported.</div>
          ) : (
            ports.map((p: any, i: number) => (
              <div
                key={`${p.pid}-${i}`}
                data-testid={`port-row-${p.pid}-${i}`}
                style={{ padding: "4px 0", borderBottom: "1px solid var(--border)" }}
              >
                {p.command} (pid {p.pid}) listening on {p.address}
              </div>
            ))
          )}
        </div>
      )}
    </section>
  );
}
