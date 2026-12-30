import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Button, LoadingState } from "../components/ui";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";

const DEFAULT_RETENTION_LIMIT = 20;
const NOTE_TITLE_MAX = 200;
const NOTE_BODY_MAX = 200_000;
const JARGON_PATTERN = /\b(?:broker|pty|rpc|cdp)\b/i;

interface WorkspaceOption {
  id: string;
  name?: string;
  path?: string;
}

interface NoteRecord {
  note_id: string;
  project_id?: string | null;
  title?: string;
  body?: string;
  sha256?: string;
  updated_at_ms?: number;
}

interface SnapshotRecord {
  snapshot_id: string;
  project_id?: string | null;
  label?: string;
  file_count?: number;
  files?: unknown;
  digest_sha256?: string;
  created_at_ms?: number;
}

function plainErrorMessage(error: unknown, fallback: string): string {
  const detail = userErrorMessage(error, fallback).trim();
  if (!detail || JARGON_PATTERN.test(detail)) return fallback;
  return detail;
}

function normalizeRetentionLimit(value: unknown, fallback = DEFAULT_RETENTION_LIMIT): number {
  const parsed = typeof value === "number" ? value : typeof value === "string" ? Number(value) : Number.NaN;
  return Number.isFinite(parsed) && parsed > 0 ? Math.round(parsed) : fallback;
}

function snapshotFileCount(snapshot: SnapshotRecord): number {
  if (typeof snapshot.file_count === "number" && Number.isFinite(snapshot.file_count)) return snapshot.file_count;
  if (Array.isArray(snapshot.files)) return snapshot.files.length;
  if (snapshot.files && typeof snapshot.files === "object") return Object.keys(snapshot.files).length;
  return 0;
}

function formatTimestamp(value: unknown): string {
  const numeric = typeof value === "number" ? value : typeof value === "string" ? Number(value) : Number.NaN;
  if (!Number.isFinite(numeric) || numeric <= 0) return "";
  return new Date(numeric).toLocaleString();
}

export function NotesView({
  broker,
  onOpenSettings,
}: {
  broker: BrokerClient;
  onOpenSettings?: () => void;
}) {
  const [projects, setProjects] = useState<WorkspaceOption[]>([]);
  const [projectId, setProjectId] = useState("");
  const [notes, setNotes] = useState<NoteRecord[]>([]);
  const [snapshots, setSnapshots] = useState<SnapshotRecord[]>([]);
  const [snapshotsEnabled, setSnapshotsEnabled] = useState(false);
  const [retentionLimit, setRetentionLimit] = useState(DEFAULT_RETENTION_LIMIT);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [newTitle, setNewTitle] = useState("");
  const [newBody, setNewBody] = useState("");
  const [editingNoteId, setEditingNoteId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [editBody, setEditBody] = useState("");
  const [deleteNoteConfirmId, setDeleteNoteConfirmId] = useState<string | null>(null);
  const [restoreSnapshotConfirmId, setRestoreSnapshotConfirmId] = useState<string | null>(null);
  const [deleteSnapshotConfirmId, setDeleteSnapshotConfirmId] = useState<string | null>(null);
  const [snapshotLabel, setSnapshotLabel] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const loadSequence = useRef(0);
  const busyRef = useRef<string | null>(null);

  const beginBusy = (action: string): boolean => {
    if (busyRef.current) return false;
    busyRef.current = action;
    setBusyAction(action);
    return true;
  };

  const endBusy = () => {
    busyRef.current = null;
    setBusyAction(null);
  };

  const load = useCallback(async (preferredProjectId?: string) => {
    const sequence = ++loadSequence.current;
    if (broker.status !== "connected") {
      setProjects([]);
      setProjectId("");
      setNotes([]);
      setSnapshots([]);
      setLoading(false);
      setLoadError("Not connected. Connect to load notes and snapshots.");
      return;
    }

    setLoading(true);
    setLoadError(null);
    try {
      const [projectResult, settingsResult] = await Promise.all([
        broker.request("project.list"),
        broker.request("settings.get").catch(() => null),
      ]);
      if (sequence !== loadSequence.current) return;

      const rawProjects: unknown[] = Array.isArray(projectResult?.projects) ? projectResult.projects : [];
      const projectList: WorkspaceOption[] = rawProjects.filter((project): project is WorkspaceOption =>
        Boolean(project && typeof project === "object" && typeof (project as WorkspaceOption).id === "string"),
      );
      setProjects(projectList);
      const nextProjectId =
        preferredProjectId && projectList.some((project) => project.id === preferredProjectId)
          ? preferredProjectId
          : (projectList[0]?.id ?? "");
      setProjectId(nextProjectId);

      const preferences =
        settingsResult?.preferences && typeof settingsResult.preferences === "object"
          ? settingsResult.preferences as Record<string, unknown>
          : null;
      if (preferences) setSnapshotsEnabled(Boolean(preferences.snapshots_enabled));

      const query = nextProjectId ? { project_id: nextProjectId } : {};
      const [notesResult, snapshotsResult] = await Promise.all([
        broker.request("notes.list", query),
        broker.request("snapshots.list", query),
      ]);
      if (sequence !== loadSequence.current) return;

      setNotes(Array.isArray(notesResult?.notes) ? notesResult.notes : []);
      setSnapshots(Array.isArray(snapshotsResult?.snapshots) ? snapshotsResult.snapshots : []);
      setRetentionLimit(normalizeRetentionLimit(snapshotsResult?.retention_limit));
      setEditingNoteId(null);
      setDeleteNoteConfirmId(null);
      setRestoreSnapshotConfirmId(null);
      setDeleteSnapshotConfirmId(null);
    } catch (error) {
      if (sequence !== loadSequence.current) return;
      setLoadError(plainErrorMessage(error, "Could not load notes and snapshots."));
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);

  useEffect(() => {
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [load]);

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
        if (!preferences.snapshots_enabled) setRestoreSnapshotConfirmId(null);
      }
    });
  }, [broker]);

  const visibleNotes = useMemo(
    () => notes.filter((note) => !note.project_id || note.project_id === projectId),
    [notes, projectId],
  );
  const visibleSnapshots = useMemo(
    () => snapshots.filter((snapshot) => !snapshot.project_id || snapshot.project_id === projectId),
    [snapshots, projectId],
  );

  const projectForRecord = (recordProjectId?: unknown): string => {
    return typeof recordProjectId === "string" && recordProjectId.trim() ? recordProjectId : projectId;
  };

  const changeProject = (nextProjectId: string) => {
    if (busyRef.current) return;
    setProjectId(nextProjectId);
    setEditingNoteId(null);
    setDeleteNoteConfirmId(null);
    setRestoreSnapshotConfirmId(null);
    setDeleteSnapshotConfirmId(null);
    setActionError(null);
    void load(nextProjectId);
  };

  const createNote = async () => {
    if (!projectId) {
      toast.error("Select a workspace before saving a note.");
      return;
    }
    if (!newTitle.trim() && !newBody.trim()) {
      const message = "Enter a note title or body.";
      setActionError(message);
      toast.error(message);
      return;
    }

    if (!beginBusy("note-create")) return;
    setActionError(null);
    try {
      const result = await broker.request("notes.save", {
        project_id: projectId,
        title: newTitle,
        body: newBody,
      });
      const saved = result?.note as NoteRecord | undefined;
      if (saved?.note_id) {
        setNotes((current) => [saved, ...current.filter((note) => note.note_id !== saved.note_id)]);
      } else {
        const listed = await broker.request("notes.list", { project_id: projectId });
        setNotes(Array.isArray(listed?.notes) ? listed.notes : []);
      }
      setNewTitle("");
      setNewBody("");
      toast.success("Note created");
    } catch (error) {
      const message = plainErrorMessage(error, "Could not save the note.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const beginEdit = (note: NoteRecord) => {
    setEditingNoteId(note.note_id);
    setEditTitle(note.title ?? "");
    setEditBody(note.body ?? "");
    setDeleteNoteConfirmId(null);
    setActionError(null);
  };

  const saveEditedNote = async (note: NoteRecord) => {
    if (!editTitle.trim() && !editBody.trim()) {
      const message = "Enter a note title or body.";
      setActionError(message);
      toast.error(message);
      return;
    }
    const targetProjectId = projectForRecord(note.project_id);
    if (!targetProjectId) {
      toast.error("Select a workspace before updating a note.");
      return;
    }

    const action = `note-edit:${note.note_id}`;
    if (!beginBusy(action)) return;
    setActionError(null);
    try {
      const result = await broker.request("notes.save", {
        note_id: note.note_id,
        project_id: targetProjectId,
        title: editTitle,
        body: editBody,
      });
      const saved = result?.note as NoteRecord | undefined;
      setNotes((current) =>
        current.map((item) =>
          item.note_id === note.note_id
            ? (saved?.note_id ? saved : { ...item, title: editTitle, body: editBody })
            : item,
        ),
      );
      setEditingNoteId(null);
      toast.success("Note updated");
    } catch (error) {
      const message = plainErrorMessage(error, "Could not update the note.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const deleteNote = async (note: NoteRecord) => {
    const targetProjectId = projectForRecord(note.project_id);
    if (!targetProjectId) {
      toast.error("Select a workspace before deleting a note.");
      return;
    }

    const action = `note-delete:${note.note_id}`;
    if (!beginBusy(action)) return;
    setActionError(null);
    try {
      await broker.request("notes.delete", {
        note_id: note.note_id,
        project_id: targetProjectId,
        approved: true,
      });
      setNotes((current) => current.filter((item) => item.note_id !== note.note_id));
      setDeleteNoteConfirmId(null);
      if (editingNoteId === note.note_id) setEditingNoteId(null);
      toast.success("Note deleted");
    } catch (error) {
      const message = plainErrorMessage(error, "Could not delete the note.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const createSnapshot = async () => {
    if (!snapshotsEnabled) {
      toast.error("Enable snapshots in Settings before creating one.");
      return;
    }
    if (!projectId) {
      toast.error("Select a workspace before creating a snapshot.");
      return;
    }

    if (!beginBusy("snapshot-create")) return;
    setActionError(null);
    try {
      const label = snapshotLabel.trim() || "Snapshot";
      const result = await broker.request("snapshots.create", {
        project_id: projectId,
        label,
      });
      if (result?.retention_limit !== undefined) {
        setRetentionLimit(normalizeRetentionLimit(result.retention_limit, retentionLimit));
      }
      const created = result?.snapshot as SnapshotRecord | undefined;
      const pruned = new Set(
        Array.isArray(result?.pruned_snapshot_ids) ? result.pruned_snapshot_ids.map((id: unknown) => String(id)) : [],
      );
      if (created?.snapshot_id) {
        setSnapshots((current) => [
          created,
          ...current.filter((snapshot) => snapshot.snapshot_id !== created.snapshot_id && !pruned.has(snapshot.snapshot_id)),
        ]);
      } else {
        const listed = await broker.request("snapshots.list", { project_id: projectId });
        setSnapshots(Array.isArray(listed?.snapshots) ? listed.snapshots : []);
        if (listed?.retention_limit !== undefined) {
          setRetentionLimit(normalizeRetentionLimit(listed.retention_limit));
        }
      }
      setSnapshotLabel("");
      toast.success("Snapshot created");
    } catch (error) {
      const message = plainErrorMessage(error, "Could not create the snapshot.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const restoreSnapshot = async (snapshot: SnapshotRecord) => {
    if (!snapshotsEnabled) {
      toast.error("Enable snapshots in Settings before restoring one.");
      return;
    }
    const targetProjectId = projectForRecord(snapshot.project_id);
    if (!targetProjectId) {
      toast.error("Select a workspace before restoring a snapshot.");
      return;
    }

    const action = `snapshot-restore:${snapshot.snapshot_id}`;
    if (!beginBusy(action)) return;
    setActionError(null);
    try {
      const result = await broker.request("snapshots.restore", {
        snapshot_id: snapshot.snapshot_id,
        project_id: targetProjectId,
        approved: true,
      });
      setRestoreSnapshotConfirmId(null);
      toast.success(`Restored ${Number(result?.restored_files ?? 0)} files`);
    } catch (error) {
      const message = plainErrorMessage(error, "Could not restore the snapshot.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const deleteSnapshot = async (snapshot: SnapshotRecord) => {
    const targetProjectId = projectForRecord(snapshot.project_id);
    if (!targetProjectId) {
      toast.error("Select a workspace before deleting a snapshot.");
      return;
    }

    const action = `snapshot-delete:${snapshot.snapshot_id}`;
    if (!beginBusy(action)) return;
    setActionError(null);
    try {
      await broker.request("snapshots.delete", {
        snapshot_id: snapshot.snapshot_id,
        project_id: targetProjectId,
        approved: true,
      });
      setSnapshots((current) => current.filter((item) => item.snapshot_id !== snapshot.snapshot_id));
      setDeleteSnapshotConfirmId(null);
      toast.success("Snapshot deleted");
    } catch (error) {
      const message = plainErrorMessage(error, "Could not delete the snapshot.");
      setActionError(message);
      toast.error(message);
    } finally {
      endBusy();
    }
  };

  const busy = busyAction !== null;

  return (
    <div className="notes-page" data-testid="notes-view" aria-busy={busy ? true : undefined}>
      <header className="notes-page-header">
        <div className="notes-page-heading">
          <h1>Notes and Snapshots</h1>
          <p className="notes-page-description">
            Keep workspace notes alongside restorable file checkpoints.
          </p>
        </div>
        <div className="notes-workspace-picker">
          <label htmlFor="notes-project-select">Workspace</label>
          <select
            id="notes-project-select"
            className="notes-select"
            data-testid="notes-project-select"
            aria-label="Workspace"
            value={projectId}
            disabled={loading || busy}
            onChange={(event) => changeProject(event.target.value)}
          >
            {projects.length === 0 ? (
              <option value="">No workspaces</option>
            ) : (
              projects.map((project) => (
                <option key={project.id} value={project.id}>
                  {project.name?.trim() || project.id}
                </option>
              ))
            )}
          </select>
        </div>
      </header>

      {loading ? (
        <LoadingState className="notes-state">Loading notes and snapshots...</LoadingState>
      ) : loadError ? (
        <div className="notes-state notes-state-error" role="alert" data-testid="notes-error">
          <span>{loadError}</span>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            data-testid="notes-retry"
            loading={loading}
            onClick={() => void load(projectId || undefined)}
          >
            Retry
          </Button>
        </div>
      ) : (
        <>
          {actionError ? (
            <div className="notes-state notes-state-error" role="alert">
              {actionError}
            </div>
          ) : null}

          <section className="notes-section" aria-labelledby="notes-section-heading">
            <div className="notes-section-header">
              <h2 id="notes-section-heading">Notes</h2>
              <span className="notes-section-meta">
                {visibleNotes.length} {visibleNotes.length === 1 ? "note" : "notes"}
              </span>
            </div>

            <div className="notes-compose-row">
              <input
                className="notes-input"
                data-testid="notes-new-title"
                aria-label="Note title"
                placeholder="Note title"
                maxLength={NOTE_TITLE_MAX}
                value={newTitle}
                disabled={!projectId || busy}
                onChange={(event) => setNewTitle(event.target.value)}
              />
              <Button
                type="button"
                variant="primary"
                size="sm"
                data-testid="notes-save"
                loading={busyAction === "note-create"}
                disabled={!projectId || busy}
                onClick={() => void createNote()}
              >
                Save note
              </Button>
            </div>
            <textarea
              className="notes-textarea"
              data-testid="notes-new-body"
              aria-label="Note body"
              placeholder="Write note details (optional)"
              maxLength={NOTE_BODY_MAX}
              value={newBody}
              disabled={!projectId || busy}
              onChange={(event) => setNewBody(event.target.value)}
            />

            {visibleNotes.length === 0 ? (
              <div className="notes-empty" role="status">
                {projectId ? "No notes in this workspace yet." : "Select or add a workspace to create notes."}
              </div>
            ) : (
              <div className="notes-list">
                {visibleNotes.map((note) => {
                  const editing = editingNoteId === note.note_id;
                  const deleting = busyAction === `note-delete:${note.note_id}`;
                  const updateTime = formatTimestamp(note.updated_at_ms);
                  const digest = String(note.sha256 ?? "").slice(0, 12);
                  return (
                    <article
                      key={note.note_id}
                      className="notes-row"
                      data-testid={`note-row-${note.note_id}`}
                    >
                      {editing ? (
                        <>
                          <div className="notes-row-edit">
                            <input
                              className="notes-input"
                              data-testid={`note-edit-title-${note.note_id}`}
                              aria-label="Edit note title"
                              placeholder="Note title"
                              maxLength={NOTE_TITLE_MAX}
                              value={editTitle}
                              disabled={busy}
                              onChange={(event) => setEditTitle(event.target.value)}
                            />
                            <textarea
                              className="notes-textarea"
                              data-testid={`note-edit-body-${note.note_id}`}
                              aria-label="Edit note body"
                              placeholder="Note body"
                              maxLength={NOTE_BODY_MAX}
                              value={editBody}
                              disabled={busy}
                              onChange={(event) => setEditBody(event.target.value)}
                            />
                          </div>
                          <div className="notes-row-actions">
                            <Button
                              type="button"
                              variant="primary"
                              size="sm"
                              data-testid={`note-edit-save-${note.note_id}`}
                              loading={busyAction === `note-edit:${note.note_id}`}
                              disabled={busy}
                              onClick={() => void saveEditedNote(note)}
                            >
                              Save changes
                            </Button>
                            <Button
                              type="button"
                              variant="ghost"
                              size="sm"
                              data-testid={`note-edit-cancel-${note.note_id}`}
                              disabled={busy}
                              onClick={() => setEditingNoteId(null)}
                            >
                              Cancel
                            </Button>
                          </div>
                        </>
                      ) : (
                        <>
                          <div className="notes-row-header">
                            <div className="notes-row-copy">
                              <h3 className="notes-row-title">{note.title?.trim() || "Untitled note"}</h3>
                              {note.body ? <p className="notes-row-body">{note.body}</p> : null}
                            </div>
                            <div className="notes-row-actions">
                              <Button
                                type="button"
                                variant="secondary"
                                size="sm"
                                data-testid={`note-edit-${note.note_id}`}
                                disabled={busy}
                                onClick={() => beginEdit(note)}
                              >
                                Edit
                              </Button>
                              {deleteNoteConfirmId === note.note_id ? (
                                <span className="notes-confirm" role="group" aria-label="Confirm note deletion">
                                  <Button
                                    type="button"
                                    variant="danger"
                                    size="sm"
                                    data-testid={`note-delete-confirm-${note.note_id}`}
                                    loading={deleting}
                                    disabled={busy}
                                    onClick={() => void deleteNote(note)}
                                  >
                                    Confirm delete
                                  </Button>
                                  <Button
                                    type="button"
                                    variant="ghost"
                                    size="sm"
                                    disabled={busy}
                                    onClick={() => setDeleteNoteConfirmId(null)}
                                  >
                                    Cancel
                                  </Button>
                                </span>
                              ) : (
                                <Button
                                  type="button"
                                  variant="danger"
                                  size="sm"
                                  data-testid={`note-delete-${note.note_id}`}
                                  disabled={busy}
                                  onClick={() => {
                                    setDeleteNoteConfirmId(note.note_id);
                                    setEditingNoteId(null);
                                  }}
                                >
                                  Delete
                                </Button>
                              )}
                            </div>
                          </div>
                          {updateTime || digest ? (
                            <div className="notes-row-meta">
                              {updateTime ? <span>Updated {updateTime}</span> : null}
                              {digest ? <span>Digest {digest}</span> : null}
                            </div>
                          ) : null}
                        </>
                      )}
                    </article>
                  );
                })}
              </div>
            )}
          </section>

          <section className="notes-section" aria-labelledby="snapshots-section-heading">
            <div className="notes-section-header">
              <div className="notes-section-title-group">
                <h2 id="snapshots-section-heading">Snapshots</h2>
                <span className="notes-retention" data-testid="notes-snapshot-retention">
                  Retention limit: {retentionLimit} snapshots per workspace
                </span>
              </div>
              <span className="notes-section-meta">
                {visibleSnapshots.length} saved
              </span>
            </div>

            {!snapshotsEnabled ? (
              <div className="notes-notice" data-testid="snapshot-enabled-notice" role="status">
                <span>
                  Snapshots are disabled. Enable snapshots in Settings to create or restore them. Existing snapshots can still be deleted.
                </span>
                {onOpenSettings ? (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    data-testid="snapshot-open-settings"
                    onClick={onOpenSettings}
                  >
                    Open Settings
                  </Button>
                ) : null}
              </div>
            ) : null}

            <div className="notes-snapshot-controls">
              <input
                className="notes-input"
                data-testid="snapshot-label"
                aria-label="Snapshot label"
                placeholder="Snapshot label (optional)"
                maxLength={200}
                value={snapshotLabel}
                disabled={busy}
                onChange={(event) => setSnapshotLabel(event.target.value)}
              />
              <Button
                type="button"
                variant="secondary"
                size="sm"
                data-testid="snapshot-create"
                loading={busyAction === "snapshot-create"}
                disabled={!snapshotsEnabled || !projectId || busy}
                title={!snapshotsEnabled ? "Enable snapshots in Settings to create one" : undefined}
                onClick={() => void createSnapshot()}
              >
                Create snapshot
              </Button>
            </div>

            {visibleSnapshots.length === 0 ? (
              <div className="notes-empty" role="status">
                {projectId ? "No snapshots for this workspace yet." : "Select or add a workspace to manage snapshots."}
              </div>
            ) : (
              <div className="notes-list">
                {visibleSnapshots.map((snapshot) => {
                  const fileCount = snapshotFileCount(snapshot);
                  const digest = String(snapshot.digest_sha256 ?? "").slice(0, 12);
                  const created = formatTimestamp(snapshot.created_at_ms);
                  const restoring = busyAction === `snapshot-restore:${snapshot.snapshot_id}`;
                  const deleting = busyAction === `snapshot-delete:${snapshot.snapshot_id}`;
                  return (
                    <article
                      key={snapshot.snapshot_id}
                      className="notes-row notes-snapshot-row"
                      data-testid={`notes-snapshot-row-${snapshot.snapshot_id}`}
                    >
                      <div className="notes-row-header">
                        <div className="notes-row-copy">
                          <h3 className="notes-row-title">{snapshot.label?.trim() || "Snapshot"}</h3>
                          <p className="notes-row-meta">
                            {fileCount} {fileCount === 1 ? "file" : "files"}
                            {digest ? ` · digest ${digest}` : ""}
                            {created ? ` · ${created}` : ""}
                          </p>
                        </div>
                        <div className="notes-row-actions">
                          {snapshotsEnabled && restoreSnapshotConfirmId === snapshot.snapshot_id ? (
                            <span className="notes-confirm" role="group" aria-label="Confirm snapshot restore">
                              <Button
                                type="button"
                                variant="primary"
                                size="sm"
                                data-testid={`notes-snapshot-restore-confirm-${snapshot.snapshot_id}`}
                                loading={restoring}
                                disabled={busy}
                                onClick={() => void restoreSnapshot(snapshot)}
                              >
                                Confirm restore
                              </Button>
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                disabled={busy}
                                onClick={() => setRestoreSnapshotConfirmId(null)}
                              >
                                Cancel
                              </Button>
                            </span>
                          ) : (
                            <Button
                              type="button"
                              variant="secondary"
                              size="sm"
                              data-testid={`notes-snapshot-restore-${snapshot.snapshot_id}`}
                              disabled={!snapshotsEnabled || busy}
                              title={!snapshotsEnabled ? "Enable snapshots in Settings to restore" : undefined}
                              onClick={() => {
                                setRestoreSnapshotConfirmId(snapshot.snapshot_id);
                                setDeleteSnapshotConfirmId(null);
                              }}
                            >
                              Restore
                            </Button>
                          )}

                          {deleteSnapshotConfirmId === snapshot.snapshot_id ? (
                            <span className="notes-confirm notes-confirm-danger" role="group" aria-label="Confirm snapshot deletion">
                              <Button
                                type="button"
                                variant="danger"
                                size="sm"
                                data-testid={`notes-snapshot-delete-confirm-${snapshot.snapshot_id}`}
                                loading={deleting}
                                disabled={busy}
                                onClick={() => void deleteSnapshot(snapshot)}
                              >
                                Confirm delete
                              </Button>
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                disabled={busy}
                                onClick={() => setDeleteSnapshotConfirmId(null)}
                              >
                                Cancel
                              </Button>
                            </span>
                          ) : (
                            <Button
                              type="button"
                              variant="danger"
                              size="sm"
                              data-testid={`notes-snapshot-delete-${snapshot.snapshot_id}`}
                              disabled={busy}
                              onClick={() => {
                                setDeleteSnapshotConfirmId(snapshot.snapshot_id);
                                setRestoreSnapshotConfirmId(null);
                              }}
                            >
                              Delete
                            </Button>
                          )}
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
