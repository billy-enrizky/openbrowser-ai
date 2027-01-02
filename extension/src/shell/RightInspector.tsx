import { Fragment, useCallback, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { toast } from "sonner";
import { ArrowUp, Check, ChevronLeft, ChevronRight, CircleAlert, FilePlus2, FileText, Folder, GitBranch, GitCompareArrows, Link2, ListTree, LoaderCircle, type LucideIcon, MessageSquareText, Plus, RefreshCw, Search, Sparkles, Trash2, Users, Wrench, X } from "lucide-react";
import { Button, Card, CardHeader, EmptyState, Field, InlineMeta, Input, LoadingState, Select, ShowMore, Skeleton } from "../components/ui";
import { RichText } from "../components/RichText";
import { isRichText } from "../lib/rich-text";
import { DiffView } from "../components/DiffView";
import { ExternalLink } from "../components/ExternalLink";
import { BrokerError, GIT_NETWORK_TIMEOUT_MS, GITHUB_CLI_TIMEOUT_MS, userErrorMessage, utf8ByteLength, type BrokerClient } from "../lib/protocol";
import { clampInspectorWidth, INSPECTOR_MAX, INSPECTOR_MIN, useWorkspaceStore, type RunSnapshot } from "../state/store";
import { activeSubagents, isActiveSubagent, mergeSubagent, mergeSubagentList, subagentActionLabel, subagentDuration, subagentStatusLabel, subagentStepLabel, subagentStepStatusVisible } from "../lib/subagents";
import { type Project, type RunSubagent, type Thread, type ThreadMessage, type Worktree } from "../lib/workspace-types";
import { INSPECTOR_TABS, inspectorSlug, type InspectorTab } from "./inspector-tabs";
import { OrchestratorPanel } from "./OrchestratorPanel";

const TAB_ICONS: Record<InspectorTab, LucideIcon> = {
  Files: FileText,
  Changes: GitCompareArrows,
  Workers: Users,
  "Side chat": MessageSquareText,
};

function inspectorTabId(tab: InspectorTab): string {
  return `inspector-tab-${inspectorSlug(tab)}`;
}

export function RightInspector({
  broker,
  tab,
  onTabChange,
  onClose,
  project,
  worktreeId,
  thread,
  changesPart = "changes",
  onChangesPart,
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
  changesPart?: ChangesPart;
  onChangesPart?: (part: ChangesPart) => void;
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
            const Icon = TAB_ICONS[item];
            const active = tab === item;
            const name = item;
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
                aria-label={name}
                aria-controls="inspector-panel"
                title={name}
                data-inspector-tab={item}
                className={active ? "active" : ""}
                tabIndex={active ? 0 : -1}
                onClick={() => onTabChange(item)}
              >
                <Icon size={14} strokeWidth={1.9} aria-hidden="true" />
                <span className="inspector-tab-label">{item}</span>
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
        {tab === "Files" ? <FilesPanel broker={broker} project={project} worktreeId={worktreeId} /> : null}
        {tab === "Changes" ? <ChangesPanel broker={broker} project={project} worktreeId={worktreeId} part={changesPart} onPart={onChangesPart} onProjectChanged={onProjectChanged} /> : null}
        {tab === "Workers" ? <SubagentsPanel broker={broker} thread={thread} onOpenThread={onOpenThread} /> : null}
        {tab === "Side chat" ? <SideChatPanel broker={broker} thread={thread} /> : null}
      </div>
    </aside>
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
            <div className="editor-edit">
              <textarea
                ref={textareaRef}
                aria-label="Edit file content"
                data-testid="file-editor-textarea"
                value={editContent}
                onChange={(e) => {
                  setEditContent(e.target.value);
                  setSaveError("");
                }}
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

type GitAction = "commit" | "push" | "pull-request";

const GIT_ACTIONS: Record<GitAction, { ask: (branch: string) => string; done: string; failed: string }> = {
  commit: { ask: () => "", done: "Changes committed", failed: "Could not commit the changes." },
  push: { ask: (branch) => `Send the branch ${branch} to GitHub?`, done: "Sent to GitHub", failed: "Could not send the branch." },
  "pull-request": { ask: (branch) => `Create a pull request for ${branch}? People with access to the repository can see it.`, done: "Pull request created", failed: "Could not create the pull request." },
};

const MAIN_FOLDER = "";

/** What changed in the project folder, or in a separate copy of it. A copy can also be committed, sent and turned into a pull request here. */
export function DiffPanel({ broker, project, initialWorktreeId, onProjectChanged }: { broker: BrokerClient; project: Project | null; initialWorktreeId?: string; onProjectChanged?: () => void }) {
  const diffDefaults = useWorkspaceStore((state) => state.preferences.diff_defaults) as { layout?: unknown; word_wrap?: unknown } | undefined;
  const [diff, setDiff] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState<GitAction | null>(null);
  const [copies, setCopies] = useState<Worktree[]>(project?.worktrees ?? []);
  const [copyId, setCopyId] = useState(MAIN_FOLDER);
  const loadSequence = useRef(0);

  useEffect(() => {
    const next = project?.worktrees ?? [];
    setCopies(next);
    setCopyId((current) => {
      const wanted = initialWorktreeId || current;
      return next.some((copy) => copy.id === wanted) ? wanted : next[0]?.id ?? MAIN_FOLDER;
    });
  }, [project?.id, project?.path, initialWorktreeId]);

  const copy = copies.find((item) => item.id === copyId) ?? null;

  const load = async () => {
    if (!project) return;
    const sequence = ++loadSequence.current;
    setLoading(true);
    try {
      const next = await broker.request("project.diff", {
        project_id: project.id || project.path,
        root: project.path,
        worktree_id: copyId || undefined,
      });
      if (sequence !== loadSequence.current) return;
      setDiff(typeof next?.diff === "string" ? next.diff : "");
      setError(null);
    } catch (caught) {
      if (sequence === loadSequence.current) setError(userErrorMessage(caught, "Could not load the changes."));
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
  }, [broker.status, project?.id, copyId]);

  const refreshCopies = async () => {
    if (!project) return;
    try {
      const listed = await broker.request("project.list");
      const found = (listed.projects ?? []).find((item: Project) => item.path === project.path || (Boolean(project.id) && item.id === project.id));
      if (found) setCopies(found.worktrees ?? []);
    } catch {
      // The list stays as it is until the connection is back.
    }
    onProjectChanged?.();
  };

  const git = async (action: GitAction) => {
    if (!project || !copy) return;
    if (action !== "commit" && !window.confirm(GIT_ACTIONS[action].ask(copy.branch))) return;
    const target = { project_id: project.id, worktree_id: copy.id, root: project.path, path: copy.path, branch: copy.branch, approved: true };
    const key = `${action}:${project.id}:${copy.id}:${copy.head ?? ""}${action === "push" ? "" : `:${message.trim()}`}`;
    setBusy(action);
    setError(null);
    try {
      if (action === "commit") {
        await broker.requestWithOperation("git.stage", `stage:${key}`, { ...target, paths: ["."] });
        await broker.requestWithOperation("git.commit", key, { ...target, message: message.trim() });
        setMessage("");
      } else if (action === "push") {
        await broker.requestWithOperation("git.push", key, target, GIT_NETWORK_TIMEOUT_MS);
      } else {
        await broker.requestWithOperation("git.pr.create", key, { ...target, title: message.trim() || copy.slug }, GITHUB_CLI_TIMEOUT_MS);
      }
      toast.success(GIT_ACTIONS[action].done);
    } catch (caught) {
      setError(userErrorMessage(caught, GIT_ACTIONS[action].failed));
    } finally {
      await refreshCopies();
      await load();
      setBusy(null);
    }
  };

  if (!project) return <EmptyState title="Choose a project first" />;
  const canWrite = Boolean(copy?.owned);
  return (
    <div className="inspector-stack">
      <div className="changes-head">
        {copies.length > 0 ? (
          <Select aria-label="Folder" data-testid="diff-worktree-select" value={copyId} onChange={(event) => setCopyId(event.target.value)}>
            <option value={MAIN_FOLDER}>Project folder</option>
            {copies.map((item) => <option key={item.id} value={item.id}>Copy {item.slug}</option>)}
          </Select>
        ) : null}
        <Button size="sm" variant="secondary" loading={loading} data-testid="diff-refresh" onClick={load}>Refresh</Button>
      </div>
      {canWrite && copy ? (
        <div className="changes-commit" data-testid="git-write-actions">
          <Input aria-label="What did you change?" placeholder="What did you change?" value={message} onChange={(event) => setMessage(event.target.value)} data-testid="git-commit-message" />
          <Button size="sm" variant="primary" loading={busy === "commit"} disabled={busy !== null || !message.trim() || !diff} data-testid="git-commit-btn" onClick={() => void git("commit")}>Commit</Button>
          <Button size="sm" variant="secondary" loading={busy === "push"} disabled={busy !== null} data-testid="git-push-btn" onClick={() => void git("push")}>{copy.pushed ? "Send again" : "Send to GitHub"}</Button>
          {copy.pushed && !copy.pr_url ? (
            <Button size="sm" variant="secondary" loading={busy === "pull-request"} disabled={busy !== null} data-testid="git-pr-btn" onClick={() => void git("pull-request")}>Create pull request</Button>
          ) : null}
          {copy.pr_url ? <ExternalLink broker={broker} href={copy.pr_url}>Open the pull request</ExternalLink> : null}
        </div>
      ) : null}
      {error ? <p className="settings-error" role="alert" data-testid="changes-error">{error}</p> : null}
      {diff === null ? (loading ? <Skeleton rows={8} label="Loading the changes" /> : null) : diff ? (
        <DiffView text={diff} layout={diffDefaults?.layout === "split" ? "split" : "unified"} wrap={diffDefaults?.word_wrap !== false} />
      ) : <div data-testid="diff-empty-view"><EmptyState title="No changes" /></div>}
    </div>
  );
}

export type ChangesPart = "changes" | "pull-request";

const CHANGES_PARTS: Record<ChangesPart, string> = { changes: "Your changes", "pull-request": "Pull request" };

function ChangesPanel({ broker, project, worktreeId, part, onPart, onProjectChanged }: {
  broker: BrokerClient;
  project: Project | null;
  worktreeId?: string;
  part: ChangesPart;
  onPart?: (part: ChangesPart) => void;
  onProjectChanged?: () => void;
}) {
  return (
    <>
      <div className="changes-parts" role="group" aria-label="Show">
        {(Object.keys(CHANGES_PARTS) as ChangesPart[]).map((item) => (
          <button key={item} type="button" aria-pressed={part === item} data-testid={`changes-part-${item}`} onClick={() => onPart?.(item)}>{CHANGES_PARTS[item]}</button>
        ))}
      </div>
      {part === "changes"
        ? <DiffPanel broker={broker} project={project} initialWorktreeId={worktreeId} onProjectChanged={onProjectChanged} />
        : <PullRequestPanel broker={broker} project={project} initialWorktreeId={worktreeId} />}
    </>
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
        <strong>Workers of this run</strong>
        <span>Started by the agent</span>
      </div>
      <div className="worker-panel-head">
        <div>
          <strong>{workers.length ? `${workers.length} ${workers.length === 1 ? "worker" : "workers"}` : "Workers"}</strong>
          <span>{workers.length ? `${running.length} running / ${snapshot?.status ?? thread.status}` : "Workers the agent starts"}</span>
        </div>
        <Button data-testid="start-worker" size="sm" variant="secondary" onClick={() => setLaunchSignal((value) => value + 1)}><Plus size={14} /> Worker</Button>
      </div>
      {snapshot?.subagents_truncated ? <p className="worker-truncated">Older workers are not shown.</p> : null}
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
