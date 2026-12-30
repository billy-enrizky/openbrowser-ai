import { FolderGit2, FolderOpen, GitBranch, Plus, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Button, Input, LoadingState, Select } from "../components/ui";
import type { BrokerClient } from "../lib/protocol";
import { GIT_NETWORK_TIMEOUT_MS, PICK_FOLDER_TIMEOUT_MS, userErrorMessage } from "../lib/protocol";
import type { Project, Worktree } from "../lib/workspace-types";

function projectKey(project: Project): string {
  return project.id || project.path;
}

function worktreeLabel(worktree: Worktree): string {
  const branch = worktree.branch ? ` · ${worktree.branch}` : "";
  return `${worktree.slug}${branch}`;
}

/**
 * New thread dialog: pick a project and its worktree (or create either one) without
 * leaving the thread workspace. Mirrors the T3 Code and Orca create-thread flow.
 */
export function NewThreadModal({
  open,
  onClose,
  broker,
  initialProjectId = null,
  onProjectsChanged,
  onStart,
}: {
  open: boolean;
  onClose: () => void;
  broker: BrokerClient;
  initialProjectId?: string | null;
  onProjectsChanged?: () => void;
  onStart: (project: Project, worktree: Worktree | null) => Promise<void>;
}) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedProjectId, setSelectedProjectId] = useState("");
  const [selectedWorktreeId, setSelectedWorktreeId] = useState("");
  const [busy, setBusy] = useState<"start" | "project" | "worktree" | "pick" | null>(null);
  const [creatingProject, setCreatingProject] = useState(false);
  const [projectInput, setProjectInput] = useState("");
  const [preview, setPreview] = useState<Record<string, any> | null>(null);
  const [validating, setValidating] = useState(false);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [creatingWorktree, setCreatingWorktree] = useState(false);
  const [worktreeName, setWorktreeName] = useState("");
  const [worktreeBranch, setWorktreeBranch] = useState("");
  const [worktreeError, setWorktreeError] = useState<string | null>(null);
  const previewSeqRef = useRef(0);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const openerRef = useRef<HTMLElement | null>(null);

  const selectedProject = projects.find((project) => projectKey(project) === selectedProjectId) ?? null;
  const worktrees = selectedProject?.worktrees ?? [];

  const loadProjects = useCallback(
    async (preferredId?: string | null) => {
      setLoading(true);
      setError(null);
      try {
        const result = await broker.request("project.list");
        const listed = Array.isArray(result?.projects) ? (result.projects as Project[]) : [];
        setProjects(listed);
        setSelectedProjectId((current) => {
          const candidates = [preferredId, current, initialProjectId];
          for (const candidate of candidates) {
            if (candidate && listed.some((project) => projectKey(project) === candidate)) return candidate;
          }
          return listed.length ? projectKey(listed[0]) : "";
        });
        if (listed.length === 0) setCreatingProject(true);
      } catch (err) {
        setError(userErrorMessage(err, "Could not list projects"));
      } finally {
        setLoading(false);
      }
    },
    [broker, initialProjectId],
  );

  useEffect(() => {
    if (!open) return;
    openerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setError(null);
    setProjectError(null);
    setWorktreeError(null);
    setCreatingWorktree(false);
    setWorktreeName("");
    setWorktreeBranch("");
    setProjectInput("");
    setPreview(null);
    setSelectedWorktreeId("");
    void loadProjects(initialProjectId);
    return () => {
      const opener = openerRef.current;
      openerRef.current = null;
      if (opener && document.contains(opener)) opener.focus();
    };
    // Reload only when the dialog opens; project selection changes are local.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key !== "Tab") return;
      const root = dialogRef.current;
      if (!root) return;
      const focusables = Array.from(
        root.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
        ),
      );
      if (focusables.length === 0) {
        event.preventDefault();
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;
      const inside = active ? root.contains(active) : false;
      if (event.shiftKey) {
        if (!inside || active === first) {
          event.preventDefault();
          last.focus();
        }
      } else if (!inside || active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  useEffect(() => {
    if (!open || !creatingProject) {
      setPreview(null);
      setValidating(false);
      if (!open) setProjectError(null);
      return;
    }
    const trimmed = projectInput.trim();
    if (!trimmed) {
      setPreview(null);
      setProjectError(null);
      setValidating(false);
      return;
    }
    const seq = ++previewSeqRef.current;
    setValidating(true);
    setProjectError(null);
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const result = await broker.request("project.add_source.preview", {
            source_kind: "auto",
            target: trimmed,
          });
          if (seq !== previewSeqRef.current) return;
          setPreview(result);
          if (result?.valid === false && typeof result.reason === "string" && result.reason.trim()) {
            setProjectError(result.reason);
          }
        } catch (err) {
          if (seq !== previewSeqRef.current) return;
          setPreview(null);
          setProjectError(userErrorMessage(err, "Could not check the project path"));
        } finally {
          if (seq === previewSeqRef.current) setValidating(false);
        }
      })();
    }, 160);
    return () => window.clearTimeout(timer);
  }, [open, creatingProject, projectInput, broker]);

  if (!open) return null;

  const pickLocalFolder = async () => {
    setBusy("pick");
    setProjectError(null);
    try {
      const picked = await broker.request(
        "project.pick_folder",
        {
          initial_dir: projectInput.trim() || undefined,
          prompt: "Choose a local project folder",
        },
        PICK_FOLDER_TIMEOUT_MS,
      );
      if (picked?.cancelled || !picked?.path) return;
      setProjectInput(String(picked.path));
    } catch (err) {
      setProjectError(userErrorMessage(err, "Could not open the file manager"));
    } finally {
      setBusy(null);
    }
  };

  const submitProject = async () => {
    const trimmed = projectInput.trim();
    if (!trimmed) return;
    setBusy("project");
    setProjectError(null);
    try {
      let resolved = preview;
      if (!resolved || resolved.target !== trimmed) {
        resolved = await broker.request("project.add_source.preview", { source_kind: "auto", target: trimmed });
        setPreview(resolved);
      }
      if (resolved?.valid === false) {
        setProjectError(String(resolved.reason || "Invalid project path"));
        return;
      }
      const kind = String(resolved?.source_kind ?? "auto");
      const commitTarget =
        kind === "git_url" || kind === "github_repo" ? trimmed : String(resolved?.resolved_path ?? trimmed);
      const committed =
        kind === "git_url" || kind === "github_repo"
          ? await broker.request(
              "project.add_source.commit",
              {
                source_kind: kind,
                target: commitTarget,
                name: typeof resolved?.name === "string" ? resolved.name : undefined,
                confirmed: true,
              },
              GIT_NETWORK_TIMEOUT_MS,
            )
          : await broker.request("project.add_source.commit", {
              source_kind: kind,
              target: commitTarget,
              name: typeof resolved?.name === "string" ? resolved.name : undefined,
              confirmed: true,
            });
      const added = committed?.project as Project | undefined;
      setProjectInput("");
      setPreview(null);
      setCreatingProject(false);
      onProjectsChanged?.();
      await loadProjects(added ? projectKey(added) : undefined);
      toast.success(added?.name ? `Opened ${added.name}` : "Project ready");
    } catch (err) {
      setProjectError(userErrorMessage(err, "Could not open or create the project"));
    } finally {
      setBusy(null);
    }
  };

  const createWorktree = async () => {
    if (!selectedProject) return;
    const name = worktreeName.trim();
    if (!name) return;
    setBusy("worktree");
    setWorktreeError(null);
    try {
      const payload: Record<string, unknown> = {
        name,
        branch: worktreeBranch.trim() || undefined,
        base: "HEAD",
      };
      if (selectedProject.id) payload.project_id = selectedProject.id;
      payload.root = selectedProject.path;
      const result = await broker.request("worktree.create", payload);
      const created = result?.worktree as Worktree | undefined;
      setWorktreeName("");
      setWorktreeBranch("");
      setCreatingWorktree(false);
      onProjectsChanged?.();
      await loadProjects(selectedProjectId);
      setSelectedWorktreeId(created?.id ?? "");
      toast.success("Worktree created");
    } catch (err) {
      setWorktreeError(userErrorMessage(err, "Worktree creation failed"));
    } finally {
      setBusy(null);
    }
  };

  const start = async () => {
    if (!selectedProject) return;
    setBusy("start");
    setError(null);
    try {
      const worktree = worktrees.find((item) => item.id === selectedWorktreeId) ?? null;
      await onStart(selectedProject, worktree);
      onClose();
    } catch (err) {
      setError(userErrorMessage(err, "Could not create the thread"));
    } finally {
      setBusy(null);
    }
  };

  const creating = busy === "project";
  const canSubmitProject = Boolean(projectInput.trim()) && !creating && busy !== "pick" && preview?.valid !== false;

  return (
    <div
      ref={dialogRef}
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="New thread"
      data-testid="new-thread-modal"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 70,
        background: "rgba(9, 10, 14, 0.62)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 16,
      }}
    >
      <div
        style={{
          width: "min(600px, 94vw)",
          maxHeight: "86vh",
          overflowY: "auto",
          background: "var(--surface)",
          color: "var(--text)",
          border: "1px solid var(--border)",
          borderRadius: 12,
          padding: 16,
          display: "flex",
          flexDirection: "column",
          gap: 14,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 style={{ margin: 0, fontSize: 16 }}>New thread</h2>
          <button
            type="button"
            aria-label="Close new thread"
            data-testid="new-thread-close"
            onClick={onClose}
            style={{ border: 0, background: "transparent", color: "inherit", cursor: "pointer" }}
          >
            <X size={16} />
          </button>
        </div>

        {loading && projects.length === 0 ? <LoadingState>Loading projects</LoadingState> : null}
        {error ? (
          <p className="error-text" role="alert" data-testid="new-thread-error">
            {error}
          </p>
        ) : null}

        {!loading || projects.length > 0 ? (
          <>
            <div className="field">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <label htmlFor="new-thread-project-select">Project</label>
                <Button
                  size="sm"
                  variant="ghost"
                  data-testid="new-thread-toggle-project"
                  onClick={() => {
                    setCreatingProject((value) => !value);
                    setProjectError(null);
                  }}
                >
                  <Plus size={13} aria-hidden="true" />
                  {creatingProject ? "Use an existing project" : "New project"}
                </Button>
              </div>
              {projects.length > 0 && !creatingProject ? (
                <Select
                  id="new-thread-project-select"
                  data-testid="new-thread-project-select"
                  value={selectedProjectId}
                  onChange={(event) => {
                    setSelectedProjectId(event.target.value);
                    setSelectedWorktreeId("");
                    setCreatingWorktree(false);
                  }}
                >
                  {projects.map((project) => (
                    <option key={projectKey(project)} value={projectKey(project)}>
                      {project.name}
                      {project.branch ? ` · ${project.branch}` : ""}
                    </option>
                  ))}
                </Select>
              ) : null}
              {selectedProject && !creatingProject ? (
                <p className="muted" style={{ margin: 0, fontSize: 12 }}>
                  <FolderGit2 size={12} aria-hidden="true" /> {selectedProject.path}
                </p>
              ) : null}
            </div>

            {creatingProject ? (
              <div className="choose-project-card" data-testid="new-thread-project-form" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div className="choose-project-row">
                  <Input
                    aria-label="Project name or local folder path"
                    data-testid="new-thread-project-input"
                    value={projectInput}
                    onChange={(event) => setProjectInput(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" && canSubmitProject) {
                        event.preventDefault();
                        void submitProject();
                      }
                    }}
                    placeholder="Type a project name or path (e.g. my-app or ~/Documents/repo)"
                  />
                  <Button
                    variant="secondary"
                    data-testid="new-thread-pick-folder"
                    loading={busy === "pick"}
                    disabled={creating}
                    onClick={() => void pickLocalFolder()}
                  >
                    <FolderOpen size={15} aria-hidden="true" /> Select local folder
                  </Button>
                  <Button
                    variant="primary"
                    data-testid="new-thread-create-project"
                    loading={creating}
                    disabled={!canSubmitProject}
                    onClick={() => void submitProject()}
                  >
                    {preview?.source_kind === "local_folder" ? "Open project" : "Create project"}
                  </Button>
                </div>
                {projectError ? (
                  <p className="error-text" role="alert" data-testid="new-thread-project-error">
                    {projectError}
                  </p>
                ) : null}
                {!projectError && validating ? (
                  <p className="muted" data-testid="new-thread-project-validating" style={{ display: "flex", alignItems: "center", gap: 6, margin: 0 }}>
                    <span className="spinner" aria-hidden="true" />
                    Checking project path...
                  </p>
                ) : null}
                {!projectError && preview?.valid ? (
                  <p className="muted" data-testid="new-thread-project-preview" style={{ margin: 0 }}>
                    {preview.will_create
                      ? `Will create new project folder: ${preview.resolved_path}`
                      : `Ready to open folder: ${preview.resolved_path ?? preview.target}${preview.branch ? ` (${preview.branch})` : ""}`}
                  </p>
                ) : null}
              </div>
            ) : null}

            {selectedProject && !creatingProject ? (
              <div className="field">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <label htmlFor="new-thread-worktree-select">Worktree</label>
                  <Button
                    size="sm"
                    variant="ghost"
                    data-testid="new-thread-toggle-worktree"
                    onClick={() => {
                      setCreatingWorktree((value) => !value);
                      setWorktreeError(null);
                    }}
                  >
                    <GitBranch size={13} aria-hidden="true" />
                    {creatingWorktree ? "Use an existing worktree" : "New worktree"}
                  </Button>
                </div>
                {!creatingWorktree ? (
                  <Select
                    id="new-thread-worktree-select"
                    data-testid="new-thread-worktree-select"
                    value={selectedWorktreeId}
                    onChange={(event) => setSelectedWorktreeId(event.target.value)}
                  >
                    <option value="">Project root{selectedProject.branch ? ` · ${selectedProject.branch}` : ""}</option>
                    {worktrees.map((worktree) => (
                      <option key={worktree.id} value={worktree.id}>
                        {worktreeLabel(worktree)}
                      </option>
                    ))}
                  </Select>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }} data-testid="new-thread-worktree-form">
                    <div className="choose-project-row">
                      <Input
                        aria-label="Worktree name"
                        data-testid="new-thread-worktree-name"
                        value={worktreeName}
                        onChange={(event) => setWorktreeName(event.target.value)}
                        placeholder="Worktree name (e.g. fix-auth)"
                        onKeyDown={(event) => {
                          if (event.key === "Enter" && worktreeName.trim() && busy !== "worktree") {
                            event.preventDefault();
                            void createWorktree();
                          }
                        }}
                      />
                      <Input
                        aria-label="Worktree branch"
                        data-testid="new-thread-worktree-branch"
                        value={worktreeBranch}
                        onChange={(event) => setWorktreeBranch(event.target.value)}
                        placeholder="agent/my-task"
                      />
                      <Button
                        variant="secondary"
                        data-testid="new-thread-create-worktree"
                        loading={busy === "worktree"}
                        disabled={!worktreeName.trim() || busy === "worktree"}
                        onClick={() => void createWorktree()}
                      >
                        Create worktree
                      </Button>
                    </div>
                    {worktreeError ? (
                      <p className="error-text" role="alert" data-testid="new-thread-worktree-error">
                        {worktreeError}
                      </p>
                    ) : null}
                  </div>
                )}
              </div>
            ) : null}

            <div className="button-row" style={{ justifyContent: "flex-end" }}>
              <Button variant="ghost" data-testid="new-thread-cancel" onClick={onClose}>
                Cancel
              </Button>
              <Button
                variant="primary"
                data-testid="new-thread-start"
                loading={busy === "start"}
                disabled={!selectedProject || creatingProject || busy !== null}
                onClick={() => void start()}
              >
                Start thread
              </Button>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}
