import { useEffect, useRef, useState } from "react";
import { FolderOpen, GitBranch, Github, Plus, X } from "lucide-react";
import { toast } from "sonner";
import type { BrokerClient } from "../lib/protocol";
import { GIT_NETWORK_TIMEOUT_MS, PICK_FOLDER_TIMEOUT_MS, userErrorMessage } from "../lib/protocol";
import type { Project } from "../lib/workspace-types";

type SourceKind = "new_project" | "local_folder" | "git_url" | "github_repo";

const SOURCES: Array<{ kind: SourceKind; label: string; description: string; badge?: string }> = [
  { kind: "new_project", label: "New project", description: "Create and initialize a new local project folder" },
  { kind: "local_folder", label: "Local folder", description: "Pick an existing folder from your file manager" },
  { kind: "git_url", label: "Git URL", description: "Clone a repository over HTTPS or SSH" },
  { kind: "github_repo", label: "GitHub repository", description: "Connect via disclosed GitHub CLI or OAuth (no URL tokens)", badge: "Setup Required" },
];

export function ProjectSourceSheet({
  open,
  onClose,
  broker,
  onProjectAdded,
}: {
  open: boolean;
  onClose: () => void;
  broker: BrokerClient;
  onProjectAdded?: (project?: Project) => void;
}) {
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<SourceKind | null>(null);
  const [target, setTarget] = useState("");
  const [name, setName] = useState("");
  const [preview, setPreview] = useState<Record<string, any> | null>(null);
  const [validating, setValidating] = useState(false);
  const [picking, setPicking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const targetRef = useRef<HTMLInputElement | null>(null);
  const previewSeqRef = useRef(0);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const openerRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    openerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    return () => {
      const opener = openerRef.current;
      openerRef.current = null;
      if (opener && document.contains(opener)) opener.focus();
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        if (selected) {
          setSelected(null);
          setPreview(null);
          setError(null);
        } else {
          onClose();
        }
        return;
      }
      if (event.key === "Backspace" && selected) {
        const el = event.target as HTMLElement | null;
        const tag = el?.tagName;
        const typing = (tag === "INPUT" || tag === "TEXTAREA") && (el as HTMLInputElement | HTMLTextAreaElement).value.length > 0;
        if (!typing) {
          event.preventDefault();
          setSelected(null);
          setPreview(null);
          setError(null);
        }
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
  }, [open, selected, onClose]);

  useEffect(() => {
    if (!open) return;
    if (selected) targetRef.current?.focus();
    else searchRef.current?.focus();
  }, [open, selected]);

  // Auto-validate source by default whenever source kind, target, or name changes.
  useEffect(() => {
    if (!open || !selected) {
      setPreview(null);
      setValidating(false);
      return;
    }
    const effective = target.trim() || (selected === "new_project" ? name.trim() : "");
    if (!effective) {
      setPreview(null);
      setError(null);
      setValidating(false);
      return;
    }
    const seq = ++previewSeqRef.current;
    setValidating(true);
    setError(null);
    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const res = await broker.request("project.add_source.preview", {
            source_kind: selected,
            target: target.trim(),
            name: name.trim() || undefined,
          });
          if (seq !== previewSeqRef.current) return;
          setPreview(res);
          if (res?.valid === false && typeof res.reason === "string" && res.reason.trim()) {
            setError(res.reason);
          } else {
            setError(null);
          }
        } catch (err) {
          if (seq !== previewSeqRef.current) return;
          setPreview(null);
          setError(userErrorMessage(err, "Source validation failed"));
        } finally {
          if (seq === previewSeqRef.current) setValidating(false);
        }
      })();
    }, 150);
    return () => window.clearTimeout(timer);
  }, [open, selected, target, name, broker]);

  if (!open) return null;

  const filtered = SOURCES.filter(
    (s) =>
      !query.trim() ||
      s.label.toLowerCase().includes(query.trim().toLowerCase()) ||
      s.description.toLowerCase().includes(query.trim().toLowerCase()),
  );

  const pickLocalFolder = async () => {
    setPicking(true);
    setError(null);
    try {
      const picked = await broker.request(
        "project.pick_folder",
        {
          initial_dir: target.trim() || undefined,
          prompt: selected === "new_project" ? "Choose a parent folder or project directory" : "Select local project folder",
        },
        PICK_FOLDER_TIMEOUT_MS,
      );
      if (picked?.cancelled || !picked?.path) return;
      setTarget(String(picked.path));
      if (!name.trim() && typeof picked.name === "string" && picked.name.trim()) {
        setName(picked.name.trim());
      }
    } catch (err) {
      setError(userErrorMessage(err, "Could not open file manager"));
    } finally {
      setPicking(false);
    }
  };

  const commitSource = async () => {
    if (!selected) return;
    const effective = target.trim() || (selected === "new_project" ? name.trim() : "");
    if (!effective) {
      setError("Enter a project name or select a folder first.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      let resolvedPreview = preview;
      if (!resolvedPreview || resolvedPreview.target !== effective) {
        resolvedPreview = await broker.request("project.add_source.preview", {
          source_kind: selected,
          target: target.trim(),
          name: name.trim() || undefined,
        });
        setPreview(resolvedPreview);
      }
      if (resolvedPreview && resolvedPreview.valid === false) {
        setError(String(resolvedPreview.reason || "Invalid project source"));
        return;
      }
      const commitTarget =
        selected === "git_url" || selected === "github_repo"
          ? target.trim()
          : (resolvedPreview?.resolved_path ?? target.trim() ?? effective);
      const commitPayload = {
        source_kind: selected,
        target: commitTarget,
        name: name.trim() || undefined,
        confirmed: true,
      };
      const res =
        selected === "git_url" || selected === "github_repo"
          ? await broker.request("project.add_source.commit", commitPayload, GIT_NETWORK_TIMEOUT_MS)
          : await broker.request("project.add_source.commit", commitPayload);
      toast.success(selected === "new_project" ? "Project created" : "Project registered");
      onProjectAdded?.(res?.project as Project | undefined);
      setSelected(null);
      setPreview(null);
      setTarget("");
      setName("");
      onClose();
    } catch (err) {
      setError(userErrorMessage(err, "Could not register project"));
    } finally {
      setBusy(false);
    }
  };

  const effectiveInput = target.trim() || (selected === "new_project" ? name.trim() : "");
  const canCommit = Boolean(effectiveInput) && !busy && !picking && preview?.valid !== false;

  return (
    <div
      ref={dialogRef}
      role="dialog"
      aria-modal="true"
      aria-label="Add project source"
      data-testid="project-source-sheet"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 55,
        background: "rgba(9, 10, 14, 0.56)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 16,
      }}
    >
      <div
        style={{
          width: "min(560px, 92vw)",
          background: "var(--surface)",
          color: "var(--text)",
          border: "1px solid var(--border)",
          borderRadius: 12,
          padding: 16,
          display: "flex",
          flexDirection: "column",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 style={{ margin: 0, fontSize: 15 }}>Add project</h2>
          <button type="button" aria-label="Close add project" onClick={onClose} style={{ border: 0, background: "transparent", color: "inherit", cursor: "pointer" }}>
            <X size={16} />
          </button>
        </div>

        {!selected ? (
          <>
            <input
              ref={searchRef}
              type="search"
              placeholder="Search sources..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              data-testid="project-source-search"
              style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
            />
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {filtered.map((s) => (
                <button
                  key={s.kind}
                  type="button"
                  data-testid={`project-source-${s.kind}`}
                  onClick={() => setSelected(s.kind)}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    padding: "10px 12px",
                    borderRadius: 8,
                    border: "1px solid var(--border)",
                    background: "transparent",
                    color: "inherit",
                    cursor: "pointer",
                    textAlign: "left",
                  }}
                >
                  <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    {s.kind === "local_folder" && <FolderOpen size={15} />}
                    {s.kind === "git_url" && <GitBranch size={15} />}
                    {s.kind === "github_repo" && <Github size={15} />}
                    {s.kind === "new_project" && <Plus size={15} />}
                    <span>
                      <strong style={{ display: "block", fontSize: 13 }}>{s.label}</strong>
                      <span style={{ fontSize: 12, opacity: 0.72 }}>{s.description}</span>
                    </span>
                  </span>
                  {s.badge && (
                    <span style={{ fontSize: 11, padding: "2px 6px", borderRadius: 6, border: "1px solid var(--border)" }}>
                      {s.badge}
                    </span>
                  )}
                </button>
              ))}
            </div>
          </>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ fontSize: 13, fontWeight: 600 }}>
              {SOURCES.find((s) => s.kind === selected)?.label}
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <input
                ref={targetRef}
                placeholder={
                  selected === "new_project"
                    ? "Project name or folder path (e.g. my-app or ~/Documents/my-app)"
                    : selected === "local_folder"
                      ? "Choose a folder or type a local path"
                      : selected === "github_repo"
                        ? "owner/repository"
                        : "https://github.com/org/repo.git"
                }
                value={target}
                onChange={(e) => setTarget(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && canCommit) {
                    e.preventDefault();
                    void commitSource();
                  }
                }}
                data-testid="project-source-target"
                style={{ flex: 1, padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
              />
              {(selected === "local_folder" || selected === "new_project") && (
                <button
                  type="button"
                  disabled={picking || busy}
                  onClick={() => void pickLocalFolder()}
                  data-testid="project-source-browse"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 6,
                    padding: "8px 12px",
                    borderRadius: 8,
                    border: "1px solid var(--border)",
                    background: "var(--raised)",
                    color: "inherit",
                    cursor: "pointer",
                    whiteSpace: "nowrap",
                  }}
                >
                  {picking ? <span className="spinner" aria-hidden="true" /> : <FolderOpen size={14} />}
                  {picking ? "Opening..." : "Select folder"}
                </button>
              )}
            </div>
            <input
              placeholder="Optional display name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && canCommit) {
                  e.preventDefault();
                  void commitSource();
                }
              }}
              data-testid="project-source-name"
              style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
            />
            {error && <div role="alert" style={{ color: "#ef4444", fontSize: 12 }}>{error}</div>}
            {!error && validating && (
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, opacity: 0.72 }} data-testid="project-source-validating">
                <span className="spinner" aria-hidden="true" />
                Checking path...
              </div>
            )}
            {!error && preview?.valid && (
              <div
                data-testid="project-source-preview"
                style={{ fontSize: 12, padding: "8px 10px", border: "1px solid var(--border)", borderRadius: 8, opacity: 0.9 }}
              >
                {preview.will_create
                  ? `Will create folder: ${preview.resolved_path}`
                  : `Folder ready: ${preview.resolved_path ?? preview.target}${preview.branch ? ` (${preview.branch})` : ""}`}
              </div>
            )}
            <div style={{ display: "flex", gap: 8 }}>
              <button type="button" onClick={() => { setSelected(null); setPreview(null); setError(null); }}>
                Back
              </button>
              <button
                type="button"
                disabled={!canCommit}
                onClick={() => void commitSource()}
                data-testid="project-source-commit"
              >
                {busy ? <span className="spinner" aria-hidden="true" /> : null}
                {busy
                  ? selected === "new_project"
                    ? "Creating..."
                    : "Adding..."
                  : selected === "new_project"
                    ? "Create project"
                    : "Add project"}
              </button>
            </div>
          </div>
        )}
        <div style={{ fontSize: 11, opacity: 0.65 }}>Esc Back / Close, Backspace Back</div>
      </div>
    </div>
  );
}
