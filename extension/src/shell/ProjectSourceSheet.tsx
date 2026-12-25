import { useEffect, useRef, useState } from "react";
import { FolderOpen, GitBranch, Github, Plus, X } from "lucide-react";
import { toast } from "sonner";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";

type SourceKind = "new_project" | "local_folder" | "git_url" | "github_repo";

const SOURCES: Array<{ kind: SourceKind; label: string; description: string; badge?: string }> = [
  { kind: "new_project", label: "New project", description: "Initialize a new local workspace folder" },
  { kind: "local_folder", label: "Local folder", description: "Attach an existing local repository directory" },
  { kind: "git_url", label: "Git URL", description: "Clone a repository over HTTPS or SSH" },
  { kind: "github_repo", label: "GitHub repository", description: "Connect via disclosed GitHub CLI or OAuth (no URL tokens)", badge: "Setup Required" },
];

/**
 * T3-GAP-04: Searchable Add Project source sheet matching T3 Code live capture
 * (New project, Local folder, Git URL, GitHub repository with Setup Required badge,
 * preview + explicit confirmation, Escape/Backspace back navigation).
 */
export function ProjectSourceSheet({
  open,
  onClose,
  broker,
  onProjectAdded,
}: {
  open: boolean;
  onClose: () => void;
  broker: BrokerClient;
  onProjectAdded?: () => void;
}) {
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<SourceKind | null>(null);
  const [target, setTarget] = useState("");
  const [name, setName] = useState("");
  const [preview, setPreview] = useState<Record<string, any> | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const targetRef = useRef<HTMLInputElement | null>(null);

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
        const target = event.target as HTMLElement | null;
        const tag = target?.tagName;
        const typing = (tag === "INPUT" || tag === "TEXTAREA") && (target as HTMLInputElement | HTMLTextAreaElement).value.length > 0;
        if (!typing) {
          event.preventDefault();
          setSelected(null);
          setPreview(null);
          setError(null);
        }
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

  if (!open) return null;

  const filtered = SOURCES.filter(
    (s) =>
      !query.trim() ||
      s.label.toLowerCase().includes(query.trim().toLowerCase()) ||
      s.description.toLowerCase().includes(query.trim().toLowerCase()),
  );

  const runPreview = async () => {
    if (!selected) return;
    setBusy(true);
    setError(null);
    try {
      const res = await broker.request("project.add_source.preview", {
        source_kind: selected,
        target,
      });
      setPreview(res);
    } catch (err) {
      setError(userErrorMessage(err, "Source preview failed"));
    } finally {
      setBusy(false);
    }
  };

  const commitSource = async () => {
    if (!selected) return;
    setBusy(true);
    setError(null);
    try {
      await broker.request("project.add_source.commit", {
        source_kind: selected,
        target: preview?.resolved_path ?? target,
        name: name || undefined,
        confirmed: true,
      });
      toast.success("Project registered");
      onProjectAdded?.();
      setSelected(null);
      setPreview(null);
      setTarget("");
      onClose();
    } catch (err) {
      setError(userErrorMessage(err, "Could not register project"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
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
            <input
              ref={targetRef}
              placeholder={selected === "local_folder" ? "/absolute/path/to/repo" : "https://github.com/org/repo.git"}
              value={target}
              onChange={(e) => setTarget(e.target.value)}
              data-testid="project-source-target"
              style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
            />
            <input
              placeholder="Optional display name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
            />
            {error && <div role="alert" style={{ color: "#ef4444", fontSize: 12 }}>{error}</div>}
            {preview && (
              <pre data-testid="project-source-preview" style={{ fontSize: 12, padding: 8, border: "1px solid var(--border)", borderRadius: 6, overflow: "auto" }}>
                {JSON.stringify(preview, null, 2)}
              </pre>
            )}
            <div style={{ display: "flex", gap: 8 }}>
              <button type="button" onClick={() => { setSelected(null); setPreview(null); setError(null); }}>
                Back
              </button>
              <button type="button" disabled={busy} onClick={() => void runPreview()} data-testid="project-source-validate">
                {busy ? "Validating..." : "Validate source"}
              </button>
              {preview?.valid && (
                <button type="button" disabled={busy} onClick={() => void commitSource()} data-testid="project-source-commit">
                  Confirm and add
                </button>
              )}
            </div>
          </div>
        )}
        <div style={{ fontSize: 11, opacity: 0.65 }}>Esc Back / Close, Backspace Back</div>
      </div>
    </div>
  );
}
