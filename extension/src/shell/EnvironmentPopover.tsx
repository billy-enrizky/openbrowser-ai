import { useEffect, useRef, useState } from "react";
import { GitBranch, Laptop, Terminal, ChevronDown } from "lucide-react";
import { toast } from "sonner";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";

export interface EnvironmentInfo {
  project_id: string;
  name: string;
  path: string;
  branch: string;
  host: string;
  worktree_count: number;
  editors_available: string[];
  can_add_project_script: boolean;
}

/**
 * T3-GAP-03: Keyboard-reachable environment popover shown in the top bar when the
 * thread sidebar is collapsed, exposing project, host, branch/worktree, editor
 * availability, and project-script setup without reopening the sidebar.
 */
export function EnvironmentPopover({
  broker,
  projectId,
  onAddProjectScript,
}: {
  broker: BrokerClient;
  projectId?: string;
  onAddProjectScript?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<EnvironmentInfo | null>(null);
  const [openingEditor, setOpeningEditor] = useState<string | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open || broker.status !== "connected") return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    void broker
      .request("project.environment", projectId ? { project_id: projectId } : {})
      .then((res) => {
        if (!cancelled) {
          setInfo(res as EnvironmentInfo);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(userErrorMessage(err, "Environment metadata unavailable"));
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, broker, projectId]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  const openEditor = async (editor: string) => {
    if (!info) return;
    setOpeningEditor(editor);
    try {
      await broker.request("project.open_editor", { project_id: info.project_id, editor });
      toast.success(`Opened ${info.name} in ${editor}`);
      setOpen(false);
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not open the editor"));
    } finally {
      setOpeningEditor(null);
    }
  };

  return (
    <div style={{ position: "relative" }}>
      <button
        ref={triggerRef}
        type="button"
        data-testid="collapsed-environment-trigger"
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen((v) => !v)}
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 6,
          padding: "4px 10px",
          borderRadius: 6,
          border: "1px solid var(--border)",
          background: "var(--surface)",
          color: "inherit",
          fontSize: 12,
          cursor: "pointer",
        }}
      >
        <Laptop size={13} />
        <span>{info?.name ?? "Environment"}</span>
        <ChevronDown size={12} />
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Workspace environment"
          data-testid="collapsed-environment-popover"
          style={{
            position: "absolute",
            right: 0,
            top: "calc(100% + 6px)",
            width: 300,
            padding: 12,
            borderRadius: 10,
            border: "1px solid var(--border)",
            background: "var(--surface)",
            color: "var(--text)",
            boxShadow: "0 12px 32px rgba(0, 0, 0, 0.28)",
            zIndex: 45,
            display: "flex",
            flexDirection: "column",
            gap: 8,
            fontSize: 12,
          }}
        >
          {broker.status !== "connected" && !info && (
            <div role="status" style={{ opacity: 0.75 }}>Connect the runtime to view workspace environment metadata.</div>
          )}
          {broker.status === "connected" && (loading || (!info && !error)) && (
            <div role="status">Loading environment...</div>
          )}
          {error && <div role="alert">{error}</div>}
          {info && (
            <>
              <div style={{ fontWeight: 600 }}>{info.name}</div>
              <div style={{ opacity: 0.75, wordBreak: "break-all" }}>{info.path}</div>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <GitBranch size={13} />
                <span>{info.branch} ({info.worktree_count} worktrees)</span>
              </div>
              <div style={{ opacity: 0.75 }}>Host: {info.host}</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6, paddingTop: 4, borderTop: "1px solid var(--border)" }}>
                {info.editors_available.length > 0 ? (
                  <>
                    <div>Open in editor</div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                      {info.editors_available.map((editor) => (
                        <button
                          key={editor}
                          type="button"
                          data-testid={`env-open-editor-${editor}`}
                          disabled={openingEditor !== null}
                          onClick={() => void openEditor(editor)}
                          style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "6px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", cursor: "pointer" }}
                        >
                          {openingEditor === editor ? "Opening..." : editor}
                        </button>
                      ))}
                    </div>
                  </>
                ) : (
                  <div style={{ opacity: 0.7 }}>No allowlisted local editor binary detected. Install one of code, cursor, zed, or nvim on the host to enable open-in-editor.</div>
                )}
                <button
                  type="button"
                  data-testid="env-add-project-script"
                  onClick={() => {
                    setOpen(false);
                    onAddProjectScript?.();
                  }}
                  style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "6px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", cursor: "pointer" }}
                >
                  <Terminal size={13} /> Add project script
                </button>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
