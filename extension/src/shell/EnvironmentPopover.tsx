import { useEffect, useRef, useState } from "react";
import { GitBranch, Laptop, RefreshCw, Terminal, ChevronDown } from "lucide-react";
import { toast } from "sonner";
import type { BrokerClient, BrokerStatus } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";

export interface ShellEnvInfo {
  platform: string;
  shell: string;
  sources_loaded: string[];
  variable_count: number;
  path_entries_count: number;
  provider_keys?: string[];
  provider_keys_detected?: Record<string, { detected: boolean; env_var: string; source: string | null }>;
}

export interface EnvironmentInfo {
  project_id: string;
  name: string;
  path: string;
  branch: string;
  host: string;
  worktree_count: number;
  worktree_id?: string | null;
  worktree_slug?: string | null;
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
  worktreeId,
  onAddProjectScript,
}: {
  broker: BrokerClient;
  projectId?: string;
  worktreeId?: string;
  onAddProjectScript?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [brokerStatus, setBrokerStatus] = useState<BrokerStatus>(broker.status);
  const [connecting, setConnecting] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(broker.lastAutoConnectError ?? null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<EnvironmentInfo | null>(null);
  const [shellEnv, setShellEnv] = useState<ShellEnvInfo | null>(null);
  const [refreshingEnv, setRefreshingEnv] = useState(false);
  const [openingEditor, setOpeningEditor] = useState<string | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    setBrokerStatus(broker.status);
    setConnectError(broker.lastAutoConnectError ?? null);
    if (typeof broker.onStatus !== "function") return;
    return broker.onStatus((next) => {
      setBrokerStatus(next);
      if (next === "connected") {
        setConnectError(null);
      } else if (broker.lastAutoConnectError) {
        setConnectError(broker.lastAutoConnectError);
      }
    });
  }, [broker]);

  useEffect(() => {
    if (!open || brokerStatus !== "connected") return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    const envParams: Record<string, unknown> = {};
    if (projectId) envParams.project_id = projectId;
    if (worktreeId) envParams.worktree_id = worktreeId;
    void Promise.all([
      broker.request("project.environment", envParams),
      broker.request("env.get").catch(() => null),
    ])
      .then(([res, envRes]) => {
        if (!cancelled) {
          setInfo(res as EnvironmentInfo);
          if (envRes && typeof envRes === "object" && Array.isArray((envRes as ShellEnvInfo).sources_loaded)) {
            setShellEnv(envRes as ShellEnvInfo);
          }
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
  }, [open, broker, brokerStatus, projectId, worktreeId]);

  const tryAutoConnect = async () => {
    if (typeof broker.autoConnect !== "function") return;
    setConnecting(true);
    setConnectError(null);
    try {
      const result = await broker.autoConnect();
      if (result.connected) {
        setBrokerStatus("connected");
        toast.success(result.started ? "Started and connected local runtime" : "Connected to local runtime");
      } else {
        const reason = result.reason || "Native host com.openbrowser.broker is not registered for this extension.";
        setConnectError(reason);
        toast.error(reason);
      }
    } catch (err) {
      const message = userErrorMessage(err, "Automatic runtime connection failed");
      setConnectError(message);
      toast.error(message);
    } finally {
      setConnecting(false);
    }
  };

  const reloadShellEnv = async () => {
    setRefreshingEnv(true);
    try {
      const updated = await broker.request("env.refresh");
      setShellEnv(updated as ShellEnvInfo);
      toast.success("Reloaded shell and OS environment configuration");
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not reload shell environment"));
    } finally {
      setRefreshingEnv(false);
    }
  };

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
      const payload: Record<string, unknown> = { project_id: info.project_id, editor };
      if (worktreeId) payload.worktree_id = worktreeId;
      await broker.request("project.open_editor", payload);
      toast.success(`Opened ${info.worktree_slug ?? info.name} in ${editor}`);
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
          {(brokerStatus === "connecting" || brokerStatus === "reconnecting" || connecting) && !info && (
            <div role="status" style={{ opacity: 0.8 }}>Connecting to local runtime...</div>
          )}
          {brokerStatus === "disconnected" && !connecting && !info && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div role="status" style={{ opacity: 0.8 }}>Connect the runtime to view workspace environment metadata.</div>
              {(connectError || broker.lastAutoConnectError) && (
                <div style={{ opacity: 0.7, fontSize: 11 }} data-testid="env-autoconnect-reason">
                  {connectError || broker.lastAutoConnectError}
                </div>
              )}
              {typeof broker.autoConnect === "function" && (
                <button
                  type="button"
                  data-testid="env-auto-connect"
                  disabled={connecting}
                  onClick={() => void tryAutoConnect()}
                  style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", gap: 6, padding: "6px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", cursor: "pointer" }}
                >
                  Auto-connect runtime
                </button>
              )}
              {typeof chrome !== "undefined" && chrome.runtime?.id && (
                <div style={{ opacity: 0.75, fontSize: 11, wordBreak: "break-all" }} data-testid="env-native-host-hint">
                  Register once for automatic connect:{" "}
                  <code>openbrowser-native-host --install-user --extension-id {chrome.runtime.id}</code>
                </div>
              )}
            </div>
          )}
          {brokerStatus === "connected" && (loading || (!info && !error)) && (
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
              {info.worktree_slug ? (
                <div data-testid="env-worktree-slug" style={{ opacity: 0.85 }}>Worktree: {info.worktree_slug}</div>
              ) : null}
              <div style={{ opacity: 0.75 }}>Host: {info.host}</div>
              {shellEnv && (
                <div
                  data-testid="shell-env-summary"
                  style={{ display: "flex", flexDirection: "column", gap: 4, paddingTop: 4, borderTop: "1px solid var(--border)" }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                    <span style={{ fontWeight: 600 }}>Shell environment ({shellEnv.platform})</span>
                    <button
                      type="button"
                      data-testid="env-refresh-shell"
                      disabled={refreshingEnv}
                      onClick={() => void reloadShellEnv()}
                      style={{ display: "inline-flex", alignItems: "center", gap: 4, padding: "2px 6px", borderRadius: 4, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 11, cursor: "pointer" }}
                    >
                      <RefreshCw size={11} /> {refreshingEnv ? "Reloading..." : "Reload"}
                    </button>
                  </div>
                  <div style={{ opacity: 0.75 }}>
                    Sources: {shellEnv.sources_loaded?.length ? shellEnv.sources_loaded.join(", ") : "process defaults"}
                  </div>
                  <div style={{ opacity: 0.75 }}>
                    Recognized vars: {shellEnv.variable_count}, PATH entries: {shellEnv.path_entries_count}
                  </div>
                  {shellEnv.provider_keys && shellEnv.provider_keys.length > 0 && (
                    <div style={{ opacity: 0.85 }}>
                      Provider keys detected: {shellEnv.provider_keys.join(", ")} (redacted)
                    </div>
                  )}
                </div>
              )}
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
