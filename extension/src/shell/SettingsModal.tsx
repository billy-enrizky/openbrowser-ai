import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { X, Search, ShieldCheck, Check, AlertTriangle } from "lucide-react";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";
import {
  KEYBINDING_DEFAULTS,
  KEYBINDING_LABELS,
  normalizeChord,
  resolveKeybindings,
  type KeybindingAction,
} from "../lib/keybindings";
import { isWasmCoreReady, wasmMcpDiffPreview, type McpDiffPreview } from "../lib/wasm-core";
import type { ViewId } from "./ActivityRail";
import type { InspectorTab } from "./RightInspector";

export type SettingsSectionId =
  | "general"
  | "appearance"
  | "chat"
  | "diffs"
  | "keybindings"
  | "voice"
  | "snapshots"
  | "providers"
  | "threads"
  | "browser"
  | "devices"
  | "scheduled"
  | "projects"
  | "source_control"
  | "mcp"
  | "usage"
  | "remote_connect"
  | "people";

interface SectionDef {
  id: SettingsSectionId;
  group: "Workspace" | "Agents" | "Code & Control Plane";
  label: string;
}

const SECTIONS: SectionDef[] = [
  { id: "general", group: "Workspace", label: "General" },
  { id: "appearance", group: "Workspace", label: "Appearance" },
  { id: "chat", group: "Workspace", label: "Chat" },
  { id: "diffs", group: "Workspace", label: "Diffs and pull requests" },
  { id: "keybindings", group: "Workspace", label: "Keybindings" },
  { id: "voice", group: "Workspace", label: "Voice" },
  { id: "snapshots", group: "Workspace", label: "Snapshots" },
  { id: "providers", group: "Agents", label: "Providers" },
  { id: "threads", group: "Agents", label: "Threads" },
  { id: "browser", group: "Agents", label: "Browser" },
  { id: "devices", group: "Agents", label: "Devices and Hosts" },
  { id: "scheduled", group: "Agents", label: "Scheduled tasks" },
  { id: "projects", group: "Code & Control Plane", label: "Projects" },
  { id: "source_control", group: "Code & Control Plane", label: "Source control and issues" },
  { id: "mcp", group: "Code & Control Plane", label: "MCP Configuration" },
  { id: "usage", group: "Code & Control Plane", label: "Usage" },
  { id: "remote_connect", group: "Code & Control Plane", label: "Remote Connect" },
  { id: "people", group: "Code & Control Plane", label: "People" },
];

const LAST_SECTION_KEY = "openbrowser.settings.lastSection";

export function SettingsModal({
  open,
  onClose,
  broker,
  theme,
  onThemeChange,
  onPreferencesChange,
  onOpenProjectSource,
  onOpenView,
  onOpenInspector,
}: {
  open: boolean;
  onClose: () => void;
  broker: BrokerClient;
  theme: "dark" | "light";
  onThemeChange: (next: "dark" | "light") => void;
  onPreferencesChange?: (next: Record<string, unknown>) => void;
  onOpenProjectSource?: () => void;
  onOpenView?: (view: ViewId) => void;
  onOpenInspector?: (tab: InspectorTab) => void;
}) {
  const [section, setSection] = useState<SettingsSectionId>(() => {
    try {
      const saved = localStorage.getItem(LAST_SECTION_KEY) as SettingsSectionId | null;
      return saved && SECTIONS.some((s) => s.id === saved) ? saved : "general";
    } catch {
      return "general";
    }
  });
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [settingsData, setSettingsData] = useState<Record<string, any> | null>(null);
  const [remoteData, setRemoteData] = useState<{ remote_opt_in?: boolean; hosts?: any[]; devices?: any[] }>({});
  const [mcpHarness, setMcpHarness] = useState("claude-code");
  const [mcpPath, setMcpPath] = useState(".claude.json");
  const [mcpServerName, setMcpServerName] = useState("openbrowser");
  const [mcpCommand, setMcpCommand] = useState("openbrowser-ai");
  const [mcpDiff, setMcpDiff] = useState<McpDiffPreview | null>(null);
  const [mcpError, setMcpError] = useState<string | null>(null);
  const [remoteName, setRemoteName] = useState("");
  const [remoteUrl, setRemoteUrl] = useState("");
  const [remotePin, setRemotePin] = useState("");
  const [snapshots, setSnapshots] = useState<any[]>([]);
  const [kbDraft, setKbDraft] = useState<Record<string, string>>({});
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    try {
      localStorage.setItem(LAST_SECTION_KEY, section);
    } catch {
      // Ignore storage failures in restricted contexts.
    }
  }, [section]);

  useEffect(() => {
    if (!open) return;
    const previouslyFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    searchInputRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key === "/" && document.activeElement !== searchInputRef.current) {
        const target = event.target as HTMLElement | null;
        const tag = target?.tagName;
        if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
          event.preventDefault();
          searchInputRef.current?.focus();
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
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      if (previouslyFocused && document.contains(previouslyFocused)) {
        previouslyFocused.focus();
      }
    };
  }, [open]);

  useEffect(() => {
    if (!open || broker.status !== "connected") return;
    let cancelled = false;
    setLoading(true);
    void Promise.all([
      broker.request("settings.get").catch(() => null),
      broker.request("remote.hosts.list").catch(() => ({})),
      broker.request("snapshots.list").catch(() => ({ snapshots: [] })),
    ]).then(([settings, remote, snapRes]) => {
      if (cancelled) return;
      if (settings) {
        setSettingsData(settings);
        if (settings.preferences && typeof settings.preferences === "object") {
          onPreferencesChange?.(settings.preferences as Record<string, unknown>);
          setKbDraft(resolveKeybindings((settings.preferences as Record<string, unknown>).keybindings));
        }
      }
      if (remote) setRemoteData(remote);
      if (snapRes && Array.isArray(snapRes.snapshots)) setSnapshots(snapRes.snapshots);
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [open, broker]);

  const filteredSections = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return SECTIONS;
    return SECTIONS.filter((s) => s.label.toLowerCase().includes(q) || s.group.toLowerCase().includes(q));
  }, [query]);

  if (!open) return null;

  const prefs = settingsData?.preferences ?? {};

  const patchPreference = async (patch: Record<string, unknown>) => {
    try {
      const res = await broker.request("settings.patch", patch);
      const nextPrefs = (res.preferences ?? { ...prefs, ...patch }) as Record<string, unknown>;
      setSettingsData((prev) => ({ ...prev, preferences: nextPrefs }));
      onPreferencesChange?.(nextPrefs);
      toast.success("Settings saved");
    } catch (err) {
      toast.error(userErrorMessage(err, "Failed to save setting"));
    }
  };

  const resolvedBindings = resolveKeybindings(prefs.keybindings);
  const diffDefaults = (prefs.diff_defaults && typeof prefs.diff_defaults === "object" ? prefs.diff_defaults : {}) as Record<string, unknown>;

  const saveKeybindings = async () => {
    const cleaned: Record<string, string> = {};
    for (const action of Object.keys(KEYBINDING_DEFAULTS) as KeybindingAction[]) {
      const raw = kbDraft[action] ?? resolvedBindings[action];
      const norm = normalizeChord(raw);
      if (!norm) {
        toast.error(`Invalid shortcut for ${KEYBINDING_LABELS[action]}: ${raw}`);
        return;
      }
      cleaned[action] = norm;
    }
    await patchPreference({ keybindings: cleaned });
  };

  const createSettingsSnapshot = async () => {
    try {
      await broker.request("snapshots.create", { label: `Checkpoint ${new Date().toISOString()}` });
      const snapRes = await broker.request("snapshots.list").catch(() => ({ snapshots: [] }));
      if (Array.isArray(snapRes.snapshots)) setSnapshots(snapRes.snapshots);
      toast.success("Verified snapshot created");
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot failed"));
    }
  };

  const restoreSettingsSnapshot = async (snapshotId: string) => {
    if (!window.confirm(`Restore snapshot ${snapshotId}?`)) return;
    try {
      await broker.request("snapshots.restore", { snapshot_id: snapshotId, confirmed: true });
      toast.success("Snapshot restored");
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot restore failed"));
    }
  };

  const previewMcpDiff = async () => {
    setMcpError(null);
    setMcpDiff(null);
    try {
      const payload = {
        harness_id: mcpHarness,
        relative_path: mcpPath,
        servers: { [mcpServerName]: { command: mcpCommand, args: ["--mcp"] } },
      };
      if (broker.status === "connected") {
        const preview = await broker.request("mcp.diff", payload);
        setMcpDiff(preview as McpDiffPreview);
      } else if (isWasmCoreReady()) {
        const preview = await wasmMcpDiffPreview({
          harness_id: mcpHarness,
          relative_path: mcpPath,
          existing: {},
          updates: payload.servers,
        });
        setMcpDiff(preview);
      } else {
        throw new Error("Connect to the broker to inspect local MCP config files");
      }
    } catch (err) {
      setMcpError(userErrorMessage(err, "Failed to compute MCP diff"));
    }
  };

  const applyMcpDiff = async () => {
    if (!mcpDiff) return;
    try {
      await broker.request("mcp.apply", {
        harness_id: mcpDiff.harness_id,
        relative_path: mcpDiff.relative_path,
        confirmed: true,
        base_sha256: mcpDiff.base_sha256,
        next_sha256: mcpDiff.next_sha256,
        servers: { [mcpServerName]: { command: mcpCommand, args: ["--mcp"] } },
      });
      toast.success(`MCP configuration updated for ${mcpDiff.harness_id}`);
      setMcpDiff(null);
    } catch (err) {
      setMcpError(userErrorMessage(err, "MCP apply failed"));
    }
  };

  const startRemotePair = async () => {
    try {
      const res = await broker.request("remote.pair.start", {
        name: remoteName || "Remote host",
        route_url: remoteUrl,
        tls_pin_sha256: remotePin || undefined,
        permission_ceiling: "supervised",
      });
      toast.success(`Pairing started for ${res.host?.name ?? "host"}`);
      const next = await broker.request("remote.hosts.list");
      setRemoteData(next);
    } catch (err) {
      toast.error(userErrorMessage(err, "Remote pairing refused"));
    }
  };

  const revokeRemote = async (id: string) => {
    try {
      await broker.request("remote.host.revoke", { host_id: id, device_id: id });
      toast.success("Remote grant revoked immediately");
      const next = await broker.request("remote.hosts.list");
      setRemoteData(next);
    } catch (err) {
      toast.error(userErrorMessage(err, "Revoke failed"));
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Workspace settings"
      data-testid="settings-modal"
      ref={dialogRef}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 60,
        background: "rgba(9, 10, 14, 0.62)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 16,
      }}
    >
      <div
        className="settings-modal-sheet"
        style={{
          width: "min(960px, 94vw)",
          height: "min(680px, 88vh)",
          background: "var(--surface)",
          color: "var(--text)",
          border: "1px solid var(--border)",
          borderRadius: 12,
          display: "grid",
          gridTemplateColumns: "240px 1fr",
          overflow: "hidden",
        }}
      >
        <aside
          aria-label="Settings sections"
          style={{
            borderRight: "1px solid var(--border)",
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 8,
            overflowY: "auto",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 6, border: "1px solid var(--border)", borderRadius: 8, padding: "4px 8px" }}>
            <Search size={14} />
            <input
              ref={searchInputRef}
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search settings (/)"
              aria-label="Search settings sections"
              data-testid="settings-modal-search"
              style={{ border: 0, background: "transparent", color: "inherit", width: "100%", outline: "none", fontSize: 13 }}
            />
          </div>
          {(["Workspace", "Agents", "Code & Control Plane"] as const).map((group) => {
            const items = filteredSections.filter((s) => s.group === group);
            if (!items.length) return null;
            return (
              <div key={group} style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                <div style={{ fontSize: 11, fontWeight: 600, opacity: 0.65, padding: "6px 8px 2px" }}>{group}</div>
                {items.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    data-testid={`settings-section-${item.id}`}
                    aria-current={section === item.id ? "page" : undefined}
                    onClick={() => setSection(item.id)}
                    style={{
                      textAlign: "left",
                      padding: "6px 8px",
                      borderRadius: 6,
                      border: 0,
                      cursor: "pointer",
                      fontSize: 13,
                      background: section === item.id ? "var(--surface-raised, rgba(128,128,128,0.16))" : "transparent",
                      color: "inherit",
                      fontWeight: section === item.id ? 600 : 400,
                    }}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            );
          })}
        </aside>

        <section style={{ display: "flex", flexDirection: "column", minWidth: 0, overflow: "hidden" }}>
          <header style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "12px 16px", borderBottom: "1px solid var(--border)" }}>
            <h2 style={{ margin: 0, fontSize: 15 }}>
              {SECTIONS.find((s) => s.id === section)?.label ?? "Settings"}
            </h2>
            <button
              type="button"
              aria-label="Close settings"
              data-testid="settings-modal-close"
              onClick={onClose}
              style={{ border: 0, background: "transparent", color: "inherit", cursor: "pointer", padding: 4 }}
            >
              <X size={16} />
            </button>
          </header>

          <div style={{ padding: 16, overflowY: "auto", flex: 1, display: "flex", flexDirection: "column", gap: 12 }}>
            {loading && <div role="status">Loading broker settings...</div>}

            {section === "appearance" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ fontSize: 13, fontWeight: 600 }}>Color scheme</div>
                <div style={{ display: "flex", gap: 8 }}>
                  {(["light", "dark"] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      data-testid={`settings-theme-${mode}`}
                      onClick={() => {
                        onThemeChange(mode);
                        void patchPreference({ theme: mode });
                      }}
                      style={{
                        padding: "8px 14px",
                        borderRadius: 8,
                        border: theme === mode ? "2px solid var(--accent, #22c55e)" : "1px solid var(--border)",
                        background: "transparent",
                        color: "inherit",
                        cursor: "pointer",
                      }}
                    >
                      {mode === "light" ? "Light" : "Dark"}
                    </button>
                  ))}
                </div>
                <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
                  <input
                    type="checkbox"
                    checked={Boolean(prefs.reduced_motion)}
                    onChange={(e) => void patchPreference({ reduced_motion: e.target.checked })}
                  />
                  Prefer reduced motion
                </label>
              </div>
            )}

            {section === "chat" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 13 }}>
                  <span>Follow-up behavior (EX29 queue &amp; steer)</span>
                  <select
                    value={prefs.followup_mode ?? "steer"}
                    onChange={(e) => void patchPreference({ followup_mode: e.target.value })}
                  >
                    <option value="steer">Steer active run (within parent ceiling)</option>
                    <option value="queue">Queue FIFO after current run</option>
                  </select>
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 13 }}>
                  <span>Subagents and side chats</span>
                  <select
                    value={prefs.subagent_surface ?? "side-panel"}
                    onChange={(e) => void patchPreference({ subagent_surface: e.target.value })}
                  >
                    <option value="side-panel">Side panel inspector</option>
                    <option value="inline">Inline thread cards</option>
                  </select>
                </label>
              </div>
            )}

            {section === "voice" && (
              <div data-testid="settings-voice-na" style={{ fontSize: 13, opacity: 0.85 }}>
                Not applicable in this build: the Chrome extension requests no microphone permission and the local broker has no voice adapter. No dead controls are rendered.
              </div>
            )}

            {section === "people" && (
              <div data-testid="settings-people-na" style={{ fontSize: 13, opacity: 0.85 }}>
                Not applicable in a single-user local broker. Device and access-control schemas preserve host and environment identity for future sharing without fabricating a multi-user identity model.
              </div>
            )}

            {section === "usage" && (
              <div data-testid="settings-usage-pane" style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 13 }}>
                <div>Measured runs recorded by broker: <strong>{settingsData?.usage?.measured_runs ?? 0}</strong></div>
                <div style={{ opacity: 0.8 }}>
                  Provider billing and credit balances are unavailable because no provider billing API is connected. No synthetic token counts or spend numbers are invented.
                </div>
              </div>
            )}

            {section === "mcp" && (
              <div data-testid="settings-mcp-pane" style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <ShieldCheck size={15} />
                  <span>EX37 MCP Config Apply: exact allowlisted target, unknown keys preserved, secrets redacted before diff review.</span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                  <label>
                    Harness
                    <select
                      data-testid="mcp-harness-select"
                      value={mcpHarness}
                      onChange={(e) => {
                        const next = e.target.value;
                        setMcpHarness(next);
                        setMcpPath(next === "codex" ? ".codex/config.toml" : next === "claude-code" ? ".claude.json" : ".cursor/mcp.json");
                      }}
                      style={{ width: "100%" }}
                    >
                      <option value="claude-code">Claude Code (.claude.json)</option>
                      <option value="codex">Codex (.codex/config.toml)</option>
                      <option value="cursor">Cursor (.cursor/mcp.json)</option>
                    </select>
                  </label>
                  <label>
                    Allowlisted target path
                    <input value={mcpPath} onChange={(e) => setMcpPath(e.target.value)} style={{ width: "100%" }} />
                  </label>
                  <label>
                    Server name
                    <input value={mcpServerName} onChange={(e) => setMcpServerName(e.target.value)} style={{ width: "100%" }} />
                  </label>
                  <label>
                    Command
                    <input value={mcpCommand} onChange={(e) => setMcpCommand(e.target.value)} style={{ width: "100%" }} />
                  </label>
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button type="button" data-testid="mcp-preview-diff" onClick={() => void previewMcpDiff()}>
                    Preview redacted diff
                  </button>
                  {mcpDiff && (
                    <button type="button" data-testid="mcp-apply-confirmed" onClick={() => void applyMcpDiff()}>
                      <Check size={14} /> Confirm and apply
                    </button>
                  )}
                </div>
                {mcpError && (
                  <div role="alert" style={{ display: "flex", gap: 6, color: "#ef4444" }}>
                    <AlertTriangle size={14} /> {mcpError}
                  </div>
                )}
                {mcpDiff && (
                  <pre data-testid="mcp-diff-output" style={{ fontSize: 12, padding: 10, borderRadius: 8, border: "1px solid var(--border)", overflow: "auto", maxHeight: 240 }}>
                    {JSON.stringify(
                      {
                        base_sha256: mcpDiff.base_sha256,
                        next_sha256: mcpDiff.next_sha256,
                        preserved_unknown_keys: mcpDiff.preserved_unknown_keys,
                        added_servers: mcpDiff.added_servers,
                        redacted_after: mcpDiff.redacted_after,
                      },
                      null,
                      2,
                    )}
                  </pre>
                )}
              </div>
            )}

            {(section === "devices" || section === "remote_connect") && (
              <div data-testid="settings-remote-pane" style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
                <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input
                    type="checkbox"
                    data-testid="remote-opt-in-toggle"
                    checked={Boolean(prefs.remote_opt_in)}
                    onChange={(e) => void patchPreference({ remote_opt_in: e.target.checked })}
                  />
                  Enable opt-in remote WSS hosts (pinned TLS identity required; never falls back to loopback)
                </label>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                  <input placeholder="Host label" value={remoteName} onChange={(e) => setRemoteName(e.target.value)} />
                  <input placeholder="wss://host.example.com:8765" value={remoteUrl} onChange={(e) => setRemoteUrl(e.target.value)} />
                  <input placeholder="64-hex SHA-256 TLS pin" value={remotePin} onChange={(e) => setRemotePin(e.target.value)} style={{ gridColumn: "1 / -1" }} />
                </div>
                <div>
                  <button type="button" data-testid="remote-pair-start" onClick={() => void startRemotePair()}>
                    Start remote pairing
                  </button>
                </div>
                <div>
                  <strong>Paired hosts ({remoteData.hosts?.length ?? 0})</strong>
                  {(remoteData.hosts ?? []).map((h: any) => (
                    <div key={h.host_id} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: "1px solid var(--border)" }}>
                      <span>{h.name} ({h.route_url}) - {h.state}</span>
                      <button type="button" onClick={() => void revokeRemote(h.host_id)}>Revoke</button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {section === "keybindings" && (
              <div data-testid="settings-keybindings-pane" style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 13 }}>
                {(Object.keys(KEYBINDING_DEFAULTS) as KeybindingAction[]).map((action) => (
                  <label key={action} style={{ display: "grid", gridTemplateColumns: "1fr 160px", gap: 8, alignItems: "center" }}>
                    <span>{KEYBINDING_LABELS[action]}</span>
                    <input
                      data-testid={`keybinding-input-${action}`}
                      value={kbDraft[action] ?? resolvedBindings[action]}
                      onChange={(e) => setKbDraft((prev) => ({ ...prev, [action]: e.target.value }))}
                      style={{ padding: "4px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
                    />
                  </label>
                ))}
                <div style={{ display: "flex", gap: 8, paddingTop: 6 }}>
                  <button type="button" data-testid="keybindings-save" onClick={() => void saveKeybindings()}>
                    Save keybindings
                  </button>
                  <button
                    type="button"
                    data-testid="keybindings-reset"
                    onClick={() => {
                      setKbDraft({ ...KEYBINDING_DEFAULTS });
                      void patchPreference({ keybindings: { ...KEYBINDING_DEFAULTS } });
                    }}
                  >
                    Reset defaults
                  </button>
                </div>
              </div>
            )}

            {section === "snapshots" && (
              <div data-testid="settings-snapshots-pane" style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
                <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input
                    type="checkbox"
                    data-testid="snapshots-enabled-toggle"
                    checked={Boolean(prefs.snapshots_enabled)}
                    onChange={(e) => void patchPreference({ snapshots_enabled: e.target.checked })}
                  />
                  Enable verified project snapshots (EX33)
                </label>
                <div>
                  <button type="button" data-testid="settings-create-snapshot" onClick={() => void createSettingsSnapshot()}>
                    Create snapshot
                  </button>
                </div>
                <div>
                  <strong>Saved snapshots ({snapshots.length})</strong>
                  {snapshots.map((snap: any) => (
                    <div key={snap.snapshot_id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 0", borderBottom: "1px solid var(--border)" }}>
                      <span>{snap.label} ({String(snap.sha256 ?? "").slice(0, 10)})</span>
                      <button type="button" onClick={() => void restoreSettingsSnapshot(String(snap.snapshot_id))}>Restore</button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {(section === "diffs" || section === "source_control") && (
              <div data-testid="settings-diffs-pane" style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span>Diff layout</span>
                  <select
                    data-testid="diff-layout-select"
                    value={diffDefaults.layout === "split" ? "split" : "unified"}
                    onChange={(e) => void patchPreference({ diff_defaults: { ...diffDefaults, layout: e.target.value } })}
                  >
                    <option value="unified">Unified</option>
                    <option value="split">Split side-by-side</option>
                  </select>
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input
                    type="checkbox"
                    data-testid="diff-word-wrap-toggle"
                    checked={diffDefaults.word_wrap !== false}
                    onChange={(e) => void patchPreference({ diff_defaults: { ...diffDefaults, word_wrap: e.target.checked } })}
                  />
                  Wrap long diff lines
                </label>
                <div style={{ display: "flex", gap: 8 }}>
                  {onOpenInspector && (
                    <>
                      <button type="button" onClick={() => onOpenInspector("Diff")}>Open Diff inspector</button>
                      <button type="button" onClick={() => onOpenInspector("Pull Request")}>Open Pull Request inspector</button>
                    </>
                  )}
                </div>
              </div>
            )}

            {section === "browser" && (
              <div data-testid="settings-browser-pane" style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
                <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input
                    type="checkbox"
                    data-testid="browser-access-toggle"
                    checked={prefs.agent_browser_access !== false}
                    onChange={(e) => void patchPreference({ agent_browser_access: e.target.checked })}
                  />
                  Allow scoped agent browser access
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input
                    type="checkbox"
                    data-testid="browser-preview-toggle"
                    checked={prefs.auto_show_preview !== false}
                    onChange={(e) => void patchPreference({ auto_show_preview: e.target.checked })}
                  />
                  Automatically display authorized screenshot previews
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span>Browser profile label</span>
                  <input
                    value={String(prefs.browser_profile ?? "Default")}
                    onChange={(e) => void patchPreference({ browser_profile: e.target.value })}
                  />
                </label>
                {onOpenInspector && (
                  <div>
                    <button type="button" onClick={() => onOpenInspector("Browser")}>Open Browser inspector</button>
                  </div>
                )}
              </div>
            )}

            {section === "projects" && (
              <div data-testid="settings-projects-pane" style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
                <div>Manage attached repositories, Git worktrees, and add-project sources.</div>
                <div style={{ display: "flex", gap: 8 }}>
                  {onOpenProjectSource && (
                    <button type="button" data-testid="settings-open-project-source" onClick={onOpenProjectSource}>
                      Add project source
                    </button>
                  )}
                  {onOpenView && (
                    <button type="button" onClick={() => onOpenView("projects")}>
                      Open Projects view
                    </button>
                  )}
                </div>
              </div>
            )}

            {!["appearance", "chat", "voice", "people", "usage", "mcp", "devices", "remote_connect", "keybindings", "snapshots", "diffs", "source_control", "browser", "projects"].includes(section) && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
                <div>
                  Control plane engine: <strong>{settingsData?.host?.engine ?? "openbrowser-broker"}</strong>
                </div>
                <div>
                  Extension WASM policy core: <strong>{isWasmCoreReady() ? "active (openbrowser-wasm-rust)" : "loading"}</strong>
                </div>
                <div>
                  Host: <strong>{settingsData?.host?.name ?? "local"}</strong>
                </div>
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span>Interface density</span>
                  <select
                    data-testid="settings-density-select"
                    value={prefs.density === "compact" ? "compact" : "comfortable"}
                    onChange={(e) => void patchPreference({ density: e.target.value })}
                  >
                    <option value="comfortable">Comfortable</option>
                    <option value="compact">Compact</option>
                  </select>
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span>Max parallel workers (EX32)</span>
                  <input
                    type="number"
                    min={1}
                    max={16}
                    value={prefs.max_parallel_workers ?? 4}
                    onChange={(e) => void patchPreference({ max_parallel_workers: Number(e.target.value) })}
                  />
                </label>
                <div style={{ display: "flex", gap: 8 }}>
                  {section === "providers" && onOpenView && (
                    <button type="button" onClick={() => onOpenView("home")}>Open provider auth</button>
                  )}
                  {section === "scheduled" && onOpenView && (
                    <button type="button" onClick={() => onOpenView("automations")}>Open scheduled automations</button>
                  )}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
