import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { X, Search } from "lucide-react";
import type { BrokerClient, Capabilities } from "../lib/protocol";
import { activeProfileForHarness, modelsForProfile, profilesForHarness, userErrorMessage } from "../lib/protocol";
import {
  KEYBINDING_DEFAULTS,
  KEYBINDING_LABELS,
  normalizeChord,
  resolveKeybindings,
  type KeybindingAction,
} from "../lib/keybindings";
import { isWasmCoreReady } from "../lib/wasm-core";
import type { ViewId } from "./ActivityRail";
import { LoadingState } from "../components/ui";
import { THEME_LABELS, THEME_PREFERENCES, type ResolvedTheme, type ThemePreference } from "../lib/theme";
import { McpSettingsPane } from "./McpSettingsPane";
import { HostsSettings } from "./HostsSettings";
import { ProviderAccountsPane, UsageSettingsPane } from "./SettingsPanes";
import { RuntimeConnectionCard } from "./Views";
import type { InspectorTab } from "./RightInspector";

export type SettingsSectionId =
  | "general"
  | "connection"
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
  { id: "connection", group: "Workspace", label: "Connection" },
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

function mergePreferences(
  previous: Record<string, unknown> | undefined,
  next: Record<string, unknown>,
): Record<string, unknown> {
  const merged: Record<string, unknown> = {};
  if (previous) Object.assign(merged, previous);
  Object.assign(merged, next);
  return merged;
}

export function SettingsModal({
  open,
  onClose,
  broker,
  capabilities,
  theme,
  themePreference,
  onThemeChange,
  onPreferencesChange,
  onOpenProjectSource,
  onOpenView,
  onOpenInspector,
  onShowTour,
}: {
  open: boolean;
  onClose: () => void;
  broker: BrokerClient;
  capabilities?: Capabilities | null;
  theme: ResolvedTheme;
  themePreference?: ThemePreference;
  onThemeChange: (next: ThemePreference) => void;
  onPreferencesChange?: (next: Record<string, unknown>) => void;
  onOpenProjectSource?: () => void;
  onOpenView?: (view: ViewId) => void;
  onOpenInspector?: (tab: InspectorTab) => void;
  onShowTour?: () => void;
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
  const [snapshots, setSnapshots] = useState<any[]>([]);
  const [snapshotProjects, setSnapshotProjects] = useState<any[]>([]);
  const [snapshotProjectId, setSnapshotProjectId] = useState("");
  const [snapshotRetentionLimit, setSnapshotRetentionLimit] = useState(20);
  const [restoreSnapshotConfirmId, setRestoreSnapshotConfirmId] = useState<string | null>(null);
  const [deleteSnapshotConfirmId, setDeleteSnapshotConfirmId] = useState<string | null>(null);
  const [snapshotBusy, setSnapshotBusy] = useState<string | null>(null);
  const snapshotBusyRef = useRef<string | null>(null);
  const [kbSaving, setKbSaving] = useState(false);
  const [savingCount, setSavingCount] = useState(0);
  const activeThemePreference: ThemePreference = themePreference ?? theme;
  const [kbDraft, setKbDraft] = useState<Record<string, string>>({});
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const onCloseRef = useRef(onClose);
  const onPreferencesChangeRef = useRef(onPreferencesChange);
  const loadDirtyRef = useRef(false);
  const preferencesRef = useRef<Record<string, unknown>>({});
  const confirmedPreferencesRef = useRef<Record<string, unknown>>({});
  const pendingPatchRef = useRef<Map<string, { seq: number; value: unknown }>>(new Map());
  const patchSeqRef = useRef(0);
  const patchQueueRef = useRef<Promise<void>>(Promise.resolve());

  useEffect(() => {
    onCloseRef.current = onClose;
    onPreferencesChangeRef.current = onPreferencesChange;
  }, [onClose, onPreferencesChange]);

  const commitPreferences = (next: Record<string, unknown>) => {
    preferencesRef.current = next;
    setSettingsData((prev) => ({ ...prev, preferences: next }));
    onPreferencesChangeRef.current?.(next);
  };

  const withPendingPatches = (snapshot: Record<string, unknown>) => {
    const next: Record<string, unknown> = { ...snapshot };
    pendingPatchRef.current.forEach((entry, key) => {
      next[key] = entry.value;
    });
    return next;
  };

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
    loadDirtyRef.current = false;
    setLoading(true);
    void Promise.all([
      broker.request("settings.get").catch(() => null),
      broker.request("snapshots.list").catch(() => ({ snapshots: [] })),
      broker.request("project.list").catch(() => ({ projects: [] })),
    ]).then(([settings, snapRes, projectRes]) => {
      if (cancelled) return;
      if (settings && !loadDirtyRef.current) {
        setSettingsData(settings);
        if (settings.preferences && typeof settings.preferences === "object") {
          const loadedPrefs = settings.preferences as Record<string, unknown>;
          preferencesRef.current = loadedPrefs;
          confirmedPreferencesRef.current = loadedPrefs;
          onPreferencesChangeRef.current?.(loadedPrefs);
          setKbDraft(resolveKeybindings(loadedPrefs.keybindings));
        }
      }
      if (snapRes && Array.isArray(snapRes.snapshots)) {
        setSnapshots(snapRes.snapshots);
        const retention = Number(snapRes.retention_limit);
        setSnapshotRetentionLimit(Number.isFinite(retention) && retention > 0 ? retention : 20);
      }
      if (projectRes && Array.isArray(projectRes.projects)) {
        const projectList = projectRes.projects;
        setSnapshotProjects(projectList);
        setSnapshotProjectId((current) =>
          current && projectList.some((proj: any) => proj.id === current) ? current : (projectList[0]?.id ?? ""),
        );
      }
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [open, broker]);

  useEffect(() => {
    if (!open || typeof broker.onEvent !== "function") return;
    return broker.onEvent((event) => {
      if (event.event !== "settings.updated") return;
      const payload = event.payload && typeof event.payload === "object"
        ? event.payload as Record<string, unknown>
        : {};
      const nextPreferences = payload.preferences && typeof payload.preferences === "object"
        ? payload.preferences as Record<string, unknown>
        : payload;
      const confirmed = mergePreferences(confirmedPreferencesRef.current, nextPreferences);
      confirmedPreferencesRef.current = confirmed;
      commitPreferences(withPendingPatches(mergePreferences(preferencesRef.current, nextPreferences)));
      if (nextPreferences.snapshots_enabled === false) setRestoreSnapshotConfirmId(null);
    });
  }, [open, broker]);

  const filteredSections = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return SECTIONS;
    return SECTIONS.filter((s) => s.label.toLowerCase().includes(q) || s.group.toLowerCase().includes(q));
  }, [query]);

  if (!open) return null;

  const prefs = settingsData?.preferences ?? {};
  const snapshotsEnabled = Boolean(prefs.snapshots_enabled);
  const visibleSnapshots = snapshots.filter(
    (snap: any) => !snap?.project_id || snap.project_id === snapshotProjectId,
  );

  const patchPreference = (patch: Record<string, unknown>): Promise<void> => {
    loadDirtyRef.current = true;
    const keys = Object.keys(patch);
    const seq = ++patchSeqRef.current;
    for (const key of keys) pendingPatchRef.current.set(key, { seq, value: patch[key] });
    commitPreferences({ ...preferencesRef.current, ...patch });
    if (patch.snapshots_enabled === false) setRestoreSnapshotConfirmId(null);
    const run = async () => {
      setSavingCount((count) => count + 1);
      try {
        const res = await broker.request("settings.patch", patch);
        const serverPrefs = res && typeof res.preferences === "object" && res.preferences !== null
          ? res.preferences as Record<string, unknown>
          : null;
        for (const key of keys) {
          if (pendingPatchRef.current.get(key)?.seq === seq) pendingPatchRef.current.delete(key);
        }
        if (serverPrefs) {
          confirmedPreferencesRef.current = mergePreferences(confirmedPreferencesRef.current, serverPrefs);
          commitPreferences(withPendingPatches(mergePreferences(preferencesRef.current, serverPrefs)));
        }
        toast.success("Settings saved");
      } catch (err) {
        let reverted = { ...preferencesRef.current };
        for (const key of keys) {
          if (pendingPatchRef.current.get(key)?.seq !== seq) continue;
          pendingPatchRef.current.delete(key);
          if (Object.prototype.hasOwnProperty.call(confirmedPreferencesRef.current, key)) {
            reverted[key] = confirmedPreferencesRef.current[key];
          } else {
            delete reverted[key];
          }
        }
        commitPreferences(withPendingPatches(reverted));
        toast.error(userErrorMessage(err, "Failed to save setting"));
      } finally {
        setSavingCount((count) => Math.max(0, count - 1));
      }
    };
    const next = patchQueueRef.current.then(run, run);
    patchQueueRef.current = next;
    return next;
  };

  const refreshSettings = async () => {
    try {
      const settings = await broker.request("settings.get");
      if (settings) {
        setSettingsData(settings);
        if (settings.preferences && typeof settings.preferences === "object") {
          preferencesRef.current = settings.preferences as Record<string, unknown>;
          confirmedPreferencesRef.current = preferencesRef.current;
        }
      }
      toast.success("Usage refreshed");
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not refresh usage"));
    }
  };

  const resolvedBindings = resolveKeybindings(prefs.keybindings);
  const diffDefaults = (prefs.diff_defaults && typeof prefs.diff_defaults === "object" ? prefs.diff_defaults : {}) as Record<string, unknown>;

  const harnesses = capabilities?.harnesses ?? [];
  const storedDefaultHarness = String(prefs.default_harness ?? "codex");
  const defaultHarness = harnesses.find((item) => item.id === storedDefaultHarness) ?? harnesses[0];
  const defaultHarnessProfiles = profilesForHarness(defaultHarness);
  const storedDefaultProfile = typeof prefs.default_profile === "string" ? prefs.default_profile : "";
  const defaultProfile = activeProfileForHarness(defaultHarness, storedDefaultProfile || null);
  const scopedModels = modelsForProfile(defaultHarness, defaultProfile?.id);
  const storedDefaultModel = typeof prefs.default_model === "string" ? prefs.default_model : "";
  const effectiveModel =
    scopedModels.find((item) => item.id === storedDefaultModel) ??
    scopedModels.find((item) => item.id === defaultProfile?.default_model) ??
    scopedModels[0];
  const effectiveEfforts = effectiveModel?.efforts ?? [];
  const storedDefaultEffort = typeof prefs.default_effort === "string" ? prefs.default_effort : "";
  const storedFallbackModel = typeof prefs.fallback_model === "string" ? prefs.fallback_model : "";
  const harnessOptions = harnesses.map((item) => ({ id: item.id, label: item.name || item.id }));
  if (!harnessOptions.some((item) => item.id === storedDefaultHarness)) {
    harnessOptions.unshift({ id: storedDefaultHarness, label: storedDefaultHarness });
  }

  const saveKeybindings = async () => {
    if (kbSaving) return;
    const cleaned: Record<string, string> = {};
    const claimed = new Map<string, KeybindingAction>();
    for (const action of Object.keys(KEYBINDING_DEFAULTS) as KeybindingAction[]) {
      const raw = kbDraft[action] ?? resolvedBindings[action];
      const norm = normalizeChord(raw);
      if (!norm) {
        toast.error(`Invalid shortcut for ${KEYBINDING_LABELS[action]}: ${raw}`);
        return;
      }
      const clash = claimed.get(norm);
      if (clash) {
        toast.error(`${KEYBINDING_LABELS[action]} and ${KEYBINDING_LABELS[clash]} cannot both use ${norm}`);
        return;
      }
      claimed.set(norm, action);
      cleaned[action] = norm;
    }
    setKbSaving(true);
    try {
      await patchPreference({ keybindings: cleaned });
    } finally {
      setKbSaving(false);
    }
  };

  const createSettingsSnapshot = async () => {
    if (!snapshotsEnabled) {
      toast.error("Enable snapshots before creating one");
      return;
    }
    if (!snapshotProjectId) {
      toast.error("Select a project before creating a snapshot");
      return;
    }
    if (snapshotBusyRef.current) return;
    snapshotBusyRef.current = "create";
    setSnapshotBusy("create");
    try {
      const result = await broker.request("snapshots.create", {
        project_id: snapshotProjectId,
        label: `Checkpoint ${new Date().toISOString()}`,
      });
      if (result?.retention_limit !== undefined) {
        const retention = Number(result.retention_limit);
        if (Number.isFinite(retention) && retention > 0) setSnapshotRetentionLimit(retention);
      }
      const snapRes = await broker.request("snapshots.list").catch(() => ({ snapshots: [] }));
      const next = Array.isArray(snapRes?.snapshots) ? [...snapRes.snapshots] : [];
      const created = result?.snapshot;
      if (created?.snapshot_id && !next.some((snap: any) => snap.snapshot_id === created.snapshot_id)) {
        next.unshift(created);
      }
      setSnapshots(next);
      if (snapRes?.retention_limit !== undefined) {
        const retention = Number(snapRes.retention_limit);
        if (Number.isFinite(retention) && retention > 0) setSnapshotRetentionLimit(retention);
      }
      toast.success("Verified snapshot created");
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot failed"));
    } finally {
      snapshotBusyRef.current = null;
      setSnapshotBusy(null);
    }
  };

  const restoreSettingsSnapshot = async (snapshotId: string) => {
    if (!snapshotsEnabled) {
      toast.error("Enable snapshots before restoring one");
      return;
    }
    const snapshot = snapshots.find((snap: any) => String(snap.snapshot_id) === snapshotId);
    const projectIdForAction = typeof snapshot?.project_id === "string" && snapshot.project_id
      ? snapshot.project_id
      : snapshotProjectId;
    if (!projectIdForAction) {
      toast.error("Select a project before restoring a snapshot");
      return;
    }
    if (snapshotBusyRef.current) return;
    snapshotBusyRef.current = `restore:${snapshotId}`;
    setSnapshotBusy(`restore:${snapshotId}`);
    try {
      await broker.request("snapshots.restore", {
        snapshot_id: snapshotId,
        project_id: projectIdForAction,
        approved: true,
      });
      setRestoreSnapshotConfirmId(null);
      toast.success("Snapshot restored");
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot restore failed"));
    } finally {
      snapshotBusyRef.current = null;
      setSnapshotBusy(null);
    }
  };

  const deleteSettingsSnapshot = async (snapshotId: string) => {
    const snapshot = snapshots.find((snap: any) => String(snap.snapshot_id) === snapshotId);
    const projectIdForAction = typeof snapshot?.project_id === "string" && snapshot.project_id
      ? snapshot.project_id
      : snapshotProjectId;
    if (!projectIdForAction) {
      toast.error("Select a project before deleting a snapshot");
      return;
    }
    if (snapshotBusyRef.current) return;
    snapshotBusyRef.current = `delete:${snapshotId}`;
    setSnapshotBusy(`delete:${snapshotId}`);
    try {
      await broker.request("snapshots.delete", {
        snapshot_id: snapshotId,
        project_id: projectIdForAction,
        approved: true,
      });
      setSnapshots((current) => current.filter((snap: any) => String(snap.snapshot_id) !== snapshotId));
      setDeleteSnapshotConfirmId(null);
      toast.success("Snapshot deleted");
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot delete failed"));
    } finally {
      snapshotBusyRef.current = null;
      setSnapshotBusy(null);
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
            <div style={{ display: "flex", alignItems: "baseline", gap: 10, minWidth: 0 }}>
              <h2 style={{ margin: 0, fontSize: 15 }}>
                {SECTIONS.find((s) => s.id === section)?.label ?? "Settings"}
              </h2>
              {loading && <LoadingState style={{ fontSize: 12, opacity: 0.7 }}>Loading broker settings...</LoadingState>}
              {savingCount > 0 && <LoadingState data-testid="settings-saving" style={{ fontSize: 12, opacity: 0.7 }}>Saving settings...</LoadingState>}
            </div>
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
            {section === "general" && (
              <div data-testid="settings-general-pane" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ fontSize: 13, fontWeight: 600 }}>Tour</div>
                <button
                  type="button"
                  data-testid="settings-show-tour"
                  onClick={() => onShowTour?.()}
                  style={{
                    alignSelf: "flex-start",
                    padding: "8px 14px",
                    borderRadius: 8,
                    border: "1px solid var(--border)",
                    background: "transparent",
                    color: "inherit",
                    cursor: "pointer",
                    fontSize: 13,
                  }}
                >
                  Show the tour again
                </button>
              </div>
            )}

            {section === "connection" && (
              <div data-testid="settings-connection-pane">
                <RuntimeConnectionCard broker={broker} />
              </div>
            )}

            {section === "appearance" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ fontSize: 13, fontWeight: 600 }}>Color scheme</div>
                <div style={{ display: "flex", gap: 8 }}>
                  {THEME_PREFERENCES.map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      data-testid={`settings-theme-${mode}`}
                      aria-pressed={activeThemePreference === mode}
                      onClick={() => {
                        onThemeChange(mode);
                        void patchPreference({ theme: mode });
                      }}
                      style={{
                        padding: "8px 14px",
                        borderRadius: 8,
                        border: activeThemePreference === mode ? "2px solid var(--accent, #22c55e)" : "1px solid var(--border)",
                        background: "transparent",
                        color: "inherit",
                        cursor: "pointer",
                      }}
                    >
                      {THEME_LABELS[mode]}
                    </button>
                  ))}
                </div>
                <span style={{ fontSize: 12, opacity: 0.75 }}>
                  System follows your operating system light or dark setting.
                </span>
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
              <div data-testid="settings-chat-pane" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 13 }}>
                  <span>Subagents and side chats</span>
                  <select
                    data-testid="settings-subagent-surface"
                    value={prefs.subagent_surface ?? "side-panel"}
                    onChange={(e) => void patchPreference({ subagent_surface: e.target.value })}
                  >
                    <option value="side-panel">Side panel inspector</option>
                    <option value="inline">Inline thread cards</option>
                  </select>
                  <span style={{ fontSize: 12, opacity: 0.75 }}>
                    Workers open in the Subagents inspector or render as cards inside the thread transcript.
                  </span>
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
              <UsageSettingsPane
                usage={settingsData?.usage as Record<string, any> | null | undefined}
                loading={loading}
                onRefresh={refreshSettings}
              />
            )}

            {section === "providers" && (
              <ProviderAccountsPane broker={broker} onOpenView={onOpenView} />
            )}

            {section === "threads" && (
              <div data-testid="settings-threads-pane" className="settings-pane-stack">
                <div className="settings-note">
                  New threads start with these defaults. Changing the harness resets the profile, model,
                  effort, and fallback model so the next list matches the harness catalog.
                </div>
                <label className="hosts-field" htmlFor="settings-default-harness">
                  <span>Default harness</span>
                  <select
                    id="settings-default-harness"
                    data-testid="threads-default-harness-select"
                    value={storedDefaultHarness}
                    onChange={(e) =>
                      void patchPreference({
                        default_harness: e.target.value,
                        default_profile: null,
                        default_model: null,
                        default_effort: null,
                        fallback_model: null,
                      })
                    }
                  >
                    {harnessOptions.map((item) => (
                      <option key={item.id} value={item.id}>{item.label}</option>
                    ))}
                  </select>
                </label>
                <label className="hosts-field" htmlFor="settings-default-profile">
                  <span>Default profile</span>
                  <select
                    id="settings-default-profile"
                    data-testid="threads-default-profile-select"
                    value={storedDefaultProfile}
                    onChange={(e) =>
                      void patchPreference({
                        default_profile: e.target.value || null,
                        default_model: null,
                        default_effort: null,
                        fallback_model: null,
                      })
                    }
                  >
                    <option value="">Automatic</option>
                    {defaultHarnessProfiles.map((profile) => (
                      <option key={profile.id} value={profile.id}>{profile.name || profile.id}</option>
                    ))}
                  </select>
                </label>
                <label className="hosts-field" htmlFor="settings-default-model">
                  <span>Default model</span>
                  <select
                    id="settings-default-model"
                    data-testid="threads-default-model-select"
                    value={storedDefaultModel}
                    onChange={(e) => void patchPreference({ default_model: e.target.value || null, default_effort: null })}
                  >
                    <option value="">Automatic</option>
                    {scopedModels.map((model) => (
                      <option key={model.id} value={model.id}>{model.name || model.id}</option>
                    ))}
                    {storedDefaultModel && !scopedModels.some((model) => model.id === storedDefaultModel) ? (
                      <option value={storedDefaultModel}>{storedDefaultModel}</option>
                    ) : null}
                  </select>
                </label>
                <label className="hosts-field" htmlFor="settings-default-effort">
                  <span>Default effort</span>
                  <select
                    id="settings-default-effort"
                    data-testid="threads-default-effort-select"
                    value={storedDefaultEffort}
                    onChange={(e) => void patchPreference({ default_effort: e.target.value || null })}
                  >
                    <option value="">Automatic</option>
                    {effectiveEfforts.map((effort) => (
                      <option key={effort.id} value={effort.id}>{effort.name || effort.id}</option>
                    ))}
                    {storedDefaultEffort && !effectiveEfforts.some((effort) => effort.id === storedDefaultEffort) ? (
                      <option value={storedDefaultEffort}>{storedDefaultEffort}</option>
                    ) : null}
                  </select>
                </label>
                <label className="hosts-field" htmlFor="settings-fallback-model">
                  <span>Fallback model</span>
                  <select
                    id="settings-fallback-model"
                    data-testid="threads-fallback-model-select"
                    value={storedFallbackModel}
                    onChange={(e) => void patchPreference({ fallback_model: e.target.value || null })}
                  >
                    <option value="">None</option>
                    {scopedModels.map((model) => (
                      <option key={model.id} value={model.id}>{model.name || model.id}</option>
                    ))}
                    {storedFallbackModel && !scopedModels.some((model) => model.id === storedFallbackModel) ? (
                      <option value={storedFallbackModel}>{storedFallbackModel}</option>
                    ) : null}
                  </select>
                </label>
                <div className="settings-note">
                  The fallback model is used for new threads when the default model is unavailable in
                  this harness.
                </div>
                <label className="hosts-field" htmlFor="settings-default-permission">
                  <span>Default permission mode</span>
                  <select
                    id="settings-default-permission"
                    data-testid="threads-default-permission-select"
                    value={String(prefs.default_permission_mode ?? "supervised")}
                    onChange={(e) => void patchPreference({ default_permission_mode: e.target.value })}
                  >
                    <option value="supervised">Supervised</option>
                    <option value="auto-accept-edits">Auto-accept edits</option>
                    <option value="auto">Auto</option>
                    <option value="full-access">Full access</option>
                  </select>
                </label>
                <label className="hosts-field" htmlFor="settings-max-workers">
                  <span>Max parallel workers per orchestrator (1-16)</span>
                  <input
                    id="settings-max-workers"
                    data-testid="orchestration-max-workers-input"
                    type="number"
                    min={1}
                    max={16}
                    value={Number(prefs.max_parallel_workers ?? 4)}
                    onChange={(e) => {
                      const next = Number(e.target.value);
                      if (Number.isFinite(next) && next >= 1 && next <= 16) {
                        void patchPreference({ max_parallel_workers: Math.trunc(next) });
                      }
                    }}
                  />
                </label>
                <div className="settings-note">
                  Orchestration defaults apply to new runs and workers. A subagent can never exceed its
                  parent permission ceiling.
                </div>
                {onOpenInspector ? (
                  <div className="settings-pane-actions">
                    <button
                      type="button"
                      className="button button-secondary button-sm"
                      onClick={() => onOpenInspector("Subagents")}
                    >
                      Open Subagents inspector
                    </button>
                  </div>
                ) : null}
              </div>
            )}

            {section === "scheduled" && (
              <div data-testid="settings-scheduled-pane" className="settings-pane-stack">
                <div className="settings-note">
                  Scheduled work is owned by the broker and runs through Automations and Bots. This
                  release does not add a second scheduler inside the extension.
                </div>
                {onOpenView ? (
                  <div className="settings-pane-actions">
                    <button
                      type="button"
                      className="button button-secondary button-sm"
                      onClick={() => onOpenView("automations")}
                    >
                      Open Automations and Bots
                    </button>
                  </div>
                ) : null}
              </div>
            )}

            {section === "mcp" && <McpSettingsPane broker={broker} active={section === "mcp"} />}

            {(section === "devices" || section === "remote_connect") && (
              <div
                data-testid={section === "devices" ? "settings-devices-pane" : "settings-remote-pane"}
                data-settings-section={section}
              >
                <HostsSettings
                  broker={broker}
                  showOptIn
                  prefs={prefs as Record<string, unknown>}
                  onPatchPreference={patchPreference}
                />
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
                      onChange={(e) => {
                        loadDirtyRef.current = true;
                        setKbDraft((prev) => ({ ...prev, [action]: e.target.value }));
                      }}
                      style={{ padding: "4px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit" }}
                    />
                  </label>
                ))}
                <div style={{ display: "flex", gap: 8, paddingTop: 6 }}>
                  <button
                    type="button"
                    data-testid="keybindings-save"
                    disabled={kbSaving}
                    onClick={() => void saveKeybindings()}
                  >
                    {kbSaving ? <span className="spinner" aria-hidden="true" /> : null}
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
              <div
                data-testid="settings-snapshots-pane"
                className="settings-snapshots-pane"
                aria-busy={snapshotBusy !== null ? true : undefined}
              >
                <label className="settings-checkbox-row">
                  <input
                    type="checkbox"
                    data-testid="snapshots-enabled-toggle"
                    checked={snapshotsEnabled}
                    onChange={(e) => void patchPreference({ snapshots_enabled: e.target.checked })}
                  />
                  Enable verified project snapshots (EX33)
                </label>
                {!snapshotsEnabled ? (
                  <div className="settings-disabled-notice" data-testid="settings-snapshots-disabled" role="status">
                    Snapshots are disabled. Enable them to create or restore snapshots. Existing snapshots can still be deleted.
                  </div>
                ) : null}
                <div className="settings-snapshot-controls">
                  <select
                    className="settings-snapshot-select"
                    aria-label="Snapshot project"
                    data-testid="settings-snapshot-project-select"
                    value={snapshotProjectId}
                    disabled={snapshotBusy !== null}
                    onChange={(e) => {
                      if (snapshotBusyRef.current) return;
                      setSnapshotProjectId(e.target.value);
                      setRestoreSnapshotConfirmId(null);
                      setDeleteSnapshotConfirmId(null);
                    }}
                  >
                    {snapshotProjects.length === 0 ? (
                      <option value="">No projects</option>
                    ) : (
                      snapshotProjects.map((proj: any) => (
                        <option key={proj.id} value={proj.id}>
                          {proj.name}
                        </option>
                      ))
                    )}
                  </select>
                  <button
                    type="button"
                    data-testid="settings-create-snapshot"
                    disabled={!snapshotsEnabled || !snapshotProjectId || snapshotBusy !== null}
                    aria-busy={snapshotBusy === "create" ? true : undefined}
                    onClick={() => void createSettingsSnapshot()}
                  >
                    {snapshotBusy === "create" ? <span className="spinner" aria-hidden="true" /> : null}
                    Create snapshot
                  </button>
                </div>
                <div className="settings-snapshot-retention" data-testid="settings-snapshot-retention">
                  Retention limit: {snapshotRetentionLimit} snapshots per workspace
                </div>
                <div>
                  <strong>Saved snapshots ({visibleSnapshots.length})</strong>
                  {visibleSnapshots.length === 0 ? (
                    <div className="settings-snapshot-empty">No saved snapshots for this workspace.</div>
                  ) : (
                    visibleSnapshots.map((snap: any) => {
                      const restoreConfirming = restoreSnapshotConfirmId === snap.snapshot_id && snapshotsEnabled;
                      const deleteConfirming = deleteSnapshotConfirmId === snap.snapshot_id;
                      const restoreBusy = snapshotBusy === `restore:${snap.snapshot_id}`;
                      const deleteBusy = snapshotBusy === `delete:${snap.snapshot_id}`;
                      return (
                        <div
                          key={snap.snapshot_id}
                          data-testid={`settings-snapshot-row-${snap.snapshot_id}`}
                          className="settings-snapshot-row"
                        >
                          <span className="settings-snapshot-meta">
                            {snap.label} ({snap.file_count ?? 0} files, digest {String(snap.digest_sha256 ?? "").slice(0, 12)})
                          </span>
                          <span className="settings-snapshot-actions">
                            {restoreConfirming ? (
                              <>
                                <button
                                  type="button"
                                  data-testid={`settings-snapshot-restore-confirm-${snap.snapshot_id}`}
                                  disabled={!snapshotsEnabled || snapshotBusy !== null}
                                  aria-busy={restoreBusy ? true : undefined}
                                  onClick={() => void restoreSettingsSnapshot(String(snap.snapshot_id))}
                                >
                                  {restoreBusy ? <span className="spinner" aria-hidden="true" /> : null}
                                  Confirm restore
                                </button>
                                <button
                                  type="button"
                                  disabled={snapshotBusy !== null}
                                  onClick={() => setRestoreSnapshotConfirmId(null)}
                                >
                                  Cancel
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                data-testid={`settings-snapshot-restore-${snap.snapshot_id}`}
                                disabled={!snapshotsEnabled || snapshotBusy !== null}
                                onClick={() => {
                                  setRestoreSnapshotConfirmId(String(snap.snapshot_id));
                                  setDeleteSnapshotConfirmId(null);
                                }}
                              >
                                Restore
                              </button>
                            )}
                            {deleteConfirming ? (
                              <>
                                <button
                                  type="button"
                                  data-testid={`settings-snapshot-delete-confirm-${snap.snapshot_id}`}
                                  disabled={snapshotBusy !== null}
                                  aria-busy={deleteBusy ? true : undefined}
                                  onClick={() => void deleteSettingsSnapshot(String(snap.snapshot_id))}
                                >
                                  {deleteBusy ? <span className="spinner" aria-hidden="true" /> : null}
                                  Confirm delete
                                </button>
                                <button
                                  type="button"
                                  disabled={snapshotBusy !== null}
                                  onClick={() => setDeleteSnapshotConfirmId(null)}
                                >
                                  Cancel
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                data-testid={`settings-snapshot-delete-${snap.snapshot_id}`}
                                disabled={snapshotBusy !== null}
                                onClick={() => {
                                  setDeleteSnapshotConfirmId(String(snap.snapshot_id));
                                  setRestoreSnapshotConfirmId(null);
                                }}
                              >
                                Delete
                              </button>
                            )}
                          </span>
                        </div>
                      );
                    })
                  )}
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
                  <span>Chrome profile label</span>
                  <input
                    data-testid="browser-profile-input"
                    value={String(prefs.browser_profile ?? "Default")}
                    onChange={(e) => void patchPreference({ browser_profile: e.target.value })}
                  />
                  <span className="settings-note">Shown in the Browser inspector. Chrome extensions act in the browser profile where they are installed and cannot switch profiles.</span>
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span>Search engine</span>
                  <input
                    data-testid="browser-search-engine-input"
                    placeholder="DuckDuckGo"
                    value={String(prefs.search_engine ?? "DuckDuckGo")}
                    onChange={(e) => void patchPreference({ search_engine: e.target.value })}
                  />
                  <span className="settings-note">DuckDuckGo, Google, Bing, Brave, Kagi, or Ecosia, or a custom URL template that contains %s.</span>
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <span>Open links behavior</span>
                  <select
                    data-testid="browser-open-links-select"
                    value={String(prefs.open_links_behavior ?? "new-tab")}
                    onChange={(e) => void patchPreference({ open_links_behavior: e.target.value })}
                  >
                    <option value="new-tab">Open in a new tab</option>
                    <option value="same-tab">Open in this tab</option>
                    <option value="ask">Ask first</option>
                  </select>
                  <span className="settings-note">Where links in the workspace open. Hold Cmd or Ctrl while clicking to force a new tab.</span>
                </label>
                <div className="settings-note">
                  Computer-use desktop control is out of scope for a Chrome extension. Page control is
                  limited to the per-tab grants shown in the Browser inspector and never reads a tab the
                  user did not authorize.
                </div>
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

            {!["connection", "appearance", "chat", "voice", "people", "usage", "mcp", "devices", "remote_connect", "keybindings", "snapshots", "diffs", "source_control", "browser", "projects", "providers", "threads", "scheduled"].includes(section) && (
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
