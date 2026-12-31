import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { X, Search } from "lucide-react";
import type { BrokerClient, Capabilities } from "../lib/protocol";
import { activeProfileForHarness, modelsForProfile, profilesForHarness, userErrorMessage } from "../lib/protocol";
import { Button, LoadingState, Select } from "../components/ui";
import { THEME_LABELS, THEME_PREFERENCES, type ResolvedTheme, type ThemePreference } from "../lib/theme";
import { McpSettingsPane } from "./McpSettingsPane";
import { ActivityLog } from "./ActivityLog";
import { ConnectionCard } from "./ConnectionCard";
import { OpenSessions } from "./OpenSessions";
import { SkillsRow } from "./SkillsRow";
import { ShortcutsPane } from "./ShortcutsPane";
import { AgentsPane } from "./AgentsPane";
import { BlockedSitesPane } from "./BlockedSitesPane";
import { SearchEngineRow } from "./SearchEngineRow";
import { UsagePane } from "./UsagePane";
import type { UseSetupResult } from "../setup/useSetup";

const SECTIONS = [
  { id: "general", label: "General", words: "tour help links" },
  { id: "appearance", label: "Appearance", words: "theme dark light color spacing" },
  { id: "shortcuts", label: "Shortcuts", words: "keys keyboard" },
  { id: "agents", label: "Agents", words: "codex claude opencode cursor sign in account api key skills" },
  { id: "threads", label: "Threads", words: "default model effort permission helpers workers chat" },
  { id: "browser", label: "Browser", words: "tabs access search engine" },
  { id: "changes", label: "Changes", words: "diff git pull request" },
  { id: "mcp", label: "MCP servers", words: "tools" },
  { id: "usage", label: "Usage", words: "tokens cost" },
  { id: "devices", label: "Devices", words: "browsers sessions sign out" },
  { id: "connection", label: "Connection and logs", words: "pairing code runtime activity" },
] as const;

export type SettingsSectionId = (typeof SECTIONS)[number]["id"];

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
  setup,
  theme,
  themePreference,
  onThemeChange,
  onPreferencesChange,
  onShowTour,
  requestedSection,
}: {
  open: boolean;
  onClose: () => void;
  broker: BrokerClient;
  capabilities?: Capabilities | null;
  setup: UseSetupResult;
  theme: ResolvedTheme;
  themePreference?: ThemePreference;
  onThemeChange: (next: ThemePreference) => void;
  onPreferencesChange?: (next: Record<string, unknown>) => void;
  onShowTour?: () => void;
  /** Opens the window at this section. Without it the last section shows. */
  requestedSection?: SettingsSectionId | null;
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
  const [savingCount, setSavingCount] = useState(0);
  const [saved, setSaved] = useState(false);
  const activeThemePreference: ThemePreference = themePreference ?? theme;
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
    if (open && requestedSection) setSection(requestedSection);
  }, [open, requestedSection]);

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
    void broker.request("settings.get").catch(() => null).then((settings) => {
      if (cancelled) return;
      if (settings && !loadDirtyRef.current) {
        setSettingsData(settings);
        if (settings.preferences && typeof settings.preferences === "object") {
          const loadedPrefs = settings.preferences as Record<string, unknown>;
          preferencesRef.current = loadedPrefs;
          confirmedPreferencesRef.current = loadedPrefs;
          onPreferencesChangeRef.current?.(loadedPrefs);
        }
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
    });
  }, [open, broker]);

  useEffect(() => {
    if (!saved) return;
    const timer = window.setTimeout(() => setSaved(false), 2000);
    return () => window.clearTimeout(timer);
  }, [saved]);

  const filteredSections = useMemo(() => {
    const q = query.trim().toLowerCase();
    return SECTIONS.filter((item) => `${item.label} ${item.words}`.toLowerCase().includes(q));
  }, [query]);

  if (!open) return null;

  const prefs = settingsData?.preferences ?? {};

  const patchPreference = (patch: Record<string, unknown>): Promise<void> => {
    loadDirtyRef.current = true;
    const keys = Object.keys(patch);
    const seq = ++patchSeqRef.current;
    for (const key of keys) pendingPatchRef.current.set(key, { seq, value: patch[key] });
    commitPreferences({ ...preferencesRef.current, ...patch });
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
        setSaved(true);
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
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not refresh usage"));
    }
  };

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

  const select = (label: string, key: string, value: string, options: { id: string; name: string }[], onPick: (next: string) => void, testid: string) => (
    <label className="settings-row" htmlFor={`settings-${key}`}>
      <span>{label}</span>
      <Select id={`settings-${key}`} data-testid={testid} value={value} onChange={(event) => onPick(event.target.value)}>
        {options.map((option) => <option key={option.id} value={option.id}>{option.name}</option>)}
      </Select>
    </label>
  );
  const toggle = (label: string, checked: boolean, onSet: (next: boolean) => void, testid: string) => (
    <label className="settings-row">
      <span>{label}</span>
      <input type="checkbox" data-testid={testid} checked={checked} onChange={(event) => onSet(event.target.checked)} />
    </label>
  );
  /** Keeps a saved choice in the list when the agent no longer offers it. */
  const choices = (first: { id: string; name: string }, items: { id: string; name?: string }[], saved: string) => [
    first,
    ...items.map((item) => ({ id: item.id, name: item.name || item.id })),
    ...(saved && !items.some((item) => item.id === saved) ? [{ id: saved, name: saved }] : []),
  ];
  const automatic = { id: "", name: "Automatic" };

  return (
    <div
      className="modal-backdrop settings-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Settings"
      data-testid="settings-modal"
      ref={dialogRef}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="settings-modal-sheet">
        <aside className="settings-nav" aria-label="Settings sections">
          <div className="settings-search">
            <Search size={14} aria-hidden="true" />
            <input
              ref={searchInputRef}
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search settings"
              aria-label="Search settings"
              data-testid="settings-modal-search"
            />
          </div>
          <nav aria-label="Sections">
            {filteredSections.map((item) => (
              <button
                key={item.id}
                type="button"
                data-testid={`settings-section-${item.id}`}
                aria-current={section === item.id ? "page" : undefined}
                onClick={() => setSection(item.id)}
              >
                {item.label}
              </button>
            ))}
            {filteredSections.length === 0 ? <p className="muted">Nothing found</p> : null}
          </nav>
        </aside>

        <section className="settings-content">
          <header>
            <h2>{SECTIONS.find((item) => item.id === section)?.label}</h2>
            {loading ? <LoadingState>Loading settings</LoadingState> : null}
            {savingCount > 0 ? <LoadingState data-testid="settings-saving">Saving</LoadingState> : saved ? <span className="settings-saved" role="status" data-testid="settings-saved">Saved</span> : null}
            <Button variant="ghost" size="icon" aria-label="Close settings" data-testid="settings-modal-close" onClick={onClose}>
              <X size={16} aria-hidden="true" />
            </Button>
          </header>

          <div className="settings-pane">
            {section === "general" ? (
              <div data-testid="settings-general-pane">
                {select("Open links", "open-links", String(prefs.open_links_behavior ?? "new-tab"), [
                  { id: "new-tab", name: "In a new tab" },
                  { id: "same-tab", name: "In this tab" },
                  { id: "ask", name: "Ask me each time" },
                ], (next) => void patchPreference({ open_links_behavior: next }), "browser-open-links-select")}
                <div className="settings-row">
                  <span>Tour</span>
                  <Button size="sm" variant="secondary" data-testid="settings-show-tour" onClick={() => onShowTour?.()}>Show the tour again</Button>
                </div>
              </div>
            ) : null}

            {section === "appearance" ? (
              <div data-testid="settings-appearance-pane">
                <div className="settings-row">
                  <span id="settings-theme-label">Theme</span>
                  <div className="settings-choice" role="group" aria-labelledby="settings-theme-label">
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
                      >
                        {THEME_LABELS[mode]}
                      </button>
                    ))}
                  </div>
                </div>
                {select("Spacing", "density", prefs.density === "compact" ? "compact" : "comfortable", [
                  { id: "comfortable", name: "Comfortable" },
                  { id: "compact", name: "Compact" },
                ], (next) => void patchPreference({ density: next }), "settings-density-select")}
              </div>
            ) : null}

            {section === "shortcuts" ? <ShortcutsPane saved={prefs.keybindings} onChange={(next) => void patchPreference({ keybindings: next })} /> : null}

            {section === "agents" ? (
              <>
                <AgentsPane setup={setup} connected={broker.status === "connected"}>
                  <SkillsRow broker={broker} />
                </AgentsPane>
              </>
            ) : null}

            {section === "threads" ? (
              <div data-testid="settings-threads-pane">
                <p className="settings-note">New threads start with these choices.</p>
                {select("Agent", "default-harness", storedDefaultHarness, harnessOptions.map((item) => ({ id: item.id, name: item.label })), (next) => void patchPreference({
                  default_harness: next, default_profile: null, default_model: null, default_effort: null, fallback_model: null,
                }), "threads-default-harness-select")}
                {defaultHarnessProfiles.length > 1 ? select("Profile", "default-profile", storedDefaultProfile, choices(automatic, defaultHarnessProfiles, ""), (next) => void patchPreference({
                  default_profile: next || null, default_model: null, default_effort: null, fallback_model: null,
                }), "threads-default-profile-select") : null}
                {select("Model", "default-model", storedDefaultModel, choices(automatic, scopedModels, storedDefaultModel), (next) => void patchPreference({ default_model: next || null, default_effort: null }), "threads-default-model-select")}
                {select("Effort", "default-effort", storedDefaultEffort, choices(automatic, effectiveEfforts, storedDefaultEffort), (next) => void patchPreference({ default_effort: next || null }), "threads-default-effort-select")}
                {select("Model when that one is not available", "fallback-model", storedFallbackModel, choices({ id: "", name: "None" }, scopedModels, storedFallbackModel), (next) => void patchPreference({ fallback_model: next || null }), "threads-fallback-model-select")}
                {select("What agents may do", "default-permission", String(prefs.default_permission_mode ?? "supervised"), [
                  { id: "supervised", name: "Read-only" },
                  { id: "auto-accept-edits", name: "Auto-accept edits" },
                  { id: "auto", name: "Auto" },
                  { id: "full-access", name: "Full access" },
                ], (next) => void patchPreference({ default_permission_mode: next }), "threads-default-permission-select")}
                {select("Show helpers of an agent", "subagent-surface", String(prefs.subagent_surface ?? "side-panel"), [
                  { id: "side-panel", name: "In the Workers tab" },
                  { id: "inline", name: "In the thread" },
                ], (next) => void patchPreference({ subagent_surface: next }), "settings-subagent-surface")}
                {select("Workers at the same time", "max-workers", String(prefs.max_parallel_workers ?? 4), Array.from({ length: 16 }, (_, index) => ({ id: String(index + 1), name: String(index + 1) })), (next) => void patchPreference({ max_parallel_workers: Number(next) }), "orchestration-max-workers-input")}
              </div>
            ) : null}

            {section === "browser" ? (
              <div data-testid="settings-browser-pane">
                {toggle("Agents can use my tabs", prefs.agent_browser_access !== false, (next) => void patchPreference({ agent_browser_access: next }), "browser-access-toggle")}
                {toggle("Show pictures that agents take of a tab", prefs.auto_show_preview !== false, (next) => void patchPreference({ auto_show_preview: next }), "browser-preview-toggle")}
                <SearchEngineRow saved={prefs.search_engine} onChange={(next) => void patchPreference({ search_engine: next })} />
                <BlockedSitesPane saved={prefs.blocked_sites} onChange={(next) => void patchPreference({ blocked_sites: next })} />
              </div>
            ) : null}

            {section === "changes" ? (
              <div data-testid="settings-diffs-pane">
                {select("Show changes", "diff-layout", diffDefaults.layout === "split" ? "split" : "unified", [
                  { id: "unified", name: "In one column" },
                  { id: "split", name: "Side by side" },
                ], (next) => void patchPreference({ diff_defaults: { ...diffDefaults, layout: next } }), "diff-layout-select")}
                {toggle("Wrap long lines", diffDefaults.word_wrap !== false, (next) => void patchPreference({ diff_defaults: { ...diffDefaults, word_wrap: next } }), "diff-word-wrap-toggle")}
              </div>
            ) : null}

            {section === "mcp" ? <McpSettingsPane broker={broker} /> : null}

            {section === "usage" ? (
              <UsagePane usage={settingsData?.usage as Record<string, unknown> | undefined} loading={loading} onRefresh={refreshSettings} />
            ) : null}

            {section === "devices" ? <OpenSessions broker={broker} /> : null}

            {section === "connection" ? (
              <div data-testid="settings-connection-pane" className="settings-pane-stack">
                <ConnectionCard broker={broker} />
                <ActivityLog broker={broker} />
              </div>
            ) : null}
          </div>
        </section>
      </div>
    </div>
  );
}
