import {
  Activity,
  Check,
  ChevronRight,
  Moon,
  PanelRight,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast, Toaster } from "sonner";
import { CommandPalette, type CommandAction } from "./components/CommandPalette";
import { StarPrompt } from "./components/StarPrompt";
import { Badge, Button, Card, CardHeader, EmptyState, Field, InlineMeta, Input, Select, ShowMore, Skeleton, StatusPill } from "./components/ui";
import { captureTab, focusTab, listDebuggerGrants, listTabsAndWindows, permissionSummary, readTab, type BrowserTab } from "./lib/chrome";
import { activeProfileForHarness, BrokerClient, defaultSelectionForHarness, modelsForProfile, openSidePanelForWindow, profilesForHarness, selectionForProfile, userErrorMessage, type BrokerEvent, type Capabilities, type ModelCapability, type Selection } from "./lib/protocol";
import { useWorkspaceStore, type LocalReceipt, type StopReceipt, type TerminalRequest } from "./state/store";
import { eventLabel, terminalOutputText } from "./lib/workspace-types";
import { flushPendingTabAudits, subscribePendingTabAuditCount } from "./lib/tab-audit";
import { closeAuditedTab, createAuditedTab, groupAuditedTabs } from "./lib/tab-actions";
import { isWasmCoreReady, wasmAtomicHarnessSwitchSync } from "./lib/wasm-core";

const TERMINAL_ARGV = ["/bin/sh", "-c", "printf openbrowser-broker-ok; sleep 30"];
const DATA_FLOW_NOTICE =
  "Page text stays in this browser and is not sent to a model or local harness run. Screenshots are captured locally, cross the authenticated loopback broker only for this workspace, and are not persisted in broker records or sent to models. Attachments are thread notes and are not sent to local harness runs.";

function modelFor(models: ModelCapability[], modelId: string): ModelCapability | undefined {
  return models.find((model) => model.id === modelId);
}

async function sha256(value: string): Promise<string> {
  const bytes = new TextEncoder().encode(value);
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

async function sha256DataUrl(dataUrl: string): Promise<string> {
  const encoded = dataUrl.split(",")[1] ?? "";
  const binary = atob(encoded);
  const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

function SetupChecklist({
  connected,
  providerReady,
  selection,
  skillsInstalled,
  busy,
  onInstallSkills,
  onDismiss,
}: {
  connected: boolean;
  providerReady: boolean;
  selection: Selection | null;
  skillsInstalled: boolean;
  busy: boolean;
  onInstallSkills: () => void;
  onDismiss: () => void;
}) {
  const steps = [
    { label: "Connect the OpenBrowser runtime", done: connected },
    { label: "Sign in with OAuth or an API key", done: providerReady },
    { label: "Choose a harness", done: Boolean(selection?.harness_id) },
    { label: "Choose a model and effort", done: Boolean(selection?.model_id && selection?.effort_id) },
    { label: "Choose a permission mode", done: Boolean(selection?.permission_mode) },
    { label: "Install OpenBrowser CLI and MCP skills", done: skillsInstalled },
  ];
  return (
    <section className="setup-checklist" aria-label="First run setup" data-testid="onboarding">
      <div className="setup-head">
        <div>
          <h2>Set up OpenBrowser</h2>
        </div>
        <Button variant="ghost" size="sm" onClick={onDismiss} aria-label="Dismiss setup checklist"><X size={15} /></Button>
      </div>
      <ol className="setup-steps">
        {steps.map((step) => (
          <li key={step.label} className={step.done ? "done" : ""}>
            <span aria-hidden="true">{step.done ? <Check size={14} /> : <ChevronRight size={14} />}</span>
            <span>{step.label}</span>
            <span className="sr-only">{step.done ? "complete" : "not complete"}</span>
          </li>
        ))}
      </ol>
      <div className="button-row">
        <Button data-testid="install-skills" variant="secondary" size="sm" onClick={onInstallSkills} loading={busy} disabled={!connected || skillsInstalled}>
          Install CLI and MCP skills
        </Button>
      </div>
    </section>
  );
}

export function App({ surface, embedded = false, broker: externalBroker, manageConnection = true, activeThreadId = null, restoring = false }: { surface: "workspace" | "sidepanel"; embedded?: boolean; broker?: BrokerClient; manageConnection?: boolean; activeThreadId?: string | null; restoring?: boolean }) {
  const brokerRef = useRef<BrokerClient | null>(null);
  if (!brokerRef.current) brokerRef.current = new BrokerClient(surface);
  const broker = externalBroker ?? brokerRef.current;
  const store = useWorkspaceStore();
  const [brokerUrl, setBrokerUrl] = useState("ws://127.0.0.1:8765");
  const brokerUrlDirty = useRef(false);
  const [pairingCode, setPairingCode] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [authMode, setAuthMode] = useState<"oauth" | "api_key">("api_key");
  const [apiKey, setApiKey] = useState("");
  const [authStatus, setAuthStatus] = useState<any>(null);
  const [permissions, setPermissions] = useState<{ permissions: string[]; origins: string[] }>({ permissions: [], origins: [] });
  const [readResult, setReadResult] = useState<{ title: string; url: string } | null>(null);
  const [screenshot, setScreenshot] = useState<string | null>(null);
  const [screenshotHash, setScreenshotHash] = useState<string | null>(null);
  const cdpAttached = store.debuggerTabId;
  const [browserActions, setBrowserActions] = useState<Array<Record<string, unknown>>>([]);
  const [receiptHash, setReceiptHash] = useState<string | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [onboardingDismissed, setOnboardingDismissed] = useState(false);
  const [skillsInstalled, setSkillsInstalled] = useState(false);
  const [skillBusy, setSkillBusy] = useState(false);
  const [windowId, setWindowId] = useState<number | undefined>(undefined);
  const [internalRestoring, setInternalRestoring] = useState(manageConnection);
  const [tabLimit, setTabLimit] = useState(8);
  const [logLimit, setLogLimit] = useState(50);

  const selectedHarness = useMemo(
    () => store.capabilities?.harnesses.find((harness) => harness.id === store.selection?.harness_id),
    [store.capabilities, store.selection],
  );
  const availableProfiles = useMemo(
    () => profilesForHarness(selectedHarness),
    [selectedHarness],
  );
  const selectedProfile = useMemo(
    () => activeProfileForHarness(selectedHarness, store.selection?.profile_id),
    [selectedHarness, store.selection?.profile_id],
  );
  const profileModels = useMemo(
    () => modelsForProfile(selectedHarness, selectedProfile?.id ?? store.selection?.profile_id),
    [selectedHarness, selectedProfile?.id, store.selection?.profile_id],
  );
  const selectedModel = useMemo(
    () => modelFor(profileModels, store.selection?.model_id ?? ""),
    [profileModels, store.selection],
  );
  const provider = selectedModel && store.capabilities ? store.capabilities.providers[selectedModel.provider] : undefined;
  const isNativeAuth = Boolean(provider?.auth.native?.supported);

  const appendLog = useCallback((line: string) => {
    useWorkspaceStore.getState().appendLog(line);
  }, []);

  const refreshPermissions = useCallback(async () => {
    setPermissions(await permissionSummary());
  }, []);

  const refreshTabs = useCallback(async () => {
    const scope = useWorkspaceStore.getState().scope;
    const [result, attachedIds] = await Promise.all([listTabsAndWindows(scope), listDebuggerGrants()]);
    useWorkspaceStore.getState().setTabs(result.tabs, result.windows);
    if (attachedIds.length > 0) useWorkspaceStore.getState().setDebuggerTabId(attachedIds[0]);
    else useWorkspaceStore.getState().setDebuggerTabId(null);
  }, []);

  const loadCapabilities = useCallback(async () => {
    const capabilities: Capabilities = await broker.request("capabilities.get");
    useWorkspaceStore.getState().setCapabilities(capabilities);
    const harness = capabilities.harnesses[0];
    const selection = defaultSelectionForHarness(harness);
    useWorkspaceStore.getState().setSelection(selection);
    await broker.request("selection.set", selection);
    appendLog(`Connected to ${capabilities.host.name} on ${capabilities.host.platform}`);
    await refreshTabs();
    await refreshPermissions();
  }, [appendLog, broker, refreshPermissions, refreshTabs]);

  useEffect(() => subscribePendingTabAuditCount((count) => {
    useWorkspaceStore.getState().setPendingTabAuditCount(count);
  }), []);

  useEffect(() => {
    const unsubscribeStatus = broker.onStatus((status, detail) => {
      useWorkspaceStore.getState().setStatus(status, detail);
      if (status === "connected") {
        void flushPendingTabAudits(broker).then((result) => {
          if (result.flushed > 0) appendLog(`Flushed ${result.flushed} pending tab audit${result.flushed === 1 ? "" : "s"}`);
        }).catch(() => undefined);
      }
    });
    const unsubscribeEvents = broker.onEvent((event: BrokerEvent) => {
      let line: string | null = null;
      const eventTerminalId = String(event.payload.terminal_id ?? "");
      if (event.event === "terminal.output") {
        const text = terminalOutputText(event.payload);
        if (eventTerminalId && text) useWorkspaceStore.getState().appendTerminalOutput(eventTerminalId, text);
        const current = useWorkspaceStore.getState().terminal;
        if (current && current.terminal_id === eventTerminalId) {
          useWorkspaceStore.getState().appendOutput(text);
        }
      } else if (event.event === "terminal.started") {
        const provenance = event.payload.provenance as Record<string, unknown> | undefined;
        if (provenance?.kind === "agent-run") {
          line = "Agent run process started";
        } else {
          useWorkspaceStore.getState().setTerminal({
            terminal_id: eventTerminalId,
            pid: Number(event.payload.pid),
            pgid: Number(event.payload.pgid),
            started_at_ms: Number(event.ts),
          });
          line = eventLabel(event.event);
        }
      } else if (event.event === "terminal.stopped") {
        const current = useWorkspaceStore.getState().terminal;
        if (!current || current.terminal_id === eventTerminalId) line = eventLabel(event.event);
      } else if (event.event === "approval.cancelled") {
        const requestId = String(event.payload.request_id ?? "");
        const current = useWorkspaceStore.getState().terminalRequest;
        if (current && current.request_id === requestId) {
          useWorkspaceStore.getState().setTerminalRequest(null);
          const reason = typeof event.payload.reason === "string" ? event.payload.reason : "broker_restarted";
          const message = `Approval ${requestId} was cancelled by the broker restart (${reason}). Request a new terminal approval.`;
          line = message;
          toast.error(message);
        }
      } else {
        line = eventLabel(event.event);
      }
      if (line) appendLog(line);
    });
    return () => {
      unsubscribeStatus();
      unsubscribeEvents();
    };
  }, [appendLog, broker]);

  useEffect(() => {
    void (async () => {
      const stored = await chrome.storage.local.get(["openbrowser.broker.url", "openbrowser.starPromptDismissed", "openbrowser.theme", "openbrowser.onboardingDismissed"]);
      if (!brokerUrlDirty.current && typeof stored["openbrowser.broker.url"] === "string") setBrokerUrl(stored["openbrowser.broker.url"]);
      if (stored["openbrowser.starPromptDismissed"] === true) useWorkspaceStore.getState().setStarDismissed(true);
      if (stored["openbrowser.onboardingDismissed"] === true) setOnboardingDismissed(true);
      const storedTheme = stored["openbrowser.theme"];
      if (storedTheme === "light" || storedTheme === "dark") setTheme(storedTheme);
      else if (window.matchMedia("(prefers-color-scheme: light)").matches) setTheme("light");
    })();
  }, []);

  useEffect(() => {
    if (!manageConnection) {
      setInternalRestoring(false);
      return;
    }
    void (async () => {
      try {
        const result = await broker.autoConnect();
        if (result.connected) {
          await loadCapabilities();
          appendLog(
            result.method === "native"
              ? result.started
                ? "Started and connected to the local runtime automatically"
                : "Connected to the running local runtime automatically"
              : "Restored the paired runtime session",
          );
        }
      } finally {
        setInternalRestoring(false);
      }
    })();
  }, [appendLog, broker, loadCapabilities, manageConnection]);

  useEffect(() => {
    if (!manageConnection || typeof chrome === "undefined" || !chrome.runtime?.onMessage) return;
    const onMessage = (message: any) => {
      if (message?.type !== "workspace.autoconnect") return;
      if (broker.status === "connected" || broker.status === "connecting") return;
      void broker.autoConnect().then(async (result) => {
        if (result.connected) {
          await loadCapabilities();
          appendLog("Connected to the local runtime automatically");
        }
      });
    };
    chrome.runtime.onMessage.addListener(onMessage);
    return () => chrome.runtime.onMessage.removeListener(onMessage);
  }, [appendLog, broker, loadCapabilities, manageConnection]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    void chrome.storage.local.set({ "openbrowser.theme": theme });
  }, [theme]);

  useEffect(() => {
    let active = true;
    const refreshWindow = () => {
      void chrome.windows
        .getCurrent()
        .then((current) => {
          if (active) setWindowId(current.id);
        })
        .catch(() => {
          if (active) setWindowId(undefined);
        });
    };
    refreshWindow();
    window.addEventListener("focus", refreshWindow);
    return () => {
      active = false;
      window.removeEventListener("focus", refreshWindow);
    };
  }, []);

  useEffect(() => {
    if (!selectedModel || selectedModel.provider === "none" || isNativeAuth || store.status !== "connected") {
      setAuthStatus(null);
      return;
    }
    void broker
      .request("auth.status", { provider: selectedModel.provider })
      .then((status) => setAuthStatus(status))
      .catch(() => setAuthStatus(null));
  }, [broker, isNativeAuth, selectedModel, store.status]);

  const connect = async () => {
    setBusy("connect");
    try {
      await broker.connect(brokerUrl, pairingCode);
      await loadCapabilities();
      toast.success("Runtime connected");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not connect to runtime"));
    } finally {
      setBusy(null);
    }
  };

  const autoConnectNow = async () => {
    setBusy("autoconnect");
    try {
      const result = await broker.autoConnect(brokerUrl);
      if (result.connected) {
        if (result.url) setBrokerUrl(result.url);
        await loadCapabilities();
        toast.success(result.started ? "Runtime started and connected automatically" : "Runtime connected automatically");
      } else {
        toast.error(result.reason || "Native host com.openbrowser.broker is not registered yet.");
      }
    } catch (error) {
      toast.error(userErrorMessage(error, "Automatic runtime connection failed"));
    } finally {
      setBusy(null);
    }
  };

  const disconnect = async () => {
    await broker.disconnect();
    useWorkspaceStore.getState().setCapabilities(null);
    useWorkspaceStore.getState().setSelection(null);
    useWorkspaceStore.getState().resetRun();
    appendLog("Disconnected from runtime");
  };

  const updateSelection = async (patch: Partial<Selection>) => {
    if (!store.selection) return;
    const next = { ...store.selection, ...patch };
    useWorkspaceStore.getState().setSelection(next);
    await broker.request("selection.set", next);
  };

  const selectHarness = async (harnessId: string) => {
    const capabilities = store.capabilities;
    const harness = capabilities?.harnesses.find((item) => item.id === harnessId);
    if (!harness) return;
    if (isWasmCoreReady() && capabilities) {
      const switched = wasmAtomicHarnessSwitchSync({
        harnesses: capabilities.harnesses,
        providers: capabilities.providers,
        previous: store.selection,
        target_harness_id: harnessId,
      });
      await updateSelection(switched.selection);
      return;
    }
    await updateSelection(defaultSelectionForHarness(harness));
  };

  const selectProfile = async (profileId: string) => {
    if (!selectedHarness || !store.capabilities) return;
    if (isWasmCoreReady()) {
      const switched = wasmAtomicHarnessSwitchSync({
        harnesses: store.capabilities.harnesses,
        providers: store.capabilities.providers,
        previous: store.selection,
        target_harness_id: selectedHarness.id,
        preferred_profile: profileId,
      });
      await updateSelection(switched.selection);
      return;
    }
    await updateSelection(selectionForProfile(selectedHarness, profileId, store.selection?.permission_mode));
  };

  const selectModel = async (modelId: string) => {
    if (!selectedHarness) return;
    const model = profileModels.find((item) => item.id === modelId) ?? selectedHarness.models.find((item) => item.id === modelId);
    if (!model) return;
    const nextEffort =
      (selectedProfile?.default_effort && model.efforts.find((item) => item.id === selectedProfile.default_effort)?.id) ??
      model.efforts[0].id;
    await updateSelection({ model_id: model.id, effort_id: nextEffort, provider_id: model.provider });
  };

  const validateApiKey = async () => {
    if (!selectedModel) return;
    setBusy("api-key");
    try {
      const result = await broker.request("auth.api_key.validate", { provider: selectedModel.provider, api_key: apiKey });
      setApiKey("");
      if (result.valid) toast.success("API key validated and stored in the runtime keychain");
      else toast.error(result.error || "API key was not accepted");
      setAuthStatus(await broker.request("auth.status", { provider: selectedModel.provider }));
    } catch (error) {
      setApiKey("");
      toast.error(userErrorMessage(error, "API key validation failed"));
    } finally {
      setBusy(null);
    }
  };

  const clearApiKey = async () => {
    if (!selectedModel) return;
    setBusy("api-key-clear");
    try {
      await broker.request("auth.api_key.clear", { provider: selectedModel.provider });
      setAuthStatus(await broker.request("auth.status", { provider: selectedModel.provider }));
      toast.success("Stored API key removed from the runtime");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not clear API key"));
    } finally {
      setBusy(null);
    }
  };

  const revokeOAuth = async () => {
    if (!selectedModel) return;
    setBusy("oauth-revoke");
    try {
      await broker.request("auth.oauth.revoke", { provider: selectedModel.provider });
      setAuthStatus(await broker.request("auth.status", { provider: selectedModel.provider }));
      toast.success("OAuth session revoked");
    } catch (error) {
      toast.error(userErrorMessage(error, "OAuth revoke failed"));
    } finally {
      setBusy(null);
    }
  };

  const oauthSignIn = async () => {
    if (!selectedModel) return;
    setBusy("oauth");
    try {
      const granted = await chrome.permissions.request({ permissions: ["identity"] } as any);
      if (!granted) throw new Error("Identity permission was not granted.");
      const started = await broker.request("auth.oauth.start", { provider: selectedModel.provider });
      const callback = await chrome.identity.launchWebAuthFlow({ url: started.authorization_url, interactive: true });
      if (!callback) throw new Error("OAuth flow returned no callback.");
      await broker.request("auth.oauth.complete", { provider: selectedModel.provider, callback_url: callback });
      setAuthStatus(await broker.request("auth.status", { provider: selectedModel.provider }));
      toast.success("OAuth connected through the runtime");
    } catch (error) {
      toast.error(userErrorMessage(error, "OAuth sign-in failed"));
    } finally {
      setBusy(null);
    }
  };

  const requestTerminal = async () => {
    if (!store.selection || !store.host) return;
    setBusy("terminal-request");
    try {
      const request: TerminalRequest = await broker.request("terminal.request", {
        argv: TERMINAL_ARGV,
        cwd: store.host.default_cwd,
        env_keys: [],
        provenance: { kind: "user", surface: "vertical-slice" },
        timeout_seconds: 60,
        ...store.selection,
        thread_id: activeThreadId,
      });
      useWorkspaceStore.getState().setTerminalRequest(request);
      appendLog(`Approval requested for ${request.argv.join(" ")}`);
    } catch (error) {
      toast.error(userErrorMessage(error, "Terminal request failed"));
    } finally {
      setBusy(null);
    }
  };

  const decide = async (decision: "approved" | "declined") => {
    if (!store.terminalRequest) return;
    setBusy("approval");
    try {
      await broker.request("approval.decide", {
        request_id: store.terminalRequest.request_id,
        command_hash: store.terminalRequest.command_hash,
        decision,
      });
      appendLog(`Approval ${decision}`);
      if (decision === "approved") {
        const terminal = await broker.request("terminal.start", { request_id: store.terminalRequest.request_id });
        useWorkspaceStore.getState().setTerminal(terminal);
        appendLog(`Terminal started with process ${terminal.pid}`);
      } else {
        useWorkspaceStore.getState().setTerminalRequest(null);
      }
    } catch (error) {
      toast.error(userErrorMessage(error, "Approval failed"));
    } finally {
      setBusy(null);
    }
  };

  const stopTerminal = async () => {
    if (!store.terminal) return;
    setBusy("stop");
    try {
      const stop: StopReceipt = await broker.request("terminal.stop", { terminal_id: store.terminal.terminal_id });
      useWorkspaceStore.getState().setStop(stop);
      appendLog(`Stop verified. Process group alive: ${stop.process_group_alive}. Leader alive: ${stop.leader_alive}`);
      if (stop.process_group_alive || stop.leader_alive) toast.error("Process tree is still alive");
      else toast.success("Terminal stopped and process tree is gone");
    } catch (error) {
      toast.error(userErrorMessage(error, "Stop failed"));
    } finally {
      setBusy(null);
    }
  };

  const createBrowserTab = async () => {
    try {
      const tab = await createAuditedTab(broker);
      appendLog(`Created tab ${tab.id}`);
      await refreshTabs();
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not create tab"));
    }
  };

  const groupIncludedTabs = async () => {
    try {
      const groupIds = await groupAuditedTabs(broker, store.tabs);
      appendLog(`Grouped included tabs in ${groupIds.length} group${groupIds.length === 1 ? "" : "s"}`);
      toast.success("Included tabs grouped");
      await refreshTabs();
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not group tabs"));
    }
  };

  const closeBrowserTab = async (tab: BrowserTab) => {
    try {
      const result = await closeAuditedTab(broker, tab, `Close tab ${tab.tab_id}?`);
      if (result.declined) {
        appendLog(`Close declined for tab ${tab.tab_id}`);
        return;
      }
      appendLog(`Closed tab ${tab.tab_id}`);
      await refreshTabs();
    } catch (error) {
      toast.error(userErrorMessage(error, "Close failed"));
    }
  };

  const toggleScope = async (tab: BrowserTab) => {
    try {
      await useWorkspaceStore.getState().toggleScope(tab);
      appendLog(`${tab.in_scope ? "Removed" : "Added"} tab ${tab.tab_id} ${tab.in_scope ? "from" : "to"} scope`);
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not update tab scope"));
    }
  };

  const focus = async (tab: BrowserTab) => {
    try {
      await focusTab(tab);
      setBrowserActions((actions) => [...actions, { action: "focus", tab_id: tab.tab_id, window_id: tab.window_id, at: new Date().toISOString() }]);
      appendLog(`Focused tab ${tab.tab_id}`);
      await refreshTabs();
    } catch (error) {
      const message = userErrorMessage(error, "Focus failed");
      appendLog(`Focus failed: ${message}`);
      toast.error(message);
    }
  };

  const read = async (tab: BrowserTab) => {
    try {
      const result = await readTab(tab);
      setReadResult({ title: result.title, url: result.url });
      setBrowserActions((actions) => [...actions, { action: "read", ...result, sent_to_model: false, at: new Date().toISOString() }]);
      appendLog(`Read tab ${tab.tab_id}: ${result.title}`);
    } catch (error) {
      const message = userErrorMessage(error, "Read failed");
      appendLog(`Read failed: ${message}`);
      toast.error(message);
    }
  };

  const capture = async (tab: BrowserTab) => {
    appendLog(`Capture requested for tab ${tab.tab_id}`);
    useWorkspaceStore.getState().setDebuggerTabId(tab.tab_id);
    try {
      const dataUrl = await captureTab(tab);
      const hash = await sha256DataUrl(dataUrl);
      setScreenshot(dataUrl);
      setScreenshotHash(hash);
      setBrowserActions((actions) => [
        ...actions,
        { action: "screenshot", tab_id: tab.tab_id, window_id: tab.window_id, sha256: hash, sent_to_model: false, at: new Date().toISOString() },
      ]);
      appendLog(`Captured tab ${tab.tab_id} through the scoped debugger`);
      await refreshPermissions();
      await refreshTabs();
    } catch (error) {
      const message = userErrorMessage(error, "Screenshot failed");
      appendLog(`Screenshot failed: ${message}`);
      toast.error(message);
    } finally {
      useWorkspaceStore.getState().setDebuggerTabId(null);
    }
  };

  const handleBrowserRequest = useCallback(async (method: string, params: Record<string, unknown>): Promise<Record<string, unknown>> => {
    const scope = useWorkspaceStore.getState().scope;
    const fresh = await listTabsAndWindows(scope);
    useWorkspaceStore.getState().setTabs(fresh.tabs, fresh.windows);
    if (method === "tabs.list") return { tabs: fresh.tabs, windows: fresh.windows };
    if (useWorkspaceStore.getState().preferences.agent_browser_access === false) {
      throw new Error("Agent browser access is disabled in Settings.");
    }
    const tabId = Number(params.tab_id);
    const tab = fresh.tabs.find((item) => item.tab_id === tabId);
    if (!tab) throw new Error("The requested tab is not available.");
    if (!tab.in_scope) throw new Error("The requested tab is outside the approved scope.");
    if (method === "tab.focus") {
      await focusTab(tab);
      setBrowserActions((actions) => [...actions, { action: "focus", tab_id: tab.tab_id, window_id: tab.window_id, source: "broker", at: new Date().toISOString() }]);
      return { tab_id: tab.tab_id, window_id: tab.window_id, focused: true };
    }
    if (method === "tab.read") {
      const result = await readTab(tab);
      setReadResult({ title: result.title, url: result.url });
      setBrowserActions((actions) => [...actions, { action: "read", ...result, source: "broker", sent_to_model: false, at: new Date().toISOString() }]);
      return { ...result };
    }
    if (method === "tab.screenshot") {
      useWorkspaceStore.getState().setDebuggerTabId(tab.tab_id);
      try {
        const dataUrl = await captureTab(tab);
        const hash = await sha256DataUrl(dataUrl);
        setScreenshot(dataUrl);
        setScreenshotHash(hash);
        setBrowserActions((actions) => [...actions, { action: "screenshot", tab_id: tab.tab_id, window_id: tab.window_id, sha256: hash, source: "broker", sent_to_model: false, at: new Date().toISOString() }]);
        return { mime: "image/png", base64: dataUrl.split(",")[1] ?? "", sha256: hash };
      } finally {
        useWorkspaceStore.getState().setDebuggerTabId(null);
      }
    }
    throw new Error(`Unsupported browser method: ${method}`);
  }, []);

  useEffect(() => broker.setBrowserRequestHandler(handleBrowserRequest), [broker, handleBrowserRequest]);

  const installSkills = async () => {
    setSkillBusy(true);
    try {
      const result = await broker.request("skills.install");
      const linked = (result.targets ?? []).some((target: any) => target.status === "linked" || target.status === "current");
      setSkillsInstalled(linked);
      if (linked) toast.success("OpenBrowser skills installed or refreshed");
      else toast.error("No skill target was linked. Review the install receipt.");
    } catch (error) {
      toast.error(userErrorMessage(error, "Skill installation failed"));
    } finally {
      setSkillBusy(false);
    }
  };

  const dismissOnboarding = async () => {
    setOnboardingDismissed(true);
    await chrome.storage.local.set({ "openbrowser.onboardingDismissed": true });
  };

  const buildReceipt = async () => {
    setBusy("receipt");
    try {
      const brokerReceipt = await broker.request("receipt.get");
      const state = useWorkspaceStore.getState();
      const receipt: LocalReceipt = {
        generated_at: new Date().toISOString(),
        broker: brokerReceipt,
        selection: state.selection,
        terminal_request: state.terminalRequest,
        stop: state.stop,
        browser_actions: browserActions,
        data_flow: { sent_to_model: false, notice: DATA_FLOW_NOTICE },
      };
      const serialized = JSON.stringify(receipt, null, 2);
      useWorkspaceStore.getState().setReceipt(receipt);
      setReceiptHash(await sha256(serialized));
      appendLog("Receipt generated");
    } catch (error) {
      toast.error(userErrorMessage(error, "Receipt failed"));
    } finally {
      setBusy(null);
    }
  };

  const dismissStar = async () => {
    useWorkspaceStore.getState().setStarDismissed(true);
    await chrome.storage.local.set({ "openbrowser.starPromptDismissed": true });
  };

  const openSidePanel = () => {
    void openSidePanelForWindow(windowId).catch((error) => {
      const message = userErrorMessage(error, "Could not open the side panel");
      appendLog(`Side panel failed: ${message}`);
      toast.error(message);
    });
  };

  const flushTabAudits = async () => {
    try {
      const result = await flushPendingTabAudits(broker);
      useWorkspaceStore.getState().setPendingTabAuditCount(result.pending);
      if (result.flushed > 0) {
        const message = `Flushed ${result.flushed} pending tab audit${result.flushed === 1 ? "" : "s"}`;
        appendLog(message);
        toast.success(message);
      } else if (result.pending > 0) {
        toast.error("Tab audit rows are still pending; check the broker connection.");
      } else {
        toast.success("No tab audits are pending");
      }
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not flush tab audits"));
    }
  };

  const commandActions: CommandAction[] = [
    { id: "connect", label: "Connect to local runtime", run: connect, disabled: store.status === "connected" },
    { id: "request-terminal", label: "Request terminal approval", shortcut: "Alt+N", run: requestTerminal, disabled: store.status !== "connected" },
    { id: "stop", label: "Stop active terminal", shortcut: "Alt+S", run: stopTerminal, disabled: !store.terminal },
    { id: "tabs", label: "Refresh tabs and windows", shortcut: "Alt+T", run: refreshTabs },
    { id: "flush-tab-audits", label: "Flush pending tab audits", run: flushTabAudits, disabled: store.pendingTabAuditCount === 0 },
    { id: "receipt", label: "Build run receipt", run: buildReceipt, disabled: store.status !== "connected" },
    { id: "side-panel", label: "Open side panel", run: openSidePanel },
    { id: "theme", label: theme === "dark" ? "Switch to light theme" : "Switch to dark theme", run: () => setTheme(theme === "dark" ? "light" : "dark") },
  ];

  useEffect(() => {
    if (embedded) return;
    const listener = (event: KeyboardEvent) => {
      if (!event.altKey) return;
      if (event.key.toLowerCase() === "n") {
        event.preventDefault();
        void requestTerminal();
      }
      if (event.key.toLowerCase() === "s") {
        event.preventDefault();
        void stopTerminal();
      }
      if (event.key.toLowerCase() === "t") {
        event.preventDefault();
        void refreshTabs();
      }
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  });

  const connected = store.status === "connected";
  const loading = restoring || internalRestoring || store.status === "connecting" || store.status === "reconnecting";
  const showRun = connected || Boolean(store.terminalRequest || store.terminal || store.stop);
  const showReceipt = Boolean(store.stop || store.receipt);

  return (
    <div className={`app-shell ${surface}${embedded ? " embedded" : ""} data-surface={surface}`}>
      {embedded ? null : <Toaster position="top-left" offset={{ top: 76, left: 16 }} mobileOffset={{ top: 76, left: 12, right: 12 }} richColors closeButton />}
      {embedded ? null : <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} actions={commandActions} />}
      {embedded ? null : (
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true"><Activity size={15} strokeWidth={1.75} /></span>
          <div>
            <p className="brand-name">OpenBrowser</p>
          </div>
        </div>
        <div className="topbar-actions">
          <span data-testid="connection-status" data-status={store.status}>
            <StatusPill status={store.status} />
          </span>
          <Button variant="ghost" size="icon" aria-label="Toggle theme" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
            {theme === "dark" ? <SunIcon /> : <MoonIcon />}
          </Button>
          <Button className="topbar-command" variant="ghost" size="sm" onClick={() => setPaletteOpen(true)}>
            Commands <kbd>Ctrl K</kbd>
          </Button>
          <Button data-testid="open-side-panel" variant="secondary" size="icon" aria-label="Open side panel" title="Open side panel" onClick={openSidePanel}>
            <PanelRight size={15} aria-hidden="true" />
          </Button>
        </div>
      </header>
      )}

      {!store.starDismissed ? <StarPrompt broker={broker} onDismiss={dismissStar} /> : null}

      <main className="workspace-main">
        <h1 className="sr-only">Workspace</h1>

        {!onboardingDismissed ? (
          <SetupChecklist
            connected={connected}
            providerReady={Boolean(selectedModel && (selectedModel.provider === "none" || isNativeAuth || authStatus?.oauth?.authenticated || authStatus?.api_key?.authenticated))}
            selection={store.selection}
            skillsInstalled={skillsInstalled}
            busy={skillBusy}
            onInstallSkills={() => void installSkills()}
            onDismiss={() => void dismissOnboarding()}
          />
        ) : null}

        <div className="grid">
          <div className="column">
            <Card>
              <CardHeader title="Runtime connection" />
              <div className="form-grid">
                <Field label="Runtime URL" htmlFor="broker-url" help="Loopback ws:// connection only. Remote wss:// connections are not enabled in this build.">
                  <Input data-testid="broker-url" id="broker-url" value={brokerUrl} onChange={(event) => { brokerUrlDirty.current = true; setBrokerUrl(event.target.value); }} autoComplete="off" spellCheck={false} />
                </Field>
                <Field label="Pairing code" htmlFor="pairing-code" help="Read the pairing code printed by the runtime. It expires after 15 minutes and is not saved in local storage.">
                  <Input data-testid="pairing-code" id="pairing-code" type="password" value={pairingCode} onChange={(event) => setPairingCode(event.target.value)} autoComplete="off" />
                </Field>
              </div>
              <div className="button-row">
                <Button data-testid="connect-button" variant={connected ? "secondary" : "primary"} loading={busy === "connect"} onClick={connect} disabled={!pairingCode || connected}>
                  Connect
                </Button>
                <Button data-testid="auto-connect-button" variant="secondary" loading={busy === "autoconnect"} onClick={autoConnectNow} disabled={connected}>
                  Auto-connect
                </Button>
                <Button variant="secondary" onClick={disconnect} disabled={store.status === "disconnected"}>
                  Disconnect
                </Button>
              </div>
              {!connected && typeof chrome !== "undefined" && chrome.runtime?.id ? (
                <p className="status-detail" data-testid="native-host-setup-hint">
                  Zero-click auto-connect uses native host <code>com.openbrowser.broker</code>. Register once with:{" "}
                  <code>python -m openbrowser.broker --install-native-host --extension-id {chrome.runtime.id}</code>
                </p>
              ) : null}
              {store.statusDetail ? <p className="status-detail">{store.statusDetail}</p> : null}
            </Card>

            {store.capabilities && store.selection ? (
              <Card>
                <CardHeader title="Execution policy" />
                <div className="form-grid">
                  <Field label="Harness" htmlFor="harness">
                    <Select data-testid="harness-select" id="harness" value={store.selection.harness_id} onChange={(event) => void selectHarness(event.target.value)}>
                      {store.capabilities.harnesses.map((harness) => <option key={harness.id} value={harness.id}>{harness.name}</option>)}
                    </Select>
                  </Field>
                  {availableProfiles.length > 0 ? (
                    <Field
                      label="Profile"
                      htmlFor="profile"
                      help={
                        selectedProfile?.env_key
                          ? `${selectedProfile.env_key}: ${selectedProfile.env_key_detected ? "detected in shell/OS env" : "not detected in shell/OS env"}`
                          : selectedProfile?.source ?? undefined
                      }
                    >
                      <Select data-testid="profile-select" id="profile" value={selectedProfile?.id ?? store.selection.profile_id ?? "default"} onChange={(event) => void selectProfile(event.target.value)}>
                        {availableProfiles.map((profile) => <option key={profile.id} value={profile.id}>{profile.name}</option>)}
                      </Select>
                    </Field>
                  ) : null}
                  <Field label="Model" htmlFor="model">
                    <Select data-testid="model-select" id="model" value={store.selection.model_id} onChange={(event) => void selectModel(event.target.value)}>
                      {profileModels.map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}
                    </Select>
                  </Field>
                  <Field label="Effort" htmlFor="effort">
                    <Select data-testid="effort-select" id="effort" value={store.selection.effort_id} onChange={(event) => void updateSelection({ effort_id: event.target.value })}>
                      {selectedModel?.efforts.map((effort) => <option key={effort.id} value={effort.id}>{effort.name}</option>)}
                    </Select>
                  </Field>
                  <Field label="Permission mode" htmlFor="permission">
                    <Select data-testid="permission-select" id="permission" value={store.selection.permission_mode} onChange={(event) => void updateSelection({ permission_mode: event.target.value })}>
                      {selectedHarness?.permission_modes.map((mode) => <option key={mode.id} value={mode.id}>{mode.name}</option>)}
                    </Select>
                  </Field>
                  <div className="auth-panel">
                    {isNativeAuth && provider?.auth.native?.supported ? (
                      <div className="native-auth" data-testid="native-harness-auth">
                        <ShieldCheck size={16} aria-hidden="true" />
                        <div>
                          <p>Uses the local {selectedHarness?.name} sign-in</p>
                          <p className="muted">{provider.auth.native.description}</p>
                        </div>
                      </div>
                    ) : null}
                    {!isNativeAuth ? <div className="auth-tabs" role="tablist" aria-label="Authentication method">
                      <button data-testid="auth-oauth" role="tab" aria-selected={authMode === "oauth"} className={authMode === "oauth" ? "active" : ""} onClick={() => setAuthMode("oauth")}>OAuth subscription</button>
                      <button data-testid="auth-api-key" role="tab" aria-selected={authMode === "api_key"} className={authMode === "api_key" ? "active" : ""} onClick={() => setAuthMode("api_key")}>API key</button>
                    </div> : null}
                    {!isNativeAuth && selectedModel?.provider === "none" ? <p className="muted">This harness does not require provider authentication.</p> : null}
                    {!isNativeAuth && provider && provider.id !== "none" && authMode === "oauth" ? (
                      <div className="auth-body">
                        {!provider.auth.oauth.configured ? <p className="muted">Configure OAuth client metadata in the runtime provider file.</p> : null}
                        <div className="button-row">
                          <Button data-testid="oauth-signin" variant="secondary" onClick={oauthSignIn} loading={busy === "oauth"} disabled={!provider.auth.oauth.configured} title="The runtime uses Authorization Code with PKCE and performs the token exchange without a client secret.">
                            Sign in with OAuth
                          </Button>
                          {authStatus?.oauth?.authenticated ? (
                            <Button data-testid="revoke-oauth" variant="danger" onClick={revokeOAuth} loading={busy === "oauth-revoke"}>Revoke OAuth</Button>
                          ) : null}
                        </div>
                      </div>
                    ) : null}
                    {!isNativeAuth && provider && provider.id !== "none" && authMode === "api_key" ? (
                      <div className="auth-body">
                        <Field label="Provider API key" htmlFor="api-key" help="The key is sent only to the runtime for validation and OS keychain storage. It is cleared from this field immediately.">
                          <Input data-testid="api-key-input" id="api-key" type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} autoComplete="off" />
                        </Field>
                        <div className="button-row">
                          <Button data-testid="validate-api-key" variant="secondary" onClick={validateApiKey} loading={busy === "api-key"} disabled={!apiKey}>
                            Validate and store key
                          </Button>
                          {(authStatus?.api_key?.stored ?? (authStatus?.api_key?.authenticated && authStatus?.api_key?.method !== "env")) ? (
                            <Button data-testid="clear-api-key" variant="danger" onClick={clearApiKey} loading={busy === "api-key-clear"}>Clear stored key</Button>
                          ) : null}
                        </div>
                      </div>
                    ) : null}
                    {!isNativeAuth && authStatus ? (
                      <InlineMeta className="auth-status">
                        <span role="status">OAuth: {authStatus.oauth?.authenticated ? "connected" : "not connected"}</span>
                        <span>
                          API key:{" "}
                          {(authStatus.api_key?.stored ?? (authStatus.api_key?.authenticated && authStatus.api_key?.method !== "env"))
                            ? "stored"
                            : "not stored"}
                        </span>
                        {authStatus.api_key?.env_detected && authStatus.api_key?.env_var ? (
                          <span data-testid="auth-env-detected">
                            Shell env: {authStatus.api_key.env_var} ({authStatus.api_key.env_source ?? authStatus.api_key.source ?? "shell"})
                          </span>
                        ) : null}
                      </InlineMeta>
                    ) : null}
                  </div>
                </div>
              </Card>
            ) : null}

            {showRun ? (
              <Card>
                <CardHeader title="Terminal approval" />
                <div className="command-preview">
                  <code>{TERMINAL_ARGV.join(" ")}</code>
                  <dl>
                    <div><dt>Working directory</dt><dd>{store.host?.default_cwd ?? "Connect to resolve"}</dd></div>
                    <div><dt>Environment</dt><dd>PATH, TERM=xterm-256color, NO_COLOR=1. No provider secrets.</dd></div>
                    <div><dt>Provenance</dt><dd>User request</dd></div>
                    <div><dt>Mode</dt><dd>{store.selection?.permission_mode ?? "not selected"}</dd></div>
                  </dl>
                </div>
                {!store.stop && !store.terminal && !store.terminalRequest ? (
                  <Button data-testid="request-terminal" variant="primary" onClick={requestTerminal} loading={busy === "terminal-request"} disabled={!connected || !store.selection}>
                    Request approval
                  </Button>
                ) : null}
                {store.terminalRequest && !store.terminal && !store.stop ? (
                  <div className="approval-card" role="group" aria-label="Terminal approval">
                    <div className="approval-request">
                      <p>Approval required</p>
                      <code>{store.terminalRequest.command_hash}</code>
                    </div>
                    <div className="button-row">
                      <Button data-testid="approve-terminal" variant="primary" onClick={() => decide("approved")} loading={busy === "approval"}>
                        Approve and run
                      </Button>
                      <Button variant="danger" onClick={() => decide("declined")}>
                        Decline
                      </Button>
                    </div>
                  </div>
                ) : null}
                <div className="terminal-output" aria-live="polite" aria-label="Terminal output">
                  <div className="terminal-toolbar">
                    <span>Output</span>
                    <span>{store.terminal ? `Process ${store.terminal.pid}` : "Idle"}</span>
                  </div>
                  <pre data-testid="terminal-output">{store.output || "No output yet."}</pre>
                </div>
                {store.terminal && !store.stop ? (
                  <div className="button-row">
                    <Button data-testid="stop-terminal" variant="danger" onClick={stopTerminal} loading={busy === "stop"}>
                      Stop run
                    </Button>
                  </div>
                ) : null}
                {store.stop ? (
                  <div className={`proof ${store.stop.process_group_alive || store.stop.leader_alive ? "proof-fail" : "proof-pass"}`} role="status">
                    <p>Exit code {String(store.stop.exit_code)}</p>
                    <p>process group alive: {String(store.stop.process_group_alive)}</p>
                    <p>leader alive: {String(store.stop.leader_alive)}</p>
                    <p>escaped processes alive: {String(store.stop.escaped_processes_alive ?? false)}</p>
                    <p>owned process group: {store.stop.ownership ?? "unknown"}</p>
                    {store.stop.audit_error ? <p>Audit: {store.stop.audit_error}</p> : null}
                    <InlineMeta>
                      <span>PGID {store.stop.pgid}</span>
                      <span>Peak RSS {store.stop.peak_rss_bytes} bytes</span>
                    </InlineMeta>
                  </div>
                ) : null}
              </Card>
            ) : null}
          </div>

          <div className="column">
            <Card>
              <CardHeader
                title="Tabs and windows"
                action={<div className="button-row"><Button data-testid="create-tab" variant="secondary" size="sm" onClick={createBrowserTab}>New tab</Button><Button data-testid="group-tabs" variant="secondary" size="sm" onClick={() => void groupIncludedTabs()}>Group included</Button><Button data-testid="refresh-tabs" variant="secondary" size="sm" onClick={refreshTabs}>Refresh tabs</Button></div>}
              />
              <div className="permission-summary">
                <span className="sr-only" data-testid="tab-list-total" data-count={store.tabs.length}>{store.tabs.length} tabs</span>
                {cdpAttached !== null ? <Badge tone="warning">Debugger attached to tab {cdpAttached}</Badge> : null}
                {store.pendingTabAuditCount > 0 ? (
                  <span className="badge badge-warning" data-testid="tab-audit-pending">
                    {store.pendingTabAuditCount} tab audit{store.pendingTabAuditCount === 1 ? "" : "s"} pending
                  </span>
                ) : null}
                <span title={permissions.permissions.join(", ")}>Chrome permissions: {permissions.permissions.join(", ") || "none"}</span>
              </div>
              {loading && store.tabs.length === 0 ? (
                <Skeleton rows={4} label="Loading tabs" />
              ) : store.tabs.length === 0 ? (
                <EmptyState title="No tabs loaded" />
              ) : (
                <>
                <div className="tab-list" role="list">
                  {store.tabs.slice(0, tabLimit).map((tab) => (
                    <div className="tab-row" role="listitem" key={tab.tab_id} data-testid={`tab-row-${tab.tab_id}`}>
                      <div className="tab-main">
                        <p className="tab-title">{tab.title}</p>
                        <p className="tab-url">{tab.url || "No URL available"}</p>
                        <InlineMeta className="tab-meta">
                          <span>Tab {tab.tab_id}</span>
                          <span>Window {tab.window_id}</span>
                          {tab.active ? <span>Active</span> : null}
                        </InlineMeta>
                      </div>
                      <div className="tab-actions">
                        <Button data-testid={`scope-${tab.tab_id}`} variant="secondary" size="sm" onClick={() => void toggleScope(tab)}>
                          {tab.in_scope ? "Exclude" : "Include"}
                        </Button>
                        <Button data-testid={`focus-${tab.tab_id}`} variant="ghost" size="sm" onClick={() => focus(tab)} disabled={!tab.in_scope}>Focus</Button>
                        <Button data-testid={`read-${tab.tab_id}`} variant="ghost" size="sm" onClick={() => read(tab)} disabled={!tab.in_scope}>Read</Button>
                        <Button data-testid={`capture-${tab.tab_id}`} variant="ghost" size="sm" onClick={() => capture(tab)} disabled={!tab.in_scope}>Capture</Button>
                        <Button data-testid={`close-${tab.tab_id}`} variant="ghost" size="sm" onClick={() => closeBrowserTab(tab)} disabled={!tab.in_scope || tab.url.startsWith("chrome-extension://")}>Close</Button>
                      </div>
                    </div>
                  ))}
                </div>
                {tabLimit < store.tabs.length ? <ShowMore onClick={() => setTabLimit((value) => value + 8)} /> : null}
                </>
              )}
              {readResult ? (
                <div className="read-result" data-testid="tab-read-result">
                  <p>{readResult.title}</p>
                  <p className="tab-url">{readResult.url}</p>
                </div>
              ) : null}
              {screenshot ? (
                <figure className="screenshot">
                  <img src={screenshot} data-sha256={screenshotHash ?? ""} alt="Authorized tab screenshot" />
                  <figcaption>SHA-256 {screenshotHash}</figcaption>
                </figure>
              ) : null}
              <p className="data-flow"><ShieldCheck size={16} aria-hidden="true" /> {DATA_FLOW_NOTICE}</p>
            </Card>

            {showReceipt ? (
              <Card>
                <CardHeader title="Receipt" />
                <Button data-testid="build-receipt" variant="primary" onClick={buildReceipt} loading={busy === "receipt"} disabled={!connected}>
                  Build receipt
                </Button>
                {store.receipt ? (
                  <div className="receipt" data-testid="receipt">
                    <div className="receipt-head">
                      <span className="status-text status-success">Receipt ready</span>
                      <span>SHA-256 {receiptHash}</span>
                    </div>
                    <pre data-testid="receipt-json">{JSON.stringify(store.receipt, null, 2)}</pre>
                  </div>
                ) : null}
              </Card>
            ) : null}

            {store.log.length ? (
              <Card>
                <CardHeader title="Run log" />
                <div className="log" role="log" aria-live="polite">
                  {store.log.slice(-logLimit).map((line, index) => <p key={`${index}-${line}`}>{line}</p>)}
                </div>
                {logLimit < store.log.length ? <ShowMore onClick={() => setLogLimit((value) => value + 50)} /> : null}
              </Card>
            ) : null}
          </div>
        </div>
      </main>

      {embedded ? null : (
      <footer className="statusbar" aria-label="Workspace status">
        <span>Host: {store.host?.name ?? "none"}</span>
        <span>Run: {store.terminal ? (store.stop ? "stopped" : "running") : "idle"}</span>
        <Button variant="ghost" size="sm" onClick={stopTerminal} disabled={!store.terminal}>Stop</Button>
        <Button variant="ghost" size="sm" onClick={() => void broker.resume()} disabled={store.status === "connected" || store.status === "disconnected"}>Reconnect</Button>
      </footer>
      )}
    </div>
  );
}

function SunIcon() {
  return <Sun size={16} aria-hidden="true" />;
}

function MoonIcon() {
  return <Moon size={16} aria-hidden="true" />;
}
