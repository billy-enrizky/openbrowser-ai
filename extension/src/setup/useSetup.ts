import { useCallback, useEffect, useRef, useState } from "react";
import { FORBIDDEN_MESSAGE, RUNTIME_FORBIDDEN, RUNTIME_NOT_INSTALLED } from "../lib/native-host";
import { PICK_FOLDER_TIMEOUT_MS, userErrorMessage, type BrokerClient } from "../lib/protocol";
import type {
  AgentAccountSaveInput,
  AgentAccountSaveResult,
  AgentInstallProgress,
  AgentSignInProgress,
  Project,
  SetupAccountKind,
  SetupAgent,
  SetupNext,
  SetupStatus,
} from "../lib/workspace-types";
import { currentStep, normalizeSetupMemory, SETUP_MEMORY_KEY, emptySetupMemory, type SetupMemory, type SetupStep } from "./steps";

export interface SetupProgress {
  state: AgentInstallProgress["state"];
  error: string | null;
}

export interface SetupSignInState {
  agent_id: string;
  state: AgentSignInProgress["state"] | "starting";
  url: string | null;
  error: string | null;
}

export const SETUP_UNAVAILABLE = "OpenBrowser could not start.";

function normalizeNext(value: unknown): SetupNext {
  if (value === "agents" || value === "sign_in" || value === "project") return value;
  return null;
}

function normalizeAccountKind(value: unknown): SetupAccountKind | null {
  return value === "api_key" || value === "bedrock" || value === "vertex" || value === "azure" || value === "litellm"
    ? value
    : null;
}

function normalizeAgent(value: unknown): SetupAgent | null {
  if (!value || typeof value !== "object") return null;
  const source = value as Record<string, unknown>;
  const id = typeof source.id === "string" ? source.id : "";
  if (!id) return null;
  return {
    id,
    name: typeof source.name === "string" && source.name ? source.name : id,
    installed: source.installed === true,
    version: typeof source.version === "string" && source.version ? source.version : null,
    ready: source.ready === true,
    method: typeof source.method === "string" && source.method ? source.method : null,
    accounts: Array.isArray(source.accounts)
      ? source.accounts.map(normalizeAccountKind).filter((item): item is SetupAccountKind => item !== null)
      : [],
    install: typeof source.install === "string" ? source.install : "",
    sign_in: typeof source.sign_in === "string" ? source.sign_in : "",
  };
}

export function normalizeSetupStatus(value: unknown): SetupStatus {
  const source = value && typeof value === "object" ? (value as Record<string, unknown>) : {};
  const agents = Array.isArray(source.agents)
    ? source.agents.map(normalizeAgent).filter((item): item is SetupAgent => item !== null)
    : [];
  return {
    agents,
    git: source.git === true,
    project: source.project === true,
    next: normalizeNext(source.next),
  };
}

function normalizeInstallState(value: unknown): AgentInstallProgress["state"] {
  if (value === "downloading" || value === "installing" || value === "done" || value === "failed") return value;
  return "installing";
}

function normalizeSignInState(value: unknown): AgentSignInProgress["state"] {
  if (value === "waiting" || value === "done" || value === "failed" || value === "cancelled") return value;
  return "waiting";
}

async function readSetupMemory(): Promise<SetupMemory> {
  const area = (globalThis as { chrome?: typeof chrome }).chrome?.storage?.local;
  if (!area?.get) return emptySetupMemory();
  try {
    const stored = await area.get(SETUP_MEMORY_KEY);
    return normalizeSetupMemory(stored?.[SETUP_MEMORY_KEY]);
  } catch {
    return emptySetupMemory();
  }
}

async function writeSetupMemory(memory: SetupMemory): Promise<void> {
  const area = (globalThis as { chrome?: typeof chrome }).chrome?.storage?.local;
  if (!area?.set) return;
  try {
    await area.set({ [SETUP_MEMORY_KEY]: memory });
  } catch {
    // The in-memory state still works for this page.
  }
}

export interface UseSetupResult {
  step: SetupStep;
  agents: SetupAgent[];
  status: SetupStatus | null;
  error: string | null;
  later: boolean;
  tourSeen: boolean;
  loading: boolean;
  progress: Record<string, SetupProgress>;
  signInState: SetupSignInState | null;
  start: () => Promise<void>;
  install: (agentIds: string | string[]) => Promise<void>;
  signIn: (agentId: string) => Promise<void>;
  cancelSignIn: (agentId: string) => Promise<void>;
  saveAccount: (input: AgentAccountSaveInput) => Promise<AgentAccountSaveResult[]>;
  createProject: (name: string) => Promise<Project | null>;
  chooseFolder: () => Promise<Project | null>;
  finishLater: () => Promise<void>;
  resume: () => Promise<void>;
  finish: () => Promise<void>;
  refresh: () => Promise<SetupStatus | null>;
  probe: () => Promise<void>;
  /** Loads the agents for the settings window, also after the first setup is finished. */
  showAgents: () => Promise<SetupStatus | null>;
  clearAccount: (agentId: string) => Promise<void>;
  markTourSeen: () => Promise<void>;
}

export function useSetup(broker: BrokerClient): UseSetupResult {
  const [memory, setMemory] = useState<SetupMemory>(emptySetupMemory);
  const memoryRef = useRef<SetupMemory>(emptySetupMemory());
  const [step, setStep] = useState<SetupStep>("start");
  const [agents, setAgents] = useState<SetupAgent[]>([]);
  const [status, setStatus] = useState<SetupStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<Record<string, SetupProgress>>({});
  const [signInState, setSignInState] = useState<SetupSignInState | null>(null);
  const [connected, setConnected] = useState(broker.status === "connected");
  const [loading, setLoading] = useState(true);
  const mounted = useRef(true);
  const pendingInstalls = useRef<Set<string>>(new Set());
  const probing = useRef(false);
  const agentsShown = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const saveMemory = useCallback(async (patch: Partial<SetupMemory>): Promise<SetupMemory> => {
    const next = { ...memoryRef.current, ...patch };
    memoryRef.current = next;
    setMemory(next);
    await writeSetupMemory(next);
    return next;
  }, []);

  const applyStatus = useCallback((nextStatus: SetupStatus) => {
    setStatus(nextStatus);
    setAgents(nextStatus.agents);
    setConnected(true);
    const nextStep = currentStep({
      connected: true,
      missing: false,
      next: nextStatus.next,
      stored: memoryRef.current,
    });
    setStep(nextStep);
  }, []);

  const refreshStatus = useCallback(async (): Promise<SetupStatus | null> => {
    if (memoryRef.current.finished && !agentsShown.current) {
      setStep("done");
      return null;
    }
    if (broker.status !== "connected") return null;
    try {
      const result = await broker.request("setup.status");
      const nextStatus = normalizeSetupStatus(result);
      if (!mounted.current) return nextStatus;
      applyStatus(nextStatus);
      return nextStatus;
    } catch (caught) {
      if (mounted.current && broker.status === "connected") {
        setError(userErrorMessage(caught, "Could not check setup."));
      }
      return null;
    }
  }, [applyStatus, broker]);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const stored = await readSetupMemory();
      if (cancelled) return;
      memoryRef.current = stored;
      setMemory(stored);
      const isConnected = broker.status === "connected";
      setConnected(isConnected);
      if (isConnected) {
        if (memoryRef.current.finished) setStep("done");
        else await refreshStatus();
        if (cancelled) return;
      } else {
        setStep(currentStep({ connected: false, missing: true, next: null, stored }));
      }
      setLoading(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [broker, refreshStatus]);

  useEffect(() => {
    return broker.onStatus((next) => {
      const isConnected = next === "connected";
      setConnected(isConnected);
      if (isConnected) void refreshStatus();
    });
  }, [broker, refreshStatus]);

  const probe = useCallback(async () => {
    if (probing.current) return;
    probing.current = true;
    try {
      const result = await broker.autoConnect();
      if (!mounted.current) return;
      if (result.connected) {
        setConnected(true);
        setError(null);
        await refreshStatus();
      } else if (result.code === RUNTIME_NOT_INSTALLED) {
        setError((current) => (current === SETUP_UNAVAILABLE ? null : current));
      } else if (result.code === RUNTIME_FORBIDDEN) {
        setError(result.reason || FORBIDDEN_MESSAGE);
      } else {
        setError(SETUP_UNAVAILABLE);
      }
    } catch {
      if (mounted.current) setError(SETUP_UNAVAILABLE);
    } finally {
      probing.current = false;
    }
  }, [broker, refreshStatus]);

  useEffect(() => {
    let timer: ReturnType<typeof setInterval> | null = null;

    const startTimer = () => {
      if (typeof document !== "undefined" && document.visibilityState !== "visible") return;
      if (timer !== null) return;
      timer = setInterval(() => {
        void probe();
      }, 2000);
    };
    const stopTimer = () => {
      if (timer === null) return;
      clearInterval(timer);
      timer = null;
    };
    const onVisibility = () => {
      if (typeof document !== "undefined" && document.visibilityState === "visible") startTimer();
      else stopTimer();
    };

    if (step === "install" && !connected) {
      startTimer();
      document.addEventListener("visibilitychange", onVisibility);
    }
    return () => {
      stopTimer();
      if (typeof document !== "undefined") document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [connected, probe, step]);

  useEffect(() => {
    return broker.onEvent(async (event) => {
      if (event.event === "agent.install.progress") {
        const agentId = String(event.payload.agent_id ?? "");
        if (!agentId) return;
        const state = normalizeInstallState(event.payload.state);
        const message = typeof event.payload.error === "string" && event.payload.error ? event.payload.error : null;
        setProgress((current) => ({ ...current, [agentId]: { state, error: message } }));
        if (state === "done" || state === "failed") {
          if (state === "done") {
            setAgents((current) => current.map((agent) => (agent.id === agentId ? { ...agent, installed: true } : agent)));
          } else if (message) {
            setError(message);
          }
          pendingInstalls.current.delete(agentId);
          if (pendingInstalls.current.size === 0) await refreshStatus();
        }
        return;
      }
      if (event.event === "agent.sign_in.progress") {
        const agentId = String(event.payload.agent_id ?? "");
        if (!agentId) return;
        const state = normalizeSignInState(event.payload.state);
        const url = typeof event.payload.url === "string" && event.payload.url ? event.payload.url : null;
        const message = typeof event.payload.error === "string" && event.payload.error ? event.payload.error : null;
        setSignInState({ agent_id: agentId, state, url, error: message });
        if (state === "done") await refreshStatus();
        else if (state === "failed" && message) setError(message);
        return;
      }
      if (event.event === "agent.account.saved" || event.event === "agent.account.cleared") {
        await refreshStatus();
      }
    });
  }, [broker, refreshStatus]);

  const start = useCallback(async () => {
    const next = await saveMemory({ started: true });
    setError(null);
    if (broker.status === "connected") {
      setConnected(true);
      await refreshStatus();
    } else {
      setConnected(false);
      setStep(currentStep({ connected: false, missing: true, next: null, stored: next }));
    }
  }, [broker, refreshStatus, saveMemory]);

  const install = useCallback(
    async (agentIds: string | string[]) => {
      const list = Array.isArray(agentIds) ? agentIds : [agentIds];
      const unique = [...new Set(list)].filter((id) => id && !agents.some((agent) => agent.id === id && agent.installed));
      if (unique.length === 0) return;
      setError(null);
      for (const agentId of unique) pendingInstalls.current.add(agentId);
      setProgress((current) => {
        const next = { ...current };
        for (const agentId of unique) next[agentId] = { state: "downloading", error: null };
        return next;
      });
      await Promise.all(
        unique.map(async (agentId) => {
          try {
            await broker.request("agent.install", { agent_id: agentId });
          } catch (caught) {
            pendingInstalls.current.delete(agentId);
            const message = userErrorMessage(caught, `Could not install ${agentId}.`);
            setProgress((current) => ({ ...current, [agentId]: { state: "failed", error: message } }));
            setError(message);
          }
        }),
      );
    },
    [agents, broker],
  );

  const signIn = useCallback(
    async (agentId: string) => {
      setError(null);
      setSignInState({ agent_id: agentId, state: "starting", url: null, error: null });
      try {
        await broker.request("agent.sign_in", { agent_id: agentId });
      } catch (caught) {
        const message = userErrorMessage(caught, `Could not sign in to ${agentId}.`);
        setSignInState({ agent_id: agentId, state: "failed", url: null, error: message });
        setError(message);
      }
    },
    [broker],
  );

  const cancelSignIn = useCallback(
    async (agentId: string) => {
      try {
        await broker.request("agent.sign_in.cancel", { agent_id: agentId });
      } catch (caught) {
        setError(userErrorMessage(caught, "Could not cancel the sign-in."));
      }
    },
    [broker],
  );

  const saveAccount = useCallback(
    async (input: AgentAccountSaveInput): Promise<AgentAccountSaveResult[]> => {
      try {
        const response = await broker.request("agent.account.save", input);
        const results: AgentAccountSaveResult[] = Array.isArray(response?.results)
          ? response.results.map((item: Record<string, unknown>) => ({
              agent_id: typeof item.agent_id === "string" ? item.agent_id : "",
              ok: item.ok === true,
              ...(typeof item.error === "string" && item.error ? { error: item.error } : {}),
              ...(Array.isArray(item.models)
                ? { models: item.models.filter((model): model is string => typeof model === "string") }
                : {}),
            }))
          : [];
        if (results.some((result) => result.ok)) await refreshStatus();
        const failure = results.find((result) => !result.ok && result.error);
        if (failure && !results.some((result) => result.ok)) {
          setError(failure.error ?? null);
        } else {
          setError(null);
        }
        return results;
      } catch (caught) {
        setError(userErrorMessage(caught, "Could not save the account."));
        return [];
      }
    },
    [broker, refreshStatus],
  );

  const showAgents = useCallback(() => {
    agentsShown.current = true;
    setError(null);
    return refreshStatus();
  }, [refreshStatus]);

  const clearAccount = useCallback(
    async (agentId: string) => {
      try {
        await broker.request("agent.account.clear", { agent_id: agentId });
        await refreshStatus();
      } catch (caught) {
        setError(userErrorMessage(caught, "Could not remove the account."));
      }
    },
    [broker, refreshStatus],
  );

  const createProject = useCallback(
    async (name: string): Promise<Project | null> => {
      const clean = name.trim();
      if (!clean) {
        setError("Enter a project name.");
        return null;
      }
      try {
        const response = await broker.request("project.add_source.commit", {
          source_kind: "new_project",
          target: clean,
          name: clean,
          confirmed: true,
        });
        await refreshStatus();
        setError(null);
        return (response?.project as Project | undefined) ?? null;
      } catch (caught) {
        setError(userErrorMessage(caught, "Could not create the project."));
        return null;
      }
    },
    [broker, refreshStatus],
  );

  const chooseFolder = useCallback(async (): Promise<Project | null> => {
    try {
      const picked = await broker.request(
        "project.pick_folder",
        { prompt: "Choose a project folder" },
        PICK_FOLDER_TIMEOUT_MS,
      );
      if (!picked || picked.cancelled || !picked.path) return null;
      const response = await broker.request("project.add_source.commit", {
        source_kind: "local_folder",
        target: String(picked.path),
        ...(typeof picked.name === "string" ? { name: picked.name } : {}),
        confirmed: true,
      });
      await refreshStatus();
      setError(null);
      return (response?.project as Project | undefined) ?? null;
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not open the folder chooser."));
      return null;
    }
  }, [broker, refreshStatus]);

  const finishLater = useCallback(async () => {
    await saveMemory({ later: true });
  }, [saveMemory]);

  const resume = useCallback(async () => {
    await saveMemory({ later: false });
    if (broker.status === "connected") await refreshStatus();
  }, [broker, refreshStatus, saveMemory]);

  const finish = useCallback(async () => {
    await saveMemory({ finished: true, later: false });
    setStep("done");
  }, [saveMemory]);

  const markTourSeen = useCallback(async () => {
    await saveMemory({ tourSeen: true });
  }, [saveMemory]);

  return {
    step,
    agents,
    status,
    error,
    later: memory.later,
    tourSeen: memory.tourSeen,
    loading,
    progress,
    signInState,
    start,
    install,
    signIn,
    cancelSignIn,
    saveAccount,
    createProject,
    chooseFolder,
    finishLater,
    resume,
    finish,
    refresh: refreshStatus,
    probe,
    showAgents,
    clearAccount,
    markTourSeen,
  };
}
