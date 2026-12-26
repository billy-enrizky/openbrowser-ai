import { Bot, Check, CircleAlert, Clock3, FolderGit2, GitBranch, LoaderCircle, MessageSquare, Play, RefreshCw, Square, Users } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { Button, EmptyState, Field, Input, Select, Skeleton } from "../components/ui";
import { BrokerError, userErrorMessage, type BrokerClient, type Capabilities } from "../lib/protocol";
import type { Orchestrator, OrchestratorWorker, Thread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";

const PERMISSION_RANK: Record<string, number> = {
  supervised: 0,
  "auto-accept-edits": 1,
  auto: 2,
  "full-access": 3,
};

const RANK_PERMISSION = ["supervised", "auto-accept-edits", "auto", "full-access"] as const;

const ACTIVE_STATUSES = new Set(["starting", "working"]);

const STATUS_LABEL: Record<string, string> = {
  starting: "Starting",
  working: "Working",
  completed: "Completed",
  failed: "Failed",
  stopped: "Stopped",
  interrupted: "Interrupted",
};

const ORCHESTRATOR_STATE_LABEL: Record<string, string> = {
  planning: "Planning",
  launching: "Launching",
  running: "Running",
  stopping: "Stopping",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled",
};

export interface OrchestratorDraft {
  summary: string;
  prompt: string;
  harnessId: string;
  modelId: string;
  effortId: string;
  permissionMode: string;
  worktreeSlug: string;
}

export function isActiveWorker(status: string): boolean {
  return ACTIVE_STATUSES.has(status);
}

/** Some brokers do not implement the optional orchestrator RPCs. */
export function isUnsupportedOrchestratorError(error: unknown): boolean {
  return (
    error instanceof BrokerError &&
    error.code === "invalid_request" &&
    /unsupported message type|unknown method|method not found|not supported/i.test(error.message)
  );
}

export function isTerminalOrchestrator(state: string): boolean {
  return state === "completed" || state === "failed" || state === "cancelled";
}

/** Mirrors the broker ceiling: a worker can never exceed the parent thread permission. */
export function capPermission(parent: string, requested: string): string {
  const p = PERMISSION_RANK[parent] ?? 0;
  const r = PERMISSION_RANK[requested] ?? 0;
  return RANK_PERMISSION[Math.min(p, r)];
}

export function buildWorkerSpec(draft: OrchestratorDraft): Record<string, unknown> {
  const spec: Record<string, unknown> = {
    harness_id: draft.harnessId,
    model_id: draft.modelId,
    effort_id: draft.effortId,
    permission_mode: draft.permissionMode,
    summary: draft.summary.trim() || "Worker task",
    prompt: draft.prompt.trim(),
  };
  const slug = draft.worktreeSlug.trim();
  if (slug) spec.worktree_slug = slug;
  return spec;
}

/** Counts active orchestrated workers per child thread and per parent thread across every orchestrator. */
export function workerCountsByThread(orchestrators: Orchestrator[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const orchestrator of orchestrators) {
    let active = 0;
    for (const worker of orchestrator.workers) {
      if (isActiveWorker(worker.status)) {
        active += 1;
        counts.set(worker.thread_id, (counts.get(worker.thread_id) ?? 0) + 1);
      }
    }
    if (active > 0) counts.set(orchestrator.parent_thread_id, (counts.get(orchestrator.parent_thread_id) ?? 0) + active);
  }
  return counts;
}

export function workerElapsedLabel(worker: OrchestratorWorker, now = Date.now()): string {
  const end = worker.finished_at_ms ?? now;
  const seconds = Math.max(0, Math.floor((end - worker.started_at_ms) / 1000));
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${seconds % 60}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m`;
}

function firstHarness(capabilities: Capabilities | null) {
  return capabilities?.harnesses.find((harness) => harness.available !== false) ?? capabilities?.harnesses[0] ?? null;
}

function defaultsFor(
  capabilities: Capabilities | null,
  thread: Thread | null,
  selection: { harness_id?: string; model_id?: string; effort_id?: string; permission_mode?: string } | null,
): OrchestratorDraft {
  const fallbackHarness = firstHarness(capabilities);
  const harnessId = capabilities?.harnesses.some((h) => h.id === thread?.harness_id)
    ? thread!.harness_id
    : capabilities?.harnesses.some((h) => h.id === selection?.harness_id)
      ? selection!.harness_id!
      : fallbackHarness?.id ?? "";
  const harness = capabilities?.harnesses.find((h) => h.id === harnessId) ?? fallbackHarness;
  const modelId = harness?.models.some((m) => m.id === thread?.model_id)
    ? thread!.model_id
    : harness?.models.some((m) => m.id === selection?.model_id)
      ? selection!.model_id!
      : harness?.models[0]?.id ?? "";
  const model = harness?.models.find((m) => m.id === modelId) ?? harness?.models[0];
  const effortId = model?.efforts.some((e) => e.id === thread?.effort_id)
    ? thread!.effort_id
    : model?.efforts.some((e) => e.id === selection?.effort_id)
      ? selection!.effort_id!
      : model?.efforts[0]?.id ?? "";
  const permissionMode = thread?.permission_mode || selection?.permission_mode || "supervised";
  return { summary: "", prompt: "", harnessId, modelId, effortId, permissionMode, worktreeSlug: "" };
}

function WorkerReceipt({ worker }: { worker: OrchestratorWorker }) {
  if (isActiveWorker(worker.status)) {
    return (
      <span className="orchestrator-receipt orchestrator-receipt-live">
        <LoaderCircle size={12} className="spin" aria-hidden="true" />
        {worker.terminal_id ? `Terminal ${worker.terminal_id.slice(0, 8)}` : "Spawning harness process"}
      </span>
    );
  }
  if (worker.status === "failed") {
    return (
      <span className="orchestrator-receipt orchestrator-receipt-failed">
        <CircleAlert size={12} aria-hidden="true" />
        {worker.process_tree_gone === false ? "Process tree may still be alive" : "Process tree gone"}
        {typeof worker.exit_code === "number" ? ` / exit ${worker.exit_code}` : ""}
      </span>
    );
  }
  return (
    <span className="orchestrator-receipt orchestrator-receipt-ok">
      <Check size={12} aria-hidden="true" />
      Process tree gone{typeof worker.exit_code === "number" ? ` / exit ${worker.exit_code}` : ""}
    </span>
  );
}

function WorkerCard({
  worker,
  orchestrator,
  harnessName,
  onOpenThread,
  onStopWorker,
  onSteerWorker,
  stopping,
  now,
}: {
  worker: OrchestratorWorker;
  orchestrator: Orchestrator;
  harnessName: (id: string) => string;
  onOpenThread: (threadId: string) => void;
  onStopWorker: (worker: OrchestratorWorker) => void;
  onSteerWorker: (worker: OrchestratorWorker, instruction: string) => Promise<boolean>;
  stopping: boolean;
  now: number;
}) {
  const active = isActiveWorker(worker.status);
  const capped = capPermission(orchestrator.parent_permission_mode, worker.permission_mode);
  const modelName = worker.model_id || "model";
  const [steerOpen, setSteerOpen] = useState(false);
  const [steerText, setSteerText] = useState("");
  const [steering, setSteering] = useState(false);
  const [steerError, setSteerError] = useState<string | null>(null);
  const steers = Array.isArray(worker.steers) ? worker.steers : [];
  const lastSteer = steers.length ? steers[steers.length - 1] : null;
  const submitSteer = async () => {
    const instruction = steerText.trim();
    if (!instruction || steering) return;
    setSteering(true);
    setSteerError(null);
    const recorded = await onSteerWorker(worker, instruction);
    setSteering(false);
    if (recorded) {
      setSteerText("");
      setSteerOpen(false);
    } else {
      setSteerError("Steer was not recorded. The worker may have finished or the runtime refused the instruction.");
    }
  };
  return (
    <article
      className={`worker-card orchestrator-worker-card orchestrator-worker-${worker.status}`}
      role="listitem"
      data-testid={`worker-card-${worker.worker_id}`}
      data-status={worker.status}
    >
      <div className="orchestrator-worker-head">
        <span className={`worker-dot worker-dot-${worker.status}`} aria-hidden="true" />
        <strong className="orchestrator-worker-title" title={worker.summary}>{worker.summary || "Worker task"}</strong>
        <span className={`orchestrator-status orchestrator-status-${worker.status}`}>{STATUS_LABEL[worker.status] ?? worker.status}</span>
      </div>
      <div className="orchestrator-worker-meta">
        <span className="orchestrator-elapsed" data-testid={`worker-elapsed-${worker.worker_id}`}>
          {active ? <LoaderCircle size={12} className="spin" aria-hidden="true" /> : <Clock3 size={12} aria-hidden="true" />}
          {active ? "Working for " : "Worked for "}
          {workerElapsedLabel(worker, now)}
        </span>
        <span>{harnessName(worker.harness_id)} / {modelName}{worker.effort_id ? ` / ${worker.effort_id}` : ""}</span>
      </div>
      <div className="orchestrator-worker-grid">
        <span className="orchestrator-fact">
          <Bot size={12} aria-hidden="true" />
          Permission capped at {capped}
        </span>
        <span className="orchestrator-fact" title={worker.worktree_path ?? worker.worktree_slug}>
          <FolderGit2 size={12} aria-hidden="true" />
          {worker.worktree_slug}
        </span>
        <span className="orchestrator-fact">
          <GitBranch size={12} aria-hidden="true" />
          {worker.branch ?? "branch pending"}
        </span>
        {worker.run_id ? <span className="orchestrator-fact orchestrator-mono">run {worker.run_id.slice(0, 8)}</span> : null}
      </div>
      {worker.error ? <p className="orchestrator-worker-error" role="alert">{worker.error}</p> : null}
      {active && worker.run_id ? (
        <div className="orchestrator-worker-steer" data-testid={`worker-steer-panel-${worker.worker_id}`}>
          {lastSteer ? (
            <p className="orchestrator-steer-record" data-testid={`worker-steer-record-${worker.worker_id}`}>
              <MessageSquare size={11} aria-hidden="true" />
              <span className="orchestrator-steer-instruction">{lastSteer.instruction}</span>
              <span className="orchestrator-steer-mode">{lastSteer.effective_permission_mode}</span>
            </p>
          ) : null}
          {steerOpen ? (
            <form
              className="orchestrator-steer-form"
              data-testid={`worker-steer-form-${worker.worker_id}`}
              onSubmit={(event) => {
                event.preventDefault();
                void submitSteer();
              }}
            >
              <Input
                aria-label={`Steer worker ${worker.summary || worker.worker_id}`}
                data-testid={`worker-steer-input-${worker.worker_id}`}
                value={steerText}
                placeholder="Tell this worker what to change"
                onChange={(event) => setSteerText(event.target.value)}
              />
              <Button
                data-testid={`worker-steer-send-${worker.worker_id}`}
                size="sm"
                variant="secondary"
                type="submit"
                loading={steering}
                disabled={!steerText.trim() || steering}
              >
                Send steer
              </Button>
              <Button
                size="sm"
                variant="ghost"
                type="button"
                onClick={() => {
                  setSteerOpen(false);
                  setSteerError(null);
                }}
              >
                Cancel
              </Button>
            </form>
          ) : null}
          {steerError ? (
            <p className="orchestrator-worker-error" role="alert" data-testid={`worker-steer-error-${worker.worker_id}`}>
              {steerError}
            </p>
          ) : null}
        </div>
      ) : null}
      <div className="orchestrator-worker-foot">
        <WorkerReceipt worker={worker} />
        <div className="orchestrator-worker-actions">
          {active && worker.run_id ? (
            <Button
              data-testid={`worker-steer-toggle-${worker.worker_id}`}
              size="sm"
              variant="secondary"
              aria-expanded={steerOpen}
              aria-label={`Steer worker ${worker.summary || worker.worker_id}`}
              onClick={() => setSteerOpen((open) => !open)}
            >
              <MessageSquare size={11} aria-hidden="true" /> Steer
            </Button>
          ) : null}
          {active && worker.run_id ? (
            <Button
              className="orchestrator-worker-stop"
              data-testid={`worker-stop-${worker.worker_id}`}
              size="sm"
              variant="danger"
              loading={stopping}
              aria-label={`Stop worker ${worker.summary || worker.worker_id}`}
              onClick={() => onStopWorker(worker)}
            >
              <Square size={11} aria-hidden="true" /> Stop
            </Button>
          ) : null}
          <button
            className="orchestrator-open-thread"
            type="button"
            data-testid={`worker-open-${worker.worker_id}`}
            aria-label={`Open child thread ${worker.summary || worker.worker_id}`}
            onClick={() => onOpenThread(worker.thread_id)}
          >
            Open thread
          </button>
        </div>
      </div>
    </article>
  );
}

export function OrchestratorPanel({
  broker,
  thread,
  onOpenThread,
  onWorkersChanged,
  launchSignal = 0,
}: {
  broker: BrokerClient;
  thread: Thread | null;
  onOpenThread: (threadId: string) => void;
  onWorkersChanged?: () => void;
  launchSignal?: number;
}) {
  const store = useWorkspaceStore();
  const capabilities = store.capabilities;
  const selection = store.selection;
  const connected = broker.status === "connected";
  const [orchestrators, setOrchestrators] = useState<Orchestrator[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  const [formOpen, setFormOpen] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [draft, setDraft] = useState<OrchestratorDraft>(() => defaultsFor(capabilities, thread, selection));
  const [launching, setLaunching] = useState(false);
  const [stoppingId, setStoppingId] = useState<string | null>(null);
  const [stoppingWorkerId, setStoppingWorkerId] = useState<string | null>(null);
  const [, setTick] = useState(0);
  const now = Date.now();

  const refresh = useCallback(async () => {
    if (broker.status !== "connected") {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const result = await broker.request(
        "orchestrator.list",
        thread ? { parent_thread_id: thread.thread_id } : {},
      );
      setUnsupported(false);
      setOrchestrators(Array.isArray(result.orchestrators) ? result.orchestrators : []);
    } catch (err) {
      if (isUnsupportedOrchestratorError(err)) {
        setUnsupported(true);
        setOrchestrators([]);
        setError(null);
      } else {
        setUnsupported(false);
        setError(userErrorMessage(err, "Could not load workers"));
      }
    } finally {
      setLoading(false);
    }
  }, [broker, broker.status, thread?.thread_id]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    setDraft(defaultsFor(capabilities, thread, selection));
    setFormError(null);
  }, [capabilities, thread?.thread_id, thread?.harness_id, thread?.model_id, thread?.effort_id, thread?.permission_mode]);

  useEffect(() => {
    if (launchSignal > 0 && thread) setFormOpen(true);
  }, [launchSignal, thread?.thread_id]);

  useEffect(() => {
    if (typeof broker.onStatus !== "function") return;
    return broker.onStatus((status) => {
      if (status === "connected") void refresh();
    });
  }, [broker, refresh]);

  useEffect(() => {
    if (typeof broker.onEvent !== "function") return;
    return broker.onEvent((event) => {
      if (event.event === "orchestrator.updated") {
        const payload = event.payload as unknown as Orchestrator;
        if (payload && typeof payload.orchestrator_id === "string") {
          if (thread && payload.parent_thread_id && payload.parent_thread_id !== thread.thread_id) return;
          setOrchestrators((previous) => {
            const exists = previous.some((item) => item.orchestrator_id === payload.orchestrator_id);
            return exists
              ? previous.map((item) => (item.orchestrator_id === payload.orchestrator_id ? { ...item, ...payload } : item))
              : [payload, ...previous];
          });
          setLoading(false);
          return;
        }
      }
      if (
        event.event === "orchestrator.started" ||
        event.event === "orchestrator.stopped" ||
        event.event === "worker.started" ||
        event.event === "worker.updated" ||
        event.event === "worker.steered" ||
        event.event === "worker.error"
      ) {
        void refresh();
      }
    });
  }, [broker, refresh, thread?.thread_id]);

  const anyActive = orchestrators.some((orchestrator) => orchestrator.workers.some((worker) => isActiveWorker(worker.status)));
  useEffect(() => {
    if (!anyActive) return;
    const timer = window.setInterval(() => setTick((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [anyActive]);

  const selectedHarness = useMemo(
    () => capabilities?.harnesses.find((item) => item.id === draft.harnessId) ?? null,
    [capabilities, draft.harnessId],
  );
  const selectedModel = useMemo(
    () => selectedHarness?.models.find((item) => item.id === draft.modelId) ?? selectedHarness?.models[0] ?? null,
    [selectedHarness, draft.modelId],
  );
  const harnessName = useCallback(
    (harnessId: string) => capabilities?.harnesses.find((item) => item.id === harnessId)?.name ?? (harnessId || "harness"),
    [capabilities],
  );

  // Harness switching atomically resets the model, effort, and permission to the new harness defaults.
  const changeHarness = (harnessId: string) => {
    const harness = capabilities?.harnesses.find((item) => item.id === harnessId);
    const model = harness?.models[0];
    const effort = model?.efforts[0];
    const permission = harness?.permission_modes.find((mode) => mode.id === "supervised") ?? harness?.permission_modes[0];
    setDraft((current) => ({
      ...current,
      harnessId,
      modelId: model?.id ?? "",
      effortId: effort?.id ?? "",
      permissionMode: permission?.id ?? "supervised",
    }));
  };

  const changeModel = (modelId: string) => {
    const model = selectedHarness?.models.find((item) => item.id === modelId);
    setDraft((current) => ({
      ...current,
      modelId,
      effortId: model?.efforts.some((effort) => effort.id === current.effortId)
        ? current.effortId
        : model?.efforts[0]?.id ?? "",
    }));
  };

  const parentCeiling = thread?.permission_mode || selection?.permission_mode || "supervised";
  const effectivePermission = capPermission(parentCeiling, draft.permissionMode);

  const startWorker = async () => {
    if (!thread) return;
    if (!draft.prompt.trim()) {
      setFormError("Worker prompt is required. Workers launch from a typed spec, never from page text.");
      return;
    }
    setLaunching(true);
    setFormError(null);
    let plannedId: string | null = null;
    try {
      // Add to this thread's active orchestrator so parallel workers show as one group.
      const active = orchestrators.find(
        (item) =>
          item.parent_thread_id === thread.thread_id &&
          !isTerminalOrchestrator(item.state) &&
          item.state !== "stopping",
      );
      let targetId = active?.orchestrator_id ?? null;
      if (!targetId) {
        const planned = await broker.request("orchestrator.plan", {
          parent_thread_id: thread.thread_id,
          permission_mode: parentCeiling,
        });
        targetId = planned?.orchestrator?.orchestrator_id ?? null;
        plannedId = targetId;
        if (!targetId) throw new Error("Broker did not return an orchestrator id");
      }
      const started = await broker.request("orchestrator.start", {
        orchestrator_id: targetId,
        workers: [buildWorkerSpec(draft)],
      });
      const orchestrator = started?.orchestrator as Orchestrator | undefined;
      if (orchestrator) {
        setOrchestrators((previous) => [
          orchestrator,
          ...previous.filter((item) => item.orchestrator_id !== orchestrator.orchestrator_id),
        ]);
      }
      setFormOpen(false);
      setDraft((current) => ({ ...current, summary: "", prompt: "", worktreeSlug: "" }));
      toast.success("Worker launched");
      onWorkersChanged?.();
    } catch (err) {
      if (plannedId) {
        try {
          await broker.request("orchestrator.stop", { orchestrator_id: plannedId });
        } catch {
          // A planning-only orchestrator left behind is inert; reconcile on the next list refresh.
        }
      }
      if (isUnsupportedOrchestratorError(err)) {
        setUnsupported(true);
        setFormOpen(false);
        setError(null);
      } else {
        setFormError(userErrorMessage(err, "Could not start worker"));
      }
    } finally {
      setLaunching(false);
    }
  };

  const stopWorker = async (worker: OrchestratorWorker) => {
    if (!worker.run_id) return;
    setStoppingWorkerId(worker.worker_id);
    try {
      await broker.request("run.stop", { run_id: worker.run_id });
      toast.success("Worker stopped");
      onWorkersChanged?.();
      await refresh();
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not stop worker"));
    } finally {
      setStoppingWorkerId(null);
    }
  };

  const steerWorker = async (
    orchestratorId: string,
    worker: OrchestratorWorker,
    instruction: string,
  ): Promise<boolean> => {
    try {
      await broker.request("orchestrator.worker.steer", {
        orchestrator_id: orchestratorId,
        worker_id: worker.worker_id,
        instruction,
        permission_mode: worker.permission_mode,
      });
      toast.success("Steer sent to worker");
      onWorkersChanged?.();
      await refresh();
      return true;
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not steer worker"));
      return false;
    }
  };

  const stopOrchestrator = async (orchestratorId: string) => {
    setStoppingId(orchestratorId);
    try {
      const result = await broker.request("orchestrator.stop", { orchestrator_id: orchestratorId });
      const stopped = result?.orchestrator as Orchestrator | undefined;
      if (stopped) {
        setOrchestrators((previous) =>
          previous.map((item) => (item.orchestrator_id === stopped.orchestrator_id ? stopped : item)),
        );
      } else {
        await refresh();
      }
      toast.success("Workers stopped");
      onWorkersChanged?.();
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not stop workers"));
    } finally {
      setStoppingId(null);
    }
  };

  if (!thread && orchestrators.length === 0 && !loading && connected && !unsupported) {
    return (
      <div className="orchestrator-panel" data-testid="orchestrator-panel">
        <EmptyState title="No orchestrated workers yet" detail="Select a thread to launch parallel workers." />
      </div>
    );
  }

  return (
    <div className="orchestrator-panel" data-testid="orchestrator-panel">
      <div className="orchestrator-head">
        <div>
          <strong>Orchestrated workers</strong>
          <span>
            {unsupported
              ? "Unavailable on this runtime"
              : orchestrators.length
                ? `${orchestrators.reduce((count, item) => count + item.workers.length, 0)} workers across ${orchestrators.length} ${orchestrators.length === 1 ? "orchestrator" : "orchestrators"}`
                : "Parallel child threads with real worktrees and runs"}
          </span>
        </div>
        <div className="orchestrator-head-actions">
          {thread && !unsupported ? (
            <Button
              data-testid="orchestrator-launch"
              size="sm"
              variant="secondary"
              onClick={() => setFormOpen((open) => !open)}
              aria-expanded={formOpen}
            >
              <Play size={13} /> Worker
            </Button>
          ) : null}
          <Button
            size="sm"
            variant="ghost"
            aria-label="Refresh workers"
            data-testid="orchestrator-refresh"
            onClick={() => void refresh()}
            disabled={!connected}
          >
            <RefreshCw size={13} />
          </Button>
        </div>
      </div>

      {!connected ? (
        <div className="orchestrator-notice" role="status">
          <span>Connect to the broker to launch and observe workers.</span>
          <Button size="sm" variant="secondary" onClick={() => void refresh()}>Retry</Button>
        </div>
      ) : null}

      {formOpen && thread && connected ? (
        <form
          className="orchestrator-form"
          data-testid="orchestrator-form"
          onSubmit={(event) => {
            event.preventDefault();
            void startWorker();
          }}
        >
          <div className="orchestrator-form-grid">
            <Field label="Task summary" htmlFor="orchestrator-summary">
              <Input
                id="orchestrator-summary"
                data-testid="orchestrator-summary"
                value={draft.summary}
                placeholder="Fix flaky login test"
                onChange={(event) => setDraft((current) => ({ ...current, summary: event.target.value }))}
              />
            </Field>
            <Field label="Worktree slug" htmlFor="orchestrator-slug" help="Optional. The broker creates an owned worktree under .worktrees.">
              <Input
                id="orchestrator-slug"
                data-testid="orchestrator-worktree-slug"
                value={draft.worktreeSlug}
                placeholder="auto"
                onChange={(event) => setDraft((current) => ({ ...current, worktreeSlug: event.target.value }))}
              />
            </Field>
          </div>
          <Field label="Worker prompt" htmlFor="orchestrator-prompt" help="Typed worker spec. Page text is never converted into a worker prompt.">
            <textarea
              id="orchestrator-prompt"
              data-testid="orchestrator-prompt"
              className="input orchestrator-prompt"
              rows={3}
              value={draft.prompt}
              placeholder="Run the focused test suite and report the failure"
              onChange={(event) => setDraft((current) => ({ ...current, prompt: event.target.value }))}
            />
          </Field>
          <div className="orchestrator-form-grid orchestrator-form-grid-4">
            <Field label="Harness" htmlFor="orchestrator-harness">
              <Select
                id="orchestrator-harness"
                data-testid="orchestrator-harness"
                value={draft.harnessId}
                onChange={(event) => changeHarness(event.target.value)}
              >
                {(capabilities?.harnesses ?? []).map((harness) => (
                  <option key={harness.id} value={harness.id}>{harness.name}</option>
                ))}
              </Select>
            </Field>
            <Field label="Model" htmlFor="orchestrator-model">
              <Select
                id="orchestrator-model"
                data-testid="orchestrator-model"
                value={selectedModel?.id ?? draft.modelId}
                onChange={(event) => changeModel(event.target.value)}
              >
                {(selectedHarness?.models ?? []).map((model) => (
                  <option key={model.id} value={model.id}>{model.name}</option>
                ))}
              </Select>
            </Field>
            <Field label="Effort" htmlFor="orchestrator-effort">
              <Select
                id="orchestrator-effort"
                data-testid="orchestrator-effort"
                value={draft.effortId}
                onChange={(event) => setDraft((current) => ({ ...current, effortId: event.target.value }))}
              >
                {(selectedModel?.efforts ?? []).map((effort) => (
                  <option key={effort.id} value={effort.id}>{effort.name}</option>
                ))}
              </Select>
            </Field>
            <Field label="Permission" htmlFor="orchestrator-permission">
              <Select
                id="orchestrator-permission"
                data-testid="orchestrator-permission"
                value={draft.permissionMode}
                onChange={(event) => setDraft((current) => ({ ...current, permissionMode: event.target.value }))}
              >
                {(selectedHarness?.permission_modes ?? []).map((mode) => (
                  <option key={mode.id} value={mode.id}>{mode.name}</option>
                ))}
              </Select>
            </Field>
          </div>
          <p className="orchestrator-ceiling" data-testid="orchestrator-ceiling">
            Parent ceiling {parentCeiling}. Requested {draft.permissionMode} runs as {effectivePermission}.
            {effectivePermission !== draft.permissionMode ? " The broker narrows it; a worker can never exceed its parent." : ""}
          </p>
          <p className="orchestrator-provenance">
            Each worker gets its own thread, owned worktree, harness run, and process group. Stopping the parent run or the orchestrator stops every child process.
          </p>
          {formError ? <p className="orchestrator-form-error" role="alert">{formError}</p> : null}
          <div className="orchestrator-form-actions">
            <Button data-testid="orchestrator-start" type="submit" size="sm" variant="primary" loading={launching}>
              <Play size={13} /> Launch worker
            </Button>
            <Button data-testid="orchestrator-cancel" type="button" size="sm" variant="ghost" onClick={() => setFormOpen(false)}>
              Cancel
            </Button>
          </div>
        </form>
      ) : null}

      {unsupported ? (
        <div className="orchestrator-notice" role="status" data-testid="orchestrator-unsupported">
          <span>This runtime does not support orchestrated workers. Harness-native workers from the selected run still appear below.</span>
        </div>
      ) : null}

      {!unsupported && error ? (
        <div className="orchestrator-notice orchestrator-notice-error" role="alert">
          <span>{error}</span>
          <Button size="sm" variant="secondary" onClick={() => void refresh()}>Retry</Button>
        </div>
      ) : null}

      {!unsupported && loading && orchestrators.length === 0 ? <Skeleton rows={3} label="Loading orchestrated workers" /> : null}

      {!unsupported && !loading && orchestrators.length === 0 && connected && thread ? (
        <div className="worker-empty">
          <span className="worker-empty-icon" aria-hidden="true"><Users size={18} /></span>
          <p className="empty-title">No orchestrated workers yet</p>
          <p className="muted">
            Launch a worker to create a real child thread, owned worktree, and harness run. Its status, elapsed time, permission ceiling, and process receipt appear here.
          </p>
          <Button data-testid="orchestrator-empty-launch" size="sm" variant="secondary" onClick={() => setFormOpen(true)}>
            <Play size={13} /> Launch worker
          </Button>
        </div>
      ) : null}

      {orchestrators.map((orchestrator) => {
        const active = orchestrator.workers.filter((worker) => isActiveWorker(worker.status)).length;
        return (
          <section
            key={orchestrator.orchestrator_id}
            className={`orchestrator-run orchestrator-run-${orchestrator.state}`}
            data-testid={`orchestrator-run-${orchestrator.orchestrator_id}`}
            data-state={orchestrator.state}
          >
            <header className="orchestrator-run-head">
              <span className={`orchestrator-run-state orchestrator-run-state-${orchestrator.state}`}>
                {orchestrator.state === "running" ? <LoaderCircle size={12} className="spin" aria-hidden="true" /> : null}
                {ORCHESTRATOR_STATE_LABEL[orchestrator.state] ?? orchestrator.state}
              </span>
              <span className="orchestrator-run-count">{active} / {orchestrator.workers.length} active</span>
              <span className="orchestrator-run-ceiling" data-testid={`orchestrator-ceiling-${orchestrator.orchestrator_id}`}>Ceiling {orchestrator.parent_permission_mode}</span>
              {!isTerminalOrchestrator(orchestrator.state) && connected ? (
                <Button
                  data-testid={`orchestrator-stop-${orchestrator.orchestrator_id}`}
                  className="orchestrator-stop"
                  size="sm"
                  variant="danger"
                  loading={stoppingId === orchestrator.orchestrator_id}
                  onClick={() => void stopOrchestrator(orchestrator.orchestrator_id)}
                >
                  <Square size={12} /> Stop
                </Button>
              ) : null}
            </header>
            {orchestrator.workers.length ? (
              <div className="worker-cards" role="list" aria-label="Orchestrated workers">
                {orchestrator.workers.map((worker) => (
                  <WorkerCard
                    key={worker.worker_id}
                    worker={worker}
                    orchestrator={orchestrator}
                    harnessName={harnessName}
                    onOpenThread={onOpenThread}
                    onStopWorker={(target) => void stopWorker(target)}
                    onSteerWorker={(target, instruction) => steerWorker(orchestrator.orchestrator_id, target, instruction)}
                    stopping={stoppingWorkerId === worker.worker_id}
                    now={now}
                  />
                ))}
              </div>
            ) : (
              <p className="orchestrator-run-empty">No worker specs launched for this orchestrator.</p>
            )}
          </section>
        );
      })}
    </div>
  );
}
