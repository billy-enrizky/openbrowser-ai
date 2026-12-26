import { act } from "react";
import { toast } from "sonner";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrokerError, type BrokerClient, type Capabilities } from "../lib/protocol";
import type { Orchestrator, Thread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import {
  OrchestratorPanel,
  buildWorkerSpec,
  capPermission,
  workerCountsByThread,
  workerElapsedLabel,
} from "./OrchestratorPanel";

function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string) {
  const proto =
    el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : el instanceof HTMLSelectElement
        ? HTMLSelectElement.prototype
        : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function makeMockBroker(
  handler: (method: string, params?: Record<string, unknown>) => Promise<any>,
  status = "connected",
) {
  return {
    status,
    request: vi.fn(handler),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

async function settle(ms = 20) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const capabilities = {
  protocol: 1,
  host: {
    id: "host-1",
    name: "test-host",
    platform: "macos",
    release: "arm64",
    pid: 1,
    default_cwd: "/tmp",
    broker_rss_bytes: 1,
    engine: "openbrowser-broker-rust",
  },
  harnesses: [
    {
      id: "codex",
      name: "Codex",
      kind: "local-code-agent",
      available: true,
      models: [
        {
          id: "gpt-5.6-luna",
          name: "GPT-5.6 Luna",
          provider: "openai",
          efforts: [
            { id: "low", name: "Low" },
            { id: "high", name: "High" },
          ],
          image_support: false,
        },
      ],
      permission_modes: [
        { id: "supervised", name: "Supervised", terminal: "approval" },
        { id: "full-access", name: "Full access", terminal: "none" },
      ],
      supports: { agent_run: true },
      rate_limits: {},
    },
    {
      id: "claude-code",
      name: "Claude Code",
      kind: "local-code-agent",
      available: true,
      models: [
        {
          id: "claude-sonnet-4",
          name: "Claude Sonnet 4",
          provider: "anthropic",
          efforts: [{ id: "medium", name: "Medium" }],
          image_support: true,
        },
      ],
      permission_modes: [
        { id: "supervised", name: "Supervised", terminal: "approval" },
        { id: "auto", name: "Auto", terminal: "auto" },
      ],
      supports: { agent_run: true },
      rate_limits: {},
    },
  ],
  providers: {},
} as unknown as Capabilities;

const thread = {
  thread_id: "parent-thread",
  title: "Parent",
  project: "project-1",
  branch: "main",
  worktree: "",
  pr_url: "",
  harness_id: "codex",
  model_id: "gpt-5.6-luna",
  effort_id: "low",
  permission_mode: "supervised",
  status: "working",
  pinned: false,
  snoozed_until_ms: null,
  archived: false,
  created_at_ms: 1,
  updated_at_ms: 1,
} as unknown as Thread;

function orchestrator(overrides: Partial<Orchestrator> = {}): Orchestrator {
  return {
    orchestrator_id: "orch-1",
    parent_thread_id: "parent-thread",
    parent_permission_mode: "supervised",
    max_parallel_workers: 4,
    state: "running",
    created_at_ms: 1000,
    updated_at_ms: 2000,
    workers: [
      {
        worker_id: "worker-a",
        thread_id: "worker-thread-a",
        worktree_slug: "wt-a",
        worktree_id: "wt-id-a",
        worktree_path: "/repo/.worktrees/wt-a",
        branch: "task/wt-a",
        harness_id: "codex",
        model_id: "gpt-5.6-luna",
        effort_id: "low",
        permission_mode: "supervised",
        status: "working",
        summary: "Worker A",
        run_id: "run-a",
        terminal_id: "term-a",
        pid: 111,
        pgid: 111,
        error: null,
        process_tree_gone: null,
        exit_code: null,
        started_at_ms: 1_000_000,
        updated_at_ms: 1_000_000,
        finished_at_ms: null,
      },
      {
        worker_id: "worker-b",
        thread_id: "worker-thread-b",
        worktree_slug: "wt-b",
        worktree_id: "wt-id-b",
        worktree_path: "/repo/.worktrees/wt-b",
        branch: "task/wt-b",
        harness_id: "claude-code",
        model_id: "claude-sonnet-4",
        effort_id: "medium",
        permission_mode: "supervised",
        status: "completed",
        summary: "Worker B",
        run_id: "run-b",
        terminal_id: "term-b",
        pid: 222,
        pgid: 222,
        error: null,
        process_tree_gone: true,
        exit_code: 0,
        started_at_ms: 1_000_000,
        updated_at_ms: 1_060_000,
        finished_at_ms: 1_060_000,
      },
    ],
    ...overrides,
  };
}

describe("OrchestratorPanel helpers", () => {
  it("caps permission at the parent ceiling and builds typed worker specs", () => {
    expect(capPermission("supervised", "full-access")).toBe("supervised");
    expect(capPermission("auto", "supervised")).toBe("supervised");
    expect(capPermission("full-access", "auto")).toBe("auto");
    expect(
      buildWorkerSpec({
        summary: "  Fix login ",
        prompt: " Run the tests ",
        harnessId: "codex",
        modelId: "gpt-5.6-luna",
        effortId: "high",
        permissionMode: "full-access",
        worktreeSlug: "  wt-login ",
      }),
    ).toEqual({
      harness_id: "codex",
      model_id: "gpt-5.6-luna",
      effort_id: "high",
      permission_mode: "full-access",
      summary: "Fix login",
      prompt: "Run the tests",
      worktree_slug: "wt-login",
    });
    expect(
      buildWorkerSpec({
        summary: "",
        prompt: "Task",
        harnessId: "codex",
        modelId: "gpt-5.6-luna",
        effortId: "low",
        permissionMode: "supervised",
        worktreeSlug: "",
      }),
    ).toMatchObject({ summary: "Worker task" });
  });

  it("formats worker elapsed time from the finished timestamp", () => {
    const worker = orchestrator().workers[1];
    expect(workerElapsedLabel(worker, 9_000_000)).toBe("1m 0s");
    expect(workerElapsedLabel(orchestrator().workers[0], worker.started_at_ms + 65_000)).toBe("1m 5s");
  });

  it("accumulates active workers across orchestrators that share a parent thread", () => {
    const second = orchestrator({
      orchestrator_id: "orch-2",
      workers: [{ ...orchestrator().workers[0], worker_id: "worker-c", thread_id: "worker-thread-c", status: "starting" }],
    });
    const counts = workerCountsByThread([orchestrator(), second]);
    expect(counts.get("parent-thread")).toBe(2);
    expect(counts.get("worker-thread-a")).toBe(1);
    expect(counts.get("worker-thread-b")).toBeUndefined();
    expect(counts.get("worker-thread-c")).toBe(1);
  });
});

describe("OrchestratorPanel", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    useWorkspaceStore.setState({
      capabilities,
      selection: {
        harness_id: "codex",
        model_id: "gpt-5.6-luna",
        effort_id: "low",
        permission_mode: "supervised",
        provider_id: "openai",
      },
    });
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  it("renders active and terminal worker cards with ceiling, receipt, and child-thread navigation", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "orchestrator.list") return { orchestrators: [orchestrator()] };
      return {};
    });
    const opened: string[] = [];
    await act(async () => {
      root.render(
        <OrchestratorPanel broker={broker} thread={thread} onOpenThread={(id) => opened.push(id)} />,
      );
    });
    await settle();

    const activeCard = container.querySelector('[data-testid="worker-card-worker-a"]') as HTMLElement;
    expect(activeCard).toBeTruthy();
    expect(activeCard.dataset.status).toBe("working");
    expect(activeCard.textContent).toContain("Worker A");
    expect(activeCard.textContent).toContain("Permission capped at supervised");
    expect(activeCard.textContent).toContain("wt-a");
    expect(activeCard.textContent).toContain("task/wt-a");

    const terminalCard = container.querySelector('[data-testid="worker-card-worker-b"]') as HTMLElement;
    expect(terminalCard.dataset.status).toBe("completed");
    expect(terminalCard.textContent).toContain("Process tree gone");
    expect(terminalCard.textContent).toContain("exit 0");

    expect(container.querySelector('[data-testid="orchestrator-ceiling-orch-1"]')?.textContent).toContain("Ceiling supervised");

    const openButton = container.querySelector('[data-testid="worker-open-worker-a"]') as HTMLButtonElement;
    await act(async () => {
      openButton.click();
    });
    expect(opened).toEqual(["worker-thread-a"]);
  });

  it("launches a worker through plan then start and switches models when the harness changes", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "orchestrator.list") return { orchestrators: [] };
      if (method === "orchestrator.plan") {
        return { orchestrator: { ...orchestrator({ state: "planning", workers: [] }), orchestrator_id: "orch-new" } };
      }
      if (method === "orchestrator.start") return { orchestrator: orchestrator({ orchestrator_id: "orch-new" }) };
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();

    const launch = container.querySelector('[data-testid="orchestrator-launch"]') as HTMLButtonElement;
    await act(async () => {
      launch.click();
    });

    const harnessSelect = container.querySelector('[data-testid="orchestrator-harness"]') as HTMLSelectElement;
    expect(harnessSelect.value).toBe("codex");
    expect(
      Array.from((container.querySelector('[data-testid="orchestrator-model"]') as HTMLSelectElement).options).map((o) => o.value),
    ).toEqual(["gpt-5.6-luna"]);

    // Switching harness atomically swaps the model list and resets effort and permission.
    await act(async () => {
      setNativeValue(harnessSelect, "claude-code");
    });
    const modelSelect = container.querySelector('[data-testid="orchestrator-model"]') as HTMLSelectElement;
    expect(modelSelect.value).toBe("claude-sonnet-4");
    expect(Array.from(modelSelect.options).map((o) => o.value)).toEqual(["claude-sonnet-4"]);
    expect((container.querySelector('[data-testid="orchestrator-effort"]') as HTMLSelectElement).value).toBe("medium");

    await act(async () => {
      setNativeValue(container.querySelector('[data-testid="orchestrator-summary"]') as HTMLInputElement, "Investigate login");
      setNativeValue(container.querySelector('[data-testid="orchestrator-prompt"]') as HTMLTextAreaElement, "Run the login test");
      setNativeValue(container.querySelector('[data-testid="orchestrator-worktree-slug"]') as HTMLInputElement, "wt-login");
      setNativeValue(container.querySelector('[data-testid="orchestrator-permission"]') as HTMLSelectElement, "auto");
    });

    expect(container.querySelector('[data-testid="orchestrator-ceiling"]')?.textContent).toContain("runs as supervised");

    await act(async () => {
      (container.querySelector('[data-testid="orchestrator-form"]') as HTMLFormElement).dispatchEvent(
        new Event("submit", { bubbles: true, cancelable: true }),
      );
    });
    await settle();

    const planCall = calls.find((call) => call.method === "orchestrator.plan");
    expect(planCall?.params).toEqual({ parent_thread_id: "parent-thread", permission_mode: "supervised" });
    const startCall = calls.find((call) => call.method === "orchestrator.start");
    expect(startCall?.params).toMatchObject({
      orchestrator_id: "orch-new",
      workers: [
        {
          harness_id: "claude-code",
          model_id: "claude-sonnet-4",
          effort_id: "medium",
          permission_mode: "auto",
          summary: "Investigate login",
          prompt: "Run the login test",
          worktree_slug: "wt-login",
        },
      ],
    });
  });

  it("adds another worker to the active orchestrator without planning a new one", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const active = orchestrator({ state: "running" });
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "orchestrator.list") return { orchestrators: [active] };
      if (method === "orchestrator.start") {
        return {
          orchestrator: {
            ...active,
            workers: [
              ...active.workers,
              { ...active.workers[0], worker_id: "worker-c", thread_id: "worker-thread-c", status: "starting" },
            ],
          },
        };
      }
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();
    await act(async () => {
      (container.querySelector('[data-testid="orchestrator-launch"]') as HTMLButtonElement).click();
    });
    await act(async () => {
      setNativeValue(container.querySelector('[data-testid="orchestrator-summary"]') as HTMLInputElement, "Second worker");
      setNativeValue(container.querySelector('[data-testid="orchestrator-prompt"]') as HTMLTextAreaElement, "Run the second task");
    });
    await act(async () => {
      (container.querySelector('[data-testid="orchestrator-form"]') as HTMLFormElement).dispatchEvent(
        new Event("submit", { bubbles: true, cancelable: true }),
      );
    });
    await settle();

    expect(calls.some((call) => call.method === "orchestrator.plan")).toBe(false);
    const startCall = calls.find((call) => call.method === "orchestrator.start");
    expect(startCall?.params).toMatchObject({ orchestrator_id: "orch-1" });
    const startedWorkers = (startCall?.params as { workers?: Array<{ summary?: string }> } | undefined)?.workers;
    expect(startedWorkers?.[0]?.summary).toBe("Second worker");
  });

  it("stops the orchestrator with the selected id", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "orchestrator.list") return { orchestrators: [orchestrator()] };
      if (method === "orchestrator.stop") {
        return {
          orchestrator: orchestrator({ state: "cancelled" }),
          stopped_workers: ["worker-a"],
        };
      }
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();

    const stop = container.querySelector('[data-testid="orchestrator-stop-orch-1"]') as HTMLButtonElement;
    expect(stop).toBeTruthy();
    await act(async () => {
      stop.click();
    });
    await settle(40);
    expect(calls.some((call) => call.method === "orchestrator.stop" && call.params?.orchestrator_id === "orch-1")).toBe(true);
    expect(container.querySelector('[data-testid="orchestrator-run-orch-1"]')?.getAttribute("data-state")).toBe("cancelled");
  });

  it("stops one orchestrated worker by run id without cancelling the orchestrator", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    let listCalls = 0;
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "orchestrator.list") {
        listCalls += 1;
        if (listCalls === 1) return { orchestrators: [orchestrator()] };
        const base = orchestrator();
        return {
          orchestrators: [
            orchestrator({
              workers: [
                {
                  ...base.workers[0],
                  status: "stopped",
                  process_tree_gone: true,
                  exit_code: null,
                  finished_at_ms: 2_000_000,
                },
                base.workers[1],
              ],
            }),
          ],
        };
      }
      if (method === "run.stop") return { run_id: params?.run_id, status: "stopped" };
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();

    expect(container.querySelector('[data-testid="worker-stop-worker-b"]')).toBeNull();
    const stop = container.querySelector('[data-testid="worker-stop-worker-a"]') as HTMLButtonElement;
    expect(stop).toBeTruthy();
    await act(async () => {
      stop.click();
    });
    await settle(40);

    expect(calls.some((call) => call.method === "run.stop" && call.params?.run_id === "run-a")).toBe(true);
    expect(calls.some((call) => call.method === "orchestrator.stop")).toBe(false);
    expect(container.querySelector('[data-testid="worker-card-worker-a"]')?.getAttribute("data-status")).toBe("stopped");
    expect(container.querySelector('[data-testid="worker-stop-worker-a"]')).toBeNull();
    expect(container.querySelector('[data-testid="orchestrator-run-orch-1"]')?.getAttribute("data-state")).toBe("running");
  });

  it("keeps the worker active and reports a toast when the worker stop fails", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const errorSpy = vi.spyOn(toast, "error");
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "orchestrator.list") return { orchestrators: [orchestrator()] };
      if (method === "run.stop") throw new Error("worker already finished");
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();

    const stop = container.querySelector('[data-testid="worker-stop-worker-a"]') as HTMLButtonElement;
    await act(async () => {
      stop.click();
    });
    await settle(40);

    expect(calls.some((call) => call.method === "run.stop" && call.params?.run_id === "run-a")).toBe(true);
    expect(errorSpy).toHaveBeenCalledWith("worker already finished");
    expect(container.querySelector('[data-testid="worker-card-worker-a"]')?.getAttribute("data-status")).toBe("working");
    expect((container.querySelector('[data-testid="worker-stop-worker-a"]') as HTMLButtonElement).disabled).toBe(false);
  });

  it("steers only the chosen active worker and shows the recorded steer on its card", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    let listCalls = 0;
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "orchestrator.list") {
        listCalls += 1;
        if (listCalls === 1) return { orchestrators: [orchestrator()] };
        const base = orchestrator();
        return {
          orchestrators: [
            orchestrator({
              workers: [
                {
                  ...base.workers[0],
                  steers: [
                    {
                      steer_id: "s-1",
                      run_id: "run-a",
                      thread_id: "worker-thread-a",
                      instruction: "focus on the parser tests",
                      effective_permission_mode: "supervised",
                      created_at_ms: 1_000_100,
                    },
                  ],
                },
                base.workers[1],
              ],
            }),
          ],
        };
      }
      if (method === "orchestrator.worker.steer") return { steer: { steer_id: "s-1" } };
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();

    expect(container.querySelector('[data-testid="worker-steer-toggle-worker-b"]')).toBeNull();
    expect(container.querySelector('[data-testid="worker-steer-record-worker-a"]')).toBeNull();
    const toggle = container.querySelector('[data-testid="worker-steer-toggle-worker-a"]') as HTMLButtonElement;
    expect(toggle).toBeTruthy();
    await act(async () => {
      toggle.click();
    });
    await settle();

    const input = container.querySelector('[data-testid="worker-steer-input-worker-a"]') as HTMLInputElement;
    expect(input).toBeTruthy();
    const send = container.querySelector('[data-testid="worker-steer-send-worker-a"]') as HTMLButtonElement;
    expect(send.disabled).toBe(true);
    await act(async () => {
      setNativeValue(input, "focus on the parser tests");
    });
    await settle();
    expect(send.disabled).toBe(false);
    await act(async () => {
      container
        .querySelector('[data-testid="worker-steer-form-worker-a"]')
        ?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle(40);

    expect(
      calls.some(
        (call) =>
          call.method === "orchestrator.worker.steer" &&
          call.params?.orchestrator_id === "orch-1" &&
          call.params?.worker_id === "worker-a" &&
          call.params?.instruction === "focus on the parser tests" &&
          call.params?.permission_mode === "supervised",
      ),
    ).toBe(true);
    expect(calls.some((call) => call.method === "run.stop")).toBe(false);
    expect(calls.some((call) => call.method === "orchestrator.worker.steer" && call.params?.worker_id === "worker-b")).toBe(false);
    const record = container.querySelector('[data-testid="worker-steer-record-worker-a"]');
    expect(record?.textContent).toContain("focus on the parser tests");
    expect(container.querySelector('[data-testid="worker-steer-record-worker-b"]')).toBeNull();
  });

  it("keeps the steer form open and reports an inline error when the runtime refuses the steer", async () => {
    const errorSpy = vi.spyOn(toast, "error");
    const broker = makeMockBroker(async (method) => {
      if (method === "orchestrator.list") return { orchestrators: [orchestrator()] };
      if (method === "orchestrator.worker.steer") throw new Error("steer_terminal_worker: cannot steer a terminal worker");
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();
    await act(async () => {
      (container.querySelector('[data-testid="worker-steer-toggle-worker-a"]') as HTMLButtonElement).click();
    });
    await settle();
    const input = container.querySelector('[data-testid="worker-steer-input-worker-a"]') as HTMLInputElement;
    await act(async () => {
      setNativeValue(input, "try again");
    });
    await settle();
    await act(async () => {
      container
        .querySelector('[data-testid="worker-steer-form-worker-a"]')
        ?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle(40);

    expect(errorSpy).toHaveBeenCalledWith("steer_terminal_worker: cannot steer a terminal worker");
    expect(container.querySelector('[data-testid="worker-steer-error-worker-a"]')?.textContent).toContain("Steer was not recorded");
    expect(container.querySelector('[data-testid="worker-steer-form-worker-a"]')).toBeTruthy();
    expect(container.querySelector('[data-testid="worker-steer-record-worker-a"]')).toBeNull();
  });

  it("shows the empty state and a retryable error state", async () => {
    let fail = true;
    const broker = makeMockBroker(async (method) => {
      if (method === "orchestrator.list") {
        if (fail) throw new Error("broker unavailable");
        return { orchestrators: [] };
      }
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();

    expect(container.textContent).toContain("broker unavailable");
    fail = false;
    const retry = Array.from(container.querySelectorAll("button")).find((button) => button.textContent?.includes("Retry"));
    expect(retry).toBeTruthy();
    await act(async () => {
      retry!.click();
    });
    await settle();
    expect(container.textContent).toContain("No orchestrated workers yet");
  });

  it("shows a calm unavailable notice when the broker does not implement orchestrator methods", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "orchestrator.list") {
        throw new BrokerError({
          message: "unsupported message type: orchestrator.list",
          code: "invalid_request",
          method: "orchestrator.list",
          request_id: "orchestrator-list-1",
        });
      }
      return {};
    });
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();

    const notice = container.querySelector('[data-testid="orchestrator-unsupported"]') as HTMLElement;
    expect(notice).toBeTruthy();
    expect(notice.textContent).toContain("This runtime does not support orchestrated workers.");
    expect(container.textContent).not.toContain("The runtime rejected the request as invalid");
    expect(container.querySelector('[data-testid="orchestrator-launch"]')).toBeNull();
    expect(Array.from(container.querySelectorAll("button")).some((button) => button.textContent?.includes("Retry"))).toBe(false);
  });

  it("shows the disconnected notice without a connected broker", async () => {
    const broker = makeMockBroker(async () => ({}), "disconnected");
    await act(async () => {
      root.render(<OrchestratorPanel broker={broker} thread={thread} onOpenThread={() => undefined} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect to the broker to launch and observe workers.");
  });
});
