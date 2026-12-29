import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, Capabilities, HarnessCapability, Selection } from "../lib/protocol";
import type { AgentRun, RunSubagent, Thread as WorkspaceThread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { ThreadsView } from "./Views";

function makeEventBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>) {
  let listener: ((event: any) => void | Promise<void>) | null = null;
  const broker = {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => handler(method, params)),
    onEvent: vi.fn((callback: (event: any) => void | Promise<void>) => {
      listener = callback;
      return () => {
        if (listener === callback) listener = null;
      };
    }),
    onStatus: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
  return {
    broker,
    emit: async (event: unknown) => {
      if (!listener) throw new Error("event listener not registered");
      await act(async () => {
        await listener?.(event);
      });
    },
  };
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const testHarness: HarnessCapability = {
  id: "codex",
  name: "Codex CLI",
  kind: "local",
  available: true,
  models: [{ id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "high", name: "High" }], image_support: false }],
  permission_modes: [{ id: "supervised", name: "Supervised", terminal: "supervised" }],
  supports: { agent_run: true },
  rate_limits: {},
};

const testCapabilities: Capabilities = {
  protocol: 1,
  host: { id: "host-1", name: "test-host", platform: "darwin", release: "test", pid: 1, default_cwd: "/tmp", broker_rss_bytes: 1 },
  harnesses: [testHarness],
  providers: {},
};

const testSelection: Selection = {
  harness_id: "codex",
  model_id: "gpt-5-codex",
  effort_id: "high",
  permission_mode: "supervised",
  provider_id: "openai",
};

function makeThread(): WorkspaceThread {
  return {
    thread_id: "t-1",
    title: "Parallel workers",
    project: "openbrowser",
    branch: "feat/workers",
    worktree: "/tmp/worktrees/workers",
    pr_url: "",
    harness_id: "codex",
    model_id: "gpt-5-codex",
    effort_id: "high",
    permission_mode: "supervised",
    status: "working",
    pinned: false,
    snoozed_until_ms: null,
    archived: false,
    created_at_ms: 1,
    updated_at_ms: Date.now() - 60_000,
    pending_queue_count: 0,
    draft: false,
  };
}

function makeWorker(overrides: Partial<RunSubagent> = {}): RunSubagent {
  return {
    agent_id: "worker-tax",
    name: "tax-rules",
    harness_id: "codex",
    model_id: "gpt-5-codex",
    task: "Fix EU tax",
    status: "working",
    summary: "Inspecting checkout tax rules",
    action: "spawn_agent",
    call_id: "call-1",
    permission_mode: "supervised",
    started_at_ms: 1_000,
    updated_at_ms: 1_000,
    finished_at_ms: null,
    ...overrides,
  };
}

function makeRun(worker: RunSubagent, overrides: Partial<AgentRun> = {}): AgentRun {
  return {
    run_id: "r-1",
    thread_id: "t-1",
    harness_id: "codex",
    model_id: "gpt-5-codex",
    effort_id: "high",
    permission_mode: "supervised",
    provider_id: "openai",
    cwd: "/tmp",
    prompt_sha256: "0".repeat(64),
    prompt_chars: 5,
    provenance: {},
    command_preview: [],
    status: "streaming",
    created_at_ms: 1,
    updated_at_ms: 1_000,
    started_at_ms: 1_000,
    finished_at_ms: null,
    terminal_id: "term-1",
    pid: 100,
    pgid: 100,
    exit_code: null,
    assistant_text: "",
    assistant_chars: 0,
    assistant_sha256: null,
    raw_output: "",
    output_truncated: false,
    tools: [],
    subagents: [worker],
    usage: {},
    harness_session_id: null,
    error: null,
    receipt: null,
    assistant_message_id: null,
    ...overrides,
  };
}

function baseHandler(run: AgentRun) {
  return async (method: string) => {
    if (method === "thread.get") return { messages: [], queue: null };
    if (method === "run.list") return { runs: [run] };
    if (method === "run.get") return { run };
    if (method === "audit.list") return { events: [] };
    if (method === "thread.queue.list") return { queue: null };
    return {};
  };
}

describe("run snapshot ordering", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
      tabs: [],
      windows: [],
      scope: new Map(),
      preferences: {},
      composerRequest: null,
      runSnapshot: null,
    });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  it("keeps a completed worker's summary when a stale active event arrives later", async () => {
    const completed = makeWorker({
      status: "completed",
      summary: "Done. Sent the result to the coordinator.",
      action: "wait",
      updated_at_ms: 2_000,
      finished_at_ms: 2_000,
    });
    const run = makeRun(completed, { updated_at_ms: 2_000 });
    const { broker, emit } = makeEventBroker(baseHandler(run));
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();
    expect(useWorkspaceStore.getState().runSnapshot?.subagents[0].summary).toBe("Done. Sent the result to the coordinator.");

    await emit({
      v: 1,
      schema: 1,
      type: "event",
      seq: 10,
      ts: 2_100,
      event: "run.subagent",
      payload: {
        thread_id: "t-1",
        run_id: "r-1",
        surface: null,
        subagent: makeWorker({
          status: "working",
          summary: "Inspecting checkout tax rules",
          action: "spawn_agent",
          updated_at_ms: 2_000,
        }),
      },
    });
    await settle();
    const worker = useWorkspaceStore.getState().runSnapshot?.subagents[0];
    expect(worker).toMatchObject({
      status: "completed",
      summary: "Done. Sent the result to the coordinator.",
      action: "wait",
    });
  });

  it("does not regress live workers when an older run.get response resolves late", async () => {
    const initial = makeRun(makeWorker());
    let holdRunGet = false;
    let resolveHeld: ((value: { run: AgentRun }) => void) | null = null;
    const handler = async (method: string) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [initial] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.get") {
        if (holdRunGet && !resolveHeld) {
          holdRunGet = false;
          return await new Promise<{ run: AgentRun }>((resolve) => {
            resolveHeld = resolve;
          });
        }
        return { run: initial };
      }
      return {};
    };
    const { broker, emit } = makeEventBroker(handler);
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();

    holdRunGet = true;
    await emit({
      v: 1,
      schema: 1,
      type: "event",
      seq: 11,
      ts: 2_000,
      event: "run.requested",
      payload: { thread_id: "t-1", run_id: "r-1", surface: null },
    });
    await settle();
    expect(resolveHeld).not.toBeNull();

    await emit({
      v: 1,
      schema: 1,
      type: "event",
      seq: 12,
      ts: 2_100,
      event: "run.subagent",
      payload: {
        thread_id: "t-1",
        run_id: "r-1",
        surface: null,
        subagent: makeWorker({
          status: "completed",
          summary: "Done. Sent the result to the coordinator.",
          action: "wait",
          updated_at_ms: 2_000,
          finished_at_ms: 2_000,
        }),
      },
    });
    await act(async () => {
      resolveHeld?.({ run: initial });
    });
    await settle(30);
    const worker = useWorkspaceStore.getState().runSnapshot?.subagents[0];
    expect(worker).toMatchObject({
      status: "completed",
      summary: "Done. Sent the result to the coordinator.",
      action: "wait",
    });
  });
});
