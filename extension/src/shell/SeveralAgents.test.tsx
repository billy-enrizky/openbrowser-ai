import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, Capabilities, HarnessCapability, Selection } from "../lib/protocol";
import type { AgentRun, Thread as WorkspaceThread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { ThreadsView } from "./Views";

function setNativeValue(el: HTMLTextAreaElement | HTMLInputElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>) {
  return {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => handler(method, params)),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const codexHarness: HarnessCapability = {
  id: "codex",
  name: "Codex CLI",
  kind: "local",
  available: true,
  models: [{ id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "high", name: "High" }], image_support: false }],
  permission_modes: [{ id: "supervised", name: "Supervised", terminal: "supervised" }],
  supports: { agent_run: true, subagents: true },
  rate_limits: {},
};

const opencodeHarness: HarnessCapability = {
  id: "opencode",
  name: "OpenCode",
  kind: "local",
  available: true,
  models: [{ id: "default", name: "Default", provider: "opencode", efforts: [{ id: "default", name: "Default" }], image_support: false }],
  permission_modes: [{ id: "supervised", name: "Supervised", terminal: "supervised" }],
  supports: { agent_run: true, subagents: false },
  rate_limits: {},
};

const testCapabilities: Capabilities = {
  protocol: 1,
  host: { id: "host-1", name: "test-host", platform: "darwin", release: "test", pid: 1, default_cwd: "/tmp", broker_rss_bytes: 1 },
  harnesses: [codexHarness, opencodeHarness],
  providers: {},
};

const codexSelection: Selection = {
  harness_id: "codex",
  model_id: "gpt-5-codex",
  effort_id: "high",
  permission_mode: "supervised",
  provider_id: "openai",
};

const opencodeSelection: Selection = {
  harness_id: "opencode",
  model_id: "default",
  effort_id: "default",
  permission_mode: "supervised",
  provider_id: "opencode",
};

function makeThread(overrides: Partial<WorkspaceThread> = {}): WorkspaceThread {
  return {
    thread_id: "t-1",
    title: "Split the release work",
    project: "openbrowser",
    branch: "feat/several-agents",
    worktree: "/tmp/worktrees/several",
    pr_url: "",
    harness_id: "codex",
    model_id: "gpt-5-codex",
    effort_id: "high",
    permission_mode: "supervised",
    status: "settled",
    pinned: false,
    snoozed_until_ms: null,
    archived: false,
    created_at_ms: 1,
    updated_at_ms: Date.now() - 60_000,
    pending_queue_count: 0,
    draft: false,
    ...overrides,
  };
}

function makeRun(overrides: Partial<AgentRun> = {}): AgentRun {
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
    status: "completed",
    created_at_ms: 1,
    updated_at_ms: 2,
    started_at_ms: 1,
    finished_at_ms: 2,
    terminal_id: "term-1",
    pid: 100,
    pgid: 100,
    exit_code: 0,
    assistant_text: "",
    assistant_chars: 0,
    assistant_sha256: null,
    raw_output: "",
    output_truncated: false,
    tools: [],
    subagents: [],
    usage: {},
    harness_session_id: null,
    error: null,
    receipt: null,
    assistant_message_id: null,
    ...overrides,
  };
}

function installChrome() {
  const values: Record<string, unknown> = {};
  const local = {
    get: vi.fn(async (key: string) => ({ [key]: values[key] })),
    set: vi.fn(async (update: Record<string, unknown>) => {
      Object.assign(values, update);
    }),
    remove: vi.fn(async (key: string) => {
      delete values[key];
    }),
  };
  vi.stubGlobal("chrome", {
    storage: { local },
    tabs: { query: vi.fn(async () => []) },
    windows: { getAll: vi.fn(async () => []) },
    runtime: { getURL: (path: string) => `chrome-extension://testextension/${path}`, sendMessage: vi.fn(async () => ({ ok: true, grants: [] })) },
  });
}

function baseStoreState() {
  return {
    status: "connected" as const,
    capabilities: testCapabilities,
    selection: codexSelection,
    host: testCapabilities.host,
    tabs: [],
    windows: [],
    scope: new Map(),
    preferences: {},
    composerRequest: null,
  };
}

describe("the Several agents switch", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState(baseStoreState());
    installChrome();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  const idleBroker = () =>
    makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.start") return makeRun();
      return {};
    });

  it("shows the switch only for an agent that reports helpers", async () => {
    const broker = idleBroker();
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();

    const toggle = container.querySelector("[data-testid=thread-several-agents]") as HTMLButtonElement;
    expect(toggle).not.toBeNull();
    expect(toggle.textContent).toContain("Several agents");
    expect(toggle.getAttribute("aria-pressed")).toBe("false");

    await act(async () => {
      useWorkspaceStore.setState({ selection: opencodeSelection });
    });
    await settle();
    expect(container.querySelector("[data-testid=thread-several-agents]")).toBeNull();
  });

  it("turns the switch on for the thread and sends it with the run", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.start") return makeRun();
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();

    const toggle = container.querySelector("[data-testid=thread-several-agents]") as HTMLButtonElement;
    await act(async () => {
      toggle.click();
    });
    await settle();
    const patch = calls.find((call) => call.method === "thread.update");
    expect(patch?.params).toEqual({ thread_id: "t-1", patch: { several_agents: true } });

    // The thread remembers it: opening it again shows the switch on.
    await act(async () => {
      root.unmount();
    });
    root = createRoot(container);
    useWorkspaceStore.setState(baseStoreState());
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread({ several_agents: true })} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const remembered = container.querySelector("[data-testid=thread-several-agents]") as HTMLButtonElement;
    expect(remembered.getAttribute("aria-pressed")).toBe("true");

    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Split this into two parts");
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=send-message]") as HTMLButtonElement).click();
    });
    await settle(40);
    const start = calls.find((call) => call.method === "run.start");
    expect(start?.params?.several_agents).toBe(true);
  });

  it("shows a spinner on the pin button while the thread update is in flight", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "thread.update") {
        await gate;
        return {};
      }
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const pin = container.querySelector("[data-testid=thread-pin]") as HTMLButtonElement;
    expect(pin.textContent).toContain("Pin");
    await act(async () => {
      pin.click();
    });
    await settle();
    expect(pin.disabled).toBe(true);
    expect(pin.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await settle();
    expect(pin.disabled).toBe(false);
    expect(pin.querySelector(".spinner")).toBeNull();
  });

  it("shows a spinner on the Several agents switch while the thread update is in flight", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "thread.update") {
        await gate;
        return {};
      }
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const toggle = container.querySelector("[data-testid=thread-several-agents]") as HTMLButtonElement;
    await act(async () => {
      toggle.click();
    });
    await settle();
    expect(toggle.disabled).toBe(true);
    expect(toggle.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await settle();
    expect(toggle.disabled).toBe(false);
    expect(toggle.querySelector(".spinner")).toBeNull();
  });

  it("shows the helpers of a run with their name and state", async () => {
    const runWithHelpers = makeRun({
      status: "running",
      subagents: [
        {
          agent_id: "worker-tax",
          name: "tax-rules",
          harness_id: "codex",
          model_id: "gpt-5-codex",
          task: "Fix EU tax",
          status: "working",
          summary: "Inspecting",
          action: "spawn_agent",
          call_id: "call-1",
          permission_mode: "supervised",
          started_at_ms: 1,
          updated_at_ms: 2,
          finished_at_ms: null,
        },
      ],
    });
    useWorkspaceStore.setState({ preferences: { subagent_surface: "inline" } });
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [runWithHelpers] };
      if (method === "run.get") return { run: runWithHelpers };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread({ several_agents: true })} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();

    const worker = container.querySelector("[data-testid=run-worker-worker-tax]");
    expect(worker).not.toBeNull();
    expect(worker?.textContent).toContain("Started tax-rules");
    expect(worker?.textContent).toContain("Working");
  });
});
