import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, Capabilities, Selection } from "../lib/protocol";
import type { Thread as WorkspaceThread, ThreadMessage } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { ThreadsView } from "./Views";

type Call = { method: string; params?: Record<string, unknown> };

function setNativeValue(el: HTMLTextAreaElement | HTMLInputElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, "value")?.set?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const capabilities: Capabilities = {
  protocol: 1,
  host: { id: "host-1", name: "test-host", platform: "darwin", release: "test", pid: 1, default_cwd: "/tmp", broker_rss_bytes: 1 },
  harnesses: [
    {
      id: "codex",
      name: "Codex CLI",
      kind: "local",
      available: true,
      models: [{ id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "high", name: "High" }], image_support: false }],
      permission_modes: [{ id: "supervised", name: "Supervised", terminal: "supervised" }],
      supports: { agent_run: true, subagents: false },
      rate_limits: {},
    },
  ],
};

const selection: Selection = { harness_id: "codex", model_id: "gpt-5-codex", effort_id: "high", permission_mode: "supervised", provider_id: "openai" };

function makeThread(overrides: Partial<WorkspaceThread> = {}): WorkspaceThread {
  return {
    thread_id: "t-1",
    title: "shop thread",
    project: "/Users/a/code/shop",
    branch: "main",
    worktree: "",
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

const oldMessage: ThreadMessage = {
  message_id: "m-1",
  thread_id: "t-1",
  role: "user",
  kind: "chat",
  content: "Earlier question",
  ts: 1,
  created_at_ms: 1,
  metadata: {},
};

function installChrome() {
  const values: Record<string, unknown> = {};
  vi.stubGlobal("chrome", {
    storage: {
      local: {
        get: vi.fn(async (key: string) => ({ [key]: values[key] })),
        set: vi.fn(async (update: Record<string, unknown>) => void Object.assign(values, update)),
        remove: vi.fn(async (key: string) => void delete values[key]),
      },
    },
    tabs: { query: vi.fn(async () => []) },
    windows: { getAll: vi.fn(async () => []) },
    runtime: { getURL: (path: string) => `chrome-extension://testextension/${path}`, sendMessage: vi.fn(async () => ({ ok: true, grants: [] })) },
  });
}

describe("naming a thread", () => {
  let container: HTMLDivElement;
  let root: Root;
  let calls: Call[];

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({
      status: "connected",
      capabilities,
      selection,
      host: capabilities.host,
      tabs: [],
      windows: [],
      scope: new Map(),
      preferences: {},
      composerRequest: null,
    });
    installChrome();
    calls = [];
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function brokerWith(messages: ThreadMessage[]) {
    return {
      status: "connected",
      request: vi.fn(async (method: string, params?: Record<string, unknown>) => {
        calls.push({ method, params });
        if (method === "thread.get") return { messages, queue: null, has_more: false };
        if (method === "run.list") return { runs: [] };
        if (method === "audit.list") return { events: [] };
        if (method === "thread.queue.list") return { queue: null };
        if (method === "run.start") throw new Error("no agent in this test");
        return {};
      }),
      requestWithOperation: vi.fn(async () => ({})),
      onEvent: vi.fn(() => () => undefined),
    } as unknown as BrokerClient;
  }

  async function mount(thread: WorkspaceThread, messages: ThreadMessage[]) {
    const broker = brokerWith(messages);
    act(() => {
      root.render(<ThreadsView broker={broker} thread={thread} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    return broker;
  }

  async function send(text: string) {
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => setNativeValue(textarea, text));
    await settle();
    await act(async () => (container.querySelector("[data-testid=send-message]") as HTMLButtonElement).click());
    await settle(40);
  }

  const titleUpdates = () => calls.filter((call) => call.method === "thread.update" && (call.params?.patch as { title?: string } | undefined)?.title);

  it("names a new thread after its first message", async () => {
    useWorkspaceStore.setState({ capabilities: null });
    await mount(makeThread(), []);
    await send("add a coupon code field to the cart\nkeep it simple");
    expect(titleUpdates()).toHaveLength(1);
    expect(titleUpdates()[0]!.params).toEqual({ thread_id: "t-1", patch: { title: "Add a coupon code field to the cart" } });
  });

  it("keeps a name the person chose", async () => {
    useWorkspaceStore.setState({ capabilities: null });
    await mount(makeThread({ title: "Checkout bug" }), []);
    await send("add a coupon code field");
    expect(titleUpdates()).toHaveLength(0);
  });

  it("keeps the name of a thread that already has messages", async () => {
    useWorkspaceStore.setState({ capabilities: null });
    await mount(makeThread(), [oldMessage]);
    await send("one more thing");
    expect(titleUpdates()).toHaveLength(0);
  });

  it("does not name the thread while the person is renaming it", async () => {
    useWorkspaceStore.setState({ capabilities: null });
    await mount(makeThread(), []);
    await act(async () => (container.querySelector("[data-testid=thread-title]") as HTMLButtonElement).click());
    await send("add a coupon code field");
    expect(calls.map((c) => c.method)).toContain("thread.message");
    expect(titleUpdates()).toHaveLength(0);
  });

  it("does not name the thread when a fresh read shows a chosen name", async () => {
    useWorkspaceStore.setState({ capabilities: null });
    const broker = await mount(makeThread(), []);
    const request = broker.request as unknown as ReturnType<typeof vi.fn>;
    const before = request.getMockImplementation() as (method: string, params?: Record<string, unknown>) => Promise<Record<string, unknown>>;
    request.mockImplementation(async (method: string, params?: Record<string, unknown>) => {
      const reply = await before(method, params);
      return method === "thread.get" ? { ...reply, thread: { title: "Picked by hand" } } : reply;
    });
    await send("add a coupon code field");
    expect(titleUpdates()).toHaveLength(0);
  });

  it("renames from the header with one update", async () => {
    await mount(makeThread(), []);
    await act(async () => (container.querySelector("[data-testid=thread-title]") as HTMLButtonElement).click());
    const input = container.querySelector("[data-testid=thread-title-input]") as HTMLInputElement;
    await act(async () => setNativeValue(input, "Coupon work"));
    await act(async () => {
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
    await settle();
    expect(titleUpdates()).toHaveLength(1);
    expect(titleUpdates()[0]!.params).toEqual({ thread_id: "t-1", patch: { title: "Coupon work" } });
  });
});
