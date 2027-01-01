import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, Capabilities, Selection } from "../lib/protocol";
import type { Thread as WorkspaceThread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { ThreadsView } from "./Views";

type Call = { method: string; params?: Record<string, unknown> };

function setNativeValue(el: HTMLTextAreaElement, value: string) {
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const host = { id: "host-1", name: "test-host", platform: "darwin", release: "test", pid: 1, default_cwd: "/tmp", broker_rss_bytes: 1 };

const codex = {
  id: "codex",
  name: "Codex",
  kind: "local",
  available: true,
  models: [{ id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "high", name: "High" }], image_support: false }],
  permission_modes: [
    { id: "supervised", name: "Supervised", terminal: "approval-required" },
    { id: "full-access", name: "Full access", terminal: "no-approval" },
  ],
  supports: { agent_run: true, subagents: false },
  rate_limits: {},
};

const withAgent: Capabilities = { protocol: 1, host, harnesses: [codex] };
const withoutAgent: Capabilities = { protocol: 1, host, harnesses: [] };
const selection: Selection = { harness_id: "codex", model_id: "gpt-5-codex", effort_id: "high", permission_mode: "full-access", provider_id: "openai" };

function makeThread(overrides: Partial<WorkspaceThread> = {}): WorkspaceThread {
  return {
    thread_id: "t-1",
    title: "Checkout bug",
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

const pending = {
  request_id: "req-1",
  command_hash: "hash-1",
  argv: ["/bin/sh", "-c", "ls -la"],
  cwd: "/Users/a/code/shop",
  env_keys: [],
  permission_mode: "supervised",
  provenance: { kind: "user", surface: "thread-composer" },
  timeout_seconds: 60,
  requires_approval: true,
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

describe("a command typed with an exclamation mark", () => {
  let container: HTMLDivElement;
  let root: Root;
  let calls: Call[];
  let onRunTerminal: ReturnType<typeof vi.fn<() => void>>;
  let terminalReply: () => Record<string, unknown>;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: withAgent,
      selection,
      host,
      tabs: [],
      windows: [],
      scope: new Map(),
      preferences: {},
      composerRequest: null,
      terminalRequest: null,
      terminal: null,
      stop: null,
    });
    installChrome();
    calls = [];
    onRunTerminal = vi.fn<() => void>();
    terminalReply = () => pending;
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

  async function mount(thread: WorkspaceThread, options: { running?: boolean } = {}) {
    const broker = {
      status: "connected",
      request: vi.fn(async (method: string, params?: Record<string, unknown>) => {
        calls.push({ method, params });
        if (method === "thread.get") return { messages: [], queue: null, has_more: false };
        if (method === "run.list") {
          return options.running
            ? { runs: [{ run_id: "r-1", thread_id: thread.thread_id, status: "running", created_at_ms: 1, updated_at_ms: 2, started_at_ms: 1 }] }
            : { runs: [] };
        }
        if (method === "audit.list") return { events: [] };
        if (method === "thread.queue.list") return { queue: null };
        if (method === "terminal.request") return terminalReply();
        return {};
      }),
      requestWithOperation: vi.fn(async () => ({})),
      onEvent: vi.fn(() => () => undefined),
    } as unknown as BrokerClient;
    act(() => {
      root.render(<ThreadsView broker={broker} thread={thread} onRefresh={vi.fn()} onRunTerminal={onRunTerminal} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    return broker;
  }

  const box = () => container.querySelector("#thread-composer") as HTMLTextAreaElement;
  const sendButton = () => container.querySelector("[data-testid=send-message]") as HTMLButtonElement | null;
  const asked = () => calls.filter((call) => call.method === "terminal.request");

  async function type(text: string) {
    await act(async () => setNativeValue(box(), text));
    await settle();
  }

  async function press() {
    await act(async () => sendButton()!.click());
    await settle(40);
  }

  it("asks the broker to run the command and opens the Terminal tab for the approval", async () => {
    await mount(makeThread());
    await type("!ls -la");
    await press();
    expect(asked()).toHaveLength(1);
    expect(asked()[0]!.params).toEqual({
      argv: ["/bin/sh", "-c", "ls -la"],
      env_keys: [],
      thread_id: "t-1",
      permission_mode: "supervised",
      provenance: { kind: "user", surface: "thread-composer" },
    });
    expect(onRunTerminal).toHaveBeenCalledTimes(1);
    expect(useWorkspaceStore.getState().terminalRequest?.request_id).toBe("req-1");
    expect(box().value).toBe("");
  });

  it("is never a message for the agent", async () => {
    await mount(makeThread());
    await type("!ls -la");
    await press();
    const methods = calls.map((call) => call.method);
    expect(methods).not.toContain("run.start");
    expect(methods).not.toContain("thread.message");
    expect(methods).not.toContain("thread.update");
    expect(methods).not.toContain("terminal.start");
  });

  it("asks for approval even when the agent has full access", async () => {
    await mount(makeThread({ permission_mode: "full-access" }));
    expect(useWorkspaceStore.getState().selection?.permission_mode).toBe("full-access");
    await type("!rm -rf build");
    await press();
    expect(useWorkspaceStore.getState().selection?.permission_mode).toBe("full-access");
    expect(asked()[0]!.params?.permission_mode).toBe("supervised");
  });

  it("uses the PowerShell command line on Windows", async () => {
    useWorkspaceStore.setState({ host: { ...host, platform: "windows" } });
    await mount(makeThread());
    await type("!dir");
    await press();
    expect(asked()[0]!.params?.argv).toEqual(["powershell.exe", "-NoProfile", "-Command", "dir"]);
  });

  it("works when no agent is installed", async () => {
    useWorkspaceStore.setState({ capabilities: withoutAgent, selection: null });
    await mount(makeThread({ harness_id: "" }));
    await type("!git status");
    await press();
    expect(asked()).toHaveLength(1);
    expect(onRunTerminal).toHaveBeenCalledTimes(1);
  });

  it("works while an agent is running and does not become a queued follow-up", async () => {
    await mount(makeThread({ status: "working" }), { running: true });
    await type("!ls");
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle(40);
    expect(asked()).toHaveLength(1);
    expect(calls.map((call) => call.method)).not.toContain("thread.queue.add");
  });

  it("sends the command on Enter", async () => {
    await mount(makeThread());
    await type("!pwd");
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle(40);
    expect(asked()).toHaveLength(1);
  });

  it("does nothing for a bare exclamation mark and leaves it in the box", async () => {
    await mount(makeThread());
    await type("!");
    expect(sendButton()!.disabled).toBe(true);
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle(40);
    expect(asked()).toHaveLength(0);
    expect(calls.map((call) => call.method)).not.toContain("thread.message");
    expect(box().value).toBe("!");
  });

  it("says where the command runs while it is being typed", async () => {
    await mount(makeThread());
    expect(container.querySelector("[data-testid=command-note]")).toBeNull();
    await type("!ls");
    expect(container.querySelector("[data-testid=command-note]")?.textContent).toBe("Runs in the Terminal tab after you approve it.");
    expect(sendButton()!.getAttribute("aria-label")).toBe("Ask to run");
    await type("ls");
    expect(container.querySelector("[data-testid=command-note]")).toBeNull();
    expect(sendButton()!.getAttribute("aria-label")).toBe("Send message");
  });

  it("gives the text back and says so when the broker refuses", async () => {
    terminalReply = () => {
      throw new Error("That folder is not there anymore");
    };
    await mount(makeThread());
    await type("!ls");
    await press();
    expect(onRunTerminal).not.toHaveBeenCalled();
    expect(useWorkspaceStore.getState().terminalRequest).toBeNull();
    expect(box().value).toBe("!ls");
  });

  it("does not replace a command that waits for approval", async () => {
    await mount(makeThread());
    await type("!ls");
    await press();
    expect(asked()).toHaveLength(1);
    await type("!pwd");
    expect(sendButton()!.disabled).toBe(true);
    expect(container.querySelector("[data-testid=command-note]")?.textContent).toBe("A command is waiting for approval in the Terminal tab.");
    await press();
    expect(asked()).toHaveLength(1);
    expect(useWorkspaceStore.getState().terminalRequest?.request_id).toBe("req-1");
    expect(box().value).toBe("!pwd");
  });

  it("does not forget a command that is running, so it can still be stopped", async () => {
    useWorkspaceStore.setState({ terminal: { terminal_id: "term-1", pid: 42, pgid: 42, started_at_ms: 1 } });
    await mount(makeThread());
    await type("!ls");
    expect(sendButton()!.disabled).toBe(true);
    expect(container.querySelector("[data-testid=command-note]")?.textContent).toBe("A command is running in the Terminal tab. Stop it first.");
    await press();
    expect(asked()).toHaveLength(0);
    expect(useWorkspaceStore.getState().terminal?.terminal_id).toBe("term-1");
  });

  it("can ask again after the earlier command is finished", async () => {
    await mount(makeThread());
    await type("!ls");
    await press();
    act(() => useWorkspaceStore.getState().setTerminalRequest(null));
    await settle();
    await type("!pwd");
    expect(sendButton()!.disabled).toBe(false);
    await press();
    expect(asked()).toHaveLength(2);
  });

  it("keeps a question that only contains an exclamation mark as a question", async () => {
    await mount(makeThread());
    await type("why does the build fail!");
    await press();
    expect(asked()).toHaveLength(0);
    expect(calls.map((call) => call.method)).toContain("run.start");
  });
});

describe("a thread whose agent is no longer offered", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: withAgent,
      selection: { ...selection, permission_mode: "supervised" },
      host,
      tabs: [],
      windows: [],
      scope: new Map(),
      preferences: {},
      composerRequest: null,
    });
    installChrome();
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

  it("moves to an agent that can answer", async () => {
    const broker = {
      status: "connected",
      request: vi.fn(async (method: string) => {
        if (method === "thread.get") return { messages: [], queue: null, has_more: false };
        if (method === "run.list") return { runs: [] };
        if (method === "audit.list") return { events: [] };
        if (method === "thread.queue.list") return { queue: null };
        return {};
      }),
      requestWithOperation: vi.fn(async () => ({})),
      onEvent: vi.fn(() => () => undefined),
    } as unknown as BrokerClient;
    const thread = makeThread({ harness_id: "local-terminal", model_id: "none", effort_id: "fixed" });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={thread} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    expect(useWorkspaceStore.getState().selection?.harness_id).toBe("codex");
    expect(useWorkspaceStore.getState().selection?.model_id).toBe("gpt-5-codex");
    expect(container.querySelector("[data-testid=send-message]")?.getAttribute("aria-label")).toBe("Send message");
  });
});
