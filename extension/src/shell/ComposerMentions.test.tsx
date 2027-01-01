import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, Capabilities, HarnessCapability, Selection } from "../lib/protocol";
import type { AgentRun, Thread as WorkspaceThread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { ThreadList } from "./ThreadList";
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
};

const testSelection: Selection = {
  harness_id: "codex",
  model_id: "gpt-5-codex",
  effort_id: "high",
  permission_mode: "supervised",
  provider_id: "openai",
};

function makeThread(overrides: Partial<WorkspaceThread> = {}): WorkspaceThread {
  return {
    thread_id: "t-1",
    title: "Fix queue drain",
    project: "openbrowser",
    branch: "feat/queue",
    worktree: "/tmp/worktrees/queue",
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

function makeRun(usage: Record<string, unknown>): AgentRun {
  return {
    run_id: "r-usage",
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
    usage,
    harness_session_id: null,
    error: null,
    receipt: null,
    assistant_message_id: null,
  };
}

function chromeTabs() {
  return [
    { id: 1, windowId: 1, title: "Release checklist", url: "https://example.com/private/checklist?token=secret", active: false, index: 0, pinned: false, mutedInfo: { muted: false }, audible: false, discarded: false, groupId: -1, status: "complete", documentId: "document-a" },
    { id: 2, windowId: 1, title: "Guide", url: "https://docs.example.com/guide?token=secret#frag", active: true, index: 1, pinned: false, mutedInfo: { muted: false }, audible: false, discarded: false, groupId: -1, status: "complete", documentId: "document-a" },
    { id: 3, windowId: 1, title: "Other", url: "https://other.example.com/private?secret=1#frag", active: false, index: 2, pinned: false, mutedInfo: { muted: false }, audible: false, discarded: false, groupId: -1, status: "complete", documentId: "document-b" },
  ] as unknown as chrome.tabs.Tab[];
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
  const sendMessage = vi.fn(async (_message: any): Promise<any> => ({ ok: true, grants: [] }));
  vi.stubGlobal("chrome", {
    storage: { local },
    tabs: {
      query: vi.fn(async () => chromeTabs()),
      get: vi.fn(async (id: number) => {
        const found = chromeTabs().find((tab) => tab.id === id);
        if (!found) throw new Error("Tab not found");
        return found;
      }),
    },
    windows: { getAll: vi.fn(async () => [{ id: 1, focused: true, type: "normal" }]) },
    runtime: { getURL: (path: string) => `chrome-extension://testextension/${path}`, sendMessage },
  });
  return { values, local, sendMessage };
}

function baseStoreState() {
  return {
    status: "connected" as const,
    capabilities: testCapabilities,
    selection: testSelection,
    host: testCapabilities.host,
    tabs: [],
    windows: [],
    scope: new Map(),
    preferences: {},
    composerRequest: null,
  };
}

describe("composer @ tab mentions and run defaults", () => {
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

  it("shows readable project names in the thread breadcrumb and composer context", async () => {
    const project = "/Users/test/work/harbor";
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread({ project })} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const breadcrumb = container.querySelector(".thread-breadcrumb > span") as HTMLElement;
    expect(breadcrumb.textContent).toBe("harbor");
    expect(breadcrumb.getAttribute("title")).toBe(project);
    const context = container.querySelector(`.composer-context [title="${project}"]`) as HTMLElement;
    expect(context.textContent).toContain("harbor");
  });

  it("opens a picker on @, selects with the keyboard, chips the mention, and sends safe provenance with no timeout", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.start") return makeRun({});
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();

    expect(container.querySelector("[data-testid=thread-timeout-select]")).toBeNull();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    expect(textarea.getAttribute("placeholder")).toContain("@ to mention a tab");

    await act(async () => {
      setNativeValue(textarea, "Summarize @");
    });
    await settle(40);
    expect(container.querySelector("[data-testid=composer-tab-mention-picker]")).not.toBeNull();

    await act(async () => {
      textarea.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
    });
    await act(async () => {
      textarea.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle(30);

    expect(textarea.value).toBe("Summarize @tab:2 ");
    expect(container.querySelector("[data-testid=composer-tab-mention-picker]")).toBeNull();
    expect(container.querySelector("[data-testid=composer-tab-mention-chip-2]")?.textContent).toContain("Guide");

    await act(async () => {
      (container.querySelector("[data-testid=send-message]") as HTMLButtonElement).click();
    });
    await settle(40);

    const start = calls.find((call) => call.method === "run.start");
    expect(start?.params?.timeout_seconds).toBe(0);
    expect((start?.params?.provenance as any)?.mentioned_tab_count).toBe(1);
    expect((start?.params?.provenance as any)?.mentioned_tabs).toBe("tab:2@https://docs.example.com#in-scope");
    expect((start?.params as any)?.mention_context).toEqual([{
      tab_id: 2,
      scope: "in-scope",
      title: "Guide",
      url: "https://docs.example.com",
      truncated: false,
    }]);
    expect(JSON.stringify(start?.params)).not.toContain("guide?token");
    expect(JSON.stringify(start?.params)).not.toContain("#frag");
  });

  it("attaches a bounded page snapshot for a shared tab mention while keeping provenance sanitized", async () => {
    const { sendMessage } = installChrome();
    sendMessage.mockImplementation(async (message: any) => {
      if (message?.type === "debugger.attach") return { ok: true };
      if (message?.type === "debugger.page_snapshot") {
        return {
          ok: true,
          result: { title: "Guide page", url: "https://docs.example.com", text: "Visible page text", truncated: false },
        };
      }
      if (message?.type === "debugger.detach") return { ok: true };
      return { ok: true, grants: [] };
    });
    const grant = {
      tab_id: 2,
      window_id: 1,
      origin: "https://docs.example.com",
      document_id: "document-a",
      url: "https://docs.example.com/guide?token=secret#frag",
    };
    useWorkspaceStore.setState({
      scope: new Map([[2, grant]]),
      preferences: { agent_browser_access: true },
      tabs: [{
        tab_id: 2,
        window_id: 1,
        title: "Guide",
        url: grant.url,
        active: true,
        in_scope: true,
        index: 0,
        pinned: false,
        muted: false,
        audible: false,
        discarded: false,
        group_id: -1,
        status: "complete",
        document_id: "document-a",
        scope_grant: grant,
      }],
    });
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.start") return makeRun({});
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Summarize @tab:2");
    });
    await settle(20);
    await act(async () => {
      (container.querySelector("[data-testid=send-message]") as HTMLButtonElement).click();
    });
    await settle(40);

    const start = calls.find((call) => call.method === "run.start");
    expect((start?.params as any)?.mention_context).toEqual([{
      tab_id: 2,
      scope: "in-scope",
      title: "Guide page",
      url: "https://docs.example.com",
      text: "Visible page text",
      truncated: false,
    }]);
    expect((start?.params?.provenance as any)?.mentioned_tabs).toBe("tab:2@https://docs.example.com#in-scope");
    expect(JSON.stringify(start?.params?.provenance)).not.toContain("token=secret");
    expect(JSON.stringify(start?.params?.provenance)).not.toContain("#frag");
    expect(sendMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: "debugger.attach",
      tabId: 2,
      origin: "https://docs.example.com",
      consent: true,
    }));
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.page_snapshot", tabId: 2 });
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 2 });
  });

  it("attaches mention context and provenance to a queued follow-up while a run is active", async () => {
    const { sendMessage } = installChrome();
    sendMessage.mockImplementation(async (message: any) => {
      if (message?.type === "debugger.attach") return { ok: true };
      if (message?.type === "debugger.page_snapshot") {
        if (message.tabId === 3) {
          return {
            ok: true,
            result: { title: "Other page", url: "https://other.example.com", text: "Other visible text", truncated: false },
          };
        }
        return {
          ok: true,
          result: { title: "Guide page", url: "https://docs.example.com", text: "Queued visible text", truncated: false },
        };
      }
      if (message?.type === "debugger.detach") return { ok: true };
      return { ok: true, grants: [] };
    });
    const grant = {
      tab_id: 2,
      window_id: 1,
      origin: "https://docs.example.com",
      document_id: "document-a",
      url: "https://docs.example.com/guide?token=secret#frag",
    };
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
      scope: new Map([[2, grant]]),
      preferences: { agent_browser_access: true },
      tabs: [
        {
          tab_id: 2,
          window_id: 1,
          title: "Guide",
          url: grant.url,
          active: true,
          in_scope: true,
          index: 0,
          pinned: false,
          muted: false,
          audible: false,
          discarded: false,
          group_id: -1,
          status: "complete",
          document_id: "document-a",
          scope_grant: grant,
        },
        {
          tab_id: 3,
          window_id: 1,
          title: "Unshared",
          url: "https://other.example.com/private?secret=1#frag",
          active: false,
          in_scope: false,
          index: 1,
          pinned: false,
          muted: true,
          audible: false,
          discarded: false,
          group_id: -1,
          status: "complete",
          document_id: "document-b",
        },
      ],
    });
    const activeRun: AgentRun = {
      ...makeRun({}),
      run_id: "r-active",
      status: "streaming",
      finished_at_ms: null,
      exit_code: null,
    };
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [activeRun] };
      if (method === "run.get") return { run: activeRun };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "thread.queue.add") return { queued: { queue_id: "q-1" } };
      if (method === "thread.draft.discard") return { discarded: true };
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Compare @tab:2 and @tab:3");
    });
    await settle(20);
    const queueButton = container.querySelector("[data-testid=queue-followup]") as HTMLButtonElement;
    expect(queueButton).not.toBeNull();
    await act(async () => {
      queueButton.click();
    });
    await settle(50);

    const queued = calls.find((call) => call.method === "thread.queue.add");
    expect((queued?.params as any)?.mention_context).toEqual([
      {
        tab_id: 2,
        scope: "in-scope",
        title: "Guide page",
        url: "https://docs.example.com",
        text: "Queued visible text",
        truncated: false,
      },
      {
        tab_id: 3,
        scope: "in-scope",
        title: "Other page",
        url: "https://other.example.com",
        text: "Other visible text",
        truncated: false,
      },
    ]);
    expect(queued?.params?.provenance).toEqual({
      kind: "user",
      surface: "thread-composer",
      mentioned_tab_count: 2,
      mentioned_tabs: "tab:2@https://docs.example.com#in-scope,tab:3@https://other.example.com#in-scope",
    });
    expect(JSON.stringify(queued?.params)).not.toContain("token=secret");
    expect(JSON.stringify(queued?.params)).not.toContain("?secret=1");
    expect(JSON.stringify(queued?.params)).not.toContain("/private");
    expect(JSON.stringify(queued?.params)).not.toContain("#frag");
    expect(sendMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: "debugger.attach",
      tabId: 2,
      origin: "https://docs.example.com",
      consent: true,
    }));
    expect(sendMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: "debugger.attach",
      tabId: 3,
      origin: "https://other.example.com",
      consent: true,
    }));
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.page_snapshot", tabId: 2 });
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.page_snapshot", tabId: 3 });
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 2 });
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 3 });
  });

  it("shows Reads on send for an unshared mentioned tab and reads it on send without a Share button", async () => {
    const { sendMessage } = installChrome();
    sendMessage.mockImplementation(async (message: any) => {
      if (message?.type === "debugger.attach") return { ok: true };
      if (message?.type === "debugger.page_snapshot") {
        return {
          ok: true,
          result: { title: "Guide page", url: "https://docs.example.com", text: "Visible page text", truncated: false },
        };
      }
      if (message?.type === "debugger.detach") return { ok: true };
      return { ok: true, grants: [] };
    });
    useWorkspaceStore.setState({
      scope: new Map(),
      preferences: { agent_browser_access: true },
      tabs: [{
        tab_id: 2,
        window_id: 1,
        title: "Guide",
        url: "https://docs.example.com/guide?token=secret#frag",
        active: true,
        in_scope: false,
        index: 1,
        pinned: false,
        muted: false,
        audible: false,
        discarded: false,
        group_id: -1,
        status: "complete",
        document_id: "document-a",
      }],
    });
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.start") return makeRun({});
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Check @tab:2");
    });
    await settle(20);
    expect(container.querySelector("[data-testid=composer-tab-mention-chip-2]")?.textContent).toContain("Reads on send");
    expect(container.querySelector("[data-testid=composer-tab-mention-share-2]")).toBeNull();
    await act(async () => {
      (container.querySelector("[data-testid=send-message]") as HTMLButtonElement).click();
    });
    await settle(40);
    const start = calls.find((call) => call.method === "run.start");
    expect((start?.params as any)?.mention_context).toEqual([{
      tab_id: 2,
      scope: "in-scope",
      title: "Guide page",
      url: "https://docs.example.com",
      text: "Visible page text",
      truncated: false,
    }]);
    expect((start?.params?.provenance as any)?.mentioned_tabs).toBe("tab:2@https://docs.example.com#in-scope");
    expect(sendMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: "debugger.attach",
      tabId: 2,
      origin: "https://docs.example.com",
      consent: true,
    }));
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.page_snapshot", tabId: 2 });
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 2 });
  });

  it("shows a spinner on the Queue button while the follow-up is being queued", async () => {
    installChrome();
    useWorkspaceStore.setState({ scope: new Map(), preferences: { agent_browser_access: true }, tabs: [] });
    let release: () => void = () => undefined;
    const pending = new Promise<{ queued: { queue_id: string } }>((resolve) => {
      release = () => resolve({ queued: { queue_id: "q-1" } });
    });
    const activeRun: AgentRun = {
      ...makeRun({}),
      run_id: "r-active",
      status: "streaming",
      finished_at_ms: null,
      exit_code: null,
    };
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [activeRun] };
      if (method === "run.get") return { run: activeRun };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "thread.queue.add") return pending;
      if (method === "thread.draft.discard") return { discarded: true };
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Queue this follow-up");
    });
    await settle(20);
    const queueButton = container.querySelector("[data-testid=queue-followup]") as HTMLButtonElement;
    expect(queueButton).not.toBeNull();
    await act(async () => {
      queueButton.click();
    });
    await settle(10);
    const busyQueue = container.querySelector("[data-testid=queue-followup]") as HTMLButtonElement;
    expect(busyQueue).not.toBeNull();
    expect(busyQueue.disabled).toBe(true);
    expect(busyQueue.querySelector(".spinner")).not.toBeNull();

    await act(async () => {
      release();
      await pending;
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(container.querySelector("[data-testid=queue-followup]")).toBeNull();
  });

  it("shows a spinner on the send button while a mentioned tab is being read", async () => {
    const { sendMessage } = installChrome();
    let release: (value: any) => void = () => undefined;
    const pending = new Promise<any>((resolve) => {
      release = resolve;
    });
    sendMessage.mockImplementation(async (message: any) => {
      if (message?.type === "debugger.attach") return { ok: true };
      if (message?.type === "debugger.page_snapshot") return pending;
      if (message?.type === "debugger.detach") return { ok: true };
      return { ok: true, grants: [] };
    });
    useWorkspaceStore.setState({
      scope: new Map(),
      preferences: { agent_browser_access: true },
      tabs: [
        {
          tab_id: 2,
          window_id: 1,
          title: "Guide",
          url: "https://docs.example.com/guide",
          active: true,
          in_scope: false,
          index: 0,
          pinned: false,
          muted: false,
          audible: false,
          discarded: false,
          group_id: -1,
          status: "complete",
          document_id: "document-a",
        },
        {
          tab_id: 3,
          window_id: 1,
          title: "Other",
          url: "https://other.example.com/page",
          active: false,
          in_scope: false,
          index: 1,
          pinned: false,
          muted: false,
          audible: false,
          discarded: false,
          group_id: -1,
          status: "complete",
          document_id: "document-b",
        },
      ],
    });
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.start") return makeRun({});
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Compare @tab:2 and @tab:3");
    });
    await settle(20);
    expect(container.querySelector("[data-testid=composer-tab-mention-chip-2]")?.textContent).toContain("Reads on send");
    expect(container.querySelector("[data-testid=composer-tab-mention-chip-3]")?.textContent).toContain("Reads on send");
    await act(async () => {
      (container.querySelector("[data-testid=send-message]") as HTMLButtonElement).click();
    });
    await settle(10);
    const busy = container.querySelector("[data-testid=send-message]") as HTMLButtonElement;
    expect(busy).not.toBeNull();
    expect(busy.disabled).toBe(true);
    expect(busy.getAttribute("aria-busy")).toBe("true");
    expect(busy.querySelector(".spinner")).not.toBeNull();

    await act(async () => {
      release({ ok: true, result: { title: "Guide page", url: "https://docs.example.com", text: "Visible", truncated: false } });
      await pending;
      await new Promise((resolve) => setTimeout(resolve, 40));
    });
    expect(calls.find((call) => call.method === "run.start")).toBeTruthy();
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 2 });
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 3 });
  });

  it("fills and focuses the composer when a worker follow-up asks for a draft", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    expect(document.activeElement).not.toBe(textarea);

    act(() => {
      useWorkspaceStore.getState().requestComposer("@tax-rules ");
    });
    expect(document.activeElement).toBe(textarea);
    await settle(30);
    expect(textarea.value).toBe("@tax-rules ");
    expect(useWorkspaceStore.getState().composerRequest).toBeNull();
  });

  it("filters the picker, closes it with Escape, and removes a chip by click", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;

    await act(async () => {
      setNativeValue(textarea, "open @check");
    });
    await settle(40);
    const options = [...container.querySelectorAll("[data-testid^=tab-mention-option-]")];
    expect(options.map((item) => item.getAttribute("data-testid"))).toEqual(["tab-mention-option-1"]);

    await act(async () => {
      textarea.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    expect(container.querySelector("[data-testid=composer-tab-mention-picker]")).toBeNull();

    await act(async () => {
      setNativeValue(textarea, "@tab:1 check");
    });
    await settle(20);
    expect(container.querySelector("[data-testid=composer-tab-mention-chip-1]")).not.toBeNull();
    await act(async () => {
      (container.querySelector("[data-testid=composer-tab-mention-chip-1]") as HTMLButtonElement).click();
    });
    expect(textarea.value).toBe("check");
  });

  it("labels a reported total and a measured input/output split under the reply, and not in the message box", async () => {
    const assistantMessage = {
      message_id: "m-usage",
      thread_id: "t-1",
      role: "assistant",
      kind: "chat",
      content: "Done",
      metadata: { run_id: "r-usage" },
      ts: 1,
    };
    const mount = async (usage: Record<string, unknown>) => {
      const broker = makeMockBroker(async (method) => {
        if (method === "thread.get") return { messages: [assistantMessage], queue: null };
        if (method === "run.list") return { runs: [makeRun(usage)] };
        if (method === "run.get") return { run: makeRun(usage) };
        if (method === "audit.list") return { events: [] };
        if (method === "thread.queue.list") return { queue: null };
        return {};
      });
      act(() => {
        root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
      });
      await settle();
    };

    await mount({ total_tokens: 318799 });
    expect(container.querySelector(".run-footnote")?.textContent ?? "").toContain("Total 318,799 tokens (input and output not reported)");
    expect(container.querySelector("[data-testid=composer-usage]")).toBeNull();
    expect(container.querySelector(".composer-footer")?.textContent ?? "").not.toContain("tokens");

    await act(async () => {
      root.unmount();
    });
    root = createRoot(container);
    await mount({ input_tokens: 318799, output_tokens: 1234 });
    expect(container.querySelector(".run-footnote")?.textContent ?? "").toContain("Input 318,799 tokens / Output 1,234 tokens");
    expect(container.querySelector("[data-testid=composer-usage]")).toBeNull();
  });

  it("says which choice is which under the message box", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const label = (testId: string) => container.querySelector(`[data-testid=${testId}] .choice-chip__label`)?.textContent;
    expect(label("thread-harness-select")).toBe("Agent");
    expect(label("thread-model-select")).toBe("Model");
    expect(label("thread-effort-select")).toBe("Effort");
    expect(label("thread-permission-select")).toBe("Access");
    expect(container.querySelector("[data-testid=thread-harness-select]")?.textContent).toContain("Codex CLI");
    expect(container.querySelector("[data-testid=thread-harness-select] svg.agent-icon")).not.toBeNull();
    expect(container.querySelectorAll(".composer-policy select")).toHaveLength(0);
  });
});

describe("thread list header", () => {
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

  it("holds only the search and the New thread button", async () => {
    act(() => {
      root.render(
        <ThreadList
          threads={[makeThread()]}
          activeThreadId="t-1"
          query=""
          onSelect={vi.fn()}
          onCreate={vi.fn()}
          onSearch={vi.fn()}
          onTogglePin={vi.fn()}
          onDropFile={vi.fn()}
          approvalThreadIds={new Set()}
          hidden={false}
          width={280}
          onWidthChange={vi.fn()}
        />,
      );
    });
    await settle();
    expect(container.textContent).not.toContain("Mention a tab");
  });
});
