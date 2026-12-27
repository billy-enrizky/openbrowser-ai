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
    title: "Statusbar run",
    project: "openbrowser",
    branch: "feat/statusbar",
    worktree: "/tmp/worktrees/statusbar",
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

function makeRun(status: AgentRun["status"]): AgentRun {
  return {
    run_id: "r-live",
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
    status,
    created_at_ms: 1,
    updated_at_ms: 2,
    started_at_ms: 1,
    finished_at_ms: status === "running" ? null : 2,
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
    subagents: [],
    usage: { input_tokens: 12, output_tokens: 3 },
    harness_session_id: null,
    error: null,
    receipt: null,
    assistant_message_id: null,
  };
}

describe("statusbar run state sync from the composer", () => {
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

  it("reports the started run to the statusbar owner in the same turn as the live card", async () => {
    const running = makeRun("running");
    const stopped = makeRun("stopped");
    let current: AgentRun | null = null;
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: current ? [current] : [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.start") {
        current = running;
        return running;
      }
      if (method === "run.get") return { run: current ?? running };
      if (method === "run.stop") {
        current = stopped;
        return stopped;
      }
      return {};
    });
    const onRunChange = vi.fn();
    act(() => {
      root.render(
        <ThreadsView
          broker={broker}
          thread={makeThread()}
          onRefresh={vi.fn()}
          onRunTerminal={vi.fn()}
          onOpenWorkers={vi.fn()}
          onRunChange={onRunChange}
        />,
      );
    });
    await settle();

    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "hold the run open");
    });
    await settle(30);
    const sendButton = container.querySelector("[data-testid=send-message]") as HTMLButtonElement;
    expect(sendButton.disabled).toBe(false);
    await act(async () => {
      sendButton.click();
    });
    await settle(40);

    expect(container.querySelector(".chat-live")).not.toBeNull();
    expect(container.querySelector("[data-testid=stop-run]")).not.toBeNull();
    expect(onRunChange).toHaveBeenCalledWith(expect.objectContaining({ run_id: "r-live", status: "running" }));
    expect(broker.request).toHaveBeenCalledWith("run.start", expect.objectContaining({ timeout_seconds: 0 }));

    await act(async () => {
      (container.querySelector("[data-testid=stop-run]") as HTMLButtonElement).click();
    });
    await settle(40);
    expect(onRunChange).toHaveBeenLastCalledWith(expect.objectContaining({ run_id: "r-live", status: "stopped" }));
    expect(broker.request).toHaveBeenCalledWith("run.stop", { run_id: "r-live" });
  });
});
