import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { AgentRun, RunTool, Thread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { ThreadsView, ToolActivity } from "./Views";

function makeBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>): BrokerClient {
  return {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _op: string, params?: Record<string, unknown>) => handler(method, params)),
    onStatus: vi.fn(() => () => undefined),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
}

const LONG_COMMAND =
  '/bin/zsh -lc "sed -n \'1,220p\' docs/changelog.md 2>/dev/null; printf \'---\\n\'; curl -L --max-time 20 -A \'Mozilla/5.0\' -sS -D - \'https://example.com/flights?from=CGK&to=YYZ&cabin=economy&passengers=1\'"';

const SAMPLE_TOOLS: RunTool[] = [
  {
    call_id: "call-1",
    name: "shell",
    status: "completed",
    summary: '/bin/zsh -lc "ls -la /tmp/ob-verify-29"',
    ts: 1001,
  },
  {
    call_id: "call-2",
    name: "mcp_tool_call",
    status: "completed",
    summary: '{"arguments":{"locale":"en-CA","timezone_id":"America/Toronto","query":"Jakarta CGK to Toronto YYZ flights"}}',
    ts: 1002,
  },
  {
    call_id: "call-3",
    name: "shell",
    status: "completed",
    summary: LONG_COMMAND,
    ts: 1003,
  },
];

const THREAD_FIXTURE: Thread = {
  thread_id: "thread-tools-1",
  title: "Flight lookup",
  project: "/tmp/demo",
  branch: "main",
  worktree: "",
  harness_id: "codex",
  model_id: "gpt-5.4",
  effort_id: "medium",
  permission_mode: "auto",
  status: "active",
  pinned: false,
  archived: false,
  snoozed_until_ms: null,
  pr_url: "",
  created_at_ms: 1,
  updated_at_ms: 2,
};

function makeRun(overrides: Partial<AgentRun> = {}): AgentRun {
  return {
    run_id: "run-tools-1",
    thread_id: THREAD_FIXTURE.thread_id,
    harness_id: "codex",
    model_id: "gpt-5.4",
    effort_id: "medium",
    permission_mode: "auto",
    provider_id: "openai",
    cwd: "/tmp/demo",
    prompt_sha256: "abc123",
    prompt_chars: 13,
    provenance: {},
    command_preview: ["codex", "exec"],
    status: "streaming",
    created_at_ms: 1000,
    updated_at_ms: 1000,
    started_at_ms: 1000,
    finished_at_ms: null,
    terminal_id: null,
    pid: null,
    pgid: null,
    exit_code: null,
    assistant_text: "Checking now.",
    assistant_chars: 13,
    assistant_sha256: null,
    raw_output: "",
    output_truncated: false,
    tools: SAMPLE_TOOLS,
    subagents: [],
    usage: {},
    harness_session_id: null,
    error: null,
    receipt: null,
    assistant_message_id: null,
    ...overrides,
  };
}

describe("ToolActivity collapsible disclosure and Ctrl+T toggle", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: {
        harnesses: [
          {
            id: "codex",
            name: "Codex",
            available: true,
            supports: { agent_run: true, streaming: true, tools: true, approvals: true, subagents: true, images: false },
            auth_modes: ["api_key"],
            permission_modes: [{ id: "auto", label: "Auto" }],
            models: [{ id: "gpt-5.4", name: "GPT-5.4", provider: "openai", efforts: [{ id: "medium", label: "Medium" }] }],
          },
        ],
      } as any,
      selection: {
        harness_id: "codex",
        model_id: "gpt-5.4",
        effort_id: "medium",
        permission_mode: "auto",
        provider_id: "openai",
      },
      preferences: {},
    });
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
  });

  it("renders collapsed by default with Codex-style summary and expands full commands on click", async () => {
    await act(async () => {
      root.render(<ToolActivity tools={SAMPLE_TOOLS} showShortcutHint />);
    });

    const toggle = container.querySelector<HTMLButtonElement>("[data-testid=run-tool-toggle]");
    expect(toggle).not.toBeNull();
    expect(toggle?.getAttribute("aria-expanded")).toBe("false");
    expect(toggle?.textContent).toContain("3 tool calls");
    expect(toggle?.textContent).toContain("Terminal");
    expect(toggle?.textContent).toContain("Ctrl+T");
    expect(container.querySelector("[data-testid=run-tool-list]")).toBeNull();

    await act(async () => {
      toggle?.click();
    });

    expect(toggle?.getAttribute("aria-expanded")).toBe("true");
    const rows = container.querySelectorAll("[data-testid=run-tool-row]");
    expect(rows).toHaveLength(3);
    const summaries = Array.from(container.querySelectorAll("[data-testid=run-tool-summary]")).map((el) => el.textContent);
    expect(summaries[2]).toBe(LONG_COMMAND);

    await act(async () => {
      toggle?.click();
    });

    expect(toggle?.getAttribute("aria-expanded")).toBe("false");
    expect(container.querySelector("[data-testid=run-tool-list]")).toBeNull();
  });

  it("highlights an in-progress tool in the collapsed summary header", async () => {
    const tools: RunTool[] = [
      { call_id: "a", name: "shell", status: "completed", summary: "echo done", ts: 1 },
      { call_id: "b", name: "mcp_tool_call", status: "started", summary: '{"query":"live call"}', ts: 2 },
      { call_id: "c", name: "shell", status: "completed", summary: "echo older", ts: 3 },
    ];
    await act(async () => {
      root.render(<ToolActivity tools={tools} />);
    });
    const toggle = container.querySelector("[data-testid=run-tool-toggle]");
    expect(toggle?.textContent).toContain("3 tool calls");
    expect(toggle?.textContent).toContain("mcp_tool_call");
    expect(toggle?.textContent).toContain('{"query":"live call"}');
  });

  it("expands and collapses live run tool calls via Ctrl+T and ignores non-matching modifiers or open dialogs", async () => {
    const liveRun = makeRun({ status: "streaming" });
    const broker = makeBroker(async (method) => {
      if (method === "thread.get") return { thread: THREAD_FIXTURE, messages: [] };
      if (method === "run.list") return { runs: [liveRun] };
      if (method === "run.get") return { run: liveRun };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });

    await act(async () => {
      root.render(
        <ThreadsView
          broker={broker}
          thread={THREAD_FIXTURE}
          onRefresh={vi.fn()}
          onRunTerminal={vi.fn()}
          onOpenWorkers={vi.fn()}
        />,
      );
    });

    const toggle = container.querySelector<HTMLButtonElement>("[data-testid=run-tool-toggle]");
    expect(toggle?.getAttribute("aria-expanded")).toBe("false");
    expect(container.querySelector("[data-testid=run-tool-list]")).toBeNull();

    // Non-matching modifiers (Meta+T, Ctrl+Shift+T) must not toggle.
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "t", code: "KeyT", metaKey: true, cancelable: true }));
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "T", code: "KeyT", ctrlKey: true, shiftKey: true, cancelable: true }));
    });
    expect(container.querySelector("[data-testid=run-tool-list]")).toBeNull();

    // Ctrl+T expands and prevents default.
    const expandEvent = new KeyboardEvent("keydown", { key: "t", code: "KeyT", ctrlKey: true, cancelable: true });
    await act(async () => {
      window.dispatchEvent(expandEvent);
    });
    expect(expandEvent.defaultPrevented).toBe(true);
    expect(toggle?.getAttribute("aria-expanded")).toBe("true");
    expect(container.querySelectorAll("[data-testid=run-tool-row]")).toHaveLength(3);
    expect(container.textContent).toContain(LONG_COMMAND);

    // Open dialog blocks Ctrl+T.
    const dialog = document.createElement("div");
    dialog.setAttribute("role", "dialog");
    document.body.appendChild(dialog);
    try {
      const blockedEvent = new KeyboardEvent("keydown", { key: "t", code: "KeyT", ctrlKey: true, cancelable: true });
      await act(async () => {
        window.dispatchEvent(blockedEvent);
      });
      expect(blockedEvent.defaultPrevented).toBe(false);
      expect(toggle?.getAttribute("aria-expanded")).toBe("true");
    } finally {
      dialog.remove();
    }

    // Ctrl+T collapses again once the dialog is closed.
    const collapseEvent = new KeyboardEvent("keydown", { key: "t", code: "KeyT", ctrlKey: true, cancelable: true });
    await act(async () => {
      window.dispatchEvent(collapseEvent);
    });
    expect(collapseEvent.defaultPrevented).toBe(true);
    expect(toggle?.getAttribute("aria-expanded")).toBe("false");
    expect(container.querySelector("[data-testid=run-tool-list]")).toBeNull();
  });

  it("renders collapsed tool activity on completed turns and toggles the latest turn with Ctrl+T", async () => {
    const completedRun = makeRun({
      run_id: "run-completed-1",
      status: "completed",
      finished_at_ms: 45_000,
    });
    const broker = makeBroker(async (method) => {
      if (method === "thread.get") {
        return {
          thread: THREAD_FIXTURE,
          messages: [
            {
              message_id: "msg-1",
              thread_id: THREAD_FIXTURE.thread_id,
              role: "assistant",
              kind: "text",
              content: "Done checking flights.",
              metadata: { run_id: completedRun.run_id, model_id: "gpt-5.4" },
              created_at_ms: 45_000,
            },
          ],
        };
      }
      if (method === "run.list") return { runs: [completedRun] };
      if (method === "run.get") return { run: completedRun };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });

    await act(async () => {
      root.render(
        <ThreadsView
          broker={broker}
          thread={THREAD_FIXTURE}
          onRefresh={vi.fn()}
          onRunTerminal={vi.fn()}
          onOpenWorkers={vi.fn()}
        />,
      );
    });

    const toggle = container.querySelector<HTMLButtonElement>("[data-testid=run-tool-toggle]");
    expect(toggle).not.toBeNull();
    expect(toggle?.getAttribute("aria-expanded")).toBe("false");
    expect(toggle?.textContent).toContain("3 tool calls");
    expect(toggle?.textContent).toContain("Ctrl+T");
    expect(container.querySelector("[data-testid=run-tool-list]")).toBeNull();

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "t", code: "KeyT", ctrlKey: true, cancelable: true }));
    });
    expect(toggle?.getAttribute("aria-expanded")).toBe("true");
    expect(container.querySelectorAll("[data-testid=run-tool-row]")).toHaveLength(3);
  });
});
