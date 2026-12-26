import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { Project, Thread } from "../lib/workspace-types";
import { BotsView } from "./BotsView";

const PROJECT: Project = {
  id: "proj-fixture",
  name: "runtime-repo",
  path: "/tmp/runtime-repo",
  branch: "main",
  head: "abc123",
  dirty: false,
  changed_files: 0,
  is_default: true,
};

function makeBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<unknown>, status = "connected"): BrokerClient {
  return {
    status,
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _operation: string, params?: Record<string, unknown>) => handler(method, params)),
    onStatus: vi.fn(() => () => undefined),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
}

async function settle(ms = 20) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

async function clickTestId(container: HTMLElement, testId: string) {
  const element = container.querySelector(`[data-testid="${testId}"]`) as HTMLElement | null;
  expect(element).not.toBeNull();
  await act(async () => {
    element?.click();
  });
  await settle();
}

function clickButtonText(container: HTMLElement, text: string) {
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === text);
  expect(button).toBeDefined();
  button?.click();
}

function threadFixture(id: string, title: string, status: Thread["status"], updatedAt = Date.now() - 5_000): Thread {
  return {
    thread_id: id,
    title,
    project: PROJECT.path,
    branch: "main",
    worktree: "",
    pr_url: "",
    harness_id: "codex",
    model_id: "gpt-5",
    effort_id: "low",
    permission_mode: "supervised",
    status,
    pinned: false,
    snoozed_until_ms: null,
    archived: status === "archived",
    created_at_ms: 1,
    updated_at_ms: updatedAt,
  };
}

function connectorFixture(id: string, name: string, configured: boolean, verified: boolean) {
  return { id, name, auth: "api_key", configured, verified, config: {} };
}

describe("BotsView", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
  });

  it("loads all six bot panels from live data and navigates through them", async () => {
    const onOpenThread = vi.fn();
    const onOpenView = vi.fn();
    const onOpenExplorer = vi.fn();
    const broker = makeBroker(async (method) => {
      if (method === "thread.list") {
        return {
          threads: [
            threadFixture("thr-working", "Ship the release", "working", Date.now() - 1_000),
            threadFixture("thr-settled", "Tidy notes", "settled", Date.now() - 120_000),
          ],
        };
      }
      if (method === "automation.list") {
        return {
          automations: [
            { automation_id: "auto-1", name: "Nightly", prompt: "Check", argv: null, cwd: "/tmp", interval_seconds: 60, enabled: true, created_at_ms: 1, last_run_at_ms: null, next_run_at_ms: 2 },
            { automation_id: "auto-2", name: "Weekly", prompt: "Check", argv: null, cwd: "/tmp", interval_seconds: 3600, enabled: false, created_at_ms: 1, last_run_at_ms: null, next_run_at_ms: null },
          ],
        };
      }
      if (method === "connector.list") {
        return {
          connectors: [
            connectorFixture("github", "GitHub", true, true),
            connectorFixture("slack", "Slack", false, false),
          ],
        };
      }
      if (method === "audit.list") {
        return {
          events: [
            { seq: 1, event: "run.started" },
            { seq: 2, event: "thread.created" },
          ],
        };
      }
      if (method === "approval.list") {
        return {
          approvals: [
            { request_id: "ap-1", status: "pending", argv: ["echo"], cwd: "/tmp", env_keys: [], permission_mode: "supervised", provenance: {}, timeout_seconds: 60, command_hash: "h", requires_approval: true },
            { request_id: "ap-2", status: "decided", decision: "allowed", argv: ["echo"], cwd: "/tmp", env_keys: [], permission_mode: "supervised", provenance: {}, timeout_seconds: 60, command_hash: "h", requires_approval: true },
          ],
        };
      }
      if (method === "project.files") {
        return {
          entries: [
            { name: "README.md", path: "README.md", type: "file" },
            { name: "src", path: "src", type: "directory" },
          ],
        };
      }
      throw new Error(`unexpected ${method}`);
    });

    await act(async () => {
      root.render(
        <BotsView
          broker={broker}
          project={PROJECT}
          onOpenThread={onOpenThread}
          onOpenView={onOpenView}
          onOpenExplorer={onOpenExplorer}
        />,
      );
    });
    await settle();

    const tabs = [...container.querySelectorAll('[role="tab"]')].map((item) => item.textContent?.trim());
    expect(tabs).toEqual(["Home", "Chats", "Activity", "Connectors", "Files", "People"]);
    const facts = [...container.querySelectorAll("[data-testid=bots-home] .bots-fact")].map((item) =>
      (item.textContent ?? "").replace(/\s+/g, " ").trim(),
    );
    expect(facts).toEqual([
      "Chats2",
      "Working now1",
      "Waiting for approval1",
      "Automations enabled1 of 2",
      "Connectors ready1 of 2",
    ]);

    await clickTestId(container, "bots-tab-chats");
    const chatTitles = [...container.querySelectorAll("[data-testid=bots-chat-row] .bots-row-title")].map((item) => item.textContent);
    expect(chatTitles).toEqual(["Ship the release", "Tidy notes"]);
    await act(async () => {
      (container.querySelector("[data-testid=bots-chat-row] button") as HTMLButtonElement).click();
    });
    expect(onOpenThread).toHaveBeenCalledWith("thr-working");

    const chatsTab = container.querySelector("[data-testid=bots-tab-chats]") as HTMLButtonElement;
    chatsTab.focus();
    await act(async () => {
      chatsTab.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    expect(container.querySelector("[data-testid=bots-panel-activity]")).not.toBeNull();
    const activityRows = [...container.querySelectorAll("[data-testid=bots-activity] .log p")].map((item) => item.textContent);
    expect(activityRows).toEqual(["#2 Thread created", "#1 Agent run started"]);

    await clickTestId(container, "bots-tab-connectors");
    expect(container.querySelectorAll("[data-testid=bots-connector-row]")).toHaveLength(2);
    expect(container.textContent).toContain("Configured and verified");
    expect(container.textContent).toContain("Not configured");
    await act(async () => {
      clickButtonText(container, "Manage connectors");
    });
    expect(onOpenView).toHaveBeenCalledWith("connectors");

    await clickTestId(container, "bots-tab-files");
    expect(container.querySelectorAll("[data-testid=bots-file-row]")).toHaveLength(2);
    expect(container.textContent).toContain("README.md");
    await act(async () => {
      clickButtonText(container, "Open explorer");
    });
    expect(onOpenExplorer).toHaveBeenCalledTimes(1);

    await clickTestId(container, "bots-tab-people");
    expect(container.textContent).toContain("Not applicable in a single-user local runtime");
    expect(container.textContent ?? "").not.toContain("—");
  });

  it("shows the disconnected empty state and an inline error when Refresh fails", async () => {
    const broker = makeBroker(async () => {
      throw new Error("Broker is not connected.");
    }, "disconnected");

    await act(async () => {
      root.render(
        <BotsView broker={broker} project={null} onOpenThread={vi.fn()} onOpenView={vi.fn()} onOpenExplorer={vi.fn()} />,
      );
    });
    await settle();

    expect(container.textContent).toContain("Connect the runtime to load bots");
    expect(broker.request).not.toHaveBeenCalled();

    await clickTestId(container, "bots-refresh");
    const alert = container.querySelector("[data-testid=bots-error]");
    expect(alert?.textContent).toContain("Broker is not connected.");
    expect(container.querySelector(".empty-state")).toBeNull();
    expect(container.querySelector("[data-testid=bots-retry]")).not.toBeNull();
  });

  it("reports a failed panel honestly and recovers after Retry", async () => {
    let failConnectors = true;
    const broker = makeBroker(async (method) => {
      if (method === "thread.list") return { threads: [threadFixture("thr-1", "First thread", "active")] };
      if (method === "automation.list") return { automations: [] };
      if (method === "connector.list") {
        if (failConnectors) throw new Error("Connector read failed.");
        return { connectors: [connectorFixture("webhooks", "Webhooks", true, true)] };
      }
      if (method === "audit.list") return { events: [] };
      if (method === "approval.list") return { approvals: [] };
      if (method === "project.files") return { entries: [] };
      throw new Error(`unexpected ${method}`);
    });

    await act(async () => {
      root.render(
        <BotsView broker={broker} project={PROJECT} onOpenThread={vi.fn()} onOpenView={vi.fn()} onOpenExplorer={vi.fn()} />,
      );
    });
    await settle();

    expect(container.querySelector("[data-testid=bots-error]")?.textContent).toContain("Connector read failed.");
    await clickTestId(container, "bots-tab-chats");
    expect(container.querySelectorAll("[data-testid=bots-chat-row]")).toHaveLength(1);

    await clickTestId(container, "bots-tab-connectors");
    expect(container.textContent).toContain("Connectors are unavailable. Retry above.");
    expect(container.textContent).not.toContain("No connectors");

    failConnectors = false;
    await clickTestId(container, "bots-retry");
    expect(container.querySelector("[data-testid=bots-error]")).toBeNull();
    expect(container.textContent).toContain("Webhooks");
    expect(container.textContent).toContain("Configured and verified");
  });

  it("keeps the loaded panel visible when a later Refresh fails", async () => {
    let failRefresh = false;
    const broker = makeBroker(async (method) => {
      if (method === "thread.list") return { threads: [threadFixture("thr-1", "First thread", "active")] };
      if (method === "automation.list") return { automations: [] };
      if (method === "connector.list") {
        if (failRefresh) throw new Error("Connector refresh failed.");
        return { connectors: [connectorFixture("webhooks", "Webhooks", true, true)] };
      }
      if (method === "audit.list") return { events: [] };
      if (method === "approval.list") return { approvals: [] };
      if (method === "project.files") return { entries: [] };
      throw new Error(`unexpected ${method}`);
    });

    await act(async () => {
      root.render(
        <BotsView broker={broker} project={PROJECT} onOpenThread={vi.fn()} onOpenView={vi.fn()} onOpenExplorer={vi.fn()} />,
      );
    });
    await settle();
    await clickTestId(container, "bots-tab-connectors");
    expect(container.textContent).toContain("Webhooks");

    failRefresh = true;
    await clickTestId(container, "bots-refresh");
    expect(container.querySelector("[data-testid=bots-error]")?.textContent).toContain("Connector refresh failed.");
    expect(container.textContent).toContain("Webhooks");

    failRefresh = false;
    await clickTestId(container, "bots-retry");
    expect(container.querySelector("[data-testid=bots-error]")).toBeNull();
    expect(container.textContent).toContain("Webhooks");
  });

  it("keeps the Files and People panels honest without a selected project", async () => {
    const onOpenView = vi.fn();
    const broker = makeBroker(async (method) => {
      if (method === "thread.list") return { threads: [] };
      if (method === "automation.list") return { automations: [] };
      if (method === "connector.list") return { connectors: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "approval.list") return { approvals: [] };
      throw new Error(`unexpected ${method}`);
    });

    await act(async () => {
      root.render(
        <BotsView broker={broker} project={null} onOpenThread={vi.fn()} onOpenView={onOpenView} onOpenExplorer={vi.fn()} />,
      );
    });
    await settle();

    await clickTestId(container, "bots-tab-files");
    expect(container.textContent).toContain("No project selected");
    await act(async () => {
      clickButtonText(container, "Choose project");
    });
    expect(onOpenView).toHaveBeenCalledWith("projects");

    await clickTestId(container, "bots-tab-people");
    expect(container.textContent).toContain("Not applicable in a single-user local runtime");
    expect((broker.request as ReturnType<typeof vi.fn>).mock.calls.some(([method]) => method === "project.files")).toBe(false);
  });
});
