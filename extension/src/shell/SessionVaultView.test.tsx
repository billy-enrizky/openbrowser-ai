import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { SessionVaultView } from "./SessionVaultView";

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

function vaultFixture() {
  return {
    threads: [
      {
        thread_id: "t-1",
        title: "Fix extension parity",
        status: "working",
        project: "openbrowser",
        branch: "feat/x",
        message_count: 2,
      },
    ],
    imported_sessions: [
      {
        source: "codex",
        session_id: "s-1",
        thread_id: "t-2",
        title: "Imported investigation",
        messages: 4,
        project: "openbrowser",
        branch: "main",
        model: "gpt-5",
      },
      {
        source: "claude-code",
        session_id: "s-2",
        thread_id: null,
        title: "Claude design notes",
        messages: 2,
        project: "design-system",
        branch: "main",
        model: "opus",
      },
    ],
    runs: [
      { run_id: "r-active", thread_id: "t-1", status: "running", harness_id: "codex", model_id: "gpt-5" },
      { run_id: "r-done", thread_id: "t-1", status: "completed", harness_id: "codex", model_id: "gpt-5" },
    ],
    retention: { max_age_days: 0, max_count: 0 },
    tombstone_count: 2,
  };
}

describe("SessionVaultView", () => {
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
    vi.restoreAllMocks();
  });

  it("searches threads and imported sessions, filters by source, groups, and opens a thread", async () => {
    const onOpenThread = vi.fn();
    const broker = makeMockBroker(async (method) => {
      if (method === "agent_sessions.list") return vaultFixture();
      return {};
    });

    await act(async () => {
      root.render(<SessionVaultView broker={broker} onOpenThread={onOpenThread} />);
    });

    expect(container.querySelector("[data-testid=vault-view]")).not.toBeNull();
    expect(container.textContent).toContain("Imported investigation");
    expect(container.querySelector("[data-testid=vault-counts]")?.textContent).toContain("Threads: 1");
    expect(container.querySelector("[data-testid=vault-counts]")?.textContent).toContain("Imported sessions: 2");
    expect(container.querySelector("[data-testid=vault-counts]")?.textContent).toContain("Tombstones: 2");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=vault-source-filter]") as HTMLSelectElement, "claude-code");
    });
    expect(container.textContent).toContain("Claude design notes");
    expect(container.textContent).not.toContain("Imported investigation");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=vault-source-filter]") as HTMLSelectElement, "all");
      setNativeValue(container.querySelector("[data-testid=vault-group-by]") as HTMLSelectElement, "source");
    });
    expect(container.querySelector('[data-vault-group="codex"]')).not.toBeNull();
    expect(container.querySelector('[data-vault-group="claude-code"]')).not.toBeNull();

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=vault-search]") as HTMLInputElement, "parity");
    });
    expect(container.textContent).toContain("Fix extension parity");
    expect(container.textContent).not.toContain("Imported investigation");

    await act(async () => {
      (container.querySelector("[data-testid=vault-open-t-1]") as HTMLButtonElement).click();
    });
    expect(onOpenThread).toHaveBeenCalledWith("t-1");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=vault-search]") as HTMLInputElement, "zzz-no-match");
    });
    expect(container.querySelector("[data-testid=vault-no-results]")?.textContent).toContain("No matching sessions");
  });

  it("loads the next page of imported sessions when the vault has more", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "agent_sessions.list") {
        if (params?.offset === 2) {
          return {
            ...vaultFixture(),
            imported_sessions: [
              {
                source: "codex",
                session_id: "s-3",
                thread_id: null,
                title: "Later imported session",
                messages: 1,
                project: "openbrowser",
                branch: "main",
                model: "gpt-5",
              },
            ],
            has_more: false,
            next_offset: 3,
          };
        }
        return {
          ...vaultFixture(),
          has_more: true,
          next_offset: 2,
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<SessionVaultView broker={broker} />);
    });
    expect(container.querySelector("[data-testid=vault-show-more]")).not.toBeNull();
    expect(container.textContent).not.toContain("Later imported session");

    await act(async () => {
      (container.querySelector("[data-testid=vault-show-more]") as HTMLButtonElement).click();
    });
    expect(
      calls.find((call) => call.method === "agent_sessions.list" && call.params?.offset === 2),
    ).toBeDefined();
    expect(container.textContent).toContain("Imported investigation");
    expect(container.textContent).toContain("Later imported session");
    expect(container.querySelector("[data-testid=vault-counts]")?.textContent).toContain(
      "Imported sessions: 3",
    );
    expect(container.querySelector("[data-testid=vault-show-more]")).toBeNull();
  });

  it("opens redacted session detail and bounded thread detail without exposing source paths", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "agent_sessions.list") return vaultFixture();
      if (method === "agent_sessions.open") {
        const payload = params as Record<string, unknown>;
        if (payload.source) {
          return {
            session: {
              source: "codex",
              session_id: "s-1",
              title: "Imported investigation",
              messages: 4,
              project: "openbrowser",
              branch: "main",
              model: "gpt-5",
            },
            preview: "First question",
            first_prompt: "First question",
            messages: [{ role: "user", kind: "chat", content: "A question from the agent file" }],
            has_earlier: false,
            source_files_changed: false,
            retention: { max_age_days: 0, max_count: 0 },
          };
        }
        return {
          thread_id: "t-1",
          title: "Fix extension parity",
          status: "working",
          message_count: 3,
          messages_truncated: true,
          messages: [{ message_id: "m-1", role: "user", kind: "chat", content: "Bounded recent message" }],
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<SessionVaultView broker={broker} />);
    });

    await act(async () => {
      (container.querySelector("[data-testid=vault-session-open-s-1]") as HTMLButtonElement).click();
    });
    const detail = container.querySelector("[data-testid=vault-detail]");
    expect(detail?.textContent).toContain("A question from the agent file");
    expect(detail?.textContent).toContain("source files unchanged");
    expect(detail?.textContent).not.toContain("source_path");
    expect(calls.find((call) => call.method === "agent_sessions.open")?.params).toEqual({ source: "codex", session_id: "s-1" });

    await act(async () => {
      (container.querySelector("[data-testid=vault-thread-detail-t-1]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=vault-thread-messages]")?.textContent).toContain("Bounded recent message");
    const threadOpen = calls.filter((call) => call.method === "agent_sessions.open").pop();
    expect(threadOpen?.params).toEqual({ thread_id: "t-1", limit: 50 });
  });

  it("shows a spinner only on the Details button whose request is pending", async () => {
    let release: () => void = () => undefined;
    const pending = new Promise<Record<string, unknown>>((resolve) => {
      release = () => resolve({ thread_id: "t-1", messages: [] });
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "agent_sessions.list") return vaultFixture();
      if (method === "agent_sessions.open") return pending;
      return {};
    });

    await act(async () => {
      root.render(<SessionVaultView broker={broker} />);
    });

    await act(async () => {
      (container.querySelector("[data-testid=vault-thread-detail-t-1]") as HTMLButtonElement).click();
    });
    const busyThread = container.querySelector("[data-testid=vault-thread-detail-t-1]") as HTMLButtonElement;
    expect(busyThread.disabled).toBe(true);
    expect(busyThread.querySelector(".spinner")).not.toBeNull();
    const otherSession = container.querySelector("[data-testid=vault-session-open-s-1]") as HTMLButtonElement;
    expect(otherSession.disabled).toBe(true);
    expect(otherSession.querySelector(".spinner")).toBeNull();

    await act(async () => {
      release();
      await pending;
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
    const doneThread = container.querySelector("[data-testid=vault-thread-detail-t-1]") as HTMLButtonElement;
    expect(doneThread.disabled).toBe(false);
    expect(doneThread.querySelector(".spinner")).toBeNull();
  });

  it("requires confirmation before removing a session and sends an approved vault delete", async () => {
    let sessions = vaultFixture().imported_sessions;
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "agent_sessions.list") return { ...vaultFixture(), imported_sessions: sessions };
      if (method === "agent_sessions.delete") {
        sessions = sessions.filter((session) => session.session_id !== "s-1");
        return {
          receipt_id: "rcpt-del",
          action: "agent_session.removed",
          tombstoned: true,
          source_files_changed: false,
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<SessionVaultView broker={broker} />);
    });

    await act(async () => {
      (container.querySelector("[data-testid=vault-session-delete-s-1]") as HTMLButtonElement).click();
    });
    expect(calls.some((call) => call.method === "agent_sessions.delete")).toBe(false);

    await act(async () => {
      (container.querySelector("[data-testid=vault-session-delete-confirm-s-1]") as HTMLButtonElement).click();
    });
    expect(calls.find((call) => call.method === "agent_sessions.delete")?.params).toEqual({
      kind: "session",
      source: "codex",
      session_id: "s-1",
      approved: true,
    });
    expect(container.querySelector("[data-testid=vault-session-s-1]")).toBeNull();
  });

  it("refuses active run removal, confirms settled run removal, saves retention, and prunes with confirmation", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "agent_sessions.list") return vaultFixture();
      if (method === "agent_sessions.delete") return { receipt_id: "rcpt-run", source_files_changed: false };
      if (method === "agent_sessions.retention.set") return { retention: { max_age_days: 30, max_count: 2 } };
      if (method === "agent_sessions.prune") {
        return {
          receipt_id: "rcpt-prune",
          removed_count: 1,
          remaining: 2,
          skipped_active_count: 1,
          source_files_changed: false,
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<SessionVaultView broker={broker} />);
    });

    expect((container.querySelector("[data-testid=vault-run-delete-r-active]") as HTMLButtonElement).disabled).toBe(true);

    await act(async () => {
      (container.querySelector("[data-testid=vault-run-delete-r-done]") as HTMLButtonElement).click();
    });
    expect(calls.some((call) => call.method === "agent_sessions.delete")).toBe(false);
    await act(async () => {
      (container.querySelector("[data-testid=vault-run-delete-confirm-r-done]") as HTMLButtonElement).click();
    });
    expect(calls.find((call) => call.method === "agent_sessions.delete")?.params).toEqual({
      kind: "run",
      run_id: "r-done",
      approved: true,
    });

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=vault-retention-max-count]") as HTMLInputElement, "2");
      setNativeValue(container.querySelector("[data-testid=vault-retention-max-age]") as HTMLInputElement, "30");
    });
    await act(async () => {
      (container.querySelector("[data-testid=vault-retention-save]") as HTMLButtonElement).click();
    });
    expect(calls.find((call) => call.method === "agent_sessions.retention.set")?.params).toEqual({
      max_age_days: 30,
      max_count: 2,
    });

    await act(async () => {
      (container.querySelector("[data-testid=vault-retention-prune]") as HTMLButtonElement).click();
    });
    expect(calls.some((call) => call.method === "agent_sessions.prune")).toBe(false);
    await act(async () => {
      (container.querySelector("[data-testid=vault-retention-prune-confirm]") as HTMLButtonElement).click();
    });
    expect(calls.find((call) => call.method === "agent_sessions.prune")?.params).toEqual({ approved: true });
    const receipt = container.querySelector("[data-testid=vault-prune-receipt]");
    expect(receipt?.textContent).toContain("removed 1");
    expect(receipt?.textContent).toContain("active-run records kept: 1");
    expect(receipt?.textContent).toContain("source files changed: no");
  });

  it("shows a load error with retry and recovers to the vault list", async () => {
    let fail = true;
    const broker = makeMockBroker(async (method) => {
      if (method === "agent_sessions.list") {
        if (fail) throw new Error("vault unavailable");
        return vaultFixture();
      }
      return {};
    });

    await act(async () => {
      root.render(<SessionVaultView broker={broker} />);
    });
    expect(container.querySelector("[data-testid=vault-error]")?.textContent).toContain("vault unavailable");

    fail = false;
    await act(async () => {
      (container.querySelector("[data-testid=vault-retry]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=vault-error]")).toBeNull();
    expect(container.textContent).toContain("Imported investigation");
  });
});
