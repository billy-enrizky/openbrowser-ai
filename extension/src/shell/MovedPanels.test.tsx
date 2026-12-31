import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, BrokerEvent } from "../lib/protocol";
import { useWorkspaceStore } from "../state/store";
import { ActivityLog } from "./ActivityLog";
import { OpenSessions } from "./OpenSessions";
import { PendingApprovals } from "./PendingApprovals";
import { SkillsRow } from "./SkillsRow";

let container: HTMLDivElement;
let root: Root;
let send: (event: string) => void = () => undefined;

beforeEach(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  Element.prototype.scrollIntoView = vi.fn();
  useWorkspaceStore.setState({ log: [] });
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.restoreAllMocks();
});

type Answer = (method: string, params?: Record<string, unknown>) => unknown;

function broker(answer: Answer, status = "connected") {
  return {
    status,
    ownClientId: "me",
    request: vi.fn(async (method: string, params?: Record<string, unknown>) => answer(method, params)),
    onEvent: (listener: (event: BrokerEvent) => void) => {
      send = (event) => listener({ event, payload: {} } as unknown as BrokerEvent);
      return () => undefined;
    },
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

const show = (node: ReactNode) => act(async () => root.render(node));
const query = <T extends Element = HTMLElement>(id: string) => container.querySelector<T>(`[data-testid=${id}]`);
const click = (id: string) => act(async () => query<HTMLButtonElement>(id)!.click());
const press = (name: string) => act(async () => [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === name)!.click());
const callsOf = (client: { request: ReturnType<typeof vi.fn> }, method: string) => client.request.mock.calls.filter(([name]) => name === method).map(([, params]) => params);

describe("commands that wait for the person", () => {
  const request = (id: string, more: Record<string, unknown> = {}) => ({
    request_id: id, argv: ["/bin/sleep", "30"], cwd: "/tmp", env_keys: [], permission_mode: "supervised", provenance: { kind: "automation" },
    timeout_seconds: 60, command_hash: `hash-${id}`, requires_approval: true, status: "pending", ...more,
  });

  it("shows only waiting ones, without the person's own command", async () => {
    await show(<PendingApprovals broker={broker(() => ({ approvals: [request("a"), request("b", { status: "declined" }), request("own")] }))} skipRequestId="own" />);
    expect([...container.querySelectorAll("[data-approval-request]")].map((item) => item.getAttribute("data-approval-request"))).toEqual(["a"]);
    expect(container.textContent).toContain("/bin/sleep 30");
    expect(container.textContent).toContain("It runs in /tmp");
  });

  it("takes no room when nothing waits", async () => {
    await show(<PendingApprovals broker={broker(() => ({ approvals: [] }))} />);
    expect(container.innerHTML).toBe("");
  });

  it("runs a command after the person agrees, and only then", async () => {
    let waiting = [request("a")];
    const client = broker((method) => (method === "approval.list" ? { approvals: waiting } : ((waiting = []), {})));
    await show(<PendingApprovals broker={client} />);
    await click("approval-approve-a");
    expect(callsOf(client, "approval.decide")).toEqual([{ request_id: "a", command_hash: "hash-a", decision: "approved" }]);
    expect(callsOf(client, "terminal.start")).toEqual([{ request_id: "a", command_hash: "hash-a" }]);
    expect(container.innerHTML).toBe("");
  });

  it("starts nothing when the person says no", async () => {
    const client = broker((method) => (method === "approval.list" ? { approvals: [request("a")] } : {}));
    await show(<PendingApprovals broker={client} />);
    await click("approval-decline-a");
    expect(callsOf(client, "approval.decide")).toEqual([{ request_id: "a", command_hash: "hash-a", decision: "declined" }]);
    expect(callsOf(client, "terminal.start")).toEqual([]);
  });

  it("keeps the command and says why when it could not run", async () => {
    await show(<PendingApprovals broker={broker((method) => {
      if (method === "approval.decide") throw new Error("the journal is full");
      return { approvals: [request("a")] };
    })} />);
    await click("approval-approve-a");
    expect(query("approval-error")?.textContent).toContain("the journal is full");
    expect(query("approval-pending-a")).not.toBeNull();
  });

  it("goes to the command that was asked for, and follows new ones", async () => {
    let waiting = [request("a")];
    await show(<PendingApprovals broker={broker(() => ({ approvals: waiting }))} focusRequestId="b" />);
    waiting = [request("a"), request("b")];
    await act(async () => send("approval.requested"));
    expect(document.activeElement).toBe(query("approval-pending-b"));
  });
});

describe("the log in Settings", () => {
  it("shows the newest line first", async () => {
    await show(<ActivityLog broker={broker(() => ({ events: [{ seq: 1, event: "thread.created" }, { seq: 2, event: "approval.requested" }] }))} />);
    expect([...container.querySelectorAll("[data-testid=logs-list] p")].map((line) => line.textContent)).toEqual(["Approval requested", expect.stringMatching(/thread/i)]);
  });

  it("says when there is nothing, and keeps the lines when a refresh fails", async () => {
    let fail = false;
    let events: unknown[] = [];
    await show(<ActivityLog broker={broker(() => {
      if (fail) throw new Error("no answer");
      return { events };
    })} />);
    expect(query("logs-empty")?.textContent).toBe("Nothing yet");
    events = [{ seq: 1, event: "thread.created" }];
    await click("logs-refresh");
    fail = true;
    await click("logs-refresh");
    expect(query("logs-error")?.textContent).toContain("no answer");
    expect(container.querySelectorAll("[data-testid=logs-list] p")).toHaveLength(1);
    fail = false;
    await click("logs-retry");
    expect(query("logs-error")).toBeNull();
  });
});

describe("browsers that can use the local program", () => {
  const sessions = [
    { client_id: "me", owner: "", created_at_ms: 1, last_seen_at_ms: Date.now(), connected: true },
    { client_id: "old", owner: "", created_at_ms: 1, last_seen_at_ms: Date.now() - 86_400_000 * 1.5, connected: false },
  ];

  it("names this browser and signs another one out", async () => {
    let left = sessions;
    const client = broker((method) => {
      if (method === "sessions.revoke") left = left.slice(0, 1);
      return { sessions: left };
    });
    await show(<OpenSessions broker={client} />);
    expect(query("session-me")?.textContent).toContain("This browserConnected");
    expect(query("session-old")?.textContent).toContain("Another browserLast used yesterday");
    expect(container.textContent).not.toContain("old");
    await act(async () => query("session-old")!.querySelector("button")!.click());
    expect(callsOf(client, "sessions.revoke")).toEqual([{ client_id: "old" }]);
    expect(query("session-old")).toBeNull();
  });

  it("says why signing out failed and keeps the list", async () => {
    await show(<OpenSessions broker={broker((method) => {
      if (method === "sessions.revoke") throw new Error("denied");
      return { sessions };
    })} />);
    await act(async () => query("session-old")!.querySelector("button")!.click());
    expect(query("sessions-error")?.textContent).toContain("denied");
    expect(query("session-old")).not.toBeNull();
  });

  it("asks nothing without a connection", async () => {
    const client = broker(() => ({}), "disconnected");
    await show(<OpenSessions broker={client} />);
    expect(container.textContent).toContain("OpenBrowser is not connected");
    expect(client.request).not.toHaveBeenCalled();
  });
});

describe("the skills line in Settings", () => {
  const target = (more: Record<string, unknown>) => ({ root: "/a", target: "/a/openbrowser", root_exists: true, exists: true, current: true, ...more });

  it("is one quiet line when everything is current", async () => {
    await show(<SkillsRow broker={broker(() => ({ targets: [target({}), target({ root_exists: false, current: false })] }))} />);
    expect(container.textContent).toBe("OpenBrowser skillsUp to date");
  });

  it("repairs an old version with one button", async () => {
    let current = false;
    const client = broker((method) => {
      if (method === "skills.install") current = true;
      return { targets: [target({ current })] };
    });
    await show(<SkillsRow broker={client} />);
    expect(container.textContent).toContain("Some agents have an old version");
    await press("Repair");
    expect(callsOf(client, "skills.install")).toHaveLength(1);
    expect(container.textContent).toBe("OpenBrowser skillsUp to date");
  });

  it("says what went wrong", async () => {
    await show(<SkillsRow broker={broker(() => { throw new Error("no disk space"); })} />);
    expect(container.textContent).toContain("no disk space");
    expect(container.textContent).toContain("Repair");
  });
});
