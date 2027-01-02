import { afterEach, describe, expect, it, vi } from "vitest";
import {
  BrokerClient,
  BrokerError,
  defaultSelectionForHarness,
  MAX_BROKER_MESSAGE_BYTES,
  brokerErrorGuidance,
  userErrorMessage,
  usageBreakdown,
  usageTotal,
  utf8ByteLength,
  validateBrokerUrl,
} from "./protocol";

describe("usageTotal", () => {
  it("prefers total_tokens and derives only complete input plus output pairs", () => {
    expect(usageTotal({ total_tokens: 18 })).toBe(18);
    expect(usageTotal({ total_tokens: 0 })).toBe(0);
    expect(usageTotal({ input_tokens: 3, output_tokens: 4 })).toBe(7);
    expect(usageTotal({ input: 2, output: 5 })).toBe(7);
    expect(usageTotal({ input_tokens: 0, output_tokens: 0 })).toBe(0);
    expect(usageTotal({ input_tokens: 5 })).toBeUndefined();
    expect(usageTotal({ output_tokens: 7 })).toBeUndefined();
    expect(usageTotal({ input_tokens: -1, output_tokens: 2 })).toBeUndefined();
    expect(usageTotal({ input_tokens: "5", output_tokens: 2 })).toBeUndefined();
    expect(usageTotal({ total_tokens: 18.5 })).toBeUndefined();
    expect(usageTotal({ input_tokens: 3.5, output_tokens: 4 })).toBeUndefined();
    expect(usageTotal({ input: 2.5, output: 2.5 })).toBeUndefined();
    expect(usageTotal({ input_tokens: 3, output_tokens: 4.25 })).toBeUndefined();
    expect(usageTotal({})).toBeUndefined();
  });
});


describe("usageBreakdown", () => {
  it("reports measured input and output separately and derives only a complete total", () => {
    expect(usageBreakdown({ input_tokens: 3, output_tokens: 4 })).toEqual({ input: 3, output: 4, total: 7 });
    expect(usageBreakdown({ input: 2, output: 5 })).toEqual({ input: 2, output: 5, total: 7 });
  });

  it("keeps a reported total and discloses that no split was reported", () => {
    expect(usageBreakdown({ total_tokens: 318799 })).toEqual({ total: 318799, reported_total: 318799 });
    expect(usageBreakdown({ total_tokens: 18, input_tokens: 3, output_tokens: 4 })).toEqual({
      input: 3,
      output: 4,
      total: 18,
      reported_total: 18,
    });
  });

  it("keeps single-sided counts without inventing the other side", () => {
    expect(usageBreakdown({ input_tokens: 5 })).toEqual({ input: 5 });
    expect(usageBreakdown({ output_tokens: 7 })).toEqual({ output: 7 });
    expect(usageBreakdown({ input: 5, output_tokens: -1 })).toEqual({ input: 5 });
  });

  it("returns an empty breakdown for missing or invalid usage", () => {
    expect(usageBreakdown(undefined)).toEqual({});
    expect(usageBreakdown({})).toEqual({});
    expect(usageBreakdown({ total_tokens: 18.5, input_tokens: "5", output_tokens: true })).toEqual({});
  });
});

describe("defaultSelectionForHarness", () => {
  const harness = (id: string, modelId: string, provider: string, efforts: Array<{ id: string; name: string }>) => ({
    id,
    name: id,
    kind: "test",
    models: [{ id: modelId, name: modelId, provider, efforts, image_support: true }],
    permission_modes: [
      { id: "auto", name: "Auto", terminal: "approval-required" },
      { id: "supervised", name: "Supervised", terminal: "approval-required" },
    ],
    supports: {},
    rate_limits: {},
  });

  it("selects the new harness model, effort, provider, and supervised mode", () => {
    const first = defaultSelectionForHarness(harness("first", "first-model", "openai", [{ id: "low", name: "Low" }]));
    const second = defaultSelectionForHarness(
      harness("second", "second-model", "anthropic", [
        { id: "provider-default", name: "Provider default" },
        { id: "high", name: "High" },
      ]),
    );

    expect(first).toEqual({
      harness_id: "first",
      model_id: "first-model",
      effort_id: "low",
      permission_mode: "supervised",
      provider_id: "openai",
    });
    expect(second).toEqual({
      harness_id: "second",
      model_id: "second-model",
      effort_id: "provider-default",
      permission_mode: "supervised",
      provider_id: "anthropic",
    });
    expect(second.model_id).not.toBe(first.model_id);
  });
});

function installStorage() {
  const makeArea = () => {
    const data = new Map<string, unknown>();
    return {
      data,
      get: async (keys?: string | string[] | null) => {
        if (keys === undefined || keys === null) return Object.fromEntries(data);
        const list = Array.isArray(keys) ? keys : [keys];
        const result: Record<string, unknown> = {};
        for (const key of list) if (data.has(key)) result[key] = data.get(key);
        return result;
      },
      set: async (items: Record<string, unknown>) => {
        for (const [key, value] of Object.entries(items)) data.set(key, value);
      },
      remove: async (keys: string | string[]) => {
        for (const key of Array.isArray(keys) ? keys : [keys]) data.delete(key);
      },
    };
  };
  const session = makeArea();
  const local = makeArea();
  vi.stubGlobal("chrome", { storage: { session, local } });
  return { session: session.data, local: local.data };
}

function seedPaired(storage: ReturnType<typeof installStorage>, namespace = "workspace", lastSeq?: number) {
  storage.session.set(`openbrowser.broker.clientId.${namespace}`, `client-${namespace}`);
  storage.session.set(`openbrowser.broker.resumeToken.${namespace}`, `resume-${namespace}`);
  storage.session.set(`openbrowser.broker.hostId.${namespace}`, "host-test");
  if (lastSeq !== undefined) {
    storage.session.set(`openbrowser.broker.lastSeq.${namespace}`, { host_id: "host-test", seq: lastSeq });
  }
  storage.local.set("openbrowser.broker.url", "ws://127.0.0.1:8765");
}

function brokerEvent(seq: number) {
  return { v: 1, schema: 1, type: "event", event: "thread.created", seq, ts: seq, payload: { seq } };
}

class FakeSocket {
  static OPEN = 1;
  readyState = 1;
  sent: any[] = [];
  send(data: string) { this.sent.push(JSON.parse(data)); }
  close() { this.readyState = 3; }
}

type Responder = (message: any) => Record<string, unknown> | null;

function installScriptedSockets(respond: Responder) {
  const sockets: ScriptedSocket[] = [];
  class ScriptedSocket {
    static OPEN = 1;
    readyState = 0;
    sent: any[] = [];
    onopen: ((event?: unknown) => void) | null = null;
    onclose: ((event: { reason?: string }) => void) | null = null;
    onerror: (() => void) | null = null;
    onmessage: ((event: { data: string }) => void) | null = null;
    constructor(_url: string) {
      sockets.push(this);
      queueMicrotask(() => {
        if (this.readyState !== 0) return;
        this.readyState = 1;
        this.onopen?.({});
      });
    }
    send(data: string) {
      const message = JSON.parse(data);
      this.sent.push(message);
      const response = respond(message);
      if (response) queueMicrotask(() => this.receive(response));
    }
    receive(message: Record<string, unknown>) {
      this.onmessage?.({ data: JSON.stringify(message) });
    }
    close() {
      if (this.readyState === 3) return;
      this.readyState = 3;
      this.onclose?.({ reason: "closed" });
    }
  }
  vi.stubGlobal("WebSocket", ScriptedSocket);
  return sockets;
}

function installManualSockets() {
  const sockets: ManualSocket[] = [];
  class ManualSocket {
    static OPEN = 1;
    static CONNECTING = 0;
    static CLOSED = 3;
    readyState = 0;
    sent: any[] = [];
    onopen: ((event?: unknown) => void) | null = null;
    onclose: ((event: { reason?: string }) => void) | null = null;
    onerror: (() => void) | null = null;
    onmessage: ((event: { data: string }) => void) | null = null;
    constructor(_url: string) { sockets.push(this); }
    send(data: string) { this.sent.push(JSON.parse(data)); }
    receive(message: Record<string, unknown>) { this.onmessage?.({ data: JSON.stringify(message) }); }
    open() {
      this.readyState = 1;
      this.onopen?.({});
    }
    close() {
      if (this.readyState === 3) return;
      this.readyState = 3;
      this.onclose?.({ reason: "closed" });
    }
  }
  vi.stubGlobal("WebSocket", ManualSocket);
  return sockets;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("validateBrokerUrl", () => {
  it("accepts loopback ws and rejects remote brokers", () => {
    expect(validateBrokerUrl("ws://127.0.0.1:8765")).toBe("ws://127.0.0.1:8765");
    expect(validateBrokerUrl("ws://localhost:8765/")).toBe("ws://localhost:8765");
    expect(() => validateBrokerUrl("wss://broker.example.com/rpc")).toThrow(/loopback/);
  });

  it("rejects non-loopback ws, credentials, and query tokens", () => {
    expect(() => validateBrokerUrl("ws://example.com/socket")).toThrow(/loopback/);
    expect(() => validateBrokerUrl("wss://user:pass@example.com/socket")).toThrow(/credentials/);
    expect(() => validateBrokerUrl("wss://example.com/socket?token=secret")).toThrow(/query/);
  });
});

describe("BrokerClient message size boundary", () => {
  function clientWithSocket() {
    (globalThis as any).WebSocket = FakeSocket;
    const client = new BrokerClient("workspace");
    const socket = new FakeSocket();
    (client as any).socket = socket;
    return { client, socket };
  }

  it("sends a message at exactly 1,048,576 encoded bytes", () => {
    const id = "00000000-0000-4000-8000-000000000000";
    vi.stubGlobal("crypto", { randomUUID: () => id });
    const { client, socket } = clientWithSocket();
    const message = (data: string) => ({ v: 1, type: "boundary.test", id, payload: { data } });
    const fillerLength = MAX_BROKER_MESSAGE_BYTES - utf8ByteLength(JSON.stringify(message("")));
    const pending = client.request("boundary.test", { data: "a".repeat(fillerLength) });
    expect(socket.sent).toHaveLength(1);
    for (const entry of (client as any).pending.values()) clearTimeout(entry.timer);
    (client as any).pending.clear();
    void pending;
  });

  it("rejects an encoded message one byte over the limit before sending", async () => {
    const id = "00000000-0000-4000-8000-000000000000";
    vi.stubGlobal("crypto", { randomUUID: () => id });
    const { client, socket } = clientWithSocket();
    const message = (data: string) => ({ v: 1, type: "boundary.test", id, payload: { data } });
    const fillerLength = MAX_BROKER_MESSAGE_BYTES - utf8ByteLength(JSON.stringify(message("")));
    await expect(client.request("boundary.test", { data: "a".repeat(fillerLength + 1) })).rejects.toThrow(`${MAX_BROKER_MESSAGE_BYTES} bytes`);
    expect(socket.sent).toHaveLength(0);
    expect((client as any).pending.size).toBe(0);
  });
});

describe("typed broker errors", () => {
  function clientWithSocket() {
    (globalThis as any).WebSocket = FakeSocket;
    const client = new BrokerClient("workspace");
    const socket = new FakeSocket();
    (client as any).socket = socket;
    return { client, socket };
  }

  it.each(["permission_denied", "invalid_request", "retryable", "internal_error"])("preserves %s from error envelopes", async (code) => {
    const { client, socket } = clientWithSocket();
    const pending = client.request("terminal.request", { command: "secret" });
    const sent = socket.sent[0];
    (client as any).handleMessage(JSON.stringify({
      v: 1,
      type: "terminal.request.error",
      id: sent.id,
      error: "raw broker detail",
      code,
      ...(code === "retryable" ? { retry_after_ms: 250 } : {}),
    }));
    const error = await pending.catch((reason) => reason);
    expect(error).toBeInstanceOf(BrokerError);
    expect(error).toMatchObject({
      name: "BrokerError",
      message: "raw broker detail",
      code,
      method: "terminal.request",
      request_id: sent.id,
    });
    if (code === "retryable") expect(error.retry_after_ms).toBe(250);
    const guidance = brokerErrorGuidance(error);
    expect(guidance.message).not.toContain("raw broker detail");
    expect(guidance.action.length).toBeGreaterThan(0);
    expect(userErrorMessage(error)).toBe(`${guidance.message} raw broker detail ${guidance.action}`);
  });

  it("keeps bounded, scrubbed broker detail in the user-facing message", () => {
    const error = new BrokerError({
      message: `target directory must exist https://example.test/repo?token=tok-123 Bearer abc.def ${"x".repeat(400)}`,
      code: "invalid_request",
      method: "project.add_source.commit",
      request_id: "42",
    });
    const message = userErrorMessage(error);
    expect(message).toContain("target directory must exist");
    expect(message).not.toContain("tok-123");
    expect(message).not.toContain("abc.def");
    expect(message.length).toBeLessThan(420);
  });

  it("maps the broker codes to distinct UI-safe messages and actions", () => {
    const guidance = ["permission_denied", "invalid_request", "folder_missing", "retryable", "internal_error", "hidden_keys"].map((code) => brokerErrorGuidance(code));
    expect(new Set(guidance.map((item) => `${item.message} ${item.action}`)).size).toBe(6);
  });

  it("says in plain words that a project folder is gone", () => {
    const error = new BrokerError({ code: "folder_missing", message: "folder_missing: It was moved, renamed or deleted.", method: "project.files", request_id: "r3" });
    expect(userErrorMessage(error)).toBe("OpenBrowser cannot find this folder. It was moved, renamed or deleted. Put it back, or add the project again.");
  });

  it("rejects a response envelope with an unsupported protocol version", async () => {
    const { client, socket } = clientWithSocket();
    const pending = client.request("ping");
    const sent = socket.sent[0];
    (client as any).handleMessage(JSON.stringify({ v: 2, type: "ping.ok", id: sent.id, payload: {} }));
    await expect(pending).rejects.toMatchObject({ name: "BrokerError", code: "invalid_request", method: "ping" });
  });
});

describe("protocol version and event schema", () => {
  it("accepts only v=1 events with schema=1", async () => {
    installStorage();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, { hostId: "host-test", lastSeq: 2 });
    const listener = vi.fn();
    client.onEvent(listener);
    (client as any).handleMessage(JSON.stringify({ ...brokerEvent(1), v: 2 }));
    (client as any).handleMessage(JSON.stringify({ ...brokerEvent(2), schema: 2 }));
    (client as any).handleMessage(JSON.stringify(brokerEvent(3)));
    await vi.waitFor(() => expect(listener).toHaveBeenCalledTimes(1));
    expect(listener.mock.calls[0][0].seq).toBe(3);
  });

  it("requires resume.ok to advertise protocol 1", async () => {
    const storage = installStorage();
    seedPaired(storage);
    installScriptedSockets((message) => ({
      v: 1,
      type: "resume.ok",
      id: message.id,
      payload: { host_id: "host-test", resume_token: "rotated", events: [], has_more: false },
    }));
    const client = new BrokerClient("workspace");
    await expect(client.restore()).rejects.toMatchObject({ name: "BrokerError", code: "invalid_request", method: "resume" });
  });
});

describe("durable event cursor", () => {
  it("persists accepted sequence numbers across multi-page replay and reload without replaying the journal", async () => {
    const storage = installStorage();
    seedPaired(storage, "workspace", 0);
    const resumeRequests: any[] = [];
    const responder = vi.fn((message: any) => {
      if (message.type === "resume") {
        resumeRequests.push(message);
        return {
          v: 1,
          type: "resume.ok",
          id: message.id,
          payload: {
            protocol: 1,
            host_id: "host-test",
            resume_token: "rotated",
            events: [brokerEvent(1), brokerEvent(2)],
            has_more: true,
            next_since: 2,
          },
        };
      }
      if (message.type === "events.since") {
        expect(message.payload).toMatchObject({ since: 2, limit: 500 });
        return {
          v: 1,
          type: "events.since.ok",
          id: message.id,
          payload: { events: [brokerEvent(3), brokerEvent(4)], has_more: false, next_since: 4 },
        };
      }
      return null;
    });
    installScriptedSockets(responder);
    const first = new BrokerClient("workspace");
    const firstEvents: number[] = [];
    first.onEvent((event) => { firstEvents.push(event.seq); });
    await first.restore();
    expect(firstEvents).toEqual([1, 2, 3, 4]);
    expect(storage.session.get("openbrowser.broker.lastSeq.workspace")).toEqual({ host_id: "host-test", seq: 4 });

    responder.mockImplementation((message: any) => {
      if (message.type === "resume") resumeRequests.push(message);
      return {
        v: 1,
        type: "resume.ok",
        id: message.id,
        payload: { protocol: 1, host_id: "host-test", resume_token: "rotated-again", events: [brokerEvent(4), brokerEvent(5)], has_more: false, next_since: 5 },
      };
    });
    const reloaded = new BrokerClient("workspace");
    const replayed: number[] = [];
    reloaded.onEvent((event) => { replayed.push(event.seq); });
    await reloaded.restore();
    expect(resumeRequests[1].payload.since).toBe(4);
    expect(replayed).toEqual([5]);
    expect(storage.session.get("openbrowser.broker.lastSeq.workspace")).toEqual({ host_id: "host-test", seq: 5 });
  });

  it("resets the cursor and replays from zero when the broker host identity changes", async () => {
    const storage = installStorage();
    seedPaired(storage, "workspace", 9);
    const resumeRequests: any[] = [];
    const sinceRequests: any[] = [];
    installScriptedSockets((message) => {
      if (message.type === "resume") {
        resumeRequests.push(message);
        return {
          v: 1,
          type: "resume.ok",
          id: message.id,
          payload: { protocol: 1, host_id: "host-rebuilt", resume_token: "rotated", events: [], has_more: false, next_since: 0 },
        };
      }
      if (message.type === "events.since") {
        sinceRequests.push(message);
        return {
          v: 1,
          type: "events.since.ok",
          id: message.id,
          payload: { events: [brokerEvent(1)], has_more: false, next_since: 1 },
        };
      }
      return null;
    });
    const client = new BrokerClient("workspace");
    const seen: number[] = [];
    client.onEvent((event) => { seen.push(event.seq); });
    await client.restore();
    expect(resumeRequests[0].payload.since).toBe(9);
    expect(sinceRequests[0].payload.since).toBe(0);
    expect(seen).toEqual([1]);
    expect(storage.session.get("openbrowser.broker.hostId.workspace")).toBe("host-rebuilt");
    expect(storage.session.get("openbrowser.broker.lastSeq.workspace")).toEqual({ host_id: "host-rebuilt", seq: 1 });
  });

  it("resets existing listener cursors when a resumed host identity changes", async () => {
    const storage = installStorage();
    seedPaired(storage, "workspace", 9);
    let resumeCount = 0;
    installScriptedSockets((message) => {
      if (message.type === "resume") {
        resumeCount += 1;
        if (resumeCount === 1) {
          return {
            v: 1,
            type: "resume.ok",
            id: message.id,
            payload: { protocol: 1, host_id: "host-test", resume_token: "r1", events: [brokerEvent(10)], has_more: false, next_since: 10 },
          };
        }
        return {
          v: 1,
          type: "resume.ok",
          id: message.id,
          payload: { protocol: 1, host_id: "host-rebuilt", resume_token: "r2", events: [], has_more: false, next_since: 0 },
        };
      }
      if (message.type === "events.since") {
        return {
          v: 1,
          type: "events.since.ok",
          id: message.id,
          payload: { events: [brokerEvent(1)], has_more: false, next_since: 1 },
        };
      }
      return null;
    });
    const client = new BrokerClient("workspace");
    const seen: number[] = [];
    client.onEvent((event) => { seen.push(event.seq); });
    await client.restore();
    expect(seen).toEqual([10]);
    await client.resume();
    expect(seen).toEqual([10, 1]);
    expect(storage.session.get("openbrowser.broker.hostId.workspace")).toBe("host-rebuilt");
  });

  it("keeps cursors isolated by namespace", async () => {
    const storage = installStorage();
    seedPaired(storage, "workspace", 9);
    seedPaired(storage, "secondary", 2);
    installScriptedSockets((message) => ({
      v: 1,
      type: "resume.ok",
      id: message.id,
      payload: { protocol: 1, host_id: "host-test", resume_token: "next", events: [], has_more: false },
    }));
    const workspace = new BrokerClient("workspace");
    const secondary = new BrokerClient("secondary");
    await workspace.restore();
    await secondary.restore();
    expect(storage.session.get("openbrowser.broker.lastSeq.workspace")).toEqual({ host_id: "host-test", seq: 9 });
    expect(storage.session.get("openbrowser.broker.lastSeq.secondary")).toEqual({ host_id: "host-test", seq: 2 });
  });
});

describe("a program that went away is started again", () => {
  function clientThatCannotResume() {
    installStorage();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, {
      currentUrl: "ws://127.0.0.1:8765",
      clientId: "old-client",
      resumeToken: "old-resume",
      intentionalClose: false,
    });
    const resume = vi.fn().mockRejectedValue(new Error("Broker connection failed."));
    const autoConnect = vi.fn().mockResolvedValue({ connected: true, method: "native", started: true });
    (client as any).resume = resume;
    (client as any).autoConnect = autoConnect;
    return { client, resume, autoConnect };
  }

  /** Runs the one timer that is waiting, and anything that it starts at once. */
  async function nextTimer() {
    await vi.advanceTimersToNextTimerAsync();
  }

  afterEach(() => {
    vi.useRealTimers();
  });

  it("keeps resuming on the first failure and asks for a fresh program on the second", async () => {
    vi.useFakeTimers();
    const { client, resume, autoConnect } = clientThatCannotResume();
    (client as any).scheduleReconnect("connection lost");
    await nextTimer();
    expect(resume).toHaveBeenCalledTimes(1);
    expect(autoConnect).not.toHaveBeenCalled();
    await nextTimer();
    expect(resume).toHaveBeenCalledTimes(2);
    expect(autoConnect).toHaveBeenCalledTimes(1);
    (client as any).cancelReconnectTimer();
  });

  it("asks once for a burst of failures, not on every try", async () => {
    vi.useFakeTimers();
    const { client, autoConnect } = clientThatCannotResume();
    autoConnect.mockResolvedValue({ connected: false, method: "none", reason: "OpenBrowser needs to be installed." });
    (client as any).scheduleReconnect("connection lost");
    for (let i = 0; i < 6; i += 1) await nextTimer();
    expect(autoConnect).toHaveBeenCalledTimes(1);
    (client as any).cancelReconnectTimer();
  });

  it("does not ask when the person pressed Disconnect", async () => {
    vi.useFakeTimers();
    const { client, resume, autoConnect } = clientThatCannotResume();
    (client as any).scheduleReconnect("connection lost");
    (client as any).intentionalClose = true;
    (client as any).connectionEpoch += 1;
    await nextTimer();
    await nextTimer();
    expect(resume).not.toHaveBeenCalled();
    expect(autoConnect).not.toHaveBeenCalled();
    (client as any).cancelReconnectTimer();
  });

  it("starts counting again after a resume works", async () => {
    vi.useFakeTimers();
    const { client, resume, autoConnect } = clientThatCannotResume();
    resume.mockRejectedValueOnce(new Error("down")).mockResolvedValueOnce(undefined);
    (client as any).scheduleReconnect("connection lost");
    await nextTimer();
    await nextTimer();
    expect(resume).toHaveBeenCalledTimes(2);
    expect(autoConnect).not.toHaveBeenCalled();
    expect((client as any).failedResumes).toBe(0);
    (client as any).cancelReconnectTimer();
  });
});

describe("manual connect reconnect races", () => {
  it("cancels a pending reconnect timer and backoff before pairing", async () => {
    const storage = installStorage();
    seedPaired(storage);
    installScriptedSockets((message) => ({
      v: 1,
      type: "pair.ok",
      id: message.id,
      payload: { protocol: 1, host_id: "host-test", client_id: "new-client", resume_token: "new-resume" },
    }));
    const client = new BrokerClient("workspace");
    (client as any).scheduleReconnect("connection lost");
    expect((client as any).reconnectTimer).not.toBeNull();
    await client.connect("ws://127.0.0.1:8765", "pair-code");
    expect((client as any).reconnectTimer).toBeNull();
    expect((client as any).reconnectAttempt).toBe(0);
    expect(client.status).toBe("connected");
  });

  it("does not let an in-flight resume replace a newer manual pairing socket", async () => {
    installStorage();
    const sockets = installManualSockets();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, {
      currentUrl: "ws://127.0.0.1:8765",
      clientId: "old-client",
      resumeToken: "old-resume",
      intentionalClose: false,
    });
    const staleResume = client.resume();
    const staleAssertion = expect(staleResume).rejects.toThrow();
    await vi.waitFor(() => expect(sockets).toHaveLength(1));
    const first = sockets[0];
    first.open();
    await vi.waitFor(() => expect(first.sent.some((message) => message.type === "resume")).toBe(true));

    const connecting = client.connect("ws://127.0.0.1:8765", "new-pair");
    await vi.waitFor(() => expect(sockets).toHaveLength(2));
    const second = sockets[1];
    second.open();
    await vi.waitFor(() => expect(second.sent.some((message) => message.type === "pair")).toBe(true));
    const pair = second.sent.find((message) => message.type === "pair");
    second.receive({
      v: 1,
      type: "pair.ok",
      id: pair.id,
      payload: { protocol: 1, host_id: "host-test", client_id: "new-client", resume_token: "new-resume" },
    });
    await connecting;
    await staleAssertion;
    expect((client as any).socket).toBe(second);

    first.onopen?.({});
    expect(first.readyState).toBe(3);
    expect((client as any).socket).toBe(second);
    expect(client.status).toBe("connected");
  });
});

describe("broker browser RPC", () => {
  it("answers browser.request through the registered capability handler", async () => {
    (globalThis as any).WebSocket = FakeSocket;
    const client = new BrokerClient();
    const socket = new FakeSocket();
    (client as any).socket = socket;
    client.setBrowserRequestHandler(async (method, params) => ({ method, tab_id: params.tab_id }));
    await (client as any).handleBrowserRequest({ id: "req-1", method: "tab.read", params: { tab_id: 7 } });
    expect(socket.sent[0]).toMatchObject({ type: "browser.response", id: "req-1", payload: { method: "tab.read", tab_id: 7 } });
  });

  it("returns a typed error when the handler rejects", async () => {
    (globalThis as any).WebSocket = FakeSocket;
    const client = new BrokerClient();
    const socket = new FakeSocket();
    (client as any).socket = socket;
    client.setBrowserRequestHandler(async () => { throw new Error("outside scope"); });
    await (client as any).handleBrowserRequest({ id: "req-2", method: "tab.focus", params: {} });
    expect(socket.sent[0]).toMatchObject({ type: "browser.response", id: "req-2", error: "outside scope" });
  });
});

describe("BrokerClient stable operation ids", () => {
  it("reuses the same operation id after an error and clears it after success", async () => {
    const storage = installStorage();
    const client = new BrokerClient("workspace");
    const calls: Array<{ type: string; payload: any }> = [];
    (client as any).request = async (type: string, payload: any) => {
      calls.push({ type, payload });
      if (calls.length === 1) throw new Error("timed out");
      return { ok: true };
    };
    const key = "worktree.cleanup:/repo:/repo/.worktrees/topic";
    const payload = { root: "/repo", path: "/repo/.worktrees/topic" };

    await expect(client.requestWithOperation("worktree.cleanup", key, payload)).rejects.toThrow("timed out");
    const operationId = calls[0].payload.operation_id;
    expect(typeof operationId).toBe("string");
    expect(calls[0].payload).toEqual({ ...payload, operation_id: operationId });
    expect([...storage.session.values()]).toContain(operationId);

    await expect(client.requestWithOperation("worktree.cleanup", key, payload)).resolves.toEqual({ ok: true });
    expect(calls[1].payload).toEqual({ ...payload, operation_id: operationId });
    expect([...storage.session.values()]).not.toContain(operationId);
  });

  it("persists operation ids across client instances and isolates namespaces", async () => {
    installStorage();
    const first = new BrokerClient("workspace");
    const operationId = await first.operationIdFor("worktree.cleanup:/repo:path");
    expect(typeof operationId).toBe("string");

    const reloaded = new BrokerClient("workspace");
    expect(await reloaded.operationIdFor("worktree.cleanup:/repo:path")).toBe(operationId);

    const secondary = new BrokerClient("secondary");
    expect(await secondary.operationIdFor("worktree.cleanup:/repo:path")).not.toBe(operationId);
  });

  it("clears only the completed logical operation", async () => {
    const storage = installStorage();
    const client = new BrokerClient("workspace");
    const first = await client.operationIdFor("worktree.cleanup:a");
    const second = await client.operationIdFor("worktree.cleanup:b");
    await client.clearOperationId("worktree.cleanup:a");
    expect([...storage.session.values()]).not.toContain(first);
    expect([...storage.session.values()]).toContain(second);
  });
});

describe("manual pairing failure", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("stays disconnected and does not start a reconnect loop when pairing is denied", async () => {
    vi.useFakeTimers();
    installStorage();
    const sockets: DeniedSocket[] = [];
    class DeniedSocket {
      static OPEN = 1;
      readyState = 0;
      onopen: (() => void) | null = null;
      onclose: ((event: { reason?: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      constructor(_url: string) {
        sockets.push(this);
        queueMicrotask(() => {
          this.readyState = 1;
          this.onopen?.();
        });
      }
      send(data: string) {
        const message = JSON.parse(data);
        if (message.type === "pair") {
          queueMicrotask(() => {
            this.readyState = 3;
            this.onclose?.({ reason: "pairing denied" });
          });
        }
      }
      close() {
        this.readyState = 3;
        this.onclose?.({ reason: "closed" });
      }
    }
    vi.stubGlobal("WebSocket", DeniedSocket);
    const client = new BrokerClient("workspace");
    await expect(client.connect("ws://127.0.0.1:8765", "wrong")).rejects.toThrow("That code is not right. Copy the code again.");
    expect((client as any).reconnectTimer).toBeNull();
    expect(client.status).not.toBe("reconnecting");
    await vi.advanceTimersByTimeAsync(10_000);
    expect(sockets).toHaveLength(1);
    expect(client.status).not.toBe("reconnecting");
  });
});

describe("first connection", () => {
  it("starts at the current event, so the first new event does not drop the connection", async () => {
    const storage = installStorage();
    installScriptedSockets((message) => ({
      v: 1,
      type: "pair.ok",
      id: message.id,
      payload: { protocol: 1, host_id: "host-test", client_id: "client-1", resume_token: "token-1", next_seq: 40 },
    }));
    const client = new BrokerClient("workspace");
    const seen: number[] = [];
    const statuses: string[] = [];
    client.onEvent((event) => { seen.push(event.seq); });
    client.onStatus((status) => { statuses.push(status); });
    await client.connect("ws://127.0.0.1:8765", "code");
    expect(storage.session.get("openbrowser.broker.lastSeq.workspace")).toEqual({ host_id: "host-test", seq: 40 });
    (client as any).handleMessage(JSON.stringify(brokerEvent(41)));
    await vi.waitFor(() => expect(seen).toEqual([41]));
    expect(statuses).toEqual(["connecting", "connected"]);
  });
});

describe("projection durability", () => {
  it("does not advance the cursor when a listener fails", async () => {
    const storage = installStorage();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, { hostId: "host-test", lastSeq: 2 });
    client.onEvent(() => {
      throw new Error("projection failed");
    });
    (client as any).handleMessage(JSON.stringify(brokerEvent(3)));
    await Promise.resolve();
    await Promise.resolve();
    expect((client as any).lastSeq).toBe(2);
    expect(storage.session.get("openbrowser.broker.lastSeq.workspace")).toBeUndefined();
  });

  it("awaits async listeners before persisting the cursor", async () => {
    const storage = installStorage();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, { hostId: "host-test", lastSeq: 2 });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    client.onEvent(async () => { await gate; });
    (client as any).handleMessage(JSON.stringify(brokerEvent(3)));
    await Promise.resolve();
    expect((client as any).lastSeq).toBe(2);
    release();
    await vi.waitFor(() => expect((client as any).lastSeq).toBe(3));
    expect(storage.session.get("openbrowser.broker.lastSeq.workspace")).toEqual({ host_id: "host-test", seq: 3 });
  });
});

describe("live event dispatch", () => {
  it("serializes a synchronous burst without reporting a sequence gap", async () => {
    installStorage();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, { hostId: "host-test", lastSeq: 0, status: "connected" });
    const seen: number[] = [];
    client.onEvent((event) => { seen.push(event.seq); });
    for (const seq of [1, 2, 3, 4, 5]) {
      (client as any).handleMessage(JSON.stringify(brokerEvent(seq)));
    }
    await vi.waitFor(() => expect(seen).toEqual([1, 2, 3, 4, 5]));
    expect((client as any).lastSeq).toBe(5);
  });

  it("does not re-run a successful listener when a later listener fails", async () => {
    installStorage();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, { hostId: "host-test", lastSeq: 2, status: "connected" });
    const first = vi.fn();
    client.onEvent(first);
    client.onEvent(() => { throw new Error("projection failed"); });
    (client as any).handleMessage(JSON.stringify(brokerEvent(3)));
    await vi.waitFor(() => expect(first).toHaveBeenCalledTimes(1));
    (client as any).handleMessage(JSON.stringify(brokerEvent(3)));
    await Promise.resolve();
    await Promise.resolve();
    expect(first).toHaveBeenCalledTimes(1);
    expect((client as any).lastSeq).toBe(2);
  });

  it("preserves order when listeners finish out of order", async () => {
    installStorage();
    const client = new BrokerClient("workspace");
    Object.assign(client as any, { hostId: "host-test", lastSeq: 0, status: "connected" });
    const seen: string[] = [];
    client.onEvent(async (event) => {
      if (event.seq === 1) await new Promise((resolve) => setTimeout(resolve, 10));
      seen.push(`first-${event.seq}`);
    });
    client.onEvent((event) => { seen.push(`second-${event.seq}`); });
    for (const seq of [1, 2, 3]) (client as any).handleMessage(JSON.stringify(brokerEvent(seq)));
    await vi.waitFor(() => expect(seen).toHaveLength(6));
    expect(seen).toEqual(["first-1", "second-1", "first-2", "second-2", "first-3", "second-3"]);
    expect((client as any).lastSeq).toBe(3);
  });
});

describe("broker error text", () => {
  it("drops the internal code in front of the reason", () => {
    const error = new BrokerError({ code: "invalid_request", message: "approve_then_change_argv: The command changed.", method: "terminal.start", request_id: "r1" });
    expect(userErrorMessage(error)).toContain("The command changed.");
    expect(userErrorMessage(error)).not.toContain("approve_then_change_argv");
  });

  it("keeps a normal sentence that has a colon", () => {
    const error = new BrokerError({ code: "invalid_request", message: "unknown project: sample", method: "project.read", request_id: "r2" });
    expect(userErrorMessage(error)).toContain("unknown project: sample");
  });
});
