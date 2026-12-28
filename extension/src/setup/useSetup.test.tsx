// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrokerClient, type AutoConnectResult, type BrokerEvent, type BrokerStatus } from "../lib/protocol";
import type { SetupMemory } from "./steps";
import { useSetup } from "./useSetup";

function flush() {
  return Promise.resolve().then(() => Promise.resolve());
}

function installChrome(setup: Partial<SetupMemory>) {
  const store: Record<string, unknown> = {
    "openbrowser.setup": { started: false, later: false, finished: false, tourSeen: false, ...setup },
  };
  (globalThis as any).chrome = {
    storage: {
      local: {
        get: vi.fn(async (keys: string | string[]) => {
          const list = Array.isArray(keys) ? keys : [keys];
          return Object.fromEntries(list.filter((key) => key in store).map((key) => [key, store[key]]));
        }),
        set: vi.fn(async (values: Record<string, unknown>) => Object.assign(store, values)),
      },
    },
  };
  return store;
}

function setVisibility(state: "visible" | "hidden") {
  Object.defineProperty(document, "visibilityState", { configurable: true, value: state });
  document.dispatchEvent(new Event("visibilitychange"));
}

function setupStatus(next: "agents" | "sign_in" | "project" | null, installed = false) {
  return {
    agents: [
      {
        id: "codex",
        name: "Codex",
        installed,
        version: installed ? "1.0.0" : null,
        ready: false,
        method: null,
        accounts: ["api_key"],
        install: "https://chatgpt.com/codex/install.sh",
        sign_in: "codex login",
      },
    ],
    git: true,
    project: false,
    next,
  };
}

function makeBroker(initial: BrokerStatus) {
  let status = initial;
  const statusListeners = new Set<(status: BrokerStatus, detail?: string) => void>();
  const eventListeners = new Set<(event: BrokerEvent) => void | Promise<void>>();
  const broker = {
    get status() {
      return status;
    },
    set status(value: BrokerStatus) {
      status = value;
    },
    request: vi.fn(async (_type: string, _payload?: object, _timeoutMs?: number): Promise<any> => ({})),
    autoConnect: vi.fn(async (_preferredUrl?: string): Promise<AutoConnectResult> => ({
      connected: false,
      method: "none",
      code: "runtime_not_installed",
      reason: "OpenBrowser needs to be installed.",
    })),
    onStatus: vi.fn((listener: (status: BrokerStatus, detail?: string) => void) => {
      statusListeners.add(listener);
      return () => statusListeners.delete(listener);
    }),
    onEvent: vi.fn((listener: (event: BrokerEvent) => void | Promise<void>) => {
      eventListeners.add(listener);
      return () => eventListeners.delete(listener);
    }),
    emitStatus(next: BrokerStatus, detail?: string) {
      status = next;
      for (const listener of statusListeners) listener(next, detail);
    },
    emitEvent(event: Partial<BrokerEvent> & { event: string; payload: Record<string, unknown> }) {
      const full = {
        v: 1,
        schema: 1,
        type: "event",
        seq: 1,
        ts: Date.now(),
        ...event,
      } as BrokerEvent;
      for (const listener of eventListeners) void listener(full);
    },
  };
  return broker as typeof broker & BrokerClient;
}

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const originalVisibility = Object.getOwnPropertyDescriptor(document, "visibilityState");
let unmount = () => undefined as void;

afterEach(() => {
  vi.useRealTimers();
  unmount();
  unmount = () => undefined as void;
  if (originalVisibility) Object.defineProperty(document, "visibilityState", originalVisibility);
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function mountSetup(broker: BrokerClient) {
  let current!: ReturnType<typeof useSetup>;
  const root = createRoot(document.createElement("div"));
  unmount = () => root.unmount();
  await act(async () => {
    root.render(
      <ProbeHarness
        broker={broker}
        onValue={(value) => {
          current = value;
        }}
      />,
    );
    await flush();
  });
  return {
    get current() {
      return current;
    },
  };
}

describe("useSetup", () => {
  it("asks the native host every 2 seconds only while the page is visible", async () => {
    vi.useFakeTimers();
    installChrome({ started: true });
    setVisibility("visible");
    const broker = makeBroker("disconnected");
    const view = await mountSetup(broker as unknown as BrokerClient);
    expect(view.current.step).toBe("install");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
      await flush();
    });
    expect(broker.autoConnect).toHaveBeenCalledTimes(1);

    setVisibility("hidden");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6000);
      await flush();
    });
    expect(broker.autoConnect).toHaveBeenCalledTimes(1);

    setVisibility("visible");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
      await flush();
    });
    expect(broker.autoConnect).toHaveBeenCalledTimes(2);
  });

  it("continues by itself when the host answers", async () => {
    vi.useFakeTimers();
    installChrome({ started: true });
    setVisibility("visible");
    const broker = makeBroker("disconnected");
    broker.autoConnect.mockImplementation(async () => {
      broker.status = "connected";
      return { connected: true, method: "native", url: "ws://127.0.0.1:8765" };
    });
    broker.request.mockImplementation(async (method: string) => {
      if (method === "setup.status") return setupStatus("agents");
      throw new Error(`unexpected request ${method}`);
    });
    const view = await mountSetup(broker as unknown as BrokerClient);
    expect(view.current.step).toBe("install");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
      await flush();
      await flush();
    });
    expect(view.current.step).toBe("agents");
    expect(view.current.agents[0]?.id).toBe("codex");
  });

  it("changes the step when an install progress event finishes", async () => {
    installChrome({ started: true });
    const broker = makeBroker("connected");
    let next: "agents" | "sign_in" = "agents";
    broker.request.mockImplementation(async (method: string) => {
      if (method === "setup.status") return setupStatus(next, next === "sign_in");
      if (method === "agent.install") return { agent_id: "codex", started: true };
      throw new Error(`unexpected request ${method}`);
    });
    const view = await mountSetup(broker as unknown as BrokerClient);
    expect(view.current.step).toBe("agents");

    await act(async () => {
      await view.current.install(["codex"]);
      await flush();
    });
    expect(broker.request).toHaveBeenCalledWith("agent.install", { agent_id: "codex" });
    expect(view.current.progress.codex?.state).toBe("downloading");

    next = "sign_in";
    await act(async () => {
      broker.emitEvent({
        event: "agent.install.progress",
        payload: { agent_id: "codex", state: "done", error: null },
      });
      await flush();
      await flush();
    });
    expect(view.current.progress.codex?.state).toBe("done");
    expect(view.current.step).toBe("sign_in");
  });

  it("keeps the step when the connection is lost", async () => {
    installChrome({ started: true });
    const broker = makeBroker("connected");
    broker.request.mockImplementation(async (method: string) => {
      if (method === "setup.status") return setupStatus("agents");
      throw new Error(`unexpected request ${method}`);
    });
    const view = await mountSetup(broker as unknown as BrokerClient);
    expect(view.current.step).toBe("agents");
    const statusCalls = broker.request.mock.calls.filter(([method]) => method === "setup.status").length;

    await act(async () => {
      broker.emitStatus("reconnecting", "Connection closed");
      await flush();
    });
    expect(view.current.step).toBe("agents");
    expect(broker.request.mock.calls.filter(([method]) => method === "setup.status").length).toBe(statusCalls);
  });

  it("stays done and asks the broker nothing after the setup finished", async () => {
    installChrome({ started: true, finished: true });
    const broker = makeBroker("connected");
    const view = await mountSetup(broker as unknown as BrokerClient);
    expect(view.current.step).toBe("done");
    expect(broker.request).not.toHaveBeenCalled();

    await act(async () => {
      broker.emitStatus("connected");
      await flush();
    });
    expect(view.current.step).toBe("done");
    expect(broker.request).not.toHaveBeenCalled();
  });
});

function ProbeHarness({
  broker,
  onValue,
}: {
  broker: BrokerClient;
  onValue: (value: ReturnType<typeof useSetup>) => void;
}) {
  onValue(useSetup(broker));
  return null;
}
