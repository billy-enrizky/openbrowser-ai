import { afterEach, describe, expect, it, vi } from "vitest";
import { BrokerClient } from "./protocol";

describe("BrokerClient.autoConnect", () => {
  const originalChrome = (globalThis as any).chrome;
  const originalWebSocket = (globalThis as any).WebSocket;

  afterEach(() => {
    (globalThis as any).chrome = originalChrome;
    (globalThis as any).WebSocket = originalWebSocket;
    vi.restoreAllMocks();
  });

  it("auto-connects through native host com.openbrowser.broker without storing secrets in local storage", async () => {
    const sessionStore: Record<string, unknown> = {};
    const localStore: Record<string, unknown> = { "openbrowser.broker.url": "ws://127.0.0.1:8765" };

    (globalThis as any).chrome = {
      runtime: {
        id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        lastError: null,
        sendMessage: vi.fn((msg: any, cb: (resp: any) => void) => {
          expect(msg.type).toBe("native.ensure_runtime");
          cb({
            ok: true,
            url: "ws://127.0.0.1:8765",
            pairing_code: "ephemeral-native-pairing-secret-123456",
            started: true,
            engine: "openbrowser-broker-rust",
          });
        }),
      },
      storage: {
        session: {
          get: vi.fn(async (keys: string | string[]) => {
            const list = Array.isArray(keys) ? keys : [keys];
            return Object.fromEntries(list.filter((k) => k in sessionStore).map((k) => [k, sessionStore[k]]));
          }),
          set: vi.fn(async (obj: Record<string, unknown>) => Object.assign(sessionStore, obj)),
          remove: vi.fn(async (keys: string | string[]) => {
            for (const k of Array.isArray(keys) ? keys : [keys]) delete sessionStore[k];
          }),
        },
        local: {
          get: vi.fn(async (keys: string | string[]) => {
            const list = Array.isArray(keys) ? keys : [keys];
            return Object.fromEntries(list.filter((k) => k in localStore).map((k) => [k, localStore[k]]));
          }),
          set: vi.fn(async (obj: Record<string, unknown>) => Object.assign(localStore, obj)),
        },
      },
    };

    const sentMessages: any[] = [];
    class FakeWebSocket {
      static OPEN = 1;
      static CONNECTING = 0;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: ((event: { reason?: string }) => void) | null = null;

      constructor(public url: string) {
        expect(url).toBe("ws://127.0.0.1:8765");
        queueMicrotask(() => this.onopen?.());
      }

      send(raw: string) {
        const parsed = JSON.parse(raw);
        sentMessages.push(parsed);
        if (parsed.type === "pair") {
          expect(parsed.payload.secret).toBe("ephemeral-native-pairing-secret-123456");
          queueMicrotask(() => {
            this.onmessage?.({
              data: JSON.stringify({
                v: 1,
                type: "pair.ok",
                id: parsed.id,
                payload: {
                  protocol: 1,
                  host_id: "host-auto-1",
                  client_id: "client-auto-1",
                  resume_token: "resume-session-only-secret",
                },
              }),
            });
          });
        }
      }

      close() {
        this.readyState = 3;
      }
    }
    (globalThis as any).WebSocket = FakeWebSocket;

    const client = new BrokerClient("autoconnect-test");
    const result = await client.autoConnect();

    expect(result.connected).toBe(true);
    expect(result.method).toBe("native");
    expect(result.started).toBe(true);
    expect(client.status).toBe("connected");
    expect(sentMessages[0].type).toBe("pair");
    expect(JSON.stringify(localStore)).not.toContain("ephemeral-native-pairing-secret");
    expect(JSON.stringify(localStore)).not.toContain("resume-session-only-secret");
    expect(sessionStore["openbrowser.broker.resumeToken.autoconnect-test"]).toBe("resume-session-only-secret");
  });

  it("gracefully falls back when native messaging host is not installed", async () => {
    (globalThis as any).chrome = {
      runtime: {
        id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        lastError: null,
        sendMessage: vi.fn((_msg: any, cb: (resp: any) => void) => {
          cb({ ok: false, error: "Specified native messaging host not found." });
        }),
      },
      storage: {
        session: {
          get: vi.fn(async () => ({})),
          set: vi.fn(async () => undefined),
          remove: vi.fn(async () => undefined),
        },
        local: {
          get: vi.fn(async () => ({ "openbrowser.broker.url": "ws://127.0.0.1:8765" })),
          set: vi.fn(async () => undefined),
        },
      },
    };

    const client = new BrokerClient("fallback-test");
    const result = await client.autoConnect();
    expect(result.connected).toBe(false);
    expect(result.method).toBe("none");
    expect(result.code).toBe("runtime_not_installed");
    expect(result.reason).toBe("OpenBrowser needs to be installed.");
    expect(client.status).toBe("disconnected");
  });

  it("says OpenBrowser needs to be installed when the native host finds no broker", async () => {
    (globalThis as any).chrome = {
      runtime: {
        id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        lastError: null,
        sendMessage: vi.fn((_msg: any, cb: (resp: any) => void) => {
          cb({ ok: false, code: "runtime_not_installed", error: "OpenBrowser needs to be installed." });
        }),
      },
      storage: {
        session: { get: vi.fn(async () => ({})), set: vi.fn(async () => undefined), remove: vi.fn(async () => undefined) },
        local: { get: vi.fn(async () => ({})), set: vi.fn(async () => undefined) },
      },
    };
    const result = await new BrokerClient("missing-broker-test").autoConnect();
    expect(result).toMatchObject({ connected: false, code: "runtime_not_installed", reason: "OpenBrowser needs to be installed." });
  });
});
