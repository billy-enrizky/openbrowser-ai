import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "./protocol";
import {
  MAX_PENDING_TAB_AUDITS,
  TAB_AUDIT_PENDING_KEY,
  flushPendingTabAudits,
  pendingTabAuditCount,
  performTabAction,
  recordDeclinedTabAction,
  subscribePendingTabAuditCount,
  tabAuditOrigin,
  tabAuditPendingSnapshot,
  tabAuditTarget,
  tabAuditTargetFromTab,
} from "./tab-audit";

function installExtensionStorage() {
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
  vi.stubGlobal("chrome", {
    storage: { local },
    runtime: { getURL: (path: string) => `chrome-extension://testextension/${path}` },
  });
  return { values, local };
}

function fakeBroker() {
  const request = vi.fn(async (_type: string, payload: Record<string, unknown>) => ({
    row: payload,
    duplicate: false,
  }));
  const broker = { status: "connected", request } as unknown as BrokerClient & { status: string };
  return { broker, request };
}

function interruptedRow(operationId = "tabop-interrupted-1") {
  return {
    operation_id: operationId,
    intent: "close_tab",
    browser_surface: "user_chrome",
    origin: "chrome-extension://testextension",
    targets: [{ tab_id: 4, window_id: 1, origin: "https://example.com" }],
    approval: "user_confirmed",
    command_source: { kind: "user_command", turn_id: null },
    started_at_ms: 1000,
    finished_at_ms: null,
    outcome: "pending",
    error_code: null,
    undo: "unavailable_with_reason",
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("tab audit persistence", () => {
  it("persists the intent before Chrome runs and sends one origin-only row", async () => {
    const { values } = installExtensionStorage();
    const { broker, request } = fakeBroker();
    let duringAction: unknown = null;

    const created = await performTabAction(
      broker,
      {
        intent: "open_url",
        approval: "user_confirmed",
        targets: (tab) => [tabAuditTargetFromTab(tab)],
        undo: "not_applicable",
      },
      async () => {
        duringAction = values[TAB_AUDIT_PENDING_KEY];
        return { tab_id: 9, window_id: 2, url: "https://example.com/checkout?token=top-secret#frag" };
      },
    );

    expect(created.tab_id).toBe(9);
    expect(duringAction).toHaveLength(1);
    expect((duringAction as Array<{ outcome: string }>)[0].outcome).toBe("pending");
    expect(request).toHaveBeenCalledTimes(1);
    expect(request.mock.calls[0][0]).toBe("browser.tab.record");
    const sent = request.mock.calls[0][1];
    expect(sent).toMatchObject({
      intent: "open_url",
      browser_surface: "user_chrome",
      origin: "chrome-extension://testextension",
      approval: "user_confirmed",
      outcome: "ok",
      error_code: null,
      undo: "not_applicable",
      targets: [{ tab_id: 9, window_id: 2, origin: "https://example.com" }],
    });
    expect(JSON.stringify(sent)).not.toContain("top-secret");
    expect(JSON.stringify(sent)).not.toContain("/checkout");
    expect(await pendingTabAuditCount()).toBe(0);
  });

  it("keeps an offline action visibly pending and flushes the same operation id later", async () => {
    const { values } = installExtensionStorage();
    const { broker, request } = fakeBroker();
    broker.status = "disconnected";

    await performTabAction(
      broker,
      {
        intent: "reload_tab",
        approval: "user_confirmed",
        targets: [{ tab_id: 1, window_id: 2, origin: "https://example.com" }],
        undo: "not_applicable",
      },
      async () => undefined,
    );

    expect(values[TAB_AUDIT_PENDING_KEY]).toHaveLength(1);
    expect((values[TAB_AUDIT_PENDING_KEY] as Array<{ outcome: string }>)[0].outcome).toBe("ok");
    expect(request).not.toHaveBeenCalled();
    expect(await pendingTabAuditCount()).toBe(1);

    broker.status = "connected";
    const flushed = await flushPendingTabAudits(broker);
    const operationId = (values[TAB_AUDIT_PENDING_KEY] as Array<{ operation_id: string }>);
    expect(operationId).toEqual([]);
    expect(flushed).toEqual({ flushed: 1, pending: 0 });
    expect(request).toHaveBeenCalledTimes(1);
    expect((request.mock.calls[0][1] as { operation_id: string }).operation_id).toMatch(/^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$/);
  });

  it("retries a failed broker write with the original operation id", async () => {
    installExtensionStorage();
    const { broker, request } = fakeBroker();
    request.mockRejectedValueOnce(new Error("broker unavailable"));

    await performTabAction(
      broker,
      {
        intent: "group_tabs",
        approval: "user_confirmed",
        targets: [{ tab_id: 3, window_id: 1, origin: "https://example.com" }],
        undo: "not_applicable",
      },
      async () => [7],
    );

    const pending = await tabAuditPendingSnapshot();
    expect(pending).toHaveLength(1);
    expect(pending[0].outcome).toBe("ok");
    const operationId = pending[0].operation_id;

    const flushed = await flushPendingTabAudits(broker);
    expect(flushed).toEqual({ flushed: 1, pending: 0 });
    expect(request).toHaveBeenCalledTimes(2);
    expect((request.mock.calls[1][1] as { operation_id: string }).operation_id).toBe(operationId);
  });

  it("records an interrupted local intent as a typed unknown result instead of dropping it", async () => {
    const { values } = installExtensionStorage();
    values[TAB_AUDIT_PENDING_KEY] = [interruptedRow()];
    const { broker, request } = fakeBroker();

    const result = await flushPendingTabAudits(broker);
    expect(result).toEqual({ flushed: 1, pending: 0 });
    expect(request).toHaveBeenCalledTimes(1);
    const sent = request.mock.calls[0][1];
    expect(sent).toMatchObject({
      operation_id: "tabop-interrupted-1",
      outcome: "failed",
      error_code: "result_unknown_after_interruption",
      targets: [{ tab_id: 4, window_id: 1, origin: "https://example.com" }],
    });
    expect((sent as { finished_at_ms: number }).finished_at_ms).toBeGreaterThanOrEqual(1000);
  });

  it("records a failed outcome when post-action target extraction fails", async () => {
    installExtensionStorage();
    const { broker, request } = fakeBroker();
    await expect(
      performTabAction(
        broker,
        {
          intent: "open_url",
          approval: "user_confirmed",
          targets: () => {
            throw new Error("Chrome did not return a tab id");
          },
          undo: "not_applicable",
        },
        async () => ({ ok: true }),
      ),
    ).rejects.toThrow(/tab id/i);
    expect(request).toHaveBeenCalledTimes(1);
    expect(request.mock.calls[0][1]).toMatchObject({
      outcome: "failed",
      error_code: "chrome_action_failed",
    });
    expect(await pendingTabAuditCount()).toBe(0);
  });

  it("records a declined close without executing Chrome work", async () => {
    installExtensionStorage();
    const { broker, request } = fakeBroker();
    const action = vi.fn();

    await recordDeclinedTabAction(broker, {
      intent: "close_tab",
      targets: [{ tab_id: 2, window_id: 1, origin: "https://example.com" }],
      undo: "unavailable_with_reason",
    });

    expect(action).not.toHaveBeenCalled();
    expect(request).toHaveBeenCalledTimes(1);
    expect(request.mock.calls[0][1]).toMatchObject({
      intent: "close_tab",
      approval: "declined",
      outcome: "declined",
      error_code: "user_declined",
    });
    expect(await pendingTabAuditCount()).toBe(0);
  });

  it("refuses to execute a new action when the durable audit queue is full", async () => {
    const { values } = installExtensionStorage();
    const saturated = Array.from({ length: MAX_PENDING_TAB_AUDITS }, (_, index) => ({
      ...interruptedRow(`tabop-full-${String(index).padStart(4, "0")}`),
      targets: [{ tab_id: 4, window_id: 1, origin: "https://example.com" }],
    }));
    values[TAB_AUDIT_PENDING_KEY] = saturated;
    const { broker } = fakeBroker();
    const action = vi.fn(async () => "must-not-run");

    await expect(
      performTabAction(
        broker,
        {
          intent: "reload_tab",
          approval: "user_confirmed",
          targets: [{ tab_id: 1, window_id: 1, origin: "https://example.com" }],
          undo: "not_applicable",
        },
        action,
      ),
    ).rejects.toThrow(/audit queue is full/i);
    expect(action).not.toHaveBeenCalled();
    expect(await pendingTabAuditCount()).toBe(MAX_PENDING_TAB_AUDITS);
  });

  it("publishes the pending count to subscribers", async () => {
    installExtensionStorage();
    const { broker } = fakeBroker();
    broker.status = "disconnected";
    const counts: number[] = [];
    const unsubscribe = subscribePendingTabAuditCount((count) => counts.push(count));
    await performTabAction(
      broker,
      {
        intent: "reload_tab",
        approval: "user_confirmed",
        targets: [{ tab_id: 1, window_id: 1, origin: "https://example.com" }],
        undo: "not_applicable",
      },
      async () => undefined,
    );
    expect(counts[counts.length - 1]).toBe(1);
    unsubscribe();
  });
});

describe("tab audit target sanitization", () => {
  it("keeps only the HTTP(S) origin and drops credentials, paths, queries, and fragments", () => {
    expect(tabAuditOrigin("https://user:pass@example.com:8443/checkout?token=secret#frag")).toBe(
      "https://example.com:8443",
    );
    expect(
      tabAuditTargetFromTab({
        tab_id: 3,
        window_id: 4,
        url: "https://example.com/private?token=secret",
      }),
    ).toEqual({ tab_id: 3, window_id: 4, origin: "https://example.com" });
  });

  it("uses null for browser-internal schemes and rejects invalid tab or window ids", () => {
    expect(tabAuditTarget({ tab_id: 1, window_id: 2, url: "about:blank" }).origin).toBeNull();
    expect(tabAuditTarget({ tab_id: 1, window_id: 2, url: "chrome://settings" }).origin).toBeNull();
    expect(() => tabAuditTarget({ tab_id: 0, window_id: 2 })).toThrow(/tab id/i);
    expect(() => tabAuditTarget({ tab_id: 1, window_id: -1 })).toThrow(/window id/i);
  });
});
