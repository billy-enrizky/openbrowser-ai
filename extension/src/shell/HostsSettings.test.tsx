import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { PairedDeviceRecord, RemoteHostRecord, RemoteRouteRecord } from "../lib/remote";
import { HostsSettings } from "./HostsSettings";

function setNativeValue(el: HTMLInputElement | HTMLSelectElement, value: string) {
  const proto = el instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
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

function host(overrides: Partial<RemoteHostRecord> = {}): RemoteHostRecord {
  return {
    host_id: "host-1",
    environment_id: "env-1",
    name: "GPU workstation",
    route_id: "route-1",
    route_url: "ws://127.0.0.1:8865",
    tls_pin_sha256: null,
    identity_verified: true,
    verified_at_ms: 10,
    remote_host_id: "remote-host-1",
    transport_identity: "loopback-mutual-hmac",
    permission_ceiling: "supervised",
    state: "connected",
    updated_at_ms: 20,
    last_connected_at_ms: 15,
    last_error: null,
    ...overrides,
  };
}

function device(overrides: Partial<PairedDeviceRecord> = {}): PairedDeviceRecord {
  return {
    device_id: "device-1",
    host_id: "host-1",
    environment_id: "env-1",
    route_id: "route-1",
    remote_device_id: "remote-device-1",
    client_id: "client-1",
    label: "Browser client",
    permission_ceiling: "supervised",
    revoked: false,
    peer_revoke_pending: false,
    created_at_ms: 5,
    last_seen_ms: 10,
    verified_at_ms: 10,
    ...overrides,
  };
}

function route(overrides: Partial<RemoteRouteRecord> = {}): RemoteRouteRecord {
  return {
    route_id: "route-1",
    host_id: "host-1",
    route_url: "ws://127.0.0.1:8865",
    transport: "loopback",
    state: "connected",
    created_at_ms: 1,
    updated_at_ms: 2,
    ...overrides,
  };
}

async function click(root: ParentNode, selector: string) {
  const element = root.querySelector(selector) as HTMLElement | null;
  if (!element) throw new Error(`Missing element: ${selector}`);
  await act(async () => {
    element.click();
    await Promise.resolve();
  });
}

describe("HostsSettings remote host lifecycle UI", () => {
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

  it("shows honest transport scope, opt-in default off, and persists ceiling preferences", async () => {
    const onPatchPreference = vi.fn(async () => undefined);
    const broker = makeMockBroker(async (method) => {
      if (method === "remote.hosts.list") {
        return { remote_opt_in: false, remote_permission_ceiling: "supervised", hosts: [], devices: [], routes: [] };
      }
      return {};
    });

    await act(async () => {
      root.render(
        <HostsSettings
          broker={broker}
          showOptIn
          prefs={{ remote_opt_in: false, remote_permission_ceiling: "supervised" }}
          onPatchPreference={onPatchPreference}
        />,
      );
    });
    await settle();

    expect(container.querySelector("[data-testid=remote-transport-notice]")?.textContent).toContain(
      "requires a 64-hex SHA-256 SPKI pin",
    );
    const toggle = container.querySelector("[data-testid=remote-opt-in-toggle]") as HTMLInputElement;
    expect(toggle.checked).toBe(false);
    await act(async () => {
      toggle.click();
    });
    expect(onPatchPreference).toHaveBeenCalledWith({ remote_opt_in: true });

    const ceiling = container.querySelector("[data-testid=remote-ceiling-select]") as HTMLSelectElement;
    await act(async () => {
      setNativeValue(ceiling, "full-access");
    });
    expect(onPatchPreference).toHaveBeenCalledWith({ remote_permission_ceiling: "full-access" });
    expect(container.querySelector("[data-testid=remote-hosts-empty]")?.textContent).toContain("disabled until opt-in");
  });

  it("enforces the required SPKI pin for wss routes and normalizes uppercase input", async () => {
    const upperPin = "ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789";
    const broker = makeMockBroker(async (method, params) => {
      if (method === "remote.hosts.list") {
        return { remote_opt_in: true, remote_permission_ceiling: "supervised", hosts: [], devices: [], routes: [] };
      }
      if (method === "remote.pair.start") {
        return {
          host: host({ state: "pairing", identity_verified: false, route_url: String(params?.route_url), tls_pin_sha256: String(params?.tls_pin_sha256) }),
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<HostsSettings broker={broker} showOptIn prefs={{ remote_opt_in: true }} />);
    });
    await settle();

    const routeInput = container.querySelector("[data-testid=remote-route-input]") as HTMLInputElement;
    const pinInput = container.querySelector("[data-testid=remote-pin-input]") as HTMLInputElement;

    await act(async () => {
      setNativeValue(routeInput, "wss://example.com:8765");
      setNativeValue(pinInput, "");
    });
    await click(container, "[data-testid=remote-pair-start]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pair-form-error]")?.textContent).toContain(
      "requires the 64-hex SHA-256 SPKI pin",
    );
    expect(broker.request).not.toHaveBeenCalledWith("remote.pair.start", expect.anything());

    await act(async () => {
      setNativeValue(routeInput, "ws://127.0.0.1:8765");
      setNativeValue(pinInput, upperPin);
    });
    await click(container, "[data-testid=remote-pair-start]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pair-form-error]")?.textContent).toContain(
      "only valid for wss:// routes",
    );
    expect(broker.request).not.toHaveBeenCalledWith("remote.pair.start", expect.anything());

    await act(async () => {
      setNativeValue(routeInput, "ws://remote.example.com:8765");
      setNativeValue(pinInput, "");
    });
    await click(container, "[data-testid=remote-pair-start]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pair-form-error]")?.textContent).toContain(
      "limited to loopback hosts",
    );

    await act(async () => {
      setNativeValue(routeInput, "wss://example.com:8765");
      setNativeValue(pinInput, upperPin);
    });
    await click(container, "[data-testid=remote-pair-start]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.pair.start", {
      name: "Remote host",
      route_url: "wss://example.com:8765",
      tls_pin_sha256: upperPin.toLowerCase(),
      permission_ceiling: "supervised",
    });
  });

  it("validates pairing input, enforces consent, pairs, connects, and disconnects", async () => {
    let hosts: RemoteHostRecord[] = [];
    let devices: PairedDeviceRecord[] = [];
    let routes: RemoteRouteRecord[] = [];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "remote.hosts.list") {
        return { remote_opt_in: false, remote_permission_ceiling: "supervised", hosts, devices, routes };
      }
      if (method === "remote.pair.start") {
        hosts = [host({ state: "pairing", identity_verified: false, route_url: String(params?.route_url), permission_ceiling: String(params?.permission_ceiling) })];
        routes = [route({ state: "pending", route_url: String(params?.route_url) })];
        return { host: hosts[0] };
      }
      if (method === "remote.pair.complete") {
        hosts = [host({ state: "disconnected", identity_verified: true, permission_ceiling: "auto" })];
        devices = [device({ permission_ceiling: "auto" })];
        routes = [route({ state: "ready" })];
        return { device: devices[0] };
      }
      if (method === "remote.host.connect") {
        hosts = [host({ state: "connected", identity_verified: true, permission_ceiling: "supervised" })];
        routes = [route({ state: "connected" })];
        return { effective_permission_mode: "supervised" };
      }
      if (method === "remote.host.disconnect") {
        hosts = [host({ state: "disconnected", identity_verified: true })];
        routes = [route({ state: "disconnected" })];
        return { disconnected: true };
      }
      return {};
    });

    await act(async () => {
      root.render(<HostsSettings broker={broker} showOptIn prefs={{ remote_opt_in: false }} />);
    });
    await settle();

    await click(container, "[data-testid=remote-pair-start]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pair-form-error]")?.textContent).toContain("Enter the remote host route URL");

    const routeInput = container.querySelector("[data-testid=remote-route-input]") as HTMLInputElement;
    await act(async () => {
      setNativeValue(routeInput, "wss://example.com:8765");
    });
    await click(container, "[data-testid=remote-pair-start]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pair-form-error]")?.textContent).toContain("Enable remote opt-in");

    await act(async () => {
      setNativeValue(routeInput, "ws://127.0.0.1:8865");
      setNativeValue(container.querySelector("[data-testid=remote-name-input]") as HTMLInputElement, "GPU workstation");
      setNativeValue(container.querySelector("[data-testid=remote-ceiling-input]") as HTMLSelectElement, "auto");
    });
    await click(container, "[data-testid=remote-pair-start]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.pair.start", {
      name: "GPU workstation",
      route_url: "ws://127.0.0.1:8865",
      tls_pin_sha256: undefined,
      permission_ceiling: "auto",
    });

    await click(container, "[data-testid=remote-pair-complete]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pairing-error]")?.textContent).toContain("Enter the pairing code");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=remote-pairing-code]") as HTMLInputElement, "pair-code-123");
    });
    await click(container, "[data-testid=remote-pair-complete]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pairing-error]")?.textContent).toContain("Explicit consent is required");
    expect(broker.request).not.toHaveBeenCalledWith("remote.pair.complete", expect.anything());

    const consent = container.querySelector("[data-testid=remote-consent-checkbox]") as HTMLInputElement;
    await act(async () => {
      consent.click();
    });
    await click(container, "[data-testid=remote-pair-complete]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.pair.complete", {
      host_id: "host-1",
      label: "Browser client",
      consent: true,
      pairing_code: "pair-code-123",
    });
    expect(container.querySelector("[data-testid=remote-host-state-host-1]")?.textContent).toContain("Disconnected");

    await click(container, "[data-testid=remote-host-connect-host-1]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.host.connect", {
      host_id: "host-1",
      device_id: "device-1",
      permission_mode: "auto",
    });
    expect(container.querySelector("[data-testid=remote-host-state-host-1]")?.textContent).toContain("Connected");

    await click(container, "[data-testid=remote-host-disconnect-host-1]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.host.disconnect", { host_id: "host-1" });
    expect(container.querySelector("[data-testid=remote-host-state-host-1]")?.textContent).toContain("Disconnected");
  });

  it("requires fresh verification after a route change and revokes a host with its devices", async () => {
    let hosts = [host()];
    let devices = [device()];
    let routes = [route()];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "remote.hosts.list") {
        return { remote_opt_in: false, remote_permission_ceiling: "supervised", hosts, devices, routes };
      }
      if (method === "remote.route.set") {
        hosts = [host({ route_url: String(params?.route_url), identity_verified: false, state: "disconnected" })];
        routes = [route({ route_url: String(params?.route_url), state: "disconnected" })];
        return { host: hosts[0] };
      }
      if (method === "remote.host.revoke") {
        hosts = [host({ state: "revoked", identity_verified: false })];
        devices = [device({ revoked: true, peer_revoke_pending: false })];
        routes = [route({ state: "revoked" })];
        return { revoked: true, revocation: { revoked: true, host_ids: ["host-1"], device_ids: ["device-1"], route_ids: ["route-1"] }, pending_peer_revocations: [] };
      }
      return {};
    });

    await act(async () => {
      root.render(<HostsSettings broker={broker} />);
    });
    await settle();

    await click(container, "[data-testid=remote-host-route-toggle-host-1]");
    await settle();
    expect(container.querySelector("[data-testid=remote-host-route-warning-host-1]")?.textContent).toContain("clears the verified host identity");
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=remote-host-route-input-host-1]") as HTMLInputElement, "wss://example.com:8765");
    });
    await click(container, "[data-testid=remote-host-route-apply-host-1]");
    await settle();
    expect(container.textContent).toContain("requires the 64-hex SHA-256 SPKI pin");
    expect(broker.request).not.toHaveBeenCalledWith("remote.route.set", expect.anything());
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=remote-host-route-input-host-1]") as HTMLInputElement, "ws://127.0.0.1:8866");
    });
    await click(container, "[data-testid=remote-host-route-apply-host-1]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.route.set", {
      host_id: "host-1",
      route_url: "ws://127.0.0.1:8866",
      tls_pin_sha256: undefined,
    });
    expect(container.querySelector("[data-testid=remote-host-verified-host-1]")?.textContent).toContain("Verification required");

    await click(container, "[data-testid=remote-host-revoke-host-1]");
    await settle();
    await click(container, "[data-testid=remote-host-revoke-confirm-host-1]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.host.revoke", { host_id: "host-1" });
    expect(container.querySelector("[data-testid=remote-host-state-host-1]")?.textContent).toContain("Revoked");
    const connect = container.querySelector("[data-testid=remote-host-connect-host-1]") as HTMLButtonElement;
    expect(connect.disabled).toBe(true);
    expect(container.textContent).toContain("Revoked hosts and devices cannot reconnect");
  });

  it("retries pending revocation delivery and clears the pending state", async () => {
    let hosts = [host({ state: "revoked", identity_verified: false })];
    let devices = [device({ revoked: true, peer_revoke_pending: true })];
    const broker = makeMockBroker(async (method) => {
      if (method === "remote.hosts.list") {
        return { remote_opt_in: false, remote_permission_ceiling: "supervised", hosts, devices, routes: [route({ state: "revoked" })] };
      }
      if (method === "remote.host.revoke") {
        devices = [device({ revoked: true, peer_revoke_pending: false })];
        return { revoked: true, revocation: { revoked: true, host_ids: [], device_ids: ["device-1"], route_ids: [] }, pending_peer_revocations: [] };
      }
      return {};
    });

    await act(async () => {
      root.render(<HostsSettings broker={broker} />);
    });
    await settle();

    expect(container.querySelector("[data-testid=remote-pending-revocations]")?.textContent).toContain("Offline peer revocations pending");
    await click(container, "[data-testid=remote-retry-revocations]");
    await settle();
    expect(broker.request).toHaveBeenCalledWith("remote.host.revoke", { device_id: "device-1" });
    expect(container.querySelector("[data-testid=remote-pending-revocations]")).toBeNull();
  });

  it("surfaces a load error, retries, and supports compact pair-form disclosure", async () => {
    let calls = 0;
    const broker = makeMockBroker(async (method) => {
      if (method === "remote.hosts.list") {
        calls += 1;
        if (calls === 1) throw new Error("Broker connection reset");
        return { remote_opt_in: false, hosts: [], devices: [], routes: [] };
      }
      return {};
    });

    await act(async () => {
      root.render(<HostsSettings broker={broker} compact />);
    });
    await settle();
    expect(container.querySelector("[data-testid=remote-hosts-error]")?.textContent).toContain("Broker connection reset");
    expect(container.querySelector("[data-testid=remote-pair-start]")).toBeNull();

    await click(container, "[data-testid=remote-pair-form-toggle]");
    await settle();
    expect(container.querySelector("[data-testid=remote-pair-start]")).not.toBeNull();

    await click(container, "[data-testid=remote-hosts-retry]");
    await settle();
    expect(container.querySelector("[data-testid=remote-hosts-empty]")?.textContent).toContain("No remote hosts yet");
  });
  it("shows the spinner on the pairing action that is pending, not its sibling", async () => {
    let release: () => void = () => undefined;
    const pending = new Promise<Record<string, unknown>>((resolve) => {
      release = () => resolve({ revoked: true });
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "remote.hosts.list") {
        return {
          remote_opt_in: true,
          remote_permission_ceiling: "supervised",
          hosts: [host({ state: "pairing", identity_verified: false })],
          devices: [],
          routes: [route({ state: "pending" })],
        };
      }
      if (method === "remote.host.revoke") return pending;
      return {};
    });
    await act(async () => {
      root.render(<HostsSettings broker={broker} showOptIn prefs={{ remote_opt_in: true }} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=remote-pairing-card]")).not.toBeNull();
    await click(container, "[data-testid=remote-pair-cancel]");
    const cancelButton = container.querySelector("[data-testid=remote-pair-cancel]") as HTMLButtonElement;
    const completeButton = container.querySelector("[data-testid=remote-pair-complete]") as HTMLButtonElement;
    expect(cancelButton).not.toBeNull();
    expect(cancelButton.disabled).toBe(true);
    expect(cancelButton.querySelector(".spinner")).not.toBeNull();
    expect(completeButton.querySelector(".spinner")).toBeNull();
    expect(completeButton.disabled).toBe(true);

    await act(async () => {
      release();
      await pending;
      await new Promise((resolve) => setTimeout(resolve, 15));
    });
    expect(broker.request).toHaveBeenCalledWith("remote.host.revoke", { host_id: "host-1" });
  });

});
