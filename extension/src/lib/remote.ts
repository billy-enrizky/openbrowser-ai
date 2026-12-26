export type RemoteHostState =
  | "unpaired"
  | "pairing"
  | "paired"
  | "disconnected"
  | "connecting"
  | "connected"
  | "degraded"
  | "reconnecting"
  | "revoked"
  | "failed";

export interface RemoteHostRecord {
  host_id: string;
  environment_id: string;
  name: string;
  route_id: string;
  route_url: string;
  tls_pin_sha256?: string | null;
  identity_verified: boolean;
  verified_at_ms?: number | null;
  remote_host_id?: string | null;
  transport_identity: string;
  permission_ceiling: string;
  state: RemoteHostState;
  updated_at_ms: number;
  last_connected_at_ms?: number | null;
  last_error?: string | null;
}

export interface RemoteRouteRecord {
  route_id: string;
  host_id: string;
  route_url: string;
  transport: string;
  state: string;
  created_at_ms: number;
  updated_at_ms: number;
}

export interface PairedDeviceRecord {
  device_id: string;
  host_id: string;
  environment_id: string;
  route_id: string;
  remote_device_id?: string | null;
  client_id: string;
  label: string;
  permission_ceiling: string;
  revoked: boolean;
  peer_revoke_pending: boolean;
  created_at_ms: number;
  last_seen_ms: number;
  verified_at_ms: number;
}

export interface RemoteHostsList {
  remote_opt_in: boolean;
  remote_permission_ceiling?: string;
  hosts: RemoteHostRecord[];
  devices: PairedDeviceRecord[];
  routes: RemoteRouteRecord[];
}

export interface RemoteRevocationResult {
  revoked: boolean;
  revocation: {
    revoked: boolean;
    host_ids: string[];
    device_ids: string[];
    route_ids: string[];
  };
  pending_peer_revocations?: string[];
}

export const REMOTE_PERMISSION_MODES = [
  { id: "supervised", name: "Supervised" },
  { id: "auto-accept-edits", name: "Auto-accept edits" },
  { id: "auto", name: "Auto" },
  { id: "full-access", name: "Full access" },
] as const;

export const REMOTE_CONNECTABLE_STATES: RemoteHostState[] = [
  "paired",
  "disconnected",
  "degraded",
  "reconnecting",
  "failed",
];

export function emptyRemoteHostsList(): RemoteHostsList {
  return { remote_opt_in: false, hosts: [], devices: [], routes: [] };
}

export function activeDevicesForHost(list: RemoteHostsList, hostId: string): PairedDeviceRecord[] {
  return list.devices.filter((device) => device.host_id === hostId && !device.revoked);
}

export function routesForHost(list: RemoteHostsList, hostId: string): RemoteRouteRecord[] {
  return list.routes.filter((route) => route.host_id === hostId);
}

export function pendingRevocations(list: RemoteHostsList): PairedDeviceRecord[] {
  return list.devices.filter((device) => device.revoked && device.peer_revoke_pending);
}

export function remoteHostCanConnect(host: RemoteHostRecord, list: RemoteHostsList): boolean {
  return (
    REMOTE_CONNECTABLE_STATES.includes(host.state) &&
    activeDevicesForHost(list, host.host_id).length > 0
  );
}

export function remoteHostStateTone(state: RemoteHostState): "success" | "warning" | "danger" | "neutral" {
  if (state === "connected") return "success";
  if (state === "revoked" || state === "failed" || state === "degraded") return "danger";
  if (state === "pairing" || state === "connecting" || state === "reconnecting") return "warning";
  return "neutral";
}

export function shortIdentifier(value: string, prefix = 8): string {
  const trimmed = value.trim();
  if (trimmed.length <= prefix + 4) return trimmed;
  return `${trimmed.slice(0, prefix)}...${trimmed.slice(-4)}`;
}

export function isLoopbackRouteUrl(routeUrl: string): boolean {
  try {
    const parsed = new URL(routeUrl);
    const host = parsed.hostname.toLowerCase();
    return host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
  } catch {
    return false;
  }
}

export function validateRemoteRouteInput(routeUrl: string, pin: string): string | null {
  const trimmedUrl = routeUrl.trim();
  if (!trimmedUrl) return "Enter the remote host route URL before starting pairing.";
  let parsed: URL;
  try {
    parsed = new URL(trimmedUrl);
  } catch {
    return "Enter a valid ws:// or wss:// route URL.";
  }
  if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
    return "Route URL must use ws:// or wss://.";
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    return "Route URL must not include credentials, query parameters, or a fragment.";
  }
  const trimmedPin = pin.trim();
  if (parsed.protocol === "wss:") {
    if (!/^[0-9a-fA-F]{64}$/.test(trimmedPin)) {
      return "A wss:// route requires the 64-hex SHA-256 SPKI pin from the remote broker.";
    }
    return null;
  }
  if (trimmedPin) {
    return "A TLS SPKI pin is only valid for wss:// routes.";
  }
  if (!isLoopbackRouteUrl(trimmedUrl)) {
    return "Plaintext ws:// routes are limited to loopback hosts. Use wss:// with an SPKI pin for remote hosts.";
  }
  return null;
}
