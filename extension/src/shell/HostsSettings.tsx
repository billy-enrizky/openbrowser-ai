import { useEffect, useId, useRef, useState } from "react";
import { toast } from "sonner";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";
import { Badge, Button, Input, LoadingState, Select } from "../components/ui";
import {
  activeDevicesForHost,
  emptyRemoteHostsList,
  isLoopbackRouteUrl,
  pendingRevocations,
  remoteHostCanConnect,
  remoteHostStateTone,
  routesForHost,
  REMOTE_PERMISSION_MODES,
  shortIdentifier,
  validateRemoteRouteInput,
  type PairedDeviceRecord,
  type RemoteHostRecord,
  type RemoteHostsList,
  type RemoteRevocationResult,
} from "../lib/remote";

function stateLabel(state: RemoteHostRecord["state"]): string {
  switch (state) {
    case "unpaired":
      return "Unpaired";
    case "pairing":
      return "Pairing";
    case "paired":
      return "Paired";
    case "disconnected":
      return "Disconnected";
    case "connecting":
      return "Connecting";
    case "connected":
      return "Connected";
    case "degraded":
      return "Degraded";
    case "reconnecting":
      return "Reconnecting";
    case "revoked":
      return "Revoked";
    case "failed":
      return "Failed";
    default:
      return state;
  }
}

function RemotePairingCard({
  broker,
  host,
  busy,
  onBusyChange,
  onChanged,
}: {
  broker: BrokerClient;
  host: RemoteHostRecord;
  busy: string | null;
  onBusyChange: (key: string | null) => void;
  onChanged: () => Promise<void>;
}) {
  const inputId = useId();
  const [pairingCode, setPairingCode] = useState("");
  const [label, setLabel] = useState("Browser client");
  const [consent, setConsent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const busyKey = `pair:${host.host_id}`;
  const working = busy === busyKey;
  const [pendingAction, setPendingAction] = useState<"complete" | "cancel" | null>(null);

  const complete = async () => {
    setError(null);
    if (!pairingCode.trim()) {
      setError("Enter the pairing code shown by the remote host.");
      return;
    }
    if (!consent) {
      setError("Explicit consent is required before pairing this device.");
      return;
    }
    setPendingAction("complete");
    onBusyChange(busyKey);
    try {
      await broker.request("remote.pair.complete", {
        host_id: host.host_id,
        label: label.trim() || "Browser client",
        consent: true,
        pairing_code: pairingCode.trim(),
      });
      setPairingCode("");
      toast.success(`Device paired with ${host.name}`);
      onBusyChange(null);
      await onChanged();
    } catch (err) {
      const message = userErrorMessage(err, "Pairing failed");
      setError(message);
      toast.error(message);
      onBusyChange(null);
    } finally {
      setPendingAction(null);
    }
  };

  const cancel = async () => {
    setError(null);
    setPendingAction("cancel");
    onBusyChange(busyKey);
    try {
      await broker.request("remote.host.revoke", { host_id: host.host_id });
      toast.success("Pairing cancelled and the unfinished host record was revoked");
      onBusyChange(null);
      await onChanged();
    } catch (err) {
      const message = userErrorMessage(err, "Could not cancel pairing");
      setError(message);
      toast.error(message);
      onBusyChange(null);
    } finally {
      setPendingAction(null);
    }
  };

  return (
    <div
      className="hosts-card hosts-pairing-card"
      data-testid="remote-pairing-card"
      data-host-id={host.host_id}
    >
      <div className="hosts-card-header">
        <strong>{host.name}</strong>
        <Badge tone="warning">Pairing</Badge>
      </div>
      <div className="hosts-meta">
        <span>{host.route_url}</span>
        <span>Requested ceiling: {host.permission_ceiling}</span>
      </div>
      {host.last_error ? (
        <div className="hosts-inline-error" role="alert">
          Last attempt failed: {host.last_error}
        </div>
      ) : null}
      <div className="hosts-form-grid">
        <label className="hosts-field" htmlFor={`${inputId}-code`}>
          <span>Pairing code</span>
          <Input
            id={`${inputId}-code`}
            data-testid="remote-pairing-code"
            type="password"
            autoComplete="off"
            value={pairingCode}
            onChange={(event) => setPairingCode(event.target.value)}
            placeholder="Paste the code from the remote host"
          />
        </label>
        <label className="hosts-field" htmlFor={`${inputId}-label`}>
          <span>Device label</span>
          <Input
            id={`${inputId}-label`}
            data-testid="remote-pairing-label"
            value={label}
            onChange={(event) => setLabel(event.target.value)}
          />
        </label>
      </div>
      <label className="hosts-checkbox" htmlFor={`${inputId}-consent`}>
        <input
          id={`${inputId}-consent`}
          type="checkbox"
          data-testid="remote-consent-checkbox"
          checked={consent}
          onChange={(event) => setConsent(event.target.checked)}
        />
        <span>
          I consent to pair this device with {host.name}. The remote broker can execute work under the
          intersected permission ceiling and sees requests routed through this host.
        </span>
      </label>
      {error ? (
        <div className="hosts-inline-error" role="alert" data-testid="remote-pairing-error">
          {error}
        </div>
      ) : null}
      <div className="hosts-actions">
        <Button
          variant="primary"
          size="sm"
          loading={pendingAction === "complete"}
          disabled={working}
          data-testid="remote-pair-complete"
          onClick={() => void complete()}
        >
          Complete pairing
        </Button>
        <Button
          variant="secondary"
          size="sm"
          loading={pendingAction === "cancel"}
          disabled={working}
          data-testid="remote-pair-cancel"
          onClick={() => void cancel()}
        >
          Cancel pairing
        </Button>
      </div>
    </div>
  );
}

function DeviceRow({
  device,
  busy,
  confirmDevice,
  setConfirmDevice,
  onRevoke,
}: {
  device: PairedDeviceRecord;
  busy: string | null;
  confirmDevice: string | null;
  setConfirmDevice: (id: string | null) => void;
  onRevoke: (device: PairedDeviceRecord) => Promise<void>;
}) {
  const revoking = busy === `revoke-device:${device.device_id}`;
  const confirming = confirmDevice === device.device_id;
  return (
    <div className="hosts-device-row" data-testid={`remote-device-row-${device.device_id}`}>
      <div className="hosts-device-copy">
        <strong>{device.label}</strong>
        <span className="machine-text" title={device.device_id}>
          {shortIdentifier(device.device_id)}
        </span>
        <span>Ceiling: {device.permission_ceiling}</span>
        <span className="machine-text" title={device.route_id}>
          Route {shortIdentifier(device.route_id)}
        </span>
      </div>
      <div className="hosts-device-status">
        {device.revoked ? <Badge tone="danger">Revoked</Badge> : <Badge tone="success">Active</Badge>}
        {device.peer_revoke_pending ? (
          <span className="hosts-pending-text" data-testid={`remote-device-pending-${device.device_id}`}>
            Revocation delivery pending
          </span>
        ) : null}
      </div>
      {device.revoked ? null : confirming ? (
        <div className="hosts-actions">
          <Button
            variant="danger"
            size="sm"
            loading={revoking}
            disabled={revoking}
            data-testid={`remote-device-revoke-confirm-${device.device_id}`}
            onClick={() => void onRevoke(device)}
          >
            Confirm revoke device
          </Button>
          <Button variant="secondary" size="sm" disabled={revoking} onClick={() => setConfirmDevice(null)}>
            Cancel
          </Button>
        </div>
      ) : (
        <div className="hosts-actions">
          <Button
            variant="danger"
            size="sm"
            disabled={revoking}
            data-testid={`remote-device-revoke-${device.device_id}`}
            onClick={() => setConfirmDevice(device.device_id)}
          >
            Revoke device
          </Button>
        </div>
      )}
    </div>
  );
}

export function HostsSettings({
  broker,
  showOptIn = false,
  compact = false,
  prefs,
  onPatchPreference,
}: {
  broker: BrokerClient;
  showOptIn?: boolean;
  compact?: boolean;
  prefs?: Record<string, unknown>;
  onPatchPreference?: (patch: Record<string, unknown>) => Promise<void> | void;
}) {
  const formId = useId();
  const [list, setList] = useState<RemoteHostsList>(emptyRemoteHostsList);
  const [loaded, setLoaded] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [actionErrors, setActionErrors] = useState<Record<string, string>>({});
  const [name, setName] = useState("");
  const [routeUrl, setRouteUrl] = useState("");
  const [pin, setPin] = useState("");
  const [ceiling, setCeiling] = useState("supervised");
  const [formError, setFormError] = useState<string | null>(null);
  const [confirmHost, setConfirmHost] = useState<string | null>(null);
  const [confirmDevice, setConfirmDevice] = useState<string | null>(null);
  const [routeEditing, setRouteEditing] = useState<string | null>(null);
  const [routeDraft, setRouteDraft] = useState<{ url: string; pin: string }>({ url: "", pin: "" });
  const [pairFormOpen, setPairFormOpen] = useState(!compact);

  const load = async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const res = (await broker.request("remote.hosts.list")) as Partial<RemoteHostsList> | null;
      setList({
        remote_opt_in: Boolean(res?.remote_opt_in),
        remote_permission_ceiling: res?.remote_permission_ceiling,
        hosts: Array.isArray(res?.hosts) ? res.hosts : [],
        devices: Array.isArray(res?.devices) ? res.devices : [],
        routes: Array.isArray(res?.routes) ? res.routes : [],
      });
      setLoaded(true);
    } catch (err) {
      setLoadError(userErrorMessage(err, "Could not load remote hosts"));
    } finally {
      setLoading(false);
    }
  };

  const loadRef = useRef(load);
  loadRef.current = load;

  useEffect(() => {
    if (broker.status === "connected") void loadRef.current();
    else {
      setLoading(false);
      setLoaded(false);
    }
  }, [broker.status]);

  useEffect(() => {
    if (typeof broker.onEvent !== "function") return;
    return broker.onEvent((event) => {
      if (
        event.event === "remote.pairing_started" ||
        event.event === "remote.device_paired" ||
        event.event === "remote.host_connected" ||
        event.event === "remote.host_disconnected" ||
        event.event === "remote.host_revoked" ||
        event.event === "remote.route_updated"
      ) {
        void loadRef.current();
      }
    });
  }, [broker]);

  const setActionError = (key: string, message: string | null) => {
    setActionErrors((prev) => {
      const next = { ...prev };
      if (message) next[key] = message;
      else delete next[key];
      return next;
    });
  };

  const optIn = prefs && typeof prefs.remote_opt_in === "boolean" ? prefs.remote_opt_in : list.remote_opt_in;
  const serverCeiling =
    prefs && typeof prefs.remote_permission_ceiling === "string"
      ? prefs.remote_permission_ceiling
      : (list.remote_permission_ceiling ?? "supervised");
  const pending = pendingRevocations(list);
  const pairingHosts = list.hosts.filter((host) => host.state === "pairing");

  const patchPreference = async (patch: Record<string, unknown>) => {
    if (!onPatchPreference) return;
    setBusy("prefs");
    try {
      await onPatchPreference(patch);
      await load();
    } finally {
      setBusy(null);
    }
  };

  const startPairing = async () => {
    setFormError(null);
    const trimmedUrl = routeUrl.trim();
    if (!trimmedUrl) {
      setFormError("Enter the remote host route URL before starting pairing.");
      return;
    }
    if (!optIn && !isLoopbackRouteUrl(trimmedUrl)) {
      setFormError("Enable remote opt-in before pairing a non-loopback host.");
      return;
    }
    const routeError = validateRemoteRouteInput(trimmedUrl, pin);
    if (routeError) {
      setFormError(routeError);
      return;
    }
    setBusy("pair-start");
    try {
      await broker.request("remote.pair.start", {
        name: name.trim() || "Remote host",
        route_url: trimmedUrl,
        tls_pin_sha256: pin.trim().toLowerCase() || undefined,
        permission_ceiling: ceiling,
      });
      setName("");
      setRouteUrl("");
      setPin("");
      toast.success("Pairing started. Enter the pairing code from the remote host to finish.");
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Remote pairing refused");
      setFormError(message);
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const connectHost = async (host: RemoteHostRecord) => {
    setActionError(host.host_id, null);
    const device = activeDevicesForHost(list, host.host_id)[0];
    if (!device) {
      setActionError(host.host_id, "No active paired device is bound to this host. Pair a device again.");
      return;
    }
    const key = `connect:${host.host_id}`;
    setBusy(key);
    try {
      const res = await broker.request("remote.host.connect", {
        host_id: host.host_id,
        device_id: device.device_id,
        permission_mode: host.permission_ceiling,
      });
      toast.success(`Connected to ${host.name} as ${res?.effective_permission_mode ?? host.permission_ceiling}`);
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Remote connect failed");
      setActionError(host.host_id, message);
      toast.error(message);
      await load();
    } finally {
      setBusy(null);
    }
  };

  const disconnectHost = async (host: RemoteHostRecord) => {
    setActionError(host.host_id, null);
    const key = `disconnect:${host.host_id}`;
    setBusy(key);
    try {
      await broker.request("remote.host.disconnect", { host_id: host.host_id });
      toast.success(`Disconnected from ${host.name}`);
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Remote disconnect failed");
      setActionError(host.host_id, message);
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const revokeHost = async (host: RemoteHostRecord) => {
    setActionError(host.host_id, null);
    const key = `revoke-host:${host.host_id}`;
    setBusy(key);
    try {
      const res = (await broker.request("remote.host.revoke", { host_id: host.host_id })) as RemoteRevocationResult;
      setConfirmHost(null);
      const remaining = res?.pending_peer_revocations?.length ?? 0;
      if (remaining > 0) {
        toast.success(`Host revoked locally. ${remaining} remote peer revocation is pending delivery.`);
      } else {
        toast.success("Host revoked. Bound devices and routes were revoked.");
      }
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Host revoke failed");
      setActionError(host.host_id, message);
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const revokeDevice = async (device: PairedDeviceRecord) => {
    setActionError(device.device_id, null);
    const key = `revoke-device:${device.device_id}`;
    setBusy(key);
    try {
      const res = (await broker.request("remote.host.revoke", { device_id: device.device_id })) as RemoteRevocationResult;
      setConfirmDevice(null);
      const remaining = res?.pending_peer_revocations?.length ?? 0;
      if (remaining > 0) {
        toast.success(`Device revoked locally. ${remaining} remote peer revocation is pending delivery.`);
      } else {
        toast.success("Device revoked and the remote peer was notified.");
      }
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Device revoke failed");
      setActionError(device.device_id, message);
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  const retryPendingRevocations = async () => {
    setBusy("retry-revocations");
    let remaining = 0;
    try {
      for (const device of pending) {
        try {
          const res = (await broker.request("remote.host.revoke", { device_id: device.device_id })) as RemoteRevocationResult;
          remaining = res?.pending_peer_revocations?.length ?? 0;
        } catch {
          remaining += 1;
        }
      }
      await load();
      if (remaining === 0) toast.success("Pending remote revocations delivered");
      else toast.error(`${remaining} remote peer revocation(s) are still pending delivery`);
    } finally {
      setBusy(null);
    }
  };

  const beginRouteEdit = (host: RemoteHostRecord) => {
    setActionError(host.host_id, null);
    setRouteEditing(host.host_id);
    setRouteDraft({ url: host.route_url, pin: host.tls_pin_sha256 ?? "" });
  };

  const applyRoute = async (host: RemoteHostRecord) => {
    setActionError(host.host_id, null);
    const nextUrl = routeDraft.url.trim();
    if (!nextUrl) {
      setActionError(host.host_id, "Enter a route URL before applying the change.");
      return;
    }
    const routeError = validateRemoteRouteInput(nextUrl, routeDraft.pin);
    if (routeError) {
      setActionError(host.host_id, routeError);
      return;
    }
    const key = `route:${host.host_id}`;
    setBusy(key);
    try {
      await broker.request("remote.route.set", {
        host_id: host.host_id,
        route_url: nextUrl,
        tls_pin_sha256: routeDraft.pin.trim().toLowerCase() || undefined,
      });
      setRouteEditing(null);
      toast.success("Route updated. Host verification was cleared and the active link was closed.");
      await load();
    } catch (err) {
      const message = userErrorMessage(err, "Route change refused");
      setActionError(host.host_id, message);
      toast.error(message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className={`hosts-settings${compact ? " hosts-settings-compact" : ""}`}>
      <p className="hosts-transport-notice" data-testid="remote-transport-notice">
        Every wss:// route requires a 64-hex SHA-256 SPKI pin checked against the broker certificate
        during each TLS handshake, in addition to mutual HMAC challenge proof. Plaintext ws:// remains
        limited to loopback routes. Changing a route or pin clears host verification and requires a
        fresh pinned TLS and mutual authentication handshake before routed work resumes.
      </p>

      {showOptIn ? (
        <div className="hosts-optin">
          <label className="hosts-checkbox" htmlFor={`${formId}-optin`}>
            <input
              id={`${formId}-optin`}
              type="checkbox"
              data-testid="remote-opt-in-toggle"
              checked={Boolean(optIn)}
              disabled={busy === "prefs"}
              onChange={(event) => void patchPreference({ remote_opt_in: event.target.checked })}
            />
            <span>
              Enable remote host pairings. Off by default. Non-loopback routes require wss:// with a
              64-hex SPKI pin and never fall back to loopback when they fail.
            </span>
          </label>
          <label className="hosts-field" htmlFor={`${formId}-server-ceiling`}>
            <span>Server remote permission ceiling</span>
            <Select
              id={`${formId}-server-ceiling`}
              data-testid="remote-ceiling-select"
              value={serverCeiling}
              disabled={busy === "prefs"}
              onChange={(event) => void patchPreference({ remote_permission_ceiling: event.target.value })}
            >
              {REMOTE_PERMISSION_MODES.map((mode) => (
                <option key={mode.id} value={mode.id}>
                  {mode.name}
                </option>
              ))}
            </Select>
          </label>
          {busy === "prefs" ? (
            <LoadingState className="hosts-prefs-loading" data-testid="remote-prefs-saving">
              Saving remote host settings...
            </LoadingState>
          ) : null}
        </div>
      ) : null}

      {loadError && loaded ? (
        <div className="hosts-inline-error" role="alert" data-testid="remote-hosts-inline-error">
          {loadError}{" "}
          <Button variant="secondary" size="sm" loading={loading} onClick={() => void load()}>
            Retry
          </Button>
        </div>
      ) : null}

      {pending.length > 0 ? (
        <div className="hosts-pending" role="status" data-testid="remote-pending-revocations">
          <span>
            Offline peer revocations pending for {pending.length} device(s):{" "}
            {pending.map((device) => shortIdentifier(device.device_id)).join(", ")}.
          </span>
          <Button
            variant="secondary"
            size="sm"
            loading={busy === "retry-revocations"}
            disabled={busy === "retry-revocations"}
            data-testid="remote-retry-revocations"
            onClick={() => void retryPendingRevocations()}
          >
            Retry revocation delivery
          </Button>
        </div>
      ) : null}

      {compact ? (
        <div className="hosts-actions">
          <Button
            variant="secondary"
            size="sm"
            data-testid="remote-pair-form-toggle"
            aria-expanded={pairFormOpen}
            onClick={() => setPairFormOpen((open) => !open)}
          >
            {pairFormOpen ? "Hide pairing form" : "Pair remote host"}
          </Button>
        </div>
      ) : null}

      {pairFormOpen ? (
        <div className="hosts-pair-form">
          <div className="hosts-form-grid">
            <label className="hosts-field" htmlFor={`${formId}-name`}>
              <span>Host label</span>
              <Input
                id={`${formId}-name`}
                data-testid="remote-name-input"
                placeholder="GPU workstation"
                value={name}
                onChange={(event) => setName(event.target.value)}
              />
            </label>
            <label className="hosts-field" htmlFor={`${formId}-route`}>
              <span>Route URL</span>
              <Input
                id={`${formId}-route`}
                data-testid="remote-route-input"
                placeholder="wss://host.example.com:8765 or ws://127.0.0.1:8765"
                value={routeUrl}
                onChange={(event) => setRouteUrl(event.target.value)}
              />
            </label>
            <label className="hosts-field" htmlFor={`${formId}-pin`}>
              <span>TLS SPKI pin (required for wss://)</span>
              <Input
                id={`${formId}-pin`}
                data-testid="remote-pin-input"
                placeholder="64-hex SHA-256 SPKI pin"
                value={pin}
                onChange={(event) => setPin(event.target.value)}
              />
            </label>
            <label className="hosts-field" htmlFor={`${formId}-ceiling`}>
              <span>Requested permission ceiling</span>
              <Select
                id={`${formId}-ceiling`}
                data-testid="remote-ceiling-input"
                value={ceiling}
                onChange={(event) => setCeiling(event.target.value)}
              >
                {REMOTE_PERMISSION_MODES.map((mode) => (
                  <option key={mode.id} value={mode.id}>
                    {mode.name}
                  </option>
                ))}
              </Select>
            </label>
          </div>
          {formError ? (
            <div className="hosts-inline-error" role="alert" data-testid="remote-pair-form-error">
              {formError}
            </div>
          ) : null}
          <div className="hosts-actions">
            <Button
              variant="primary"
              size="sm"
              loading={busy === "pair-start"}
              disabled={busy === "pair-start"}
              data-testid="remote-pair-start"
              onClick={() => void startPairing()}
            >
              Start pairing
            </Button>
          </div>
        </div>
      ) : null}

      {loading && !loaded ? (
        <LoadingState className="hosts-state" data-testid="remote-hosts-loading">Loading remote hosts...</LoadingState>
      ) : null}

      {loadError && !loaded ? (
        <div className="hosts-inline-error" role="alert" data-testid="remote-hosts-error">
          {loadError}{" "}
          <Button variant="secondary" size="sm" loading={loading} data-testid="remote-hosts-retry" onClick={() => void load()}>
            Retry
          </Button>
        </div>
      ) : null}

      {loaded ? (
        <>
          {pairingHosts.map((host) => (
            <RemotePairingCard
              key={host.host_id}
              broker={broker}
              host={host}
              busy={busy}
              onBusyChange={setBusy}
              onChanged={load}
            />
          ))}

          <div className="hosts-section">
            <h3 className="hosts-section-title">
              Paired hosts ({list.hosts.length})
              {loading ? <span className="spinner" role="status" aria-label="Refreshing remote hosts" /> : null}
            </h3>
            {list.hosts.length === 0 ? (
              <div className="hosts-empty" data-testid="remote-hosts-empty">
                No remote hosts yet. {optIn ? "Start pairing to add one." : "Remote pairings are disabled until opt-in is enabled."}
              </div>
            ) : null}
            {list.hosts.map((host) => {
              const devices = list.devices.filter((device) => device.host_id === host.host_id);
              const routes = routesForHost(list, host.host_id);
              const route = routes.find((item) => item.route_id === host.route_id) ?? routes[routes.length - 1];
              const connecting = busy === `connect:${host.host_id}`;
              const disconnecting = busy === `disconnect:${host.host_id}`;
              const revoking = busy === `revoke-host:${host.host_id}`;
              const editingRoute = routeEditing === host.host_id;
              const canConnect = remoteHostCanConnect(host, list);
              const hostError = actionErrors[host.host_id];
              const confirmRevoke = confirmHost === host.host_id;
              return (
                <div
                  key={host.host_id}
                  className={`hosts-card hosts-host-card hosts-state-${host.state}`}
                  data-testid={`remote-host-card-${host.host_id}`}
                >
                  <div className="hosts-card-header">
                    <strong>{host.name}</strong>
                    <span className="hosts-badges">
                      <span
                        className={`badge badge-${remoteHostStateTone(host.state)}`}
                        data-testid={`remote-host-state-${host.host_id}`}
                      >
                        {stateLabel(host.state)}
                      </span>
                      <span
                        className={`badge ${host.identity_verified ? "badge-success" : "badge-warning"}`}
                        data-testid={`remote-host-verified-${host.host_id}`}
                      >
                        {host.identity_verified ? "Identity verified" : "Verification required"}
                      </span>
                    </span>
                  </div>
                  <div className="hosts-meta">
                    <span>{host.route_url}</span>
                    <span>{route ? `${route.transport} route: ${route.state}` : "No route record"}</span>
                    {host.tls_pin_sha256 ? (
                      <span
                        className="machine-text"
                        data-testid={`remote-host-pin-${host.host_id}`}
                        title={host.tls_pin_sha256}
                      >
                        SPKI pin {shortIdentifier(host.tls_pin_sha256, 12)}
                      </span>
                    ) : null}
                    <span data-testid={`remote-host-ceiling-${host.host_id}`}>
                      Effective permission ceiling: {host.permission_ceiling}
                    </span>
                    <span className="machine-text" title={host.environment_id}>
                      Environment {shortIdentifier(host.environment_id)}
                    </span>
                    {host.remote_host_id ? (
                      <span className="machine-text" title={host.remote_host_id}>
                        Remote host {shortIdentifier(host.remote_host_id)}
                      </span>
                    ) : null}
                  </div>
                  {host.last_error ? (
                    <div className="hosts-inline-error" role="alert" data-testid={`remote-host-error-${host.host_id}`}>
                      {host.last_error}
                    </div>
                  ) : null}
                  {hostError ? (
                    <div className="hosts-inline-error" role="alert">
                      {hostError}
                    </div>
                  ) : null}
                  <div className="hosts-actions">
                    {host.state === "connected" ? (
                      <Button
                        variant="secondary"
                        size="sm"
                        loading={disconnecting}
                        disabled={Boolean(busy)}
                        data-testid={`remote-host-disconnect-${host.host_id}`}
                        onClick={() => void disconnectHost(host)}
                      >
                        Disconnect
                      </Button>
                    ) : (
                      <Button
                        variant="primary"
                        size="sm"
                        loading={connecting}
                        disabled={!canConnect || Boolean(busy)}
                        data-testid={`remote-host-connect-${host.host_id}`}
                        title={
                          canConnect
                            ? undefined
                            : host.state === "revoked"
                              ? "Revoked hosts cannot reconnect."
                              : "A paired, non-revoked device and a connectable host state are required."
                        }
                        onClick={() => void connectHost(host)}
                      >
                        Connect
                      </Button>
                    )}
                    {host.state !== "revoked" && host.state !== "pairing" && host.state !== "unpaired" ? (
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={Boolean(busy)}
                        data-testid={`remote-host-route-toggle-${host.host_id}`}
                        onClick={() => (editingRoute ? setRouteEditing(null) : beginRouteEdit(host))}
                      >
                        {editingRoute ? "Close route editor" : "Change route"}
                      </Button>
                    ) : null}
                    {host.state === "revoked" ? (
                      <span className="hosts-revoked-note">Revoked hosts and devices cannot reconnect.</span>
                    ) : confirmRevoke ? (
                      <>
                        <Button
                          variant="danger"
                          size="sm"
                          loading={revoking}
                          disabled={Boolean(busy)}
                          data-testid={`remote-host-revoke-confirm-${host.host_id}`}
                          onClick={() => void revokeHost(host)}
                        >
                          Confirm revoke host
                        </Button>
                        <Button variant="secondary" size="sm" disabled={revoking} onClick={() => setConfirmHost(null)}>
                          Cancel
                        </Button>
                      </>
                    ) : (
                      <Button
                        variant="danger"
                        size="sm"
                        disabled={Boolean(busy)}
                        data-testid={`remote-host-revoke-${host.host_id}`}
                        onClick={() => setConfirmHost(host.host_id)}
                      >
                        Revoke host
                      </Button>
                    )}
                  </div>

                  {editingRoute ? (
                    <div className="hosts-route-editor">
                      <div className="hosts-route-warning" role="note" data-testid={`remote-host-route-warning-${host.host_id}`}>
                        Changing the route or pin closes the active link, clears the verified host
                        identity, and requires a fresh pinned TLS and mutual authentication handshake
                        before work resumes.
                      </div>
                      <div className="hosts-form-grid">
                        <label className="hosts-field" htmlFor={`${formId}-route-${host.host_id}`}>
                          <span>New route URL</span>
                          <Input
                            id={`${formId}-route-${host.host_id}`}
                            data-testid={`remote-host-route-input-${host.host_id}`}
                            value={routeDraft.url}
                            onChange={(event) => setRouteDraft((draft) => ({ ...draft, url: event.target.value }))}
                          />
                        </label>
                        <label className="hosts-field" htmlFor={`${formId}-pin-${host.host_id}`}>
                          <span>TLS SPKI pin (required for wss://)</span>
                          <Input
                            id={`${formId}-pin-${host.host_id}`}
                            data-testid={`remote-host-pin-input-${host.host_id}`}
                            placeholder="64-hex SHA-256 SPKI pin"
                            value={routeDraft.pin}
                            onChange={(event) => setRouteDraft((draft) => ({ ...draft, pin: event.target.value }))}
                          />
                        </label>
                      </div>
                      <div className="hosts-actions">
                        <Button
                          variant="primary"
                          size="sm"
                          loading={busy === `route:${host.host_id}`}
                          disabled={Boolean(busy)}
                          data-testid={`remote-host-route-apply-${host.host_id}`}
                          onClick={() => void applyRoute(host)}
                        >
                          Apply route change
                        </Button>
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={Boolean(busy)}
                          onClick={() => setRouteEditing(null)}
                        >
                          Cancel
                        </Button>
                      </div>
                    </div>
                  ) : null}

                  <div className="hosts-devices">
                    <div className="hosts-devices-title">
                      Devices bound to this host ({devices.length})
                    </div>
                    {devices.length === 0 ? (
                      <div className="hosts-empty">No paired devices. Complete pairing to bind one.</div>
                    ) : (
                      devices.map((device) => (
                        <DeviceRow
                          key={device.device_id}
                          device={device}
                          busy={busy}
                          confirmDevice={confirmDevice}
                          setConfirmDevice={setConfirmDevice}
                          onRevoke={revokeDevice}
                        />
                      ))
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </>
      ) : null}
    </div>
  );
}
