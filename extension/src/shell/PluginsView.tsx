import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Badge, Button, LoadingState } from "../components/ui";
import { saveBlob } from "../lib/download";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";

const PLUGIN_CAPABILITIES = [
  { value: "read_project_files", label: "Read project files" },
  { value: "list_links", label: "List links" },
  { value: "emit_notification", label: "Emit notifications" },
  { value: "register_command", label: "Register commands" },
  { value: "format_diff", label: "Format diffs" },
] as const;
const ALLOWED_CAPABILITY_VALUES = new Set<string>(PLUGIN_CAPABILITIES.map((item) => item.value));
const MAX_MANIFEST_FILE_BYTES = 64 * 1024;
const JARGON_PATTERN = /\b(?:broker|pty|rpc|cdp)\b/i;

interface PluginRecord {
  plugin_id: string;
  name: string;
  version: string;
  pinned_sha256: string;
  capabilities: string[];
  remote_code_url?: string | null;
  state: string;
  worker_capabilities_active: boolean;
}

interface PluginReceipt {
  schema?: number;
  receipt_id: string;
  action: string;
  plugin_id: string;
  name: string;
  version: string;
  pinned_sha256: string;
  manifest_sha256: string;
  capabilities: string[];
  state: string;
  worker_capabilities_active: boolean;
  remote_code_url?: string | null;
  issuer: string;
  created_at_ms: number;
}

interface ManifestFields {
  plugin_id: string;
  name: string;
  version: string;
  capabilities: string[];
}

function isPluginRecord(value: unknown): value is PluginRecord {
  return Boolean(
    value &&
      typeof value === "object" &&
      typeof (value as PluginRecord).plugin_id === "string" &&
      typeof (value as PluginRecord).name === "string",
  );
}

function isReceiptRecord(value: unknown): value is PluginReceipt {
  return Boolean(
    value &&
      typeof value === "object" &&
      typeof (value as PluginReceipt).receipt_id === "string" &&
      typeof (value as PluginReceipt).action === "string",
  );
}

function friendlyError(error: unknown, fallback: string): string {
  const guidance = userErrorMessage(error, fallback).trim();
  const raw = (error instanceof Error ? error.message.trim() : "") || guidance;
  if (!raw) return fallback;
  if (raw.startsWith("pinned_digest_mismatch")) {
    return "The pinned digest does not match the manifest fields. Recompute the digest and review the manifest.";
  }
  if (raw.startsWith("enable_before_verify")) {
    return "The manifest digest did not verify. The plugin was marked failed and cannot be enabled.";
  }
  if (raw.startsWith("remote_code_in_extension")) {
    return "Remote executable plugin code is not allowed.";
  }
  if (raw.startsWith("capability_escalation")) {
    return "The manifest requests a capability the runtime cannot grant.";
  }
  if (raw.startsWith("plugin_manifest_secret_exposed")) {
    return "The manifest contains secret-like material and was refused.";
  }
  if (raw.startsWith("invalid_plugin_manifest")) {
    return "Check the plugin id, name, version, and pinned digest.";
  }
  if (JARGON_PATTERN.test(raw)) return guidance || fallback;
  return raw || guidance || fallback;
}

function formatTimestamp(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return "unavailable";
  return new Date(value).toLocaleString();
}

function stateTone(state: string): "success" | "warning" | "danger" {
  if (state === "enabled") return "success";
  if (state === "failed") return "danger";
  return "warning";
}

function capabilityLabel(value: string): string {
  return PLUGIN_CAPABILITIES.find((item) => item.value === value)?.label ?? value;
}

function normalizeCapabilities(values: unknown): string[] | null {
  if (!Array.isArray(values)) return null;
  const result: string[] = [];
  for (const item of values) {
    if (typeof item !== "string" || !ALLOWED_CAPABILITY_VALUES.has(item)) return null;
    if (!result.includes(item)) result.push(item);
  }
  return result;
}

async function readFileText(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read the manifest file."));
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.readAsText(file);
  });
}

function receiptFileName(receipt: PluginReceipt): string {
  return `openbrowser-plugin-receipt-${receipt.plugin_id}-${receipt.action}-${receipt.receipt_id.slice(0, 8)}.json`;
}

export function PluginsView({ broker, shortcut }: { broker: BrokerClient; shortcut?: string }) {
  const [plugins, setPlugins] = useState<PluginRecord[]>([]);
  const [receipts, setReceipts] = useState<PluginReceipt[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [pluginId, setPluginId] = useState("");
  const [pluginName, setPluginName] = useState("");
  const [pluginVersion, setPluginVersion] = useState("1.0.0");
  const [pluginPinnedSha, setPluginPinnedSha] = useState("");
  const [pinnedSource, setPinnedSource] = useState<"manual" | "computed" | null>(null);
  const [capabilities, setCapabilities] = useState<string[]>(["format_diff"]);
  const [digestBusy, setDigestBusy] = useState(false);
  const [installBusy, setInstallBusy] = useState(false);
  const [busyPluginId, setBusyPluginId] = useState<string | null>(null);
  const [busyPluginAction, setBusyPluginAction] = useState<"enable" | "disable" | "remove" | null>(null);
  const [removeConfirmId, setRemoveConfirmId] = useState<string | null>(null);
  const [discoveryNotice, setDiscoveryNotice] = useState<{ fileName: string; digest: string } | null>(null);
  const [discoveryError, setDiscoveryError] = useState<string | null>(null);
  const [receiptFilterId, setReceiptFilterId] = useState<string | null>(null);
  const loadSequence = useRef(0);

  const load = useCallback(async () => {
    const sequence = ++loadSequence.current;
    if (broker.status !== "connected") {
      setPlugins([]);
      setReceipts([]);
      setLoading(false);
      setLoadError("Not connected. Connect to load plugins.");
      return;
    }
    setLoading(true);
    setLoadError(null);
    try {
      const [pluginResult, receiptResult] = await Promise.all([
        broker.request("plugins.list"),
        broker.request("plugins.receipts", { limit: 50 }).catch(() => null),
      ]);
      if (sequence !== loadSequence.current) return;
      const pluginList: PluginRecord[] = Array.isArray(pluginResult?.plugins)
        ? pluginResult.plugins.filter(isPluginRecord)
        : [];
      const receiptList: PluginReceipt[] = Array.isArray(receiptResult?.receipts)
        ? receiptResult.receipts.filter(isReceiptRecord)
        : [];
      setPlugins(pluginList);
      setReceipts(receiptList);
    } catch (error) {
      if (sequence !== loadSequence.current) return;
      setLoadError(friendlyError(error, "Could not load plugins."));
    } finally {
      if (sequence === loadSequence.current) setLoading(false);
    }
  }, [broker]);

  useEffect(() => {
    void load();
    return () => {
      loadSequence.current += 1;
    };
  }, [load]);

  const currentFields = useCallback(
    (): ManifestFields => ({
      plugin_id: pluginId.trim(),
      name: pluginName.trim(),
      version: pluginVersion.trim(),
      capabilities,
    }),
    [pluginId, pluginName, pluginVersion, capabilities],
  );

  const invalidateComputedDigest = () => {
    if (pinnedSource === "computed") {
      setPluginPinnedSha("");
      setPinnedSource(null);
      setDiscoveryNotice(null);
    }
  };

  const requestManifestDigest = async (fields: ManifestFields): Promise<string> => {
    const result = await broker.request("plugins.manifest_digest", {
      plugin_id: fields.plugin_id,
      name: fields.name,
      version: fields.version,
      capabilities: fields.capabilities,
    });
    const digest = String(result?.manifest_sha256 ?? "").toLowerCase();
    if (!/^[0-9a-f]{64}$/.test(digest)) {
      throw new Error("The runtime did not return a valid SHA-256 digest.");
    }
    return digest;
  };

  const computeDigest = async () => {
    const fields = currentFields();
    if (!fields.plugin_id || !fields.name || !fields.version) {
      const message = "Enter the plugin id, name, and version before computing the digest.";
      setDiscoveryError(message);
      return null;
    }
    setDigestBusy(true);
    setDiscoveryError(null);
    setActionError(null);
    try {
      const digest = await requestManifestDigest(fields);
      setPluginPinnedSha(digest);
      setPinnedSource("computed");
      setDiscoveryNotice({ fileName: "Current manifest fields", digest });
      toast.success("Manifest digest computed");
      return digest;
    } catch (error) {
      const message = friendlyError(error, "Could not compute the manifest digest.");
      setDiscoveryError(message);
      toast.error(message);
      return null;
    } finally {
      setDigestBusy(false);
    }
  };

  const discoverManifestFile = async (file: File | undefined) => {
    if (!file) return;
    setDiscoveryError(null);
    setActionError(null);
    if (file.size > MAX_MANIFEST_FILE_BYTES) {
      const message = "Plugin manifests are limited to 64 KiB.";
      setDiscoveryError(message);
      toast.error(message);
      return;
    }
    try {
      const parsed: unknown = JSON.parse(await readFileText(file));
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("The selected file must contain a JSON object.");
      }
      const raw = parsed as Record<string, unknown>;
      const id = typeof raw.plugin_id === "string" ? raw.plugin_id.trim() : "";
      const name = typeof raw.name === "string" ? raw.name.trim() : "";
      const version = typeof raw.version === "string" ? raw.version.trim() : "";
      const discoveredCapabilities = normalizeCapabilities(raw.capabilities ?? []);
      if (!id || !name || !version) {
        throw new Error("The manifest needs plugin_id, name, and version.");
      }
      if (id.length > 64 || name.length > 200 || version.length > 64) {
        throw new Error("The manifest id, name, or version is too long.");
      }
      if (discoveredCapabilities === null) {
        throw new Error("The manifest requests an unknown capability.");
      }
      if (raw.remote_code_url !== undefined && raw.remote_code_url !== null) {
        throw new Error("Remote executable plugin code is not allowed.");
      }
      setPluginId(id);
      setPluginName(name);
      setPluginVersion(version);
      setCapabilities(discoveredCapabilities);
      const digest = await requestManifestDigest({ plugin_id: id, name, version, capabilities: discoveredCapabilities });
      const declaredPin = typeof raw.pinned_sha256 === "string" ? raw.pinned_sha256.trim().toLowerCase() : "";
      if (declaredPin && declaredPin !== digest) {
        setPluginPinnedSha("");
        setPinnedSource(null);
        setDiscoveryNotice(null);
        throw new Error("The manifest pinned_sha256 does not match its canonical digest.");
      }
      setPluginPinnedSha(digest);
      setPinnedSource("computed");
      setDiscoveryNotice({ fileName: file.name, digest });
      toast.success("Local manifest discovered");
    } catch (error) {
      const message = friendlyError(error, "Could not read the plugin manifest.");
      setDiscoveryError(message);
      toast.error(message);
    }
  };

  const installPlugin = async () => {
    if (broker.status !== "connected") {
      toast.error("Connect to install plugins.");
      return;
    }
    const fields = currentFields();
    if (!fields.plugin_id || !fields.name || !fields.version) {
      const message = "Plugin id, name, and version are required.";
      setActionError(message);
      toast.error(message);
      return;
    }
    if (!pluginPinnedSha.trim()) {
      const message = "Compute or enter the pinned SHA-256 digest before installing.";
      setActionError(message);
      toast.error(message);
      return;
    }
    setInstallBusy(true);
    setActionError(null);
    setDiscoveryError(null);
    try {
      const result = await broker.request("plugins.install", {
        plugin_id: fields.plugin_id,
        name: fields.name,
        version: fields.version,
        pinned_sha256: pluginPinnedSha.trim().toLowerCase(),
        capabilities: fields.capabilities,
        remote_code_url: null,
        state: "discovered",
        worker_capabilities_active: false,
      });
      const installed = result?.plugin as PluginRecord | undefined;
      const receipt = result?.receipt as PluginReceipt | undefined;
      if (installed?.plugin_id) {
        setPlugins((current) => [
          ...current.filter((plugin) => plugin.plugin_id !== installed.plugin_id),
          installed,
        ].sort((a, b) => a.plugin_id.localeCompare(b.plugin_id)));
      }
      if (receipt?.receipt_id) {
        setReceipts((current) => [receipt, ...current.filter((item) => item.receipt_id !== receipt.receipt_id)]);
      }
      setPluginId("");
      setPluginName("");
      setPluginPinnedSha("");
      setPinnedSource(null);
      setDiscoveryNotice(null);
      setRemoveConfirmId(null);
      toast.success("Plugin manifest installed. Verify the pinned digest before enabling.");
    } catch (error) {
      const message = friendlyError(error, "Could not install the plugin manifest.");
      setActionError(message);
      toast.error(message);
    } finally {
      setInstallBusy(false);
    }
  };

  const updatePlugin = async (plugin: PluginRecord, action: "enable" | "disable" | "remove") => {
    if (broker.status !== "connected") {
      toast.error("Connect to update plugins.");
      return;
    }
    const targetId = plugin.plugin_id;
    setBusyPluginId(targetId);
    setBusyPluginAction(action);
    setActionError(null);
    try {
      let result: Record<string, any>;
      if (action === "enable") {
        result = await broker.request("plugins.enable", {
          plugin_id: targetId,
          verified_sha256: plugin.pinned_sha256,
        });
      } else if (action === "disable") {
        result = await broker.request("plugins.disable", { plugin_id: targetId });
      } else {
        result = await broker.request("plugins.remove", { plugin_id: targetId });
      }
      const updated = result?.plugin as PluginRecord | undefined;
      const receipt = result?.receipt as PluginReceipt | undefined;
      if (action === "remove") {
        setPlugins((current) => current.filter((item) => item.plugin_id !== targetId));
        setRemoveConfirmId(null);
        toast.success("Plugin removed");
      } else if (updated?.plugin_id) {
        setPlugins((current) => current.map((item) => (item.plugin_id === updated.plugin_id ? updated : item)));
        toast.success(action === "enable" ? "Pinned digest verified and plugin enabled" : "Plugin disabled and worker capabilities revoked");
      }
      if (receipt?.receipt_id) {
        setReceipts((current) => [receipt, ...current.filter((item) => item.receipt_id !== receipt.receipt_id)]);
      }
    } catch (error) {
      const message = friendlyError(error, `Could not ${action} the plugin.`);
      setActionError(message);
      toast.error(message);
      if (action === "enable") {
        setPlugins((current) =>
          current.map((item) => (item.plugin_id === targetId ? { ...item, state: "failed", worker_capabilities_active: false } : item)),
        );
      }
    } finally {
      setBusyPluginId(null);
      setBusyPluginAction(null);
    }
  };

  const downloadReceipt = (receipt: PluginReceipt) => {
    const blob = new Blob([JSON.stringify(receipt, null, 2)], { type: "application/json" });
    saveBlob(receiptFileName(receipt), blob);
    toast.success("Plugin receipt downloaded");
  };

  const downloadAllReceipts = () => {
    if (receipts.length === 0) return;
    const blob = new Blob([JSON.stringify({ issuer: "openbrowser-broker", receipts }, null, 2)], {
      type: "application/json",
    });
    saveBlob("openbrowser-plugin-receipts.json", blob);
    toast.success("Plugin receipts downloaded");
  };

  const visiblePlugins = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return plugins;
    return plugins.filter((plugin) =>
      [plugin.plugin_id, plugin.name, plugin.version, plugin.state, plugin.pinned_sha256, ...(plugin.capabilities ?? [])]
        .some((value) => String(value ?? "").toLowerCase().includes(needle)),
    );
  }, [plugins, query]);

  const visibleReceipts = useMemo(
    () => (receiptFilterId ? receipts.filter((receipt) => receipt.plugin_id === receiptFilterId) : receipts),
    [receipts, receiptFilterId],
  );

  const toggleCapability = (value: string, checked: boolean) => {
    invalidateComputedDigest();
    setCapabilities((current) =>
      checked ? [...current, value] : current.filter((item) => item !== value),
    );
  };

  return (
    <div className="resource-page" data-testid="plugins-view">
      <header className="resource-page-header">
        <div className="resource-page-heading">
          <h1>Plugins</h1>
          <p className="resource-page-description">
            Discover declarative manifests, verify pinned digests, and control broker-owned capabilities. Remote executable code is never loaded into the extension.
          </p>
          {shortcut ? (
            <p className="resource-page-description" data-testid="plugins-shortcut">
              Open this view with {shortcut}. Change it in Settings, Keybindings.
            </p>
          ) : null}
        </div>
        <div className="resource-page-count" aria-live="polite">
          {visiblePlugins.length} {visiblePlugins.length === 1 ? "plugin" : "plugins"}
        </div>
      </header>

      {loading ? (
        <LoadingState className="resource-state">Loading plugins...</LoadingState>
      ) : loadError ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="plugins-error">
          <span>{loadError}</span>
          <Button variant="secondary" size="sm" data-testid="plugins-retry" loading={loading} onClick={() => void load()}>
            Retry
          </Button>
        </div>
      ) : (
        <>
          {actionError ? (
            <div className="resource-state resource-state-error" role="alert" data-testid="plugins-action-error">
              {actionError}
            </div>
          ) : null}

          <section className="resource-section" aria-labelledby="plugin-discover-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="plugin-discover-heading">Discover and install a manifest</h2>
                <span className="resource-section-meta">Plugins are declarative broker capability manifests. No remote executable code enters the extension.</span>
              </div>
            </div>
            <div className="plugins-discovery-row">
              <label className="plugins-file-picker">
                <span>Discover local manifest</span>
                <input
                  type="file"
                  accept="application/json,.json"
                  aria-label="Choose local plugin manifest"
                  data-testid="plugin-manifest-file"
                  onChange={(event) => {
                    void discoverManifestFile(event.target.files?.[0]);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
              <span className="resource-section-meta">Expected JSON: plugin_id, name, version, capabilities, optional pinned_sha256.</span>
            </div>
            {discoveryError ? (
              <div className="resource-state resource-state-error" role="alert" data-testid="plugin-discovery-error">
                {discoveryError}
              </div>
            ) : null}
            {discoveryNotice ? (
              <div className="plugins-discovery-notice" role="status" data-testid="plugin-discovery-notice">
                <span>
                  Discovered <strong>{discoveryNotice.fileName}</strong>. Canonical manifest SHA-256:{" "}
                  <code className="resource-code">{discoveryNotice.digest}</code>. Review the fields and install.
                </span>
              </div>
            ) : null}

            <div className="resource-form-grid">
              <label className="resource-field">
                <span>Plugin id</span>
                <input
                  className="resource-input"
                  data-testid="plugin-id"
                  aria-label="Plugin id"
                  placeholder="my-plugin"
                  maxLength={64}
                  value={pluginId}
                  onChange={(event) => {
                    invalidateComputedDigest();
                    setPluginId(event.target.value);
                  }}
                />
              </label>
              <label className="resource-field">
                <span>Name</span>
                <input
                  className="resource-input"
                  data-testid="plugin-name"
                  aria-label="Plugin name"
                  placeholder="My plugin"
                  maxLength={200}
                  value={pluginName}
                  onChange={(event) => {
                    invalidateComputedDigest();
                    setPluginName(event.target.value);
                  }}
                />
              </label>
              <label className="resource-field">
                <span>Version</span>
                <input
                  className="resource-input"
                  data-testid="plugin-version"
                  aria-label="Plugin version"
                  placeholder="1.0.0"
                  maxLength={64}
                  value={pluginVersion}
                  onChange={(event) => {
                    invalidateComputedDigest();
                    setPluginVersion(event.target.value);
                  }}
                />
              </label>
              <label className="resource-field">
                <span>Pinned SHA-256 digest</span>
                <input
                  className="resource-input resource-code"
                  data-testid="plugin-pinned-digest"
                  aria-label="Plugin pinned digest"
                  placeholder="64 lowercase hex characters"
                  maxLength={64}
                  value={pluginPinnedSha}
                  onChange={(event) => {
                    setPluginPinnedSha(event.target.value);
                    setPinnedSource(event.target.value.trim() ? "manual" : null);
                    setDiscoveryNotice(null);
                  }}
                />
              </label>
            </div>
            <fieldset className="resource-fieldset">
              <legend>Capabilities</legend>
              <div className="resource-chip-list">
                {PLUGIN_CAPABILITIES.map((capability) => (
                  <label key={capability.value} className="resource-checkbox-chip" title={capability.value}>
                    <input
                      type="checkbox"
                      checked={capabilities.includes(capability.value)}
                      onChange={(event) => toggleCapability(capability.value, event.target.checked)}
                    />
                    <span>{capability.label}</span>
                  </label>
                ))}
              </div>
            </fieldset>
            <div className="resource-row-actions">
              <Button
                variant="secondary"
                size="sm"
                data-testid="plugin-compute-digest"
                disabled={digestBusy || installBusy}
                loading={digestBusy}
                onClick={() => void computeDigest()}
              >
                Compute digest
              </Button>
              <Button
                variant="primary"
                size="sm"
                data-testid="plugin-install"
                disabled={installBusy}
                loading={installBusy}
                onClick={() => void installPlugin()}
              >
                Install manifest
              </Button>
            </div>
          </section>

          <section className="resource-section" aria-labelledby="plugin-list-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="plugin-list-heading">Installed plugins</h2>
                <span className="resource-section-meta">Enable only after the canonical manifest digest matches the pinned digest.</span>
              </div>
              <input
                className="resource-input resource-search"
                data-testid="plugins-search"
                aria-label="Search plugins"
                placeholder="Search id, name, capability, or state"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </div>

            {visiblePlugins.length === 0 ? (
              <div className="resource-empty" role="status" data-testid="plugins-empty">
                {query.trim() ? `No plugins match "${query.trim()}".` : "No declarative broker plugins installed."}
              </div>
            ) : (
              <div className="resource-list">
                {visiblePlugins.map((plugin) => {
                  const busy = busyPluginId === plugin.plugin_id;
                  const busyAction = busy ? busyPluginAction : null;
                  const confirmingRemove = removeConfirmId === plugin.plugin_id;
                  return (
                    <article key={plugin.plugin_id} className="resource-row" data-testid={`plugin-row-${plugin.plugin_id}`}>
                      <div className="resource-row-header">
                        <div className="resource-row-copy">
                          <h3 className="resource-row-title">
                            {plugin.name} <span className="resource-section-meta">v{plugin.version}</span>
                          </h3>
                          <p className="resource-row-meta">
                            <span className="resource-code">{plugin.plugin_id}</span>
                            <span>{plugin.worker_capabilities_active ? "Worker capabilities active" : "Worker capabilities inactive"}</span>
                          </p>
                          <p className="resource-row-meta">
                            <span className="resource-code">pinned sha256 {plugin.pinned_sha256}</span>
                          </p>
                          <div className="resource-chip-list" aria-label="Granted capabilities">
                            {(plugin.capabilities ?? []).length === 0 ? (
                              <span className="resource-section-meta">No capabilities requested</span>
                            ) : (
                              plugin.capabilities.map((capability) => (
                                <span key={capability} className="resource-chip" title={capability}>
                                  {capabilityLabel(capability)}
                                </span>
                              ))
                            )}
                          </div>
                        </div>
                        <div className="resource-row-actions">
                          <Badge tone={stateTone(plugin.state)}>{plugin.state || "unknown"}</Badge>
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid={`plugin-enable-${plugin.plugin_id}`}
                            loading={busyAction === "enable"}
                            disabled={busy || plugin.state === "enabled"}
                            onClick={() => void updatePlugin(plugin, "enable")}
                          >
                            Verify &amp; enable
                          </Button>
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid={`plugin-disable-${plugin.plugin_id}`}
                            loading={busyAction === "disable"}
                            disabled={busy || plugin.state === "disabled"}
                            onClick={() => void updatePlugin(plugin, "disable")}
                          >
                            Disable
                          </Button>
                          <Button
                            variant="ghost"
                            size="sm"
                            data-testid={`plugin-receipts-${plugin.plugin_id}`}
                            onClick={() => setReceiptFilterId(plugin.plugin_id)}
                          >
                            Receipts
                          </Button>
                          {confirmingRemove ? (
                            <span className="resource-confirm" role="group" aria-label="Confirm plugin removal">
                              <Button
                                variant="danger"
                                size="sm"
                                data-testid={`plugin-remove-confirm-${plugin.plugin_id}`}
                                loading={busyAction === "remove"}
                                disabled={busy}
                                onClick={() => void updatePlugin(plugin, "remove")}
                              >
                                Confirm remove
                              </Button>
                              <Button variant="ghost" size="sm" onClick={() => setRemoveConfirmId(null)}>
                                Cancel
                              </Button>
                            </span>
                          ) : (
                            <Button
                              variant="danger"
                              size="sm"
                              data-testid={`plugin-remove-${plugin.plugin_id}`}
                              disabled={busy}
                              onClick={() => setRemoveConfirmId(plugin.plugin_id)}
                            >
                              Remove
                            </Button>
                          )}
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )}
          </section>

          <section className="resource-section" aria-labelledby="plugin-receipts-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="plugin-receipts-heading">Plugin receipts</h2>
                <span className="resource-section-meta">
                  Broker-owned receipts record install, verify, enable, disable, fail, and remove actions.
                </span>
              </div>
              <div className="resource-row-actions">
                {receiptFilterId ? (
                  <Button variant="ghost" size="sm" data-testid="plugin-receipts-show-all" onClick={() => setReceiptFilterId(null)}>
                    Show all receipts
                  </Button>
                ) : null}
                <Button
                  variant="secondary"
                  size="sm"
                  data-testid="plugin-receipts-download-all"
                  disabled={receipts.length === 0}
                  onClick={downloadAllReceipts}
                >
                  Download all
                </Button>
              </div>
            </div>

            {visibleReceipts.length === 0 ? (
              <div className="resource-empty" role="status" data-testid="plugin-receipts-empty">
                {receiptFilterId ? "No receipts recorded for this plugin." : "No plugin receipts yet."}
              </div>
            ) : (
              <div className="resource-list">
                {visibleReceipts.map((receipt) => (
                  <article
                    key={receipt.receipt_id}
                    className="resource-row plugin-receipt-row"
                    data-testid={`plugin-receipt-${receipt.receipt_id}`}
                  >
                    <div className="resource-row-header">
                      <div className="resource-row-copy">
                        <h3 className="resource-row-title">
                          {receipt.action} <span className="resource-section-meta">{receipt.name} v{receipt.version}</span>
                        </h3>
                        <p className="resource-row-meta">
                          <span className="resource-code">{receipt.plugin_id}</span>
                          <span>state {receipt.state}</span>
                          <span>issuer {receipt.issuer}</span>
                          <span>{formatTimestamp(receipt.created_at_ms)}</span>
                        </p>
                        <p className="resource-row-meta">
                          <span className="resource-code">manifest sha256 {receipt.manifest_sha256}</span>
                        </p>
                      </div>
                      <div className="resource-row-actions">
                        <Button
                          variant="secondary"
                          size="sm"
                          data-testid={`plugin-receipt-download-${receipt.receipt_id}`}
                          onClick={() => downloadReceipt(receipt)}
                        >
                          Download receipt
                        </Button>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
