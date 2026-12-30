import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  Globe2,
  Pencil,
  Plus,
  RefreshCw,
  Server,
  ShieldCheck,
  Terminal,
  Trash2,
} from "lucide-react";
import { Button, EmptyState, Skeleton } from "../components/ui";
import {
  buildMcpMutation,
  buildMcpRemovePayload,
  countChanged,
  describeServer,
  draftFromServer,
  emptyMcpDraft,
  isServerArgsTruncated,
  mcpTargetKey,
  mcpTargetTestId,
  openBrowserMcpDraft,
  type McpApplyReceipt,
  type McpDiffPreview,
  type McpEditorDraft,
  type McpInspectResult,
  type McpMutationPayload,
  type McpServerSummary,
  type McpTarget,
} from "../lib/mcp";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";

type EditorMode = "closed" | "add" | "edit";

interface PendingReview {
  diff: McpDiffPreview;
  payload: McpMutationPayload;
  label: string;
}

function friendlyMcpError(error: unknown, fallback: string): string {
  const raw = error instanceof Error ? error.message.trim() : "";
  if (raw.startsWith("conflict:")) {
    return "The config changed on disk after the preview. Nothing was written. Review a fresh diff.";
  }
  if (raw.startsWith("write_without_diff:")) {
    return "The reviewed diff no longer matches the change. Nothing was written. Preview again.";
  }
  if (raw.startsWith("apply_without_consent:")) {
    return "Explicit consent is required before writing an MCP configuration.";
  }
  if (raw.startsWith("config_path_escape:")) {
    return "The broker refused this path because it is not an allowlisted regular harness config.";
  }
  if (raw.startsWith("missing_mcp_server:")) {
    return "That server no longer exists in the config. Refresh and try again.";
  }
  if (raw.startsWith("conflicting_mcp_server_operations:")) {
    return "A server cannot be changed and removed in the same preview.";
  }
  const guided = userErrorMessage(error, fallback).trim();
  return guided || raw || fallback;
}

function TargetStatus({ target }: { target: McpTarget }) {
  if (!target.safe_to_edit) return <span className="mcp-target-status mcp-target-status-danger">Unavailable</span>;
  if (!target.exists) return <span className="mcp-target-status">Not found</span>;
  return (
    <span className="mcp-target-status mcp-target-status-ok">
      {target.server_count} {target.server_count === 1 ? "server" : "servers"}
    </span>
  );
}

function ServerRow({
  server,
  disabled,
  removeLoading,
  onEdit,
  onRemove,
}: {
  server: McpServerSummary;
  disabled: boolean;
  removeLoading: boolean;
  onEdit: () => void;
  onRemove: () => void;
}) {
  const Icon = server.url ? Globe2 : Terminal;
  return (
    <div className="mcp-server-row" data-testid={`mcp-server-${server.name}`}>
      <span className="mcp-server-icon" aria-hidden="true">
        <Icon size={15} />
      </span>
      <div className="mcp-server-copy">
        <div className="mcp-server-heading">
          <strong>{server.name}</strong>
          <span className="mcp-chip">{server.transport === "http" ? "Remote" : server.transport === "stdio" ? "Local" : "Unknown"}</span>
          <span className={server.enabled ? "mcp-chip mcp-chip-ok" : "mcp-chip mcp-chip-muted"}>
            {server.enabled ? "Enabled" : "Disabled"}
          </span>
        </div>
        <code className="mcp-server-command">{describeServer(server)}</code>
        <div className="mcp-server-meta">
          {server.env_keys.length > 0 ? <span>Env keys: {server.env_keys.join(", ")}</span> : <span>No environment keys</span>}
          {server.header_keys.length > 0 ? <span>Header keys: {server.header_keys.join(", ")}</span> : null}
        </div>
      </div>
      <div className="mcp-server-actions">
        <Button
          type="button"
          variant="secondary"
          size="sm"
          data-testid={`mcp-edit-${server.name}`}
          onClick={onEdit}
          disabled={disabled}
          aria-label={`Edit MCP server ${server.name}`}
        >
          <Pencil size={13} /> Edit
        </Button>
        <Button
          type="button"
          variant="danger"
          size="sm"
          data-testid={`mcp-remove-${server.name}`}
          onClick={onRemove}
          loading={removeLoading}
          disabled={disabled}
          aria-label={`Remove MCP server ${server.name}`}
        >
          <Trash2 size={13} /> Remove
        </Button>
      </div>
    </div>
  );
}

export function McpSettingsPane({ broker, active }: { broker: BrokerClient; active: boolean }) {
  const [targets, setTargets] = useState<McpTarget[]>([]);
  const [selectedKey, setSelectedKey] = useState("");
  const [loadedOnce, setLoadedOnce] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [editorMode, setEditorMode] = useState<EditorMode>("closed");
  const [editingServer, setEditingServer] = useState<McpServerSummary | null>(null);
  const [draft, setDraft] = useState<McpEditorDraft>(emptyMcpDraft);
  const [pending, setPending] = useState<PendingReview | null>(null);
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState<"inspect" | "diff" | "apply" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [receipt, setReceipt] = useState<McpApplyReceipt | null>(null);
  const loadSeqRef = useRef(0);
  const nameRef = useRef<HTMLInputElement | null>(null);
  const fieldPrefix = useId();

  const loadTargets = useCallback(async () => {
    const seq = loadSeqRef.current + 1;
    loadSeqRef.current = seq;
    if (broker.status !== "connected") {
      setLoadError("Connect to the broker to inspect local MCP configurations.");
      setLoading(false);
      return;
    }
    setLoading(true);
    setBusy("inspect");
    setLoadError(null);
    try {
      const result = (await broker.request("mcp.inspect")) as McpInspectResult;
      if (seq !== loadSeqRef.current) return;
      const nextTargets = Array.isArray(result?.targets) ? result.targets : [];
      setTargets(nextTargets);
      setLoadedOnce(true);
      setSelectedKey((current) => {
        if (current && nextTargets.some((target) => mcpTargetKey(target) === current)) return current;
        const detectedWithServers = nextTargets.find((target) => target.exists && target.server_count > 0);
        if (detectedWithServers) return mcpTargetKey(detectedWithServers);
        const detected = nextTargets.find((target) => target.exists);
        return detected ? mcpTargetKey(detected) : nextTargets[0] ? mcpTargetKey(nextTargets[0]) : "";
      });
    } catch (error) {
      if (seq !== loadSeqRef.current) return;
      setLoadError(friendlyMcpError(error, "Failed to inspect local MCP configurations."));
    } finally {
      if (seq === loadSeqRef.current) {
        setLoading(false);
        setBusy((current) => (current === "inspect" ? null : current));
      }
    }
  }, [broker]);

  useEffect(() => {
    if (!active) return;
    void loadTargets();
  }, [active, loadTargets]);

  const orderedTargets = useMemo(
    () =>
      [...targets].sort((left, right) => {
        if (left.exists !== right.exists) return left.exists ? -1 : 1;
        return (
          left.harness_id.localeCompare(right.harness_id) ||
          left.relative_path.localeCompare(right.relative_path)
        );
      }),
    [targets],
  );

  const selectedTarget = useMemo(
    () => targets.find((target) => mcpTargetKey(target) === selectedKey) ?? targets[0] ?? null,
    [selectedKey, targets],
  );

  useEffect(() => {
    if (editorMode !== "closed") {
      nameRef.current?.focus();
    }
  }, [editorMode]);

  const resetPreparation = () => {
    setPending(null);
    setConsent(false);
    setActionError(null);
  };

  const selectTarget = (target: McpTarget) => {
    setSelectedKey(mcpTargetKey(target));
    setEditorMode("closed");
    setEditingServer(null);
    setDraft(emptyMcpDraft());
    setReceipt(null);
    resetPreparation();
  };

  const beginAdd = () => {
    resetPreparation();
    setReceipt(null);
    setEditingServer(null);
    setDraft(emptyMcpDraft());
    setEditorMode("add");
  };

  const beginEdit = (server: McpServerSummary) => {
    resetPreparation();
    setReceipt(null);
    setEditingServer(server);
    setDraft(draftFromServer(server));
    setEditorMode("edit");
  };

  const closeEditor = () => {
    setEditorMode("closed");
    setEditingServer(null);
    setDraft(emptyMcpDraft());
  };

  const previewMutation = async (
    target: McpTarget,
    payload: McpMutationPayload,
    label: string,
  ) => {
    resetPreparation();
    setReceipt(null);
    setBusy("diff");
    try {
      const diff = (await broker.request("mcp.diff", {
        harness_id: target.harness_id,
        relative_path: target.relative_path,
        ...payload,
      })) as McpDiffPreview;
      setPending({ diff, payload, label });
      setConsent(false);
    } catch (error) {
      setPending(null);
      setActionError(friendlyMcpError(error, "Failed to compute the MCP diff."));
    } finally {
      setBusy(null);
    }
  };

  const previewEditor = async () => {
    if (!selectedTarget) return;
    const mutation = buildMcpMutation(selectedTarget, draft, editorMode === "edit" ? editingServer ?? undefined : undefined);
    if (!mutation.ok) {
      setActionError(mutation.error);
      return;
    }
    const label = editorMode === "edit" ? `Update ${editingServer?.name}` : `Add ${draft.serverName.trim()}`;
    await previewMutation(selectedTarget, mutation.payload, label);
  };

  const previewRemove = async (server: McpServerSummary) => {
    if (!selectedTarget) return;
    closeEditor();
    await previewMutation(selectedTarget, buildMcpRemovePayload(server.name), `Remove ${server.name}`);
  };

  const applyPending = async () => {
    if (!pending || !consent || !pending.diff.changed) return;
    setBusy("apply");
    setActionError(null);
    try {
      const nextReceipt = (await broker.request("mcp.apply", {
        harness_id: pending.diff.harness_id,
        relative_path: pending.diff.relative_path,
        confirmed: true,
        base_sha256: pending.diff.base_sha256,
        next_sha256: pending.diff.next_sha256,
        ...pending.payload,
      })) as McpApplyReceipt;
      setReceipt(nextReceipt);
      setPending(null);
      setConsent(false);
      closeEditor();
      toast.success(`MCP configuration updated for ${nextReceipt.harness_id}`);
      await loadTargets();
    } catch (error) {
      const raw = error instanceof Error ? error.message.trim() : "";
      setActionError(friendlyMcpError(error, "MCP apply failed."));
      if (raw.startsWith("conflict:") || raw.startsWith("write_without_diff:")) {
        setPending(null);
        setConsent(false);
        await loadTargets();
      }
    } finally {
      setBusy(null);
    }
  };

  if (!active) return null;

  if (!loadedOnce && loading) {
    return (
      <div className="mcp-pane" data-testid="settings-mcp-pane">
        <Skeleton rows={4} label="Loading MCP configurations" />
      </div>
    );
  }

  if (!loadedOnce && loadError) {
    return (
      <div className="mcp-pane" data-testid="settings-mcp-pane">
        <div className="mcp-alert" role="alert">
          <AlertTriangle size={15} />
          <span>{loadError}</span>
          <Button type="button" variant="secondary" size="sm" data-testid="mcp-retry" loading={loading} onClick={() => void loadTargets()}>
            Try again
          </Button>
        </div>
      </div>
    );
  }

  if (!selectedTarget) {
    return (
      <div className="mcp-pane" data-testid="settings-mcp-pane">
        <EmptyState title="No MCP configuration targets" detail="The broker returned no allowlisted local harness configs." />
      </div>
    );
  }

  const canEditTarget = selectedTarget.safe_to_edit;
  const targetKey = mcpTargetKey(selectedTarget);
  const editingExisting = editorMode === "edit" ? editingServer : null;
  const argsTruncated = editingExisting ? isServerArgsTruncated(editingExisting) : false;
  const targetError =
    selectedTarget.error_code === "config_path_escape"
      ? "This config path is not safe to edit. The broker refused a symlink or non-regular file."
      : selectedTarget.error_message || "The broker could not read this MCP configuration.";
  const envPlaceholder = editingExisting
    ? "Leave blank to preserve hidden values"
    : "Optional KEY=value lines";
  const headerPlaceholder = editingExisting
    ? "Leave blank to preserve hidden header values"
    : "Optional Header=value lines";
  const previewOutput = pending
    ? JSON.stringify(
        {
          base_sha256: pending.diff.base_sha256,
          next_sha256: pending.diff.next_sha256,
          changed: pending.diff.changed,
          servers_key: pending.diff.servers_key,
          added_servers: pending.diff.added_servers,
          updated_servers: pending.diff.updated_servers,
          removed_servers: pending.diff.removed_servers,
          preserved_unknown_keys: pending.diff.preserved_unknown_keys,
          redacted_before: pending.diff.redacted_before,
          redacted_after: pending.diff.redacted_after,
        },
        null,
        2,
      )
    : "";

  return (
    <div className="mcp-pane" data-testid="settings-mcp-pane">
      <div className="mcp-pane-head">
        <div className="mcp-pane-title">
          <span className="mcp-pane-icon" aria-hidden="true">
            <ShieldCheck size={17} />
          </span>
          <div>
            <h3>Local MCP servers</h3>
            <p>
              Inspect configs discovered from local harnesses. Every change is previewed with secrets redacted and written only after explicit consent.
            </p>
          </div>
        </div>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          data-testid="mcp-refresh"
          onClick={() => void loadTargets()}
          loading={loading || busy === "inspect"}
        >
          <RefreshCw size={13} /> Refresh
        </Button>
      </div>

      {loadError ? (
        <div className="mcp-alert" role="alert">
          <AlertTriangle size={15} />
          <span>{loadError}</span>
          <Button type="button" variant="secondary" size="sm" loading={loading} onClick={() => void loadTargets()}>
            Retry
          </Button>
        </div>
      ) : null}

      <div className="mcp-target-list" role="group" aria-label="MCP configuration files">
        {orderedTargets.map((target) => {
          const key = mcpTargetKey(target);
          const selected = key === targetKey;
          return (
            <button
              key={key}
              type="button"
              className={`mcp-target-button${selected ? " is-selected" : ""}`}
              data-testid={mcpTargetTestId(target)}
              aria-pressed={selected}
              onClick={() => selectTarget(target)}
            >
              <span className="mcp-target-label">{target.label}</span>
              <code className="mcp-target-path">{target.relative_path}</code>
              <TargetStatus target={target} />
            </button>
          );
        })}
      </div>

      <section className="mcp-config-section" aria-labelledby={`${fieldPrefix}-config-title`}>
        <div className="mcp-config-head">
          <div>
            <h4 id={`${fieldPrefix}-config-title`}>{selectedTarget.label}</h4>
            <code className="mcp-config-path">{selectedTarget.relative_path}</code>
          </div>
          <div className="mcp-config-badges">
            <span className="mcp-chip">{selectedTarget.format.toUpperCase()}</span>
            <span className="mcp-chip">
              {selectedTarget.command_style === "argv_array" ? "Argv array" : "Command and args"}
            </span>
          </div>
        </div>

        {!canEditTarget ? (
          <div className="mcp-alert" role="alert" data-testid="mcp-target-error">
            <AlertTriangle size={15} />
            <span>{targetError}</span>
          </div>
        ) : null}

        {canEditTarget && !selectedTarget.exists ? (
          <div className="mcp-notice" role="status" data-testid="mcp-missing-notice">
            <Server size={15} />
            <span>
              No config file yet. Previewing a change creates <code>{selectedTarget.relative_path}</code> with mode 0600.
            </span>
          </div>
        ) : null}

        {canEditTarget ? (
          <div className="mcp-server-list-head">
            <strong>
              {selectedTarget.server_count} {selectedTarget.server_count === 1 ? "server" : "servers"}
            </strong>
            <Button
              type="button"
              variant="primary"
              size="sm"
              data-testid="mcp-add-server"
              onClick={beginAdd}
              disabled={busy !== null}
            >
              <Plus size={14} /> Add server
            </Button>
          </div>
        ) : null}

        {canEditTarget && selectedTarget.servers.length === 0 ? (
          <div className="mcp-empty-row">
            <p>No MCP servers in this config.</p>
            {selectedTarget.exists ? <span>Add a server to begin a redacted diff review.</span> : <span>Add the first server to create the file.</span>}
          </div>
        ) : null}

        {canEditTarget && selectedTarget.servers.length > 0 ? (
          <div className="mcp-server-list">
            {selectedTarget.servers.map((server) => (
              <ServerRow
                key={server.name}
                server={server}
                disabled={busy !== null}
                removeLoading={busy === "diff"}
                onEdit={() => beginEdit(server)}
                onRemove={() => void previewRemove(server)}
              />
            ))}
          </div>
        ) : null}

        {canEditTarget && editorMode !== "closed" ? (
          <section className="mcp-editor-card" aria-label={editorMode === "add" ? "Add MCP server" : `Edit ${editingServer?.name ?? "MCP server"}`}>
            <div className="mcp-editor-head">
              <div>
                <h4>{editorMode === "add" ? "Add MCP server" : `Edit ${editingServer?.name}`}</h4>
                <p>Capabilities for this target determine the fields and serialized format.</p>
              </div>
              {editorMode === "add" && !selectedTarget.servers.some((server) => server.name === "openbrowser") ? (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  data-testid="mcp-use-openbrowser-preset"
                  onClick={() => setDraft(openBrowserMcpDraft())}
                >
                  Use OpenBrowser preset
                </Button>
              ) : null}
            </div>

            <div className="mcp-form-grid">
              <label className="mcp-field">
                <span>Server name</span>
                <input
                  ref={nameRef}
                  className="input"
                  data-testid="mcp-server-name"
                  value={draft.serverName}
                  disabled={editorMode === "edit"}
                  onChange={(event) => setDraft((current) => ({ ...current, serverName: event.target.value }))}
                  autoComplete="off"
                  spellCheck={false}
                />
              </label>

              <label className="mcp-field">
                <span>Transport</span>
                <select
                  className="input select"
                  data-testid="mcp-transport-select"
                  value={draft.transport}
                  disabled={!selectedTarget.supports_remote || editorMode === "edit"}
                  title={
                    editorMode === "edit"
                      ? "Transport changes require removing and adding the server so local and remote endpoint fields do not mix."
                      : undefined
                  }
                  onChange={(event) =>
                    setDraft((current) => ({
                      ...current,
                      transport: event.target.value === "remote" ? "remote" : "local",
                    }))
                  }
                >
                  <option value="local">Local command</option>
                  {selectedTarget.supports_remote ? <option value="remote">Remote URL</option> : null}
                </select>
              </label>

              {draft.transport === "local" ? (
                <>
                  <label className="mcp-field">
                    <span>{selectedTarget.command_style === "argv_array" ? "Executable" : "Command"}</span>
                    <input
                      className="input"
                      data-testid="mcp-command-input"
                      value={draft.command}
                      onChange={(event) => setDraft((current) => ({ ...current, command: event.target.value }))}
                      autoComplete="off"
                      spellCheck={false}
                    />
                  </label>
                  <label className="mcp-field mcp-field-wide">
                    <span>Arguments</span>
                    <textarea
                      className="input"
                      data-testid="mcp-args-input"
                      rows={2}
                      value={draft.argsText}
                      onChange={(event) => setDraft((current) => ({ ...current, argsText: event.target.value }))}
                      placeholder={argsTruncated ? "Long argument list: edit the config file directly" : "One argument per line"}
                      disabled={argsTruncated}
                      title={argsTruncated ? "Discovery returns the first 8 arguments only. Editing here is disabled so hidden arguments are not dropped." : undefined}
                      spellCheck={false}
                    />
                  </label>
                </>
              ) : (
                <label className="mcp-field mcp-field-wide">
                  <span>Server URL</span>
                  <input
                    className="input"
                    data-testid="mcp-url-input"
                    value={draft.url}
                    onChange={(event) => setDraft((current) => ({ ...current, url: event.target.value }))}
                    placeholder="https://example.com/mcp"
                    autoComplete="off"
                    spellCheck={false}
                  />
                </label>
              )}

              <label className="mcp-field mcp-field-wide">
                <span>Environment variables</span>
                <textarea
                  className="input"
                  data-testid="mcp-env-input"
                  rows={2}
                  value={draft.envText}
                  onChange={(event) => setDraft((current) => ({ ...current, envText: event.target.value }))}
                  placeholder={envPlaceholder}
                  spellCheck={false}
                />
              </label>

              {draft.transport === "remote" ? (
                <label className="mcp-field mcp-field-wide">
                  <span>HTTP headers</span>
                  <textarea
                    className="input"
                    data-testid="mcp-headers-input"
                    rows={2}
                    value={draft.headersText}
                    onChange={(event) => setDraft((current) => ({ ...current, headersText: event.target.value }))}
                    placeholder={headerPlaceholder}
                    spellCheck={false}
                  />
                </label>
              ) : null}

              {selectedTarget.supports_enabled_toggle ? (
                <label className="mcp-checkbox-row">
                  <input
                    type="checkbox"
                    data-testid="mcp-enabled-toggle"
                    checked={draft.enabled}
                    onChange={(event) => setDraft((current) => ({ ...current, enabled: event.target.checked }))}
                  />
                  <span>Enabled</span>
                </label>
              ) : null}
            </div>

            <p className="mcp-secret-note">
              Existing environment and header values are never displayed or copied into the DOM. Leave those fields blank while editing to preserve them; entering lines replaces that map.
              {argsTruncated ? " This server has a longer argument list than discovery shows, so argument editing is disabled to avoid dropping hidden arguments." : ""}
            </p>

            {editingExisting ? (
              <details className="mcp-redacted-details" data-testid="mcp-redacted-config">
                <summary>
                  <ChevronDown size={14} /> Redacted current configuration
                </summary>
                <pre>{JSON.stringify(editingExisting.redacted_config, null, 2)}</pre>
              </details>
            ) : null}

            <div className="mcp-editor-actions">
              <Button
                type="button"
                variant="primary"
                data-testid="mcp-preview-diff"
                loading={busy === "diff"}
                disabled={busy !== null}
                onClick={() => void previewEditor()}
              >
                Preview redacted diff
              </Button>
              <Button type="button" variant="secondary" data-testid="mcp-cancel-editor" onClick={closeEditor} disabled={busy === "diff"}>
                Cancel
              </Button>
            </div>
          </section>
        ) : null}

        {actionError ? (
          <div className="mcp-alert" role="alert" data-testid="mcp-action-error">
            <AlertTriangle size={15} />
            <span>{actionError}</span>
          </div>
        ) : null}

        {pending ? (
          <section className="mcp-review-card" aria-label="Review MCP changes" data-testid="mcp-review-card">
            <div className="mcp-review-head">
              <div>
                <h4>Review before applying</h4>
                <p>
                  {pending.label} in <code>{pending.diff.relative_path}</code>
                </p>
              </div>
              <span className={pending.diff.changed ? "mcp-chip mcp-chip-warning" : "mcp-chip"}>
                {pending.diff.changed ? `${countChanged(pending.diff)} server ${countChanged(pending.diff) === 1 ? "change" : "changes"}` : "No changes"}
              </span>
            </div>

            <div className="mcp-review-summary">
              {pending.diff.added_servers.length > 0 ? <span><strong>Add:</strong> {pending.diff.added_servers.join(", ")}</span> : null}
              {pending.diff.updated_servers.length > 0 ? <span><strong>Update:</strong> {pending.diff.updated_servers.join(", ")}</span> : null}
              {pending.diff.removed_servers.length > 0 ? <span><strong>Remove:</strong> {pending.diff.removed_servers.join(", ")}</span> : null}
              {pending.diff.preserved_unknown_keys.length > 0 ? (
                <span><strong>Preserve top-level keys:</strong> {pending.diff.preserved_unknown_keys.join(", ")}</span>
              ) : null}
              {!pending.diff.changed ? <span>Nothing will be written.</span> : null}
            </div>

            <pre className="mcp-diff-output" data-testid="mcp-diff-output">{previewOutput}</pre>

            {pending.diff.changed ? (
              <label className="mcp-consent-row">
                <input
                  type="checkbox"
                  data-testid="mcp-consent-checkbox"
                  checked={consent}
                  disabled={busy === "apply"}
                  onChange={(event) => setConsent(event.target.checked)}
                />
                <span>
                  I reviewed this redacted diff and consent to update <code>{pending.diff.relative_path}</code>.
                </span>
              </label>
            ) : null}

            <div className="mcp-editor-actions">
              <Button
                type="button"
                variant="primary"
                data-testid="mcp-apply-confirmed"
                loading={busy === "apply"}
                disabled={!pending.diff.changed || !consent || busy !== null}
                onClick={() => void applyPending()}
              >
                <Check size={14} /> Confirm and apply
              </Button>
              <Button
                type="button"
                variant="secondary"
                data-testid="mcp-cancel-review"
                onClick={() => {
                  setPending(null);
                  setConsent(false);
                }}
                disabled={busy === "apply"}
              >
                Cancel review
              </Button>
            </div>
          </section>
        ) : null}

        {receipt ? (
          <section className="mcp-receipt-card" role="status" data-testid="mcp-apply-receipt">
            <div className="mcp-receipt-head">
              <span className="mcp-receipt-icon" aria-hidden="true"><Check size={15} /></span>
              <div>
                <h4>Configuration applied</h4>
                <code>{receipt.relative_path}</code>
              </div>
            </div>
            <div className="mcp-receipt-grid">
              <span><strong>Added:</strong> {receipt.added_servers.length}</span>
              <span><strong>Updated:</strong> {receipt.updated_servers.length}</span>
              <span><strong>Removed:</strong> {receipt.removed_servers.length}</span>
              <span><strong>Preserved keys:</strong> {receipt.preserved_unknown_keys.length}</span>
            </div>
            <div className="mcp-receipt-meta">
              <span>Receipt <code>{receipt.receipt_id}</code></span>
              <span>{Number.isFinite(receipt.applied_at_ms) ? new Date(receipt.applied_at_ms).toLocaleString() : "Timestamp unavailable"}</span>
              <span>Next SHA-256 <code>{receipt.next_sha256.slice(0, 16)}</code></span>
            </div>
          </section>
        ) : null}
      </section>
    </div>
  );
}
