import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Button, EmptyState, Input, LoadingState, Select, Skeleton } from "../components/ui";
import {
  buildMcpMutation,
  buildMcpRemovePayload,
  describeServer,
  draftFromServer,
  emptyMcpDraft,
  isServerArgsTruncated,
  mcpTargetKey,
  mcpTargetTestId,
  openBrowserMcpDraft,
  type McpDiffPreview,
  type McpEditorDraft,
  type McpInspectResult,
  type McpMutationPayload,
  type McpServerSummary,
  type McpTarget,
} from "../lib/mcp";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";

/** The file each agent reads. Other files show only when they already hold servers. */
const MAIN_FILES = [".codex/config.toml", ".claude.json", ".cursor/mcp.json", ".config/opencode/opencode.json"];

const MESSAGES: Record<string, string> = {
  conflict: "The file changed in the meantime. Nothing was saved. Try again.",
  write_without_diff: "The file changed in the meantime. Nothing was saved. Try again.",
  config_path_escape: "OpenBrowser cannot change this file safely.",
  missing_mcp_server: "This server is gone already.",
};

function mcpErrorMessage(error: unknown, fallback: string): string {
  const raw = error instanceof Error ? error.message.trim() : "";
  return MESSAGES[raw.split(":")[0]] ?? (userErrorMessage(error, fallback).trim() || fallback);
}

/** Tools of other makers that an agent may use. Each agent keeps them in its own file. */
export function McpSettingsPane({ broker }: { broker: BrokerClient }) {
  const [targets, setTargets] = useState<McpTarget[] | null>(null);
  const [selectedKey, setSelectedKey] = useState("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [editing, setEditing] = useState<"new" | McpServerSummary | null>(null);
  const [draft, setDraft] = useState<McpEditorDraft>(emptyMcpDraft);
  const [removing, setRemoving] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const nameRef = useRef<HTMLInputElement | null>(null);
  const connected = broker.status === "connected";

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const result = (await broker.request("mcp.inspect")) as McpInspectResult;
      const all = Array.isArray(result?.targets) ? result.targets : [];
      const found = all.filter((item) => MAIN_FILES.includes(item.relative_path) || item.server_count > 0).sort(
        (left, right) => Number(right.exists) - Number(left.exists) || left.label.localeCompare(right.label),
      );
      setTargets(found);
      setLoadError(null);
      setSelectedKey((current) =>
        found.some((target) => mcpTargetKey(target) === current)
          ? current
          : found.length ? mcpTargetKey(found.find((target) => target.server_count > 0) ?? found[0]) : "",
      );
    } catch (caught) {
      setLoadError(mcpErrorMessage(caught, "Could not load the servers."));
    } finally {
      setLoading(false);
    }
  }, [broker]);

  useEffect(() => {
    if (connected) void load();
  }, [connected, load]);

  useEffect(() => {
    if (editing === "new") nameRef.current?.focus();
  }, [editing]);

  const target = useMemo(() => targets?.find((item) => mcpTargetKey(item) === selectedKey) ?? null, [selectedKey, targets]);

  const close = () => {
    setEditing(null);
    setRemoving(null);
    setError(null);
    setDraft(emptyMcpDraft());
  };

  const write = async (payload: McpMutationPayload, done: string) => {
    if (!target) return;
    const file = { harness_id: target.harness_id, relative_path: target.relative_path };
    setSaving(true);
    setError(null);
    try {
      const change = (await broker.request("mcp.diff", { ...file, ...payload })) as McpDiffPreview;
      if (change.changed) {
        await broker.request("mcp.apply", {
          ...file,
          confirmed: true,
          base_sha256: change.base_sha256,
          next_sha256: change.next_sha256,
          ...payload,
        });
      }
      close();
      toast.success(done);
    } catch (caught) {
      setError(mcpErrorMessage(caught, "Could not save the change."));
    } finally {
      setSaving(false);
      await load();
    }
  };

  const save = () => {
    if (!target) return;
    const change = buildMcpMutation(target, draft, editing === "new" ? undefined : editing ?? undefined);
    if (!change.ok) {
      setError(change.error);
      return;
    }
    void write(change.payload, editing === "new" ? `${draft.serverName} added to ${target.label}` : `${draft.serverName} saved`);
  };

  if (!connected) return <EmptyState title="OpenBrowser is not connected" />;
  if (loadError) {
    return (
      <div className="resource-state resource-state-error" role="alert" data-testid="settings-mcp-pane">
        <span>{loadError}</span>
        <Button variant="secondary" size="sm" data-testid="mcp-retry" loading={loading} onClick={() => void load()}>Try again</Button>
      </div>
    );
  }
  if (!targets) return <div data-testid="settings-mcp-pane"><Skeleton rows={4} label="Loading the servers" /></div>;
  if (!target) return <div data-testid="settings-mcp-pane"><EmptyState title="No agent found" detail="Install an agent first." /></div>;

  const set = (patch: Partial<McpEditorDraft>) => setDraft((current) => ({ ...current, ...patch }));
  const existing = editing !== null && editing !== "new" ? editing : null;
  const argsLocked = existing ? isServerArgsTruncated(existing) : false;
  const text = (label: string, key: "envText" | "headersText" | "argsText", placeholder: string, testid: string, locked = false) => (
    <label className="mcp-field">
      <span>{label}</span>
      <textarea
        className="input"
        data-testid={testid}
        rows={2}
        value={draft[key]}
        placeholder={placeholder}
        disabled={locked}
        spellCheck={false}
        onChange={(event) => set({ [key]: event.target.value })}
      />
    </label>
  );

  return (
    <div className="mcp-pane" data-testid="settings-mcp-pane">
      <p className="settings-note">Extra tools for your agents. Each agent has its own list.</p>
      <div className="settings-choice mcp-agents" role="group" aria-label="Agent">
        {targets.map((item) => (
          <button
            key={mcpTargetKey(item)}
            type="button"
            data-testid={mcpTargetTestId(item)}
            aria-pressed={item === target}
            title={item.relative_path}
            onClick={() => {
              setSelectedKey(mcpTargetKey(item));
              close();
            }}
          >
            {item.label}
          </button>
        ))}
      </div>

      {!target.safe_to_edit ? (
        <p className="settings-error" role="alert" data-testid="mcp-target-error">OpenBrowser cannot change this file safely.</p>
      ) : (
        <>
          <ul className="session-list">
            {target.servers.map((server) => (
              <li key={server.name} data-testid={`mcp-server-${server.name}`}>
                <span className="mcp-server">
                  {server.name}
                  {server.enabled ? null : <span className="muted">Turned off</span>}
                  <code className="muted">{describeServer(server)}</code>
                  {server.env_keys.length + server.header_keys.length > 0 ? (
                    <span className="muted">Hidden values: {[...server.env_keys, ...server.header_keys].join(", ")}</span>
                  ) : null}
                </span>
                {removing === server.name ? (
                  <span className="row-actions">
                    <Button size="sm" variant="danger" loading={saving} data-testid={`mcp-remove-confirm-${server.name}`} onClick={() => void write(buildMcpRemovePayload(server.name), `${server.name} removed`)}>
                      Remove from {target.label}
                    </Button>
                    <Button size="sm" variant="secondary" disabled={saving} onClick={close}>Keep it</Button>
                  </span>
                ) : (
                  <span className="row-actions">
                    <Button
                      size="sm"
                      variant="secondary"
                      data-testid={`mcp-edit-${server.name}`}
                      aria-label={`Edit ${server.name}`}
                      onClick={() => {
                        close();
                        setDraft(draftFromServer(server));
                        setEditing(server);
                      }}
                    >
                      Edit
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      data-testid={`mcp-remove-${server.name}`}
                      aria-label={`Remove ${server.name}`}
                      onClick={() => {
                        close();
                        setRemoving(server.name);
                      }}
                    >
                      Remove
                    </Button>
                  </span>
                )}
              </li>
            ))}
          </ul>
          {target.servers.length === 0 && !editing ? <p className="settings-note">{target.label} has no servers.</p> : null}

          {editing ? (
            <form
              className="mcp-form"
              data-testid="mcp-form"
              onSubmit={(event) => {
                event.preventDefault();
                save();
              }}
            >
              <label className="mcp-field">
                <span>Name</span>
                <Input ref={nameRef} data-testid="mcp-server-name" value={draft.serverName} disabled={existing !== null} autoComplete="off" spellCheck={false} onChange={(event) => set({ serverName: event.target.value })} />
              </label>
              <label className="mcp-field">
                <span>Where it runs</span>
                <Select data-testid="mcp-transport-select" value={draft.transport} disabled={!target.supports_remote || existing !== null} onChange={(event) => set({ transport: event.target.value === "remote" ? "remote" : "local" })}>
                  <option value="local">On this computer</option>
                  {target.supports_remote ? <option value="remote">On the web</option> : null}
                </Select>
              </label>
              {draft.transport === "local" ? (
                <>
                  <label className="mcp-field">
                    <span>Command</span>
                    <Input data-testid="mcp-command-input" value={draft.command} autoComplete="off" spellCheck={false} onChange={(event) => set({ command: event.target.value })} />
                  </label>
                  {text("Arguments", "argsText", argsLocked ? "This list is too long to change here" : "One on each line", "mcp-args-input", argsLocked)}
                </>
              ) : (
                <label className="mcp-field">
                  <span>Address</span>
                  <Input data-testid="mcp-url-input" value={draft.url} placeholder="https://example.com/mcp" autoComplete="off" spellCheck={false} onChange={(event) => set({ url: event.target.value })} />
                </label>
              )}
              {draft.transport === "local"
                ? text("Environment variables", "envText", existing?.env_keys.length ? "Saved values stay when this is empty" : "NAME=value, one on each line", "mcp-env-input")
                : text("Headers", "headersText", existing?.header_keys.length ? "Saved values stay when this is empty" : "Name=value, one on each line", "mcp-headers-input")}
              {target.supports_enabled_toggle ? (
                <label className="settings-row">
                  <span>Turned on</span>
                  <input type="checkbox" data-testid="mcp-enabled-toggle" checked={draft.enabled} onChange={(event) => set({ enabled: event.target.checked })} />
                </label>
              ) : null}
              <div className="row-actions">
                <Button type="submit" variant="primary" size="sm" data-testid="mcp-save" loading={saving}>{existing ? "Save server" : `Add to ${target.label}`}</Button>
                <Button type="button" variant="secondary" size="sm" data-testid="mcp-cancel" disabled={saving} onClick={close}>Cancel</Button>
              </div>
            </form>
          ) : (
            <div className="row-actions">
              <Button
                size="sm"
                variant="secondary"
                data-testid="mcp-add-server"
                onClick={() => {
                  close();
                  setEditing("new");
                }}
              >
                Add a server
              </Button>
              {target.servers.some((server) => server.name === "openbrowser") ? null : (
                <Button
                  size="sm"
                  variant="secondary"
                  data-testid="mcp-add-openbrowser"
                  loading={saving}
                  onClick={() => {
                    const change = buildMcpMutation(target, openBrowserMcpDraft());
                    if (change.ok) void write(change.payload, `OpenBrowser added to ${target.label}`);
                  }}
                >
                  Add OpenBrowser
                </Button>
              )}
              {loading ? <LoadingState>Loading</LoadingState> : null}
            </div>
          )}
          {error ? <p className="settings-error" role="alert" data-testid="mcp-action-error">{error}</p> : null}
        </>
      )}
    </div>
  );
}
