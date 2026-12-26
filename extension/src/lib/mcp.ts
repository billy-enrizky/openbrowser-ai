export interface McpServerSummary {
  name: string;
  transport: string;
  enabled: boolean;
  command: string;
  args: string[];
  url: string | null;
  url_field: string | null;
  env_keys: string[];
  header_keys: string[];
  redacted_config: Record<string, unknown> | unknown;
}

export interface McpTarget extends McpTargetLike {
  exists: boolean;
  readable: boolean;
  safe_to_edit: boolean;
  server_count: number;
  servers: McpServerSummary[];
  error_code?: string | null;
  error_message?: string | null;
}

export interface McpTargetLike {
  harness_id: string;
  relative_path: string;
  label: string;
  format: string;
  servers_key: string;
  command_style: string;
  env_field: string;
  headers_field: string;
  remote_url_field: string;
  supports_remote: boolean;
  supports_enabled_toggle: boolean;
}

export interface McpInspectResult {
  targets: McpTarget[];
}

export interface McpDiffPreview {
  harness_id: string;
  relative_path: string;
  servers_key: string;
  base_sha256: string;
  next_sha256: string;
  added_servers: string[];
  updated_servers: string[];
  removed_servers: string[];
  preserved_unknown_keys: string[];
  redacted_before: Record<string, unknown>;
  redacted_after: Record<string, unknown>;
  changed: boolean;
}

export interface McpApplyReceipt {
  applied: boolean;
  changed: boolean;
  harness_id: string;
  relative_path: string;
  servers_key: string;
  base_sha256: string;
  next_sha256: string;
  added_servers: string[];
  updated_servers: string[];
  removed_servers: string[];
  preserved_unknown_keys: string[];
  receipt_id: string;
  applied_at_ms: number;
}

export interface McpEditorDraft {
  serverName: string;
  transport: "local" | "remote";
  command: string;
  argsText: string;
  url: string;
  envText: string;
  headersText: string;
  enabled: boolean;
}

export type McpMutationPayload = {
  servers?: Record<string, unknown>;
  server_patches?: Record<string, unknown>;
  remove?: string[];
};

export type McpMutationResult =
  | { ok: true; payload: McpMutationPayload }
  | { ok: false; error: string };

export function mcpTargetKey(target: Pick<McpTargetLike, "harness_id" | "relative_path">): string {
  return `${target.harness_id}:${target.relative_path}`;
}

export function emptyMcpDraft(): McpEditorDraft {
  return {
    serverName: "",
    transport: "local",
    command: "",
    argsText: "",
    url: "",
    envText: "",
    headersText: "",
    enabled: true,
  };
}

export function openBrowserMcpDraft(): McpEditorDraft {
  return {
    serverName: "openbrowser",
    transport: "local",
    command: "openbrowser-ai",
    argsText: "--mcp",
    url: "",
    envText: "",
    headersText: "",
    enabled: true,
  };
}

export function draftFromServer(server: McpServerSummary): McpEditorDraft {
  return {
    serverName: server.name,
    transport: server.url || server.transport === "http" ? "remote" : "local",
    command: server.command,
    argsText: server.args.join("\n"),
    url: server.url ?? "",
    envText: "",
    headersText: "",
    enabled: server.enabled,
  };
}

export function parseArgumentLines(text: string): string[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

export function isServerArgsTruncated(server: McpServerSummary): boolean {
  const config = server.redacted_config;
  if (!config || typeof config !== "object" || Array.isArray(config)) return false;
  const record = config as Record<string, unknown>;
  if (Array.isArray(record.command)) {
    return Math.max(0, record.command.length - 1) > server.args.length;
  }
  if (Array.isArray(record.args)) {
    return record.args.length > server.args.length;
  }
  return false;
}

export type KeyValueParseResult =
  | { ok: true; value?: Record<string, string> }
  | { ok: false; error: string };

const KEY_PATTERN = /^[A-Za-z_][A-Za-z0-9_.-]{0,127}$/;

export function parseKeyValueLines(text: string): KeyValueParseResult {
  const values: Record<string, string> = {};
  const seen = new Set<string>();
  const lines = text.split(/\r?\n/);
  let count = 0;
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index].trim();
    if (!line) continue;
    const separator = line.indexOf("=");
    if (separator <= 0) {
      return { ok: false, error: `Line ${index + 1} must use KEY=value.` };
    }
    const key = line.slice(0, separator).trim();
    const value = line.slice(separator + 1).trim();
    if (!KEY_PATTERN.test(key)) {
      return { ok: false, error: `Line ${index + 1} has an invalid key name.` };
    }
    if (seen.has(key)) {
      return { ok: false, error: `Line ${index + 1} duplicates ${key}.` };
    }
    seen.add(key);
    values[key] = value;
    count += 1;
    if (count > 128) {
      return { ok: false, error: "Environment and header maps support at most 128 entries." };
    }
  }
  return count > 0 ? { ok: true, value: values } : { ok: true };
}

export function isValidMcpServerName(name: string): boolean {
  if (name.length === 0 || name.length > 128 || name.trim() !== name) return false;
  for (let index = 0; index < name.length; index += 1) {
    const code = name.charCodeAt(index);
    if (code <= 0x1f || (code >= 0x7f && code <= 0x9f)) return false;
  }
  return true;
}

export function isValidMcpUrl(raw: string): boolean {
  try {
    const url = new URL(raw);
    if (!["http:", "https:", "ws:", "wss:"].includes(url.protocol)) return false;
    if (url.username || url.password) return false;
    return true;
  } catch {
    return false;
  }
}

function sameStringArray(left: string[], right: string[]): boolean {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function assignOptional(
  target: Record<string, unknown>,
  field: string,
  value: Record<string, string> | undefined,
) {
  if (value !== undefined) target[field] = value;
}

function buildNewServerSpec(
  target: McpTarget,
  draft: McpEditorDraft,
  env: Record<string, string> | undefined,
  headers: Record<string, string> | undefined,
): Record<string, unknown> {
  const command = draft.command.trim();
  const args = parseArgumentLines(draft.argsText);
  const url = draft.url.trim();
  if (draft.transport === "local") {
    const spec: Record<string, unknown> =
      target.command_style === "argv_array"
        ? { type: "local", command: [command, ...args] }
        : { command, args };
    assignOptional(spec, target.env_field, env);
    if (target.supports_enabled_toggle) spec.enabled = draft.enabled;
    return spec;
  }
  const spec: Record<string, unknown> =
    target.command_style === "argv_array"
      ? { type: "remote", [target.remote_url_field]: url }
      : { [target.remote_url_field]: url };
  assignOptional(spec, target.headers_field, headers);
  if (target.supports_enabled_toggle) spec.enabled = draft.enabled;
  return spec;
}

export function buildMcpMutation(
  target: McpTarget,
  draft: McpEditorDraft,
  existing?: McpServerSummary,
): McpMutationResult {
  const name = draft.serverName;
  if (!isValidMcpServerName(name)) {
    return { ok: false, error: "Enter a server name from 1 to 128 characters with no surrounding spaces or control characters." };
  }
  if (!existing && target.servers.some((server) => server.name === name)) {
    return { ok: false, error: `Server ${name} already exists in this config. Choose Edit instead.` };
  }
  if (existing && existing.name !== name) {
    return { ok: false, error: "The server name cannot be changed while editing." };
  }
  const env = parseKeyValueLines(draft.envText);
  if (!env.ok) return env;
  const headers = parseKeyValueLines(draft.headersText);
  if (!headers.ok) return headers;
  const args = parseArgumentLines(draft.argsText);

  if (draft.transport === "local") {
    const command = draft.command.trim();
    if (!command) return { ok: false, error: "Enter the executable for this local MCP server." };
  } else {
    if (!target.supports_remote) return { ok: false, error: "This harness target does not support remote MCP servers." };
    const url = draft.url.trim();
    if (!isValidMcpUrl(url)) {
      return { ok: false, error: "Enter an http, https, ws, or wss URL without embedded credentials." };
    }
  }

  if (!existing) {
    const spec = buildNewServerSpec(target, draft, env.value, headers.value);
    return { ok: true, payload: { servers: { [name]: spec } } };
  }

  if (existing && isServerArgsTruncated(existing) && !sameStringArray(args, existing.args)) {
    return {
      ok: false,
      error: "This server has more arguments than the redacted preview shows. Edit the config file directly to change its argument list.",
    };
  }

  const patch: Record<string, unknown> = {};
  const command = draft.command.trim();
  const url = draft.url.trim();

  if (draft.transport === "local") {
    if (target.command_style === "argv_array") {
      if (command !== existing.command || !sameStringArray(args, existing.args)) {
        patch.command = [command, ...args];
      }
    } else {
      if (command !== existing.command) patch.command = command;
      if (!sameStringArray(args, existing.args)) patch.args = args;
    }
    assignOptional(patch, target.env_field, env.value);
  } else {
    const urlField = existing.url_field || target.remote_url_field;
    if (url !== (existing.url ?? "")) patch[urlField] = url;
    assignOptional(patch, target.headers_field, headers.value);
  }
  if (target.supports_enabled_toggle && draft.enabled !== existing.enabled) {
    patch.enabled = draft.enabled;
  }
  if (Object.keys(patch).length === 0) {
    return { ok: false, error: "No changes to preview. Edit a field or cancel." };
  }
  return { ok: true, payload: { server_patches: { [name]: patch } } };
}

export function buildMcpRemovePayload(name: string): McpMutationPayload {
  return { remove: [name] };
}

export function describeServer(server: McpServerSummary): string {
  if (server.url) return server.url;
  if (server.command) {
    return server.args.length ? `${server.command} ${server.args.join(" ")}` : server.command;
  }
  return server.transport === "unknown" ? "Unrecognized server specification" : "No endpoint recorded";
}

export function countChanged(preview: McpDiffPreview): number {
  return preview.added_servers.length + preview.updated_servers.length + preview.removed_servers.length;
}

export function mcpTargetTestId(target: Pick<McpTargetLike, "harness_id" | "relative_path">): string {
  const suffix = target.relative_path.replace(/[^A-Za-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return `mcp-target-${target.harness_id}-${suffix}`;
}
