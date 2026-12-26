import { describe, expect, it } from "vitest";
import {
  buildMcpMutation,
  buildMcpRemovePayload,
  countChanged,
  describeServer,
  draftFromServer,
  emptyMcpDraft,
  isServerArgsTruncated,
  isValidMcpServerName,
  isValidMcpUrl,
  mcpTargetKey,
  mcpTargetTestId,
  openBrowserMcpDraft,
  parseArgumentLines,
  parseKeyValueLines,
  type McpDiffPreview,
  type McpServerSummary,
  type McpTarget,
} from "./mcp";

const baseTarget: McpTarget = {
  harness_id: "codex",
  relative_path: ".codex/config.toml",
  label: "Codex",
  format: "toml",
  servers_key: "mcp_servers",
  command_style: "string_args",
  env_field: "env",
  headers_field: "headers",
  remote_url_field: "url",
  supports_remote: true,
  supports_enabled_toggle: false,
  exists: true,
  readable: true,
  safe_to_edit: true,
  server_count: 0,
  servers: [],
};

const antigravityTarget: McpTarget = {
  ...baseTarget,
  harness_id: "antigravity",
  relative_path: ".gemini/config/mcp_config.json",
  label: "Antigravity MCP config",
  format: "json",
  servers_key: "mcpServers",
  remote_url_field: "serverUrl",
};

const openCodeTarget: McpTarget = {
  ...baseTarget,
  harness_id: "opencode",
  relative_path: ".config/opencode/opencode.json",
  label: "OpenCode",
  format: "json",
  servers_key: "mcp",
  command_style: "argv_array",
  env_field: "environment",
  headers_field: "http_headers",
  supports_enabled_toggle: true,
};

function server(overrides: Partial<McpServerSummary> = {}): McpServerSummary {
  return {
    name: "existing",
    transport: "stdio",
    enabled: true,
    command: "node",
    args: ["server.js", "--stdio"],
    url: null,
    url_field: null,
    env_keys: ["API_TOKEN"],
    header_keys: [],
    redacted_config: { command: "node" },
    ...overrides,
  };
}

describe("mcp helpers", () => {
  it("parses argument lines and key-value maps without echoing secret values in errors", () => {
    expect(parseArgumentLines(" --mcp \n\n--verbose\r\n")).toEqual(["--mcp", "--verbose"]);
    expect(parseKeyValueLines("TOKEN=sk-canary-value\nEMPTY=\n")).toEqual({
      ok: true,
      value: { TOKEN: "sk-canary-value", EMPTY: "" },
    });
    expect(parseKeyValueLines("  \n")).toEqual({ ok: true });
    expect(parseKeyValueLines("NO_SEPARATOR")).toEqual({ ok: false, error: "Line 1 must use KEY=value." });
    const invalid = parseKeyValueLines("GOOD=one\nBAD KEY=super-secret-value");
    expect(invalid.ok).toBe(false);
    if (!invalid.ok) {
      expect(invalid.error).toBe("Line 2 has an invalid key name.");
      expect(invalid.error).not.toContain("super-secret-value");
    }
    expect(parseKeyValueLines("TOKEN=one\nTOKEN=two")).toEqual({
      ok: false,
      error: "Line 2 duplicates TOKEN.",
    });
  });

  it("validates server names and URLs with the same boundaries the broker enforces", () => {
    expect(isValidMcpServerName("openbrowser")).toBe(true);
    expect(isValidMcpServerName("team.server-1")).toBe(true);
    expect(isValidMcpServerName("")).toBe(false);
    expect(isValidMcpServerName(" openbrowser")).toBe(false);
    expect(isValidMcpServerName("openbrowser ")).toBe(false);
    expect(isValidMcpServerName("bad\nname")).toBe(false);
    expect(isValidMcpServerName("a".repeat(129))).toBe(false);
    expect(isValidMcpUrl("https://example.com/mcp")).toBe(true);
    expect(isValidMcpUrl("wss://example.com/mcp")).toBe(true);
    expect(isValidMcpUrl("file:///tmp/mcp.sock")).toBe(false);
    expect(isValidMcpUrl("https://user:pass@example.com/mcp")).toBe(false);
    expect(isValidMcpUrl("not a url")).toBe(false);
  });

  it("builds add payloads from target capabilities for command, remote, and argv-array targets", () => {
    const local = buildMcpMutation(
      baseTarget,
      {
        ...emptyMcpDraft(),
        serverName: "openbrowser",
        command: "openbrowser-ai",
        argsText: "--mcp\n--log-level\ndebug",
        envText: "OPENBROWSER_TOKEN=secret-value",
      },
    );
    expect(local).toEqual({
      ok: true,
      payload: {
        servers: {
          openbrowser: {
            command: "openbrowser-ai",
            args: ["--mcp", "--log-level", "debug"],
            env: { OPENBROWSER_TOKEN: "secret-value" },
          },
        },
      },
    });

    const remote = buildMcpMutation(antigravityTarget, {
      ...emptyMcpDraft(),
      serverName: "docs",
      transport: "remote",
      url: "https://mcp.example.com/docs",
      headersText: "Authorization=Bearer redacted-test",
    });
    expect(remote).toEqual({
      ok: true,
      payload: {
        servers: {
          docs: {
            serverUrl: "https://mcp.example.com/docs",
            headers: { Authorization: "Bearer redacted-test" },
          },
        },
      },
    });

    const openCodeLocal = buildMcpMutation(openCodeTarget, {
      ...emptyMcpDraft(),
      serverName: "workspace",
      command: "openbrowser-mcp",
      argsText: "--root\n/tmp/project",
      envText: "MODE=strict",
      enabled: false,
    });
    expect(openCodeLocal).toEqual({
      ok: true,
      payload: {
        servers: {
          workspace: {
            type: "local",
            command: ["openbrowser-mcp", "--root", "/tmp/project"],
            environment: { MODE: "strict" },
            enabled: false,
          },
        },
      },
    });

    const openCodeRemote = buildMcpMutation(openCodeTarget, {
      ...emptyMcpDraft(),
      serverName: "cloud",
      transport: "remote",
      url: "ws://127.0.0.1:9090/mcp",
      headersText: "X-Workspace=alpha",
      enabled: true,
    });
    expect(openCodeRemote).toEqual({
      ok: true,
      payload: {
        servers: {
          cloud: {
            type: "remote",
            url: "ws://127.0.0.1:9090/mcp",
            http_headers: { "X-Workspace": "alpha" },
            enabled: true,
          },
        },
      },
    });
  });

  it("refuses invalid adds, duplicates, unsupported transports, and unchanged edits", () => {
    expect(buildMcpMutation(baseTarget, { ...emptyMcpDraft(), serverName: " padded" })).toEqual({
      ok: false,
      error: "Enter a server name from 1 to 128 characters with no surrounding spaces or control characters.",
    });
    expect(
      buildMcpMutation(
        { ...baseTarget, servers: [server({ name: "openbrowser" })] },
        { ...openBrowserMcpDraft() },
      ),
    ).toEqual({ ok: false, error: "Server openbrowser already exists in this config. Choose Edit instead." });
    expect(buildMcpMutation(baseTarget, { ...emptyMcpDraft(), serverName: "local" })).toEqual({
      ok: false,
      error: "Enter the executable for this local MCP server.",
    });
    expect(
      buildMcpMutation(baseTarget, {
        ...emptyMcpDraft(),
        serverName: "remote",
        transport: "remote",
        url: "https://user:pass@example.com/mcp",
      }),
    ).toEqual({
      ok: false,
      error: "Enter an http, https, ws, or wss URL without embedded credentials.",
    });
    expect(
      buildMcpMutation(
        { ...baseTarget, supports_remote: false },
        { ...emptyMcpDraft(), serverName: "remote", transport: "remote", url: "https://example.com/mcp" },
      ),
    ).toEqual({ ok: false, error: "This harness target does not support remote MCP servers." });

    const existing = server();
    const unchanged = buildMcpMutation(baseTarget, draftFromServer(existing), existing);
    expect(unchanged).toEqual({ ok: false, error: "No changes to preview. Edit a field or cancel." });

    const renamed = buildMcpMutation(
      baseTarget,
      { ...draftFromServer(existing), serverName: "renamed" },
      existing,
    );
    expect(renamed).toEqual({ ok: false, error: "The server name cannot be changed while editing." });
  });

  it("builds patches that preserve hidden env and headers and only send changed fields", () => {
    const existing = server();
    const argsOnly = buildMcpMutation(
      baseTarget,
      { ...draftFromServer(existing), argsText: "server.js\n--verbose" },
      existing,
    );
    expect(argsOnly).toEqual({ ok: true, payload: { server_patches: { existing: { args: ["server.js", "--verbose"] } } } });

    const replacementEnv = buildMcpMutation(
      baseTarget,
      { ...draftFromServer(existing), envText: "API_TOKEN=replacement" },
      existing,
    );
    expect(replacementEnv).toEqual({
      ok: true,
      payload: { server_patches: { existing: { env: { API_TOKEN: "replacement" } } } },
    });

    const remoteExisting = server({
      name: "docs",
      transport: "http",
      command: "",
      args: [],
      url: "https://mcp.example.com/docs",
      url_field: "serverUrl",
      env_keys: [],
      header_keys: ["Authorization"],
    });
    expect(draftFromServer(remoteExisting)).toMatchObject({
      serverName: "docs",
      transport: "remote",
      url: "https://mcp.example.com/docs",
      headersText: "",
      envText: "",
    });
    const headerOnly = buildMcpMutation(
      antigravityTarget,
      { ...draftFromServer(remoteExisting), headersText: "X-Team=platform" },
      remoteExisting,
    );
    expect(headerOnly).toEqual({
      ok: true,
      payload: { server_patches: { docs: { headers: { "X-Team": "platform" } } } },
    });

    const openCodeExisting = server({
      name: "workspace",
      command: "openbrowser-mcp",
      args: ["--root", "/tmp/project"],
      env_keys: [],
      enabled: true,
    });
    const toggled = buildMcpMutation(
      openCodeTarget,
      { ...draftFromServer(openCodeExisting), enabled: false },
      openCodeExisting,
    );
    expect(toggled).toEqual({ ok: true, payload: { server_patches: { workspace: { enabled: false } } } });

    const argvChanged = buildMcpMutation(
      openCodeTarget,
      { ...draftFromServer(openCodeExisting), argsText: "--root\n/tmp/other" },
      openCodeExisting,
    );
    expect(argvChanged).toEqual({
      ok: true,
      payload: { server_patches: { workspace: { command: ["openbrowser-mcp", "--root", "/tmp/other"] } } },
    });
  });

  it("detects truncated discovery arguments and refuses edits that would drop the hidden tail", () => {
    const truncated = server({
      args: ["a", "b", "c", "d", "e", "f", "g", "h"],
      redacted_config: { command: "node", args: ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"] },
    });
    expect(isServerArgsTruncated(truncated)).toBe(true);
    expect(isServerArgsTruncated(server())).toBe(false);
    expect(
      buildMcpMutation(
        baseTarget,
        { ...draftFromServer(truncated), argsText: "a\nchanged" },
        truncated,
      ),
    ).toEqual({
      ok: false,
      error: "This server has more arguments than the redacted preview shows. Edit the config file directly to change its argument list.",
    });
    expect(
      buildMcpMutation(
        baseTarget,
        { ...draftFromServer(truncated), envText: "API_TOKEN=replacement" },
        truncated,
      ),
    ).toEqual({
      ok: true,
      payload: { server_patches: { existing: { env: { API_TOKEN: "replacement" } } } },
    });
    const openCodeTruncated = server({
      command: "node",
      args: ["one", "two", "three", "four", "five", "six", "seven", "eight"],
      redacted_config: { type: "local", command: ["node", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"] },
    });
    expect(isServerArgsTruncated(openCodeTruncated)).toBe(true);
  });

  it("builds remove payloads and stable display and test identifiers", () => {
    expect(buildMcpRemovePayload("openbrowser")).toEqual({ remove: ["openbrowser"] });
    expect(mcpTargetKey(antigravityTarget)).toBe("antigravity:.gemini/config/mcp_config.json");
    expect(mcpTargetTestId(antigravityTarget)).toBe("mcp-target-antigravity-gemini-config-mcp-config-json");
    expect(describeServer(server())).toBe("node server.js --stdio");
    expect(describeServer(server({ args: [] }))).toBe("node");
    expect(describeServer(server({ command: "", args: [], url: "https://example.com/mcp" }))).toBe("https://example.com/mcp");
    expect(describeServer(server({ command: "", args: [], transport: "unknown" }))).toBe("Unrecognized server specification");
    const preview: McpDiffPreview = {
      harness_id: "codex",
      relative_path: ".codex/config.toml",
      servers_key: "mcp_servers",
      base_sha256: "a",
      next_sha256: "b",
      added_servers: ["one"],
      updated_servers: ["two", "three"],
      removed_servers: ["four"],
      preserved_unknown_keys: [],
      redacted_before: {},
      redacted_after: {},
      changed: true,
    };
    expect(countChanged(preview)).toBe(4);
  });
});
