import { AgentToolError, runAgentTool, type AgentTabsPolicy, type AgentTabsPort, type ClosedTab } from "./agent-tabs";
import { savedBlockedSites } from "./blocked-sites";

const AGENT_NAMES: Record<string, string> = {
  codex: "Codex",
  "claude-code": "Claude Code",
  opencode: "OpenCode",
  cursor: "Cursor",
};

export function agentLabel(harnessId: string): string {
  return AGENT_NAMES[harnessId] ?? "An agent";
}

export interface AgentTabsCall {
  tool: string;
  input: Record<string, unknown>;
  run_id: string;
  harness_id: string;
}

export interface AgentRequestEnv {
  port: AgentTabsPort;
  preferences: () => Record<string, unknown>;
  names: Pick<AgentTabsPolicy, "nameOf" | "setName">;
  /** One row for the log of the Browser tab. */
  record: (action: Record<string, unknown>) => void;
  /** An agent closed these tabs. */
  onClosed: (by: string, tabs: ClosedTab[]) => void;
  /** An agent used these tabs. They get a mark. */
  onUsed: (tabIds: number[]) => void;
}

const ACTION_OF_TOOL: Record<string, string> = {
  tabs_list: "list",
  tabs_read: "read",
  tabs_screenshot: "screenshot",
  tabs_open: "create",
  tabs_change: "navigate",
  tabs_rename: "rename",
  tabs_group: "group",
  tabs_close: "close",
};

function validCall(call: unknown): call is AgentTabsCall {
  if (!call || typeof call !== "object") return false;
  const item = call as Record<string, unknown>;
  return typeof item.tool === "string" && typeof item.run_id === "string" && typeof item.harness_id === "string" && (item.input === undefined || (typeof item.input === "object" && item.input !== null && !Array.isArray(item.input)));
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Result = Record<string, any>;

/** Runs one tab tool for an agent run, under the person's switch and blocked list, and writes the log row. */
export async function handleAgentTabsRequest(env: AgentRequestEnv, call: AgentTabsCall): Promise<Result> {
  if (!validCall(call)) throw new AgentToolError("The tab tool call was not understood.");
  const prefs = env.preferences();
  const by = agentLabel(call.harness_id);
  const input = call.input ?? {};
  const policy: AgentTabsPolicy = {
    enabled: () => prefs.agent_browser_access !== false,
    blocked: () => savedBlockedSites(prefs.blocked_sites),
    nameOf: env.names.nameOf,
    setName: env.names.setName,
  };
  const action = ACTION_OF_TOOL[call.tool] ?? "activity";
  const tabId = typeof input.tab_id === "number" ? input.tab_id : null;
  const base = {
    action,
    requested_by: "agent",
    agent: by,
    run_id: call.run_id,
    tab_id: tabId,
    at_ms: Date.now(),
  };
  try {
    const result = await runAgentTool(env.port, policy, call.tool, input, {
      onClosed: (tabs) => env.onClosed(by, tabs),
      onUsed: (ids) => env.onUsed(ids),
    });
    // A tool that met a blocked site answers only {tab_id, blocked: true}. Group and close name blocked tabs next to the work they did.
    const blocked = result.blocked === true;
    env.record(blocked ? { ...base, outcome: "rejected", error_code: "blocked_site" } : { ...base, outcome: "ok" });
    return result;
  } catch (error) {
    const message = error instanceof Error ? error.message : "The tab tool failed.";
    const off = message.startsWith("Agents may not use your tabs");
    env.record({ ...base, outcome: off ? "rejected" : "failed", error_code: off ? "permission_denied" : error instanceof AgentToolError ? "invalid_request" : "failed" });
    throw error;
  }
}
