import { describe, expect, it, vi } from "vitest";
import { DEFAULT_BLOCKED_SITES } from "./blocked-sites";
import { handleAgentTabsRequest, agentLabel, type AgentRequestEnv } from "./agent-tabs-request";
import type { AgentTabsPort, PortTab } from "./agent-tabs";

function tab(id: number, url: string): PortTab {
  return { id, windowId: 1, index: id, title: `T${id}`, url, active: false, pinned: false, audible: false, mutedInfo: { muted: false }, groupId: -1 };
}

function setup(preferences: Record<string, unknown> = {}, tabs: PortTab[] = [tab(1, "https://example.com/"), tab(2, "https://www.paypal.com/")]) {
  const live = new Map(tabs.map((item) => [item.id, item]));
  const actions: Array<Record<string, unknown>> = [];
  const closed: Array<{ by: string; count: number }> = [];
  const used: number[][] = [];
  const port = {
    workspaceUrl: "chrome-extension://abc/workspace.html",
    list: async () => [...live.values()],
    get: async (id: number) => {
      const found = live.get(id);
      if (!found) throw new Error("no tab");
      return found;
    },
    remove: vi.fn(async (ids: number[]) => ids.forEach((id) => live.delete(id))),
    readText: async () => ({ text: "page text", total: 9 }),
  } as unknown as AgentTabsPort;
  const env: AgentRequestEnv = {
    port,
    preferences: () => preferences,
    names: { nameOf: () => null, setName: () => undefined },
    record: (action) => actions.push(action),
    onClosed: (by, items) => closed.push({ by, count: items.length }),
    onUsed: (ids) => used.push(ids),
  };
  return { env, actions, closed, used, port };
}

describe("agentLabel", () => {
  it("names the agent in plain words", () => {
    expect(agentLabel("codex")).toBe("Codex");
    expect(agentLabel("claude-code")).toBe("Claude Code");
    expect(agentLabel("opencode")).toBe("OpenCode");
    expect(agentLabel("cursor")).toBe("Cursor");
    expect(agentLabel("something-else")).toBe("An agent");
  });
});

describe("handleAgentTabsRequest", () => {
  it("answers a list and uses the default blocked sites when none were saved", async () => {
    const { env } = setup();
    const result = await handleAgentTabsRequest(env, { tool: "tabs_list", input: {}, run_id: "r1", harness_id: "codex" });
    expect(result.tabs[0].title).toBe("T1");
    expect(result.tabs[1]).toEqual({ tab_id: 2, blocked: true });
    expect(DEFAULT_BLOCKED_SITES).toContain("paypal.com");
  });

  it("uses the list the person saved, even an empty one", async () => {
    const { env } = setup({ blocked_sites: [] });
    const result = await handleAgentTabsRequest(env, { tool: "tabs_list", input: {}, run_id: "r1", harness_id: "codex" });
    expect(result.tabs[1].title).toBe("T2");
  });

  it("refuses everything when the switch is off", async () => {
    const { env } = setup({ agent_browser_access: false });
    await expect(handleAgentTabsRequest(env, { tool: "tabs_list", input: {}, run_id: "r1", harness_id: "codex" })).rejects.toThrow(
      "Agents may not use your tabs. Turn this on in Settings, Browser.",
    );
  });

  it("writes one row to the log for each call, with the agent and the outcome", async () => {
    const { env, actions } = setup();
    await handleAgentTabsRequest(env, { tool: "tabs_list", input: {}, run_id: "r1", harness_id: "codex" });
    await handleAgentTabsRequest(env, { tool: "tabs_read", input: { tab_id: 2 }, run_id: "r1", harness_id: "codex" });
    await expect(handleAgentTabsRequest(env, { tool: "tabs_read", input: { tab_id: 77 }, run_id: "r1", harness_id: "codex" })).rejects.toThrow();
    expect(actions).toHaveLength(3);
    expect(actions[0]).toMatchObject({ action: "list", requested_by: "agent", outcome: "ok", run_id: "r1", agent: "Codex" });
    expect(actions[1]).toMatchObject({ action: "read", outcome: "rejected", error_code: "blocked_site", tab_id: 2 });
    expect(actions[2]).toMatchObject({ action: "read", outcome: "failed", tab_id: 77 });
  });

  it("tells the shell what was closed and by which agent, so Undo can show", async () => {
    const { env, closed } = setup({ blocked_sites: [] });
    await handleAgentTabsRequest(env, { tool: "tabs_close", input: { tab_ids: [1, 2] }, run_id: "r1", harness_id: "claude-code" });
    expect(closed).toEqual([{ by: "Claude Code", count: 2 }]);
  });

  it("tells the shell which tabs the agent used, so they get a mark", async () => {
    const { env, used } = setup({ blocked_sites: [] });
    await handleAgentTabsRequest(env, { tool: "tabs_read", input: { tab_id: 1 }, run_id: "r1", harness_id: "codex" });
    expect(used).toEqual([[1]]);
  });

  it("rejects a request that is not shaped like a tool call", async () => {
    const { env } = setup();
    await expect(handleAgentTabsRequest(env, { tool: 5 } as never)).rejects.toThrow("The tab tool call was not understood.");
    await expect(handleAgentTabsRequest(env, undefined as never)).rejects.toThrow("The tab tool call was not understood.");
  });

  it("gives the drawing guide even when the person switched tab use off, and touches no tab", async () => {
    const { env, actions, port } = setup({ agent_browser_access: false });
    const list = vi.spyOn(port, "list");
    const result = await handleAgentTabsRequest(env, { tool: "ui_guide", input: {}, run_id: "r1", harness_id: "codex" });
    expect(result.guide).toContain("```mermaid");
    expect(result.guide).toContain("ui_check");
    expect(list).not.toHaveBeenCalled();
    expect(actions).toEqual([]);
  });

  it("checks a block for an agent and answers what is wrong with the line of a diagram", async () => {
    const { env } = setup({ agent_browser_access: false });
    const good = await handleAgentTabsRequest(env, { tool: "ui_check", input: { kind: "chart", source: '{"type":"bar","labels":["A"],"series":[{"name":"x","values":[1]}]}' }, run_id: "r1", harness_id: "codex" });
    expect(good).toEqual({ ok: true, summary: "bar chart, 1 label, 1 series" });
    const bad = await handleAgentTabsRequest(env, { tool: "ui_check", input: { kind: "chart", source: '{"type":"pie"}' }, run_id: "r1", harness_id: "codex" });
    expect(bad.ok).toBe(false);
    expect(bad.error).toContain('"pie"');
  });

  it("refuses a check that names no kind or sends no source", async () => {
    const { env } = setup();
    await expect(handleAgentTabsRequest(env, { tool: "ui_check", input: { source: "x" }, run_id: "r1", harness_id: "codex" })).rejects.toThrow(/kind/);
    await expect(handleAgentTabsRequest(env, { tool: "ui_check", input: { kind: "chart" }, run_id: "r1", harness_id: "codex" })).rejects.toThrow(/source/);
  });
});
