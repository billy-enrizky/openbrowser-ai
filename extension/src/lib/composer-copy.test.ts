import { describe, expect, it } from "vitest";
import { agentHint, CHOICE_HELP, CHOICE_LABEL, effortHint, permissionHint, permissionLabel, profileKeyHint } from "./composer-copy";

const AGENTS = ["codex", "claude-code", "cursor", "opencode", "openbrowser-code", "local-terminal"];
// Permission ids the broker sends for each agent (rust/crates/openbrowser-broker/src/harnesses.rs permission_modes).
const MODES: Record<string, string[]> = {
  codex: ["supervised", "auto-accept-edits", "auto", "full-access"],
  "claude-code": ["supervised", "auto-accept-edits", "auto", "full-access"],
  cursor: ["supervised", "auto", "full-access"],
  opencode: ["supervised", "full-access"],
};

describe("composer copy", () => {
  it("names each choice with one plain word and explains it", () => {
    expect(CHOICE_LABEL).toEqual({ agent: "Agent", profile: "Profile", model: "Model", effort: "Effort", permission: "Access" });
    for (const help of Object.values(CHOICE_HELP)) expect(help.endsWith(".")).toBe(true);
  });

  it("describes every agent", () => {
    for (const id of AGENTS) expect(agentHint(id), id).toBeTruthy();
  });

  it("describes every access level each agent offers", () => {
    for (const [agent, modes] of Object.entries(MODES)) {
      for (const mode of modes) expect(permissionHint(agent, mode), `${agent} ${mode}`).toBeTruthy();
    }
  });

  it("warns about full access in the same words for every agent", () => {
    const hints = new Set(Object.keys(MODES).map((agent) => permissionHint(agent, "full-access")));
    expect(hints.size).toBe(1);
    expect([...hints][0]).toContain("without asking");
  });

  it("describes the effort levels the broker sends", () => {
    for (const id of ["none", "minimal", "low", "medium", "high", "xhigh", "max"]) expect(effortHint(id), id).toBeTruthy();
    expect(effortHint("provider-default")).toBeUndefined();
  });

  it("replaces the broker's jargon names for access levels and keeps unknown ones", () => {
    expect(permissionLabel("opencode", "supervised", "CLI policy")).toBe("Agent default");
    expect(permissionLabel("codex", "supervised", "Read-only")).toBe("Read only");
    expect(permissionLabel("codex", "auto-accept-edits", "Workspace write")).toBe("Edit files");
    expect(permissionLabel("cursor", "full-access", "Full access")).toBe("Full access");
    expect(permissionLabel("local-terminal", "odd-mode", "Odd name")).toBe("Odd name");
  });

  it("says where a missing key goes and stays silent for a profile with no key", () => {
    expect(profileKeyHint(null, undefined)).toBeUndefined();
    expect(profileKeyHint("OPENAI_API_KEY", true)).toBe("Its key is set on this computer");
    expect(profileKeyHint("OPENAI_API_KEY", false)).toContain("Settings, Agents");
  });

  it("uses no dash characters and no jargon words in any hint", () => {
    const all = [
      ...Object.values(CHOICE_HELP),
      ...AGENTS.map((id) => agentHint(id) ?? ""),
      ...Object.entries(MODES).flatMap(([agent, modes]) => modes.map((mode) => permissionHint(agent, mode) ?? "")),
      ...["none", "minimal", "low", "medium", "high", "xhigh", "max"].map((id) => effortHint(id) ?? ""),
      ...Object.entries(MODES).flatMap(([agent, modes]) => modes.map((mode) => permissionLabel(agent, mode, ""))),
      profileKeyHint("OPENAI_API_KEY", false) ?? "",
      profileKeyHint("OPENAI_API_KEY", true) ?? "",
    ];
    for (const text of all) {
      expect(text, text).not.toMatch(/[\u2013\u2014]/);
      expect(text.toLowerCase(), text).not.toMatch(/\b(harness|cli|broker|adapter|token|tokens|flag)\b/);
    }
  });
});
