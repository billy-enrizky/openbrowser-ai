import { describe, expect, it } from "vitest";
import { checkProgramFeatures, NEEDED_FEATURES, tooOldMessage } from "./program-features";

describe("the features of the program that the page needs", () => {
  it("is current when the program lists every needed feature", () => {
    const report = checkProgramFeatures(NEEDED_FEATURES.map((feature) => feature.id));
    expect(report).toEqual({ current: true, lost: [] });
  });

  it("is current when the program lists more than the page needs", () => {
    expect(checkProgramFeatures([...NEEDED_FEATURES.map((feature) => feature.id), "something_new"]).current).toBe(true);
  });

  it("is too old when the program lists no features, which is what every program from before the list does", () => {
    for (const listed of [undefined, null, [], "agent_tabs", 3, {}]) {
      const report = checkProgramFeatures(listed);
      expect(report.current).toBe(false);
      expect(report.lost).toHaveLength(NEEDED_FEATURES.length);
    }
  });

  it("names exactly the features that are missing", () => {
    const report = checkProgramFeatures(["typed_command", "shell_bash"]);
    expect(report.current).toBe(false);
    expect(report.lost).toEqual(["Agents cannot list, group or close your tabs."]);
  });

  it("ignores entries that are not text", () => {
    const report = checkProgramFeatures([1, null, "agent_tabs", "typed_command", "shell_bash"]);
    expect(report.current).toBe(true);
  });

  it("checks every subset of the needed features, and is current only for the full set", () => {
    const ids = NEEDED_FEATURES.map((feature) => feature.id);
    for (let mask = 0; mask < 1 << ids.length; mask += 1) {
      const listed = ids.filter((_, index) => (mask >> index) & 1);
      const report = checkProgramFeatures(listed);
      expect(report.current).toBe(listed.length === ids.length);
      expect(report.lost).toHaveLength(ids.length - listed.length);
    }
  });

  it("says in one line that the program is older, and what is lost, at most three things", () => {
    const message = tooOldMessage(checkProgramFeatures([]));
    expect(message.startsWith("The OpenBrowser program on this computer is older than this page.")).toBe(true);
    expect(message).toContain("Agents cannot list, group or close your tabs.");
    expect(message.length).toBeLessThan(400);
  });

  it("lists each feature once and gives each a sentence the person can read", () => {
    const ids = NEEDED_FEATURES.map((feature) => feature.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const feature of NEEDED_FEATURES) {
      expect(feature.lost).toMatch(/^[A-Z].*\.$/);
      expect(feature.id).toMatch(/^[a-z_]+$/);
    }
  });
});
