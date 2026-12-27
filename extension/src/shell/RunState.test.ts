import { describe, expect, it } from "vitest";
import { runStateEventThreadMatches } from "./WorkspaceShell";

describe("status bar run state event routing", () => {
  it("accepts run events for the active thread", () => {
    expect(runStateEventThreadMatches({ thread_id: "t-1", status: "running" }, "t-1")).toBe(true);
  });

  it("ignores run events from another thread so they cannot clobber the active status bar", () => {
    expect(runStateEventThreadMatches({ thread_id: "t-2", status: "completed" }, "t-1")).toBe(false);
    expect(runStateEventThreadMatches({ thread_id: "t-2", status: "failed" }, "t-1")).toBe(false);
  });

  it("ignores side chat runs and keeps global tracking when no thread is active", () => {
    expect(runStateEventThreadMatches({ thread_id: "t-1", surface: "side" }, "t-1")).toBe(false);
    expect(runStateEventThreadMatches({ thread_id: "t-2" }, null)).toBe(true);
    expect(runStateEventThreadMatches({ status: "running" }, "t-1")).toBe(true);
  });
});
