import { describe, expect, it } from "vitest";
import { activeSubagents, mergeSubagent, subagentActionLabel, subagentDuration, subagentStatusLabel } from "./subagents";
import type { RunSubagent } from "./workspace-types";

function worker(overrides: Partial<RunSubagent> = {}): RunSubagent {
  return {
    agent_id: "agent-1",
    name: "tax-rules",
    harness_id: "codex",
    model_id: "gpt-5.6-luna",
    task: "Fix EU tax",
    status: "working",
    summary: "Inspecting",
    action: "spawn_agent",
    call_id: "call-1",
    permission_mode: "supervised",
    started_at_ms: 1_000,
    updated_at_ms: 1_000,
    finished_at_ms: null,
    ...overrides,
  };
}

describe("subagent state helpers", () => {
  it("merges duplicate agent snapshots and preserves task and model", () => {
    const first = worker();
    const second = mergeSubagent([first], {
      ...first,
      status: "completed",
      action: "wait",
      summary: "Done",
      model_id: null,
      task: "",
      finished_at_ms: 5_000,
    });
    expect(second).toHaveLength(1);
    expect(second[0]).toMatchObject({ status: "completed", task: "Fix EU tax", model_id: "gpt-5.6-luna", summary: "Done" });
  });

  it("does not reopen a terminal worker on a stale wait event", () => {
    const completed = worker({ status: "completed", finished_at_ms: 5_000 });
    const merged = mergeSubagent([completed], { ...completed, status: "working", action: "wait", finished_at_ms: null })[0];
    expect(merged.status).toBe("completed");
    expect(merged.finished_at_ms).toBe(5_000);
  });

  it("reopens a terminal worker only for an explicit resume", () => {
    const completed = worker({ status: "completed", finished_at_ms: 5_000 });
    const resumed = mergeSubagent([completed], {
      ...completed,
      status: "starting",
      action: "resume_agent",
      finished_at_ms: null,
    })[0];
    expect(resumed.status).toBe("starting");
    expect(resumed.finished_at_ms).toBeNull();
  });

  it("counts only active workers and formats labels and durations", () => {
    expect(activeSubagents([worker(), worker({ agent_id: "agent-2", status: "completed" })])).toHaveLength(1);
    expect(subagentStatusLabel("interrupted")).toBe("Interrupted");
    expect(subagentActionLabel("spawn_agent")).toBe("Started");
    expect(subagentDuration(worker({ started_at_ms: 1_000, finished_at_ms: 39_000 }), 50_000)).toBe("38s");
    expect(subagentDuration(worker({ started_at_ms: 1_000, finished_at_ms: 65_000 }), 80_000)).toBe("1m 4s");
  });
});
