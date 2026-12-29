import { describe, expect, it } from "vitest";
import { activeSubagents, mergeSubagent, subagentActionLabel, subagentDuration, subagentStatusLabel, subagentStepLabel, subagentStepStatusVisible } from "./subagents";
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

  it("keeps the terminal summary and action when a stale active event arrives", () => {
    const completed = worker({
      status: "completed",
      summary: "Done. Sent the result to the coordinator.",
      action: "wait",
      updated_at_ms: 2_000,
      finished_at_ms: 2_000,
      steps: [
        { index: 0, type: "status", status: "working", text: "Inspecting checkout tax rules", tool_calls: [] },
        { index: 1, type: "status", status: "completed", text: "Done. Sent the result to the coordinator.", tool_calls: [] },
      ],
    });
    const merged = mergeSubagent([completed], worker({
      status: "working",
      summary: "Inspecting checkout tax rules",
      action: "spawn_agent",
      updated_at_ms: 2_000,
    }))[0];
    expect(merged.status).toBe("completed");
    expect(merged.summary).toBe("Done. Sent the result to the coordinator.");
    expect(merged.action).toBe("wait");
    expect(merged.steps).toHaveLength(2);
  });

  it("ignores a worker snapshot older than the current revision", () => {
    const current = worker({
      status: "working",
      summary: "Running promo regression tests",
      action: "wait",
      updated_at_ms: 3_000,
      steps: [
        { index: 0, type: "status", status: "working", text: "Writing regression tests", tool_calls: [] },
        { index: 1, type: "status", status: "working", text: "Running promo regression tests", tool_calls: [] },
      ],
    });
    const merged = mergeSubagent([current], worker({
      status: "working",
      summary: "Writing regression tests",
      action: "spawn_agent",
      updated_at_ms: 2_000,
      steps: [{ index: 0, type: "status", status: "working", text: "Writing regression tests", tool_calls: [] }],
    }))[0];
    expect(merged.summary).toBe("Running promo regression tests");
    expect(merged.action).toBe("wait");
    expect(merged.updated_at_ms).toBe(3_000);
    expect(merged.steps).toHaveLength(2);
    expect(merged.steps?.[1].text).toBe("Running promo regression tests");
  });

  it("preserves subagent steps across merges and labels step types and statuses", () => {
    const first = worker({
      steps: [{ index: 0, type: "status", status: "working", text: "Inspecting", tool_calls: [] }],
      steps_truncated: false,
    });
    const preserved = mergeSubagent([first], { ...first, steps: undefined, summary: "Updated" })[0];
    expect(preserved.steps).toHaveLength(1);
    expect(preserved.steps?.[0].text).toBe("Inspecting");
    expect(preserved.summary).toBe("Updated");
    const replaced = mergeSubagent([first], {
      ...first,
      steps: [{ index: 1, type: "assistant", status: null, text: "Done", tool_calls: [{ name: "Read", input: "{}" }] }],
      steps_truncated: true,
    })[0];
    expect(replaced.steps?.[0].type).toBe("assistant");
    expect(replaced.steps_truncated).toBe(true);
    expect(subagentStepLabel("tool_result")).toBe("Tool result");
    expect(subagentStepLabel("STATUS")).toBe("Status");
    expect(subagentStepStatusVisible("completed")).toBe(false);
    expect(subagentStepStatusVisible("DONE")).toBe(false);
    expect(subagentStepStatusVisible("failed")).toBe(true);
    expect(subagentStepStatusVisible(null)).toBe(false);
  });
});
