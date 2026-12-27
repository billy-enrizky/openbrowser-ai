import { describe, expect, it } from "vitest";
import { usageBreakdown } from "../lib/protocol";
import { statusTokenLabel } from "./WorkspaceShell";

describe("status bar token labels", () => {
  it("labels measured input and output separately", () => {
    expect(statusTokenLabel(usageBreakdown({ input_tokens: 1200, output_tokens: 345 }))).toBe(
      "input 1,200, output 345",
    );
  });

  it("labels a reported total and discloses the missing split", () => {
    expect(statusTokenLabel(usageBreakdown({ total_tokens: 318799 }))).toBe(
      "total 318,799 (input/output not reported)",
    );
  });

  it("labels a single side without inventing the other side", () => {
    expect(statusTokenLabel(usageBreakdown({ input_tokens: 42 }))).toBe("input 42 (output not reported)");
    expect(statusTokenLabel(usageBreakdown({ output_tokens: 7 }))).toBe("output 7 (input not reported)");
  });

  it("stays unavailable when no count was reported", () => {
    expect(statusTokenLabel(undefined)).toBe("unavailable");
    expect(statusTokenLabel(usageBreakdown({}))).toBe("unavailable");
  });
});
