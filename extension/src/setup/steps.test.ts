import { describe, expect, it } from "vitest";
import { currentStep, type SetupMemory } from "./steps";

function memory(overrides: Partial<SetupMemory> = {}): SetupMemory {
  return { started: false, later: false, finished: false, tourSeen: false, ...overrides };
}

describe("currentStep", () => {
  it("starts at the welcome step when nothing is installed and the person has not started", () => {
    expect(currentStep({ connected: false, missing: true, next: null, stored: memory() })).toBe("start");
  });

  it("shows the install step after the person clicks Get started", () => {
    expect(currentStep({ connected: false, missing: true, next: null, stored: memory({ started: true }) })).toBe("install");
  });

  it("shows the agents step once the host answers and no agent is installed", () => {
    expect(
      currentStep({ connected: true, missing: false, next: "agents", stored: memory({ started: true }) }),
    ).toBe("agents");
  });

  it("shows the example after the project is done without finishing the setup", () => {
    expect(
      currentStep({ connected: true, missing: false, next: null, stored: memory({ started: true }) }),
    ).toBe("example");
  });

  it("treats an existing working agent and project from before the update as done", () => {
    expect(
      currentStep({ connected: true, missing: false, next: null, stored: memory() }),
    ).toBe("done");
  });
});
