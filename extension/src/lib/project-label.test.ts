import { describe, expect, it } from "vitest";
import { projectDisplayLabel } from "./project-label";

describe("projectDisplayLabel", () => {
  it("keeps simple project names", () => {
    expect(projectDisplayLabel("harbor")).toBe("harbor");
    expect(projectDisplayLabel("docs-site")).toBe("docs-site");
  });

  it("uses the final folder name for absolute POSIX and Windows paths", () => {
    expect(projectDisplayLabel("/Users/test/work/harbor")).toBe("harbor");
    expect(projectDisplayLabel("/Users/test/work/harbor/")).toBe("harbor");
    expect(projectDisplayLabel("C:\\work\\booking-desk-application")).toBe("booking-desk-application");
    expect(projectDisplayLabel("\\\\server\\share\\repo")).toBe("repo");
  });

  it("uses the fallback for missing or empty values", () => {
    expect(projectDisplayLabel(null)).toBe("No project");
    expect(projectDisplayLabel("   ")).toBe("No project");
    expect(projectDisplayLabel("/")).toBe("No project");
  });
});
