import { describe, expect, it } from "vitest";
import { FORBIDDEN_MESSAGE, nativeHostFailure, RUNTIME_FORBIDDEN, RUNTIME_NOT_INSTALLED } from "./native-host";

describe("nativeHostFailure", () => {
  it("maps a missing native host to runtime_not_installed", () => {
    expect(nativeHostFailure("Specified native messaging host not found.")).toEqual({
      ok: false,
      code: RUNTIME_NOT_INSTALLED,
      error: "OpenBrowser needs to be installed.",
    });
  });

  it("maps a forbidden origin to runtime_forbidden with an install line message", () => {
    const failure = nativeHostFailure("Access to the specified native messaging host is forbidden.");
    expect(failure.ok).toBe(false);
    expect(failure.code).toBe(RUNTIME_FORBIDDEN);
    expect(failure.error).toBe(FORBIDDEN_MESSAGE);
    expect(failure.error).toContain("install line");
  });

  it("keeps an unknown native messaging error as the fallback message", () => {
    expect(nativeHostFailure("Something else broke")).toEqual({ ok: false, error: "Something else broke" });
    expect(nativeHostFailure(undefined)).toEqual({ ok: false, error: "OpenBrowser could not start." });
  });
});
