import { describe, expect, it } from "vitest";
import { isThemePreference, nextThemePreference, resolveTheme, THEME_LABELS, THEME_PREFERENCES } from "./theme";

describe("theme preference", () => {
  it("resolves the system preference from the operating system scheme", () => {
    expect(resolveTheme("system", true)).toBe("light");
    expect(resolveTheme("system", false)).toBe("dark");
  });

  it("keeps explicit light and dark choices regardless of the operating system", () => {
    expect(resolveTheme("light", false)).toBe("light");
    expect(resolveTheme("dark", true)).toBe("dark");
  });

  it("recognizes only the three supported preferences", () => {
    expect([...THEME_PREFERENCES]).toEqual(["system", "light", "dark"]);
    expect(THEME_LABELS).toEqual({ system: "System", light: "Light", dark: "Dark" });
    expect(isThemePreference("system")).toBe(true);
    expect(isThemePreference("light")).toBe(true);
    expect(isThemePreference("dark")).toBe(true);
    expect(isThemePreference("solarized")).toBe(false);
    expect(isThemePreference(undefined)).toBe(false);
    expect(isThemePreference(null)).toBe(false);
  });

  it("toggles the resolved theme to the opposite explicit preference", () => {
    expect(nextThemePreference("dark")).toBe("light");
    expect(nextThemePreference("light")).toBe("dark");
  });
});
