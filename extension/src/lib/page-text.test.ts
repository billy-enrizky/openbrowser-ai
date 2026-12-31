import { describe, expect, it } from "vitest";
import { PAGE_TEXT_MAX_CHARS, clampWindow, pageTextExpression, windowOfText } from "./page-text";

describe("clampWindow", () => {
  it("keeps a good offset and limit", () => {
    expect(clampWindow(0, 20000)).toEqual({ offset: 0, limit: 20000 });
    expect(clampWindow(40000, 100)).toEqual({ offset: 40000, limit: 100 });
  });

  it("falls back for numbers that are not whole or not positive, and never goes over the call limit", () => {
    expect(clampWindow(-5, 0)).toEqual({ offset: 0, limit: PAGE_TEXT_MAX_CHARS });
    expect(clampWindow(1.5, 2.5)).toEqual({ offset: 0, limit: PAGE_TEXT_MAX_CHARS });
    expect(clampWindow("7", "9")).toEqual({ offset: 0, limit: PAGE_TEXT_MAX_CHARS });
    expect(clampWindow(0, 999999)).toEqual({ offset: 0, limit: PAGE_TEXT_MAX_CHARS });
  });
});

describe("windowOfText", () => {
  it("cuts by characters, so a character made of two code units stays whole", () => {
    const text = "a😀b😀c";
    expect(windowOfText(text, 1, 2)).toEqual({ text: "😀b", total: 5 });
  });

  it("removes NUL characters and reports the size after that", () => {
    expect(windowOfText("a\u0000b", 0, 10)).toEqual({ text: "ab", total: 2 });
  });

  it("gives an empty text past the end", () => {
    expect(windowOfText("abc", 10, 5)).toEqual({ text: "", total: 3 });
  });
});

describe("pageTextExpression", () => {
  it("is one fixed read-only expression with only whole numbers inside", () => {
    const code = pageTextExpression(12, 34);
    expect(code).toContain("document.body");
    expect(code).toContain("12");
    expect(code).toContain("34");
    expect(code).not.toMatch(/fetch|XMLHttpRequest|eval\(|Function\(|import\(|location\s*=/);
  });

  it("refuses a number that is not a whole number", () => {
    expect(() => pageTextExpression(1.5, 3)).toThrow("whole numbers");
    expect(() => pageTextExpression(0, Number.NaN)).toThrow("whole numbers");
  });
});
