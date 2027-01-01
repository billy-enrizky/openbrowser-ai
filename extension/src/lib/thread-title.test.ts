import { describe, expect, it } from "vitest";
import { cleanRename, isGeneratedThreadTitle, THREAD_TITLE_LIMIT, titleFromPrompt } from "./thread-title";

describe("isGeneratedThreadTitle", () => {
  it("knows the three names OpenBrowser makes up", () => {
    expect(isGeneratedThreadTitle("shop thread", "/Users/a/code/shop")).toBe(true);
    expect(isGeneratedThreadTitle("fix-cart · shop thread", "/Users/a/code/shop")).toBe(true);
    expect(isGeneratedThreadTitle("New thread", "")).toBe(true);
    expect(isGeneratedThreadTitle("  ", "/x/y")).toBe(true);
  });

  it("keeps a name the person chose", () => {
    expect(isGeneratedThreadTitle("Checkout bug", "/Users/a/code/shop")).toBe(false);
    expect(isGeneratedThreadTitle("shop thread notes", "/Users/a/code/shop")).toBe(false);
    expect(isGeneratedThreadTitle("other thread", "/Users/a/code/shop")).toBe(false);
  });

  it("does not treat a project-less thread name as generated", () => {
    expect(isGeneratedThreadTitle("No project thread", "")).toBe(false);
  });
});

describe("titleFromPrompt", () => {
  it("uses the first line with a capital letter", () => {
    expect(titleFromPrompt("fix the cart total\nand add tests")).toBe("Fix the cart total");
  });

  it("drops markdown marks, code blocks and end punctuation", () => {
    expect(titleFromPrompt("## Add dark mode.")).toBe("Add dark mode");
    expect(titleFromPrompt("```js\nconsole.log(1)\n```\nexplain this code:")).toBe("Explain this code");
  });

  it("cuts a long first line at a word", () => {
    const title = titleFromPrompt("Please rewrite the whole checkout flow so that every step validates the address before payment");
    expect(title.endsWith("...")).toBe(true);
    expect(title.length).toBeLessThanOrEqual(51);
    expect(title.slice(0, -3)).not.toMatch(/\s$/);
  });

  it("returns nothing when the message has no words", () => {
    expect(titleFromPrompt("   \n  ")).toBe("");
    expect(titleFromPrompt("```\ncode only\n```")).toBe("");
  });
});

describe("cleanRename", () => {
  it("returns the trimmed new name", () => {
    expect(cleanRename("  Cart   bug  ", "shop thread")).toBe("Cart bug");
  });

  it("returns nothing for an empty or unchanged name", () => {
    expect(cleanRename("   ", "shop thread")).toBeNull();
    expect(cleanRename("shop thread ", "shop thread")).toBeNull();
  });

  it("keeps at most the length the broker keeps", () => {
    expect(cleanRename("a".repeat(THREAD_TITLE_LIMIT + 50), "x")).toHaveLength(THREAD_TITLE_LIMIT);
  });
});
