import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AssistantText, assistantTextChildren } from "./Views";

describe("AssistantText long-token rendering", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
  });

  it("keeps the 16000-char preview textContent exact while inserting wbr breaks in a long token", async () => {
    const text = "Codex fixture finished." + "x".repeat(131_072 - 23);
    await act(async () => {
      root.render(<AssistantText text={text} />);
    });
    const body = container.querySelector(".assistant-text");
    expect(body).not.toBeNull();
    expect(body?.textContent?.length).toBe(16_000);
    expect(body?.textContent).toBe(text.slice(0, 16_000));
    expect(Array.from(body?.textContent ?? "").slice(23).every((char) => char === "x")).toBe(true);
    expect(body?.querySelectorAll("wbr").length).toBe(Math.floor((16_000 - "Codex fixture finished.".length) / 500));
    const button = container.querySelector("[data-testid=assistant-expand]");
    expect(button?.getAttribute("aria-expanded")).toBe("false");
    expect(button?.textContent?.trim()).toBe("Show more");
  });

  it("reveals the next window on Show more with exact textContent", async () => {
    const text = "Codex fixture finished." + "x".repeat(131_072 - 23);
    await act(async () => {
      root.render(<AssistantText text={text} />);
    });
    const button = container.querySelector("[data-testid=assistant-expand]") as HTMLButtonElement;
    await act(async () => {
      button.click();
    });
    const body = container.querySelector(".assistant-text");
    expect(body?.textContent?.length).toBe(24_000);
    expect(body?.textContent).toBe(text.slice(0, 24_000));
    expect(button.textContent?.trim()).toBe("Show more");
    expect(button.getAttribute("aria-expanded")).toBe("true");
  });

  it("leaves short text and ordinary prose untouched with no wbr elements", async () => {
    const text = "Hello world, this is a normal assistant reply with ordinary words and punctuation.";
    await act(async () => {
      root.render(<AssistantText text={text} />);
    });
    const body = container.querySelector(".assistant-text");
    expect(body?.textContent).toBe(text);
    expect(body?.querySelectorAll("wbr").length).toBe(0);
    expect(container.querySelector("[data-testid=assistant-expand]")).toBeNull();
  });

  it("splits only long unbroken runs and preserves the exact rendered text", async () => {
    const text = "short " + "y".repeat(1200) + " tail";
    await act(async () => {
      root.render(<AssistantText text={text} />);
    });
    const body = container.querySelector(".assistant-text");
    expect(body?.textContent).toBe(text);
    const nodes = Array.from(body?.childNodes ?? []);
    const breakIndexes = nodes
      .map((node, index) => (node.nodeName === "WBR" ? index : -1))
      .filter((index) => index >= 0);
    expect(breakIndexes).toHaveLength(2);
    expect(nodes.slice(0, breakIndexes[0]).map((node) => node.textContent).join("")).toBe("short " + "y".repeat(500));
    expect(nodes.slice(breakIndexes[0] + 1, breakIndexes[1]).map((node) => node.textContent).join("")).toBe("y".repeat(500));
    expect(nodes.slice(breakIndexes[1] + 1).map((node) => node.textContent).join("")).toBe("y".repeat(200) + " tail");
    expect(assistantTextChildren("short words only").some((child) => typeof child === "object" && child !== null)).toBe(false);
  });

  it("renders rich Markdown through the declarative renderer while keeping safe link handling", async () => {
    const text = "## Results\n\n- **first** item\n- second item\n\n[safe](https://example.com) and [bad](javascript:alert(1))";
    await act(async () => {
      root.render(<AssistantText text={text} />);
    });
    expect(container.querySelector("[data-testid=rich-text]")).not.toBeNull();
    expect(container.querySelector(".rich-heading-2")?.textContent).toBe("Results");
    expect(container.querySelectorAll("[data-testid=rich-list] li")).toHaveLength(2);
    expect(container.querySelector(".rich-strong")?.textContent).toBe("first");
    expect(container.querySelector("a.rich-link")?.getAttribute("href")).toBe("https://example.com/");
    expect(container.querySelector("a[href^='javascript']")).toBeNull();
    expect(container.querySelector(".assistant-text")?.textContent).toContain("bad");
  });

  it("renders LaTeX-only replies through the rich renderer", async () => {
    await act(async () => {
      root.render(<AssistantText text="$\\frac{1}{2}$" />);
    });
    expect(container.querySelector("[data-testid=rich-text]")).not.toBeNull();
    expect(container.querySelector("[data-testid=rich-math] .katex")).not.toBeNull();
  });

  it("does not execute raw HTML embedded in assistant output", async () => {
    await act(async () => {
      root.render(<AssistantText text={"# Output\n\n<img src=x onerror='window.__assistantPwned=true'>"} />);
    });
    expect(container.querySelector("img")).toBeNull();
    expect((window as unknown as { __assistantPwned?: boolean }).__assistantPwned).toBeUndefined();
    expect(container.querySelector(".assistant-text")?.textContent).toContain("<img");
  });
});
