import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { Button, LoadingState, Skeleton } from "./ui";

describe("loading primitives", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  it("LoadingState shows a spinner and announces the status", () => {
    act(() => root.render(<LoadingState>Loading projects...</LoadingState>));
    const status = container.querySelector(".loading-state");
    expect(status?.getAttribute("role")).toBe("status");
    expect(status?.getAttribute("aria-live")).toBe("polite");
    expect(status?.querySelector(".spinner")).not.toBeNull();
    expect(status?.textContent).toContain("Loading projects...");
  });

  it("Skeleton shows a spinner alongside skeleton rows", () => {
    act(() => root.render(<Skeleton rows={3} label="Loading threads" />));
    const status = container.querySelector(".skeleton");
    expect(status?.getAttribute("role")).toBe("status");
    expect(status?.querySelector(".skeleton-head .spinner")).not.toBeNull();
    expect(container.querySelectorAll(".skeleton-line")).toHaveLength(3);
  });

  it("Button shows a spinner while loading and disables itself", () => {
    act(() => root.render(<Button loading>Save</Button>));
    const button = container.querySelector("button");
    expect(button?.disabled).toBe(true);
    expect(button?.querySelector(".spinner")).not.toBeNull();
    expect(button?.textContent).toContain("Save");
  });

  it("Button exposes aria-busy only while loading", () => {
    act(() => root.render(<Button loading>Save</Button>));
    expect(container.querySelector("button")?.getAttribute("aria-busy")).toBe("true");
    act(() => root.render(<Button>Save</Button>));
    expect(container.querySelector("button")?.hasAttribute("aria-busy")).toBe(false);
  });
});
