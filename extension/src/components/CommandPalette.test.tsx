import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest";
import { CommandPalette, type CommandAction } from "./CommandPalette";

function setNativeValue(el: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 20) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

describe("CommandPalette", () => {
  let container: HTMLDivElement;
  let root: Root;
  let runProject: Mock<() => void>;
  let runThread: Mock<() => void>;
  let onOpenChange: Mock<(open: boolean) => void>;
  let actions: CommandAction[];

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    Element.prototype.scrollIntoView = vi.fn();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    runProject = vi.fn<() => void>();
    runThread = vi.fn<() => void>();
    onOpenChange = vi.fn<(open: boolean) => void>();
    actions = [
      { id: "project-runtime", label: "Open project: runtime-repo", keywords: "/tmp/fixtures/runtime-repo", run: runProject },
      { id: "thread-t1", label: "Open thread: Queue drain", run: runThread },
    ];
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
    vi.restoreAllMocks();
  });

  function render() {
    act(() => {
      root.render(<CommandPalette open onOpenChange={onOpenChange} actions={actions} />);
    });
  }

  it("lists projects and threads next to commands", async () => {
    render();
    await settle();
    const text = document.body.textContent ?? "";
    expect(text).toContain("Open project: runtime-repo");
    expect(text).toContain("Open thread: Queue drain");
  });

  it("matches a project by its path and runs it on select", async () => {
    render();
    await settle();
    const input = document.querySelector<HTMLInputElement>(".command-dialog [cmdk-input]");
    expect(input).not.toBeNull();
    act(() => setNativeValue(input as HTMLInputElement, "fixtures/runtime-repo"));
    await settle();
    const items = [...document.querySelectorAll<HTMLElement>(".command-dialog [cmdk-item]")];
    expect(items.map((item) => item.textContent ?? "").join("\n")).toContain("Open project: runtime-repo");
    expect(document.body.textContent ?? "").not.toContain("Open thread: Queue drain");
    act(() => items[0]?.click());
    await settle();
    expect(runProject).toHaveBeenCalledTimes(1);
    expect(onOpenChange).toHaveBeenCalledWith(false);
  });

  it("returns focus to the opener when the palette closes", async () => {
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.textContent = "Commands";
    document.body.appendChild(trigger);
    trigger.focus();
    expect(document.activeElement).toBe(trigger);

    act(() => {
      root.render(<CommandPalette open={false} onOpenChange={onOpenChange} actions={actions} />);
    });
    await settle();
    act(() => {
      root.render(<CommandPalette open onOpenChange={onOpenChange} actions={actions} />);
    });
    await settle();
    expect(document.querySelector(".command-dialog")?.contains(document.activeElement)).toBe(true);

    act(() => {
      root.render(<CommandPalette open={false} onOpenChange={onOpenChange} actions={actions} />);
    });
    await settle();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });
});
