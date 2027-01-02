import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ShortcutsPane } from "./ShortcutsPane";

describe("shortcuts in Settings", () => {
  let container: HTMLDivElement;
  let root: Root;
  const onChange = vi.fn();
  const onWindowKey = vi.fn();

  function Host({ initial }: { initial: Record<string, unknown> }) {
    const [saved, setSaved] = useState<Record<string, unknown>>(initial);
    return <ShortcutsPane saved={saved} onChange={(next) => { onChange(next); setSaved(next); }} mac />;
  }

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    onChange.mockReset();
    onWindowKey.mockReset();
    window.addEventListener("keydown", onWindowKey);
    container = document.body.appendChild(document.createElement("div"));
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    window.removeEventListener("keydown", onWindowKey);
  });

  const show = (initial: Record<string, unknown> = {}) => act(async () => root.render(<Host initial={initial} />));
  const button = (action: string) => container.querySelector<HTMLButtonElement>(`[data-testid=shortcut-${action}]`)!;
  const click = (element: HTMLElement) => act(async () => { element.focus(); element.click(); });
  const press = (action: string, key: string, init: KeyboardEventInit = {}) => act(async () => {
    button(action).dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...init }));
  });
  const note = () => container.querySelector("[role=status]")?.textContent ?? "";

  it("shows every shortcut with the symbols of the keyboard, also the fixed one", async () => {
    await show();
    expect(button("newThread").textContent).toBe("\u21e7\u2318O");
    expect(container.textContent).toContain("Stop the agent");
    expect(container.textContent).toContain("Esc");
    expect(container.querySelectorAll("button[data-testid^=shortcut-]")).toHaveLength(5);
    expect(container.querySelector("[data-testid=shortcuts-reset]")).toBeNull();
  });

  it("saves the keys the person presses", async () => {
    await show();
    await click(button("newThread"));
    expect(button("newThread").textContent).toBe("Press the keys");
    await press("newThread", "Meta", { metaKey: true });
    expect(onChange).not.toHaveBeenCalled();
    await press("newThread", "u", { metaKey: true });
    expect(onChange).toHaveBeenCalledExactlyOnceWith({ newThread: "Mod+U" });
    expect(button("newThread").textContent).toBe("\u2318U");
    expect(onWindowKey).not.toHaveBeenCalled();
  });

  it("says why keys are refused and keeps listening", async () => {
    await show();
    await click(button("newThread"));
    await press("newThread", "t", { metaKey: true });
    expect(note()).toBe("Chrome uses \u2318T.");
    expect(onChange).not.toHaveBeenCalled();
    await press("newThread", "u", { metaKey: true });
    expect(onChange).toHaveBeenCalledOnce();
    expect(note()).toBe("");
  });

  it("keeps the old keys after Escape, and Escape does not reach the window", async () => {
    await show();
    await click(button("newThread"));
    await press("newThread", "Escape");
    expect(button("newThread").textContent).toBe("\u21e7\u2318O");
    expect(onChange).not.toHaveBeenCalled();
    expect(onWindowKey).not.toHaveBeenCalled();
  });

  it("lets Tab leave the row and stops listening", async () => {
    await show();
    await click(button("newThread"));
    await press("newThread", "Tab");
    expect(onWindowKey).toHaveBeenCalledOnce();
    await act(async () => button("openSettings").focus());
    expect(button("newThread").textContent).toBe("\u21e7\u2318O");
  });

  it("brings back all defaults with one button", async () => {
    await show({ newThread: "Mod+U", openBoards: "Alt+G" });
    await click(container.querySelector<HTMLButtonElement>("[data-testid=shortcuts-reset]")!);
    expect(onChange).toHaveBeenCalledExactlyOnceWith({ newThread: null });
    expect(button("newThread").textContent).toBe("\u21e7\u2318O");
  });
});
