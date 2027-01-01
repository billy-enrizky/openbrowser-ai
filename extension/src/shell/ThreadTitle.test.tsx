// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ThreadTitle } from "./ThreadTitle";

vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }));

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
});

function mount(onSave: (title: string) => Promise<void>, title = "shop thread") {
  act(() => root.render(<ThreadTitle title={title} onSave={onSave} />));
}

function openEditor() {
  act(() => (container.querySelector("[data-testid=thread-title]") as HTMLButtonElement).click());
  return container.querySelector("[data-testid=thread-title-input]") as HTMLInputElement;
}

function type(input: HTMLInputElement, text: string) {
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, text);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

function press(input: HTMLInputElement, key: string) {
  act(() => {
    input.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
  });
}

describe("ThreadTitle", () => {
  it("shows the name as a button that opens a field with the name selected", () => {
    mount(async () => undefined);
    expect(container.querySelector("[data-testid=thread-title]")?.textContent).toBe("shop thread");
    const input = openEditor();
    expect(input.value).toBe("shop thread");
    expect(document.activeElement).toBe(input);
  });

  it("saves the new name on Enter and goes back to the button", async () => {
    const onSave = vi.fn(async () => undefined);
    mount(onSave);
    const input = openEditor();
    type(input, "  Cart bug ");
    await act(async () => press(input, "Enter"));
    expect(onSave).toHaveBeenCalledExactlyOnceWith("Cart bug");
    expect(container.querySelector("[data-testid=thread-title-input]")).toBeNull();
  });

  it("does not save on Escape and restores the old name", () => {
    const onSave = vi.fn(async () => undefined);
    mount(onSave);
    const input = openEditor();
    type(input, "Something else");
    press(input, "Escape");
    expect(onSave).not.toHaveBeenCalled();
    expect(container.querySelector("[data-testid=thread-title]")?.textContent).toBe("shop thread");
  });

  it("saves when the field loses focus", async () => {
    const onSave = vi.fn(async () => undefined);
    mount(onSave);
    const input = openEditor();
    type(input, "Renamed");
    await act(async () => {
      input.dispatchEvent(new FocusEvent("focusout", { bubbles: true }));
    });
    expect(onSave).toHaveBeenCalledExactlyOnceWith("Renamed");
  });

  it("does nothing for an empty or unchanged name", async () => {
    const onSave = vi.fn(async () => undefined);
    mount(onSave);
    let input = openEditor();
    type(input, "   ");
    await act(async () => press(input, "Enter"));
    input = openEditor();
    await act(async () => press(input, "Enter"));
    expect(onSave).not.toHaveBeenCalled();
  });

  it("shows a spinner while saving and saves once for Enter followed by blur", async () => {
    let finish: () => void = () => undefined;
    const onSave = vi.fn(() => new Promise<void>((resolve) => { finish = resolve; }));
    mount(onSave);
    const input = openEditor();
    type(input, "Slow name");
    await act(async () => press(input, "Enter"));
    expect(container.querySelector("[role=status]")).not.toBeNull();
    expect(input.readOnly).toBe(true);
    await act(async () => {
      input.dispatchEvent(new FocusEvent("focusout", { bubbles: true }));
    });
    expect(onSave).toHaveBeenCalledTimes(1);
    await act(async () => finish());
    expect(container.querySelector("[role=status]")).toBeNull();
    expect(container.querySelector("[data-testid=thread-title]")).not.toBeNull();
  });

  it("keeps the field open with the typed name when saving fails", async () => {
    const onSave = vi.fn(async () => {
      throw new Error("broker is busy");
    });
    mount(onSave);
    const input = openEditor();
    type(input, "Will fail");
    await act(async () => press(input, "Enter"));
    const again = container.querySelector("[data-testid=thread-title-input]") as HTMLInputElement;
    expect(again).not.toBeNull();
    expect(again.value).toBe("Will fail");
    expect(again.readOnly).toBe(false);
  });
});
