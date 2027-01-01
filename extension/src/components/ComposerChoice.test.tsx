import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ComposerChoice } from "./ComposerChoice";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let container: HTMLDivElement;
let root: Root;

const OPTIONS = [
  { value: "low", label: "Low", hint: "Quick answers" },
  { value: "high", label: "High", hint: "Slower and more careful" },
];

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    await Promise.resolve();
  });
}

function chip() {
  return container.querySelector("[data-testid=effort-choice]") as HTMLButtonElement;
}

async function pick(testId: string) {
  const item = document.querySelector(`[data-testid=${testId}]`) as HTMLElement;
  await act(async () => {
    for (const type of ["pointerdown", "mousedown", "pointerup", "mouseup", "click"]) {
      // jsdom has no PointerEvent: a MouseEvent with the pointer type name reaches the same handlers.
      const event = new MouseEvent(type, { bubbles: true, cancelable: true, button: 0 });
      if (type.startsWith("pointer")) Object.defineProperty(event, "pointerType", { value: "mouse" });
      item.dispatchEvent(event);
    }
  });
  await settle();
}

async function open() {
  await act(async () => {
    chip().dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
    chip().click();
  });
  await settle();
}

describe("ComposerChoice", () => {
  beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
    document.body.innerHTML = "";
  });

  function render(onChange = vi.fn(), value = "low") {
    act(() => {
      root.render(
        <ComposerChoice
          label="Effort"
          help="How much the agent thinks before it answers."
          testId="effort-choice"
          value={value}
          options={OPTIONS}
          onChange={onChange}
        />,
      );
    });
    return onChange;
  }

  it("names the choice on the chip and describes it without saying it twice", () => {
    render();
    expect(chip().textContent).toContain("Effort");
    expect(chip().textContent).toContain("Low");
    expect(chip().getAttribute("aria-label")).toBe("Effort: Low");
    const describedBy = chip().getAttribute("aria-describedby") ?? "";
    expect(document.getElementById(describedBy)?.textContent).toBe("How much the agent thinks before it answers.");
    expect(chip().hasAttribute("title")).toBe(false);
  });

  it("shows nothing when there is nothing to pick", () => {
    act(() => {
      root.render(<ComposerChoice label="Effort" help="Help." testId="effort-choice" value="" options={[]} onChange={vi.fn()} />);
    });
    expect(container.querySelector("[data-testid=effort-choice]")).toBeNull();
  });

  it("marks a risky value so it reads in the warning colour", () => {
    act(() => {
      root.render(<ComposerChoice label="Access" help="Help." testId="effort-choice" value="low" options={OPTIONS} onChange={vi.fn()} risky />);
    });
    expect(chip().getAttribute("data-risk")).toBe("true");
    render();
    expect(chip().hasAttribute("data-risk")).toBe(false);
  });

  it("adds the caller's class to the chip so the layout needs no test id", () => {
    act(() => {
      root.render(<ComposerChoice label="Model" help="Help." testId="effort-choice" value="low" options={OPTIONS} onChange={vi.fn()} className="choice-chip--model" />);
    });
    expect(chip().classList.contains("choice-chip")).toBe(true);
    expect(chip().classList.contains("choice-chip--model")).toBe(true);
  });

  it("leaves out the icon column when no option has an icon", async () => {
    render();
    await open();
    const popup = document.querySelector("[data-testid=effort-choice-popup]") as HTMLElement;
    expect(popup.dataset.icons).toBe("false");
    expect(popup.querySelector(".choice-item__icon")).toBeNull();
    expect(popup.querySelector("[role=listbox]")?.getAttribute("aria-labelledby")).toBeTruthy();
  });

  it("lists its current value and every choice on the chip so tools can read it without opening it", () => {
    render();
    expect(chip().dataset.value).toBe("low");
    expect(JSON.parse(chip().dataset.options ?? "[]")).toEqual(["low", "high"]);
  });

  it("opens a list that explains the choice and every option", async () => {
    render();
    await open();
    const popup = document.querySelector("[data-testid=effort-choice-popup]") as HTMLElement;
    expect(popup).not.toBeNull();
    expect(popup.textContent).toContain("How much the agent thinks before it answers.");
    expect(popup.textContent).toContain("Quick answers");
    expect(popup.textContent).toContain("Slower and more careful");
  });

  it("reports the picked option once and not the option that is already chosen", async () => {
    const onChange = render();
    await open();
    await pick("effort-choice-option-low");
    expect(onChange).not.toHaveBeenCalled();

    await open();
    await pick("effort-choice-option-high");
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith("high");
  });
});
