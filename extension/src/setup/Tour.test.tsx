// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TOUR_STOPS, Tour } from "./Tour";

type Box = { left: number; top: number; width: number; height: number };

function setRect(el: Element, box: Box) {
  (el as HTMLElement).getBoundingClientRect = () =>
    ({
      left: box.left,
      top: box.top,
      width: box.width,
      height: box.height,
      right: box.left + box.width,
      bottom: box.top + box.height,
      x: box.left,
      y: box.top,
      toJSON: () => ({}),
    }) as DOMRect;
}

function stubMatchMedia(reduced: boolean) {
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: reduced && query.includes("prefers-reduced-motion"),
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
}

let container: HTMLDivElement;
let root: Root;
let composer: HTMLDivElement;
let at: HTMLButtonElement;
let many: HTMLButtonElement;
let nt: HTMLButtonElement;

async function settle() {
  await act(async () => {
    await Promise.resolve();
  });
}

async function render(stops = TOUR_STOPS, onDone = vi.fn()) {
  await act(async () => {
    root.render(<Tour stops={stops} onDone={onDone} />);
  });
  await settle();
  return onDone;
}

function byTestId(id: string) {
  return container.querySelector(`[data-testid=${id}]`) as HTMLElement | null;
}

function heading() {
  return container.querySelector("[role=dialog] h2")?.textContent?.trim() ?? "";
}

function paragraph() {
  return container.querySelector("[role=dialog] p")?.textContent?.trim() ?? "";
}

function nextButton() {
  return byTestId("tour-next") as HTMLButtonElement | null;
}

async function clickNext() {
  await act(async () => {
    nextButton()?.click();
  });
  await settle();
}

beforeEach(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  stubMatchMedia(false);
  document.body.innerHTML = "";
  composer = document.createElement("div");
  composer.className = "composer";
  setRect(composer, { left: 100, top: 200, width: 400, height: 80 });
  at = document.createElement("button");
  at.id = "at";
  setRect(at, { left: 120, top: 300, width: 30, height: 30 });
  many = document.createElement("button");
  many.id = "many";
  setRect(many, { left: 160, top: 300, width: 130, height: 30 });
  nt = document.createElement("button");
  nt.id = "nt";
  setRect(nt, { left: 20, top: 40, width: 90, height: 30 });
  document.body.append(composer, at, many, nt);
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => {
    root.unmount();
  });
  container.remove();
  vi.restoreAllMocks();
});

describe("the tour", () => {
  it("shows the four stops with the draft's words and moves focus", async () => {
    const onDone = await render();
    expect(container.querySelector("[role=dialog]")?.getAttribute("aria-modal")).toBe("true");
    expect(heading()).toBe("Write what you want");
    expect(paragraph()).toBe("Use your own words. The agent works in your project.");
    expect(nextButton()?.textContent?.trim()).toBe("Next");
    expect(byTestId("tour-skip")?.textContent?.trim()).toBe("Skip the tour");
    expect(document.activeElement).toBe(nextButton());

    await clickNext();
    expect(heading()).toBe("Show it a tab");
    expect(paragraph()).toBe("Type @ and pick an open tab.");
    expect(document.activeElement).toBe(nextButton());

    await clickNext();
    expect(heading()).toBe("Use several agents");
    expect(paragraph()).toBe("Turn this on for a big task. The agents work at the same time.");
    expect(document.activeElement).toBe(nextButton());

    await clickNext();
    expect(heading()).toBe("Start something new");
    expect(paragraph()).toBe("Each thread is its own chat. Several can work at the same time.");
    expect(nextButton()?.textContent?.trim()).toBe("Done");
    expect(byTestId("tour-skip")).toBeNull();
    expect(document.activeElement).toBe(nextButton());

    await clickNext();
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(byTestId("tour")).toBeNull();
  });

  it("ends with Escape and with Skip the tour", async () => {
    const first = await render();
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(first).toHaveBeenCalledTimes(1);
    expect(byTestId("tour")).toBeNull();

    await act(async () => {
      root.render(<div />);
    });
    const second = await render();
    await act(async () => {
      (byTestId("tour-skip") as HTMLButtonElement).click();
    });
    expect(second).toHaveBeenCalledTimes(1);
    expect(byTestId("tour")).toBeNull();
  });

  it("follows its target when the window changes", async () => {
    await render();
    let hole = byTestId("tour-hole") as HTMLElement;
    expect(hole.style.left).toBe("94px");
    expect(hole.style.top).toBe("194px");
    expect(hole.style.width).toBe("412px");
    expect(hole.style.height).toBe("92px");

    setRect(composer, { left: 10, top: 20, width: 300, height: 60 });
    await act(async () => {
      window.dispatchEvent(new Event("resize"));
    });
    hole = byTestId("tour-hole") as HTMLElement;
    expect(hole.style.left).toBe("4px");
    expect(hole.style.top).toBe("14px");
    expect(hole.style.width).toBe("312px");
    expect(hole.style.height).toBe("72px");

    setRect(composer, { left: 30, top: 50, width: 200, height: 40 });
    await act(async () => {
      window.dispatchEvent(new Event("scroll"));
    });
    hole = byTestId("tour-hole") as HTMLElement;
    expect(hole.style.left).toBe("24px");
    expect(hole.style.top).toBe("44px");
    expect(hole.style.width).toBe("212px");
    expect(hole.style.height).toBe("52px");
  });

  it("skips a stop whose target is hidden", async () => {
    at.hidden = true;
    await render();
    expect(heading()).toBe("Write what you want");
    await clickNext();
    expect(heading()).toBe("Use several agents");
    await clickNext();
    expect(heading()).toBe("Start something new");

    await act(async () => {
      root.render(<div />);
    });
    many.style.display = "none";
    at.hidden = false;
    await render();
    await clickNext();
    expect(heading()).toBe("Show it a tab");
    await clickNext();
    expect(heading()).toBe("Start something new");
  });

  it("ends when no target is visible", async () => {
    document.body.innerHTML = "";
    const onDone = await render();
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(byTestId("tour")).toBeNull();
  });

  it("reduced motion shows no movement", async () => {
    stubMatchMedia(true);
    await render();
    const hole = byTestId("tour-hole") as HTMLElement;
    const tip = byTestId("tour-tip") as HTMLElement;
    expect(byTestId("tour")?.getAttribute("data-reduced-motion")).toBe("true");
    expect(hole.style.transition).toBe("none");
    expect(tip.style.transition).toBe("none");
  });
});
