import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_BLOCKED_SITES } from "../lib/blocked-sites";
import { BlockedSitesPane } from "./BlockedSitesPane";

let container: HTMLDivElement;
let root: Root;
const q = <T extends HTMLElement>(id: string) => container.querySelector(`[data-testid="${id}"]`) as T;
const rows = () => [...container.querySelectorAll('[data-testid^="blocked-site-"]')].filter((el) => el.tagName === "LI").map((el) => el.getAttribute("data-site"));

async function render(saved: unknown, onChange = vi.fn()) {
  await act(async () => root.render(<BlockedSitesPane saved={saved} onChange={onChange} />));
  return onChange;
}

async function type(value: string) {
  const input = q<HTMLInputElement>("blocked-sites-input");
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function press(id: string) {
  await act(async () => q<HTMLButtonElement>(id).click());
}

beforeEach(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

describe("BlockedSitesPane", () => {
  it("shows the default list when nothing was saved", async () => {
    await render(undefined);
    expect(rows()).toEqual([...DEFAULT_BLOCKED_SITES]);
  });

  it("shows the saved list, even an empty one, with a plain sentence for the empty list", async () => {
    await render(["a.example", "b.example"]);
    expect(rows()).toEqual(["a.example", "b.example"]);
    await render([]);
    expect(rows()).toEqual([]);
    expect(container.textContent).toContain("No site is blocked.");
  });

  it("adds a site and saves the whole list", async () => {
    const onChange = await render(["a.example"]);
    await type("https://www.Bank.example/login");
    await press("blocked-sites-add");
    expect(onChange).toHaveBeenCalledWith(["a.example", "bank.example"]);
  });

  it("adds with the Enter key", async () => {
    const onChange = await render(["a.example"]);
    await type("c.example");
    await act(async () => {
      q<HTMLInputElement>("blocked-sites-input").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
    expect(onChange).toHaveBeenCalledWith(["a.example", "c.example"]);
  });

  it("says why a site was not added and saves nothing", async () => {
    const onChange = await render(["a.example"]);
    await type("two words");
    await press("blocked-sites-add");
    expect(onChange).not.toHaveBeenCalled();
    expect(q("blocked-sites-note").textContent).toBe("Write the name of a site, such as example.com.");
    await type("www.a.example");
    await press("blocked-sites-add");
    expect(onChange).not.toHaveBeenCalled();
    expect(q("blocked-sites-note").textContent).toBe("a.example is on the list already.");
  });

  it("removes any entry, also a default one", async () => {
    const onChange = await render(undefined);
    await press("blocked-site-remove-paypal.com");
    expect(onChange).toHaveBeenCalledTimes(1);
    const saved = onChange.mock.calls[0][0] as string[];
    expect(saved).not.toContain("paypal.com");
    expect(saved.length).toBe(DEFAULT_BLOCKED_SITES.length - 1);
  });

  it("brings the default list back with Restore defaults, and offers it only when the list differs", async () => {
    await render(undefined);
    expect(q("blocked-sites-restore")).toBeNull();
    const onChange = await render(["a.example"]);
    await press("blocked-sites-restore");
    expect(onChange).toHaveBeenCalledWith(null);
  });

  it("clears the note when the person types again", async () => {
    await render(["a.example"]);
    await type("two words");
    await press("blocked-sites-add");
    expect(q("blocked-sites-note")).not.toBeNull();
    await type("x");
    expect(q("blocked-sites-note")).toBeNull();
  });
});
