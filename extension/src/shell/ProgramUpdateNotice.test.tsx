import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NEEDED_FEATURES } from "../lib/program-features";
import { ProgramUpdateNotice } from "./ProgramUpdateNotice";

let container: HTMLDivElement;
let root: Root;
const q = <T extends HTMLElement>(id: string) => container.querySelector(`[data-testid="${id}"]`) as T | null;

const ALL = NEEDED_FEATURES.map((feature) => feature.id);

async function show(props: Partial<Parameters<typeof ProgramUpdateNotice>[0]> = {}) {
  const onDismiss = vi.fn();
  await act(async () =>
    root.render(<ProgramUpdateNotice connected features={undefined} platform="mac" onDismiss={onDismiss} {...props} />),
  );
  return onDismiss;
}

beforeEach(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: vi.fn().mockResolvedValue(undefined) } });
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

describe("the notice that the program is older than the page", () => {
  it("shows nothing when the program lists every feature that the page needs", async () => {
    await show({ features: ALL });
    expect(q("program-update-notice")).toBeNull();
  });

  it("shows nothing while the page is not connected, because there is no program to judge", async () => {
    await show({ connected: false, features: undefined });
    expect(q("program-update-notice")).toBeNull();
  });

  it("shows a plain sentence when the program lists no features, which every old program does", async () => {
    await show({ features: undefined });
    const notice = q("program-update-notice");
    expect(notice).not.toBeNull();
    expect(notice?.textContent).toContain("older than this page");
    expect(notice?.textContent).toContain("Agents cannot list, group or close your tabs.");
  });

  it("names only what is lost when one feature is missing", async () => {
    await show({ features: ALL.filter((id) => id !== "agent_tabs") });
    const text = q("program-update-notice")?.textContent ?? "";
    expect(text).toContain("Agents cannot list, group or close your tabs.");
    expect(text).not.toContain("A command that starts with !");
  });

  it("offers a copy button with the install line on a Mac, and says what to do with it", async () => {
    await show({ platform: "mac" });
    expect(q("program-update-copy")).not.toBeNull();
    expect(q("program-update-download")).toBeNull();
    expect(q("program-update-notice")?.textContent).toContain("Paste it into Terminal");
  });

  it("copies the install line when the button is pressed, and says it was copied", async () => {
    await show({ platform: "linux" });
    await act(async () => q<HTMLButtonElement>("program-update-copy")!.click());
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(expect.stringContaining("install.sh"));
    expect(q("program-update-copy")?.textContent).toBe("Copied");
  });

  it("offers a download link on Windows, not a Terminal line", async () => {
    await show({ platform: "windows" });
    const link = q<HTMLAnchorElement>("program-update-download");
    expect(link).not.toBeNull();
    expect(link?.getAttribute("href")).toContain("openbrowser.me/download/windows");
    expect(q("program-update-copy")).toBeNull();
  });

  it("hides when dismissed and tells the page", async () => {
    const onDismiss = await show();
    await act(async () => q<HTMLButtonElement>("program-update-dismiss")!.click());
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });

  it("says when the copy did not work, so the person can select the line", async () => {
    vi.stubGlobal("navigator", { clipboard: { writeText: vi.fn().mockRejectedValue(new Error("no")) } });
    await show({ platform: "mac" });
    await act(async () => q<HTMLButtonElement>("program-update-copy")!.click());
    expect(q("program-update-notice")?.textContent).toContain("Select the line and copy it.");
  });
});
