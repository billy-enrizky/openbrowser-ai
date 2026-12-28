// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SetupAgent } from "../../lib/workspace-types";
import type { UseSetupResult } from "../useSetup";
import { ExampleStep } from "./Example";

function makeAgent(overrides: Partial<SetupAgent> & { id: string; name: string }): SetupAgent {
  return {
    installed: true,
    version: "1.0.0",
    ready: false,
    method: null,
    accounts: ["api_key", "bedrock", "vertex", "azure", "litellm"],
    install: "",
    sign_in: "",
    ...overrides,
  };
}

function makeSetup(overrides: Partial<UseSetupResult> = {}): UseSetupResult {
  return {
    step: "example",
    agents: [],
    status: null,
    error: null,
    later: false,
    loading: false,
    tourSeen: false,
    progress: {},
    signInState: null,
    start: vi.fn(async () => {}),
    install: vi.fn(async () => {}),
    signIn: vi.fn(async () => {}),
    cancelSignIn: vi.fn(async () => {}),
    saveAccount: vi.fn(async () => []),
    createProject: vi.fn(async () => null),
    chooseFolder: vi.fn(async () => null),
    finishLater: vi.fn(async () => {}),
    resume: vi.fn(async () => {}),
    finish: vi.fn(async () => {}),
    refresh: vi.fn(async () => null),
    probe: vi.fn(async () => {}),
    markTourSeen: vi.fn(async () => {}),
    ...overrides,
  };
}

let container: HTMLDivElement;
let root: Root;

async function render(node: ReactNode) {
  await act(async () => {
    root.render(node);
  });
}

function buttonNamed(name: string) {
  return [...container.querySelectorAll("button")].find((button) => button.textContent?.trim() === name);
}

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
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("the example step", () => {
  it("names the person's own agent and says that it is an example", async () => {
    vi.useFakeTimers();
    const setup = makeSetup({
      agents: [
        makeAgent({ id: "codex", name: "Codex", ready: false }),
        makeAgent({ id: "claude-code", name: "Claude Code", ready: true }),
      ],
    });
    await render(<ExampleStep setup={setup} />);
    expect(container.querySelector("h1")?.textContent?.trim()).toBe("One message, several agents");
    expect(container.textContent).toContain("Claude Code can split a big task");
    expect(container.textContent).toContain("This is an example.");
    expect(container.textContent).toContain("It uses none of your plan.");

    await act(async () => {
      vi.advanceTimersByTime(4000);
    });
    expect(container.textContent).toContain("Claude Code: The page for your bakery is ready.");
    expect(buttonNamed("Show it again")).toBeTruthy();

    await act(async () => {
      buttonNamed("Show it again")?.click();
    });
    expect(setup.finish).not.toHaveBeenCalled();
    expect(setup.start).not.toHaveBeenCalled();
    expect(setup.install).not.toHaveBeenCalled();
    expect(setup.signIn).not.toHaveBeenCalled();
    expect(setup.saveAccount).not.toHaveBeenCalled();
    expect(setup.createProject).not.toHaveBeenCalled();
    expect(setup.chooseFolder).not.toHaveBeenCalled();
    expect(setup.finishLater).not.toHaveBeenCalled();
    expect(setup.markTourSeen).not.toHaveBeenCalled();
  });

  it("Start my first chat runs the first chat callback instead of finishing alone", async () => {
    const onStart = vi.fn(async () => {});
    const setup = makeSetup({ agents: [makeAgent({ id: "codex", name: "Codex", ready: true })] });
    await render(<ExampleStep setup={setup} onStart={onStart} />);
    await act(async () => {
      buttonNamed("Start my first chat")?.click();
    });
    expect(onStart).toHaveBeenCalledTimes(1);
    expect(setup.finish).not.toHaveBeenCalled();

    const solo = makeSetup({ agents: [makeAgent({ id: "codex", name: "Codex", ready: true })] });
    await render(<ExampleStep setup={solo} />);
    await act(async () => {
      buttonNamed("Start my first chat")?.click();
    });
    expect(solo.finish).toHaveBeenCalledTimes(1);
  });
});
