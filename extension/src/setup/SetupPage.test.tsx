// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SetupAgent } from "../lib/workspace-types";
import { ActivityRail } from "../shell/ActivityRail";
import { SetupPage, SetupReminder } from "./SetupPage";
import { INSTALL_SH_COMMAND, WINDOWS_DOWNLOAD_URL } from "./install-command";
import { FORBIDDEN_MESSAGE } from "../lib/native-host";
import { showsStarBanner, type SetupStep } from "./steps";
import type { UseSetupResult } from "./useSetup";

const STEPS: SetupStep[] = ["start", "install", "agents", "sign_in", "project", "example"];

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
    step: "start",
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

function heading() {
  return container.querySelector("h1")?.textContent?.trim() ?? "";
}

function buttons() {
  return [...container.querySelectorAll("button")];
}

function buttonNamed(name: string) {
  return buttons().find((button) => button.textContent?.trim() === name);
}

function setInputValue(el: HTMLInputElement | HTMLSelectElement, value: string) {
  const proto = el instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? "change" : "input", { bubbles: true }));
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
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("SetupPage", () => {
  it("the_sidebar_shows_threads_by_default_and_offers_all_13_views", async () => {
    const primary = [["threads", "Threads and Tasks"]];
    const railHost = document.createElement("div");
    const railRoot = createRoot(railHost);
    await act(async () => {
      railRoot.render(<ActivityRail active="threads" onChange={() => undefined} />);
    });
    const defaultIcons = [...railHost.querySelectorAll("[data-view]")].map((el) => [
      el.getAttribute("data-view"),
      el.getAttribute("aria-label"),
    ]);
    expect(defaultIcons).toEqual(primary);
    const more = railHost.querySelector("[data-testid=activity-rail-more]") as HTMLButtonElement;
    expect(more.getAttribute("aria-expanded")).toBe("false");
    await act(async () => {
      more.click();
    });
    const allIcons = [...railHost.querySelectorAll("[data-view]")].map((el) => [
      el.getAttribute("data-view"),
      el.getAttribute("aria-label"),
    ]);
    expect(allIcons).toHaveLength(13);
    expect(allIcons.slice(0, 1)).toEqual(primary);
    await act(async () => {
      railRoot.unmount();
    });

    for (const step of STEPS) {
      await render(<SetupPage setup={makeSetup({ step })} onNavigate={() => undefined} platform="mac" />);
      const icons = [...container.querySelectorAll(".activity-rail [data-view]")].map((el) => [
        el.getAttribute("data-view"),
        el.getAttribute("aria-label"),
      ]);
      expect(icons).toEqual(primary);
      expect(container.querySelector("[data-testid=activity-rail-more]")).not.toBeNull();
    }
  });

  it("an_icon_calls_on_navigate_with_its_view", async () => {
    const onNavigate = vi.fn();
    await render(<SetupPage setup={makeSetup({ step: "start" })} onNavigate={onNavigate} platform="mac" />);
    await act(async () => {
      (container.querySelector('[data-view="threads"]') as HTMLButtonElement).click();
    });
    expect(onNavigate).toHaveBeenCalledWith("threads");
  });

  it("the_install_line_carries_the_extension_id_when_chrome_exposes_it", async () => {
    vi.stubGlobal("chrome", { runtime: { id: "cbanpfbkhhnjaphpknfloohodngpplip" } });
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    await render(<SetupPage setup={makeSetup({ step: "install" })} onNavigate={() => undefined} platform="mac" />);
    const expected = "curl -fsSL https://openbrowser.me/install.sh | bash -s -- --extension-id cbanpfbkhhnjaphpknfloohodngpplip";
    expect(container.querySelector("code")?.textContent).toBe(expected);
    await act(async () => {
      (container.querySelector("[data-testid=setup-copy-line]") as HTMLButtonElement).click();
    });
    expect(writeText).toHaveBeenCalledWith(expected);
  });

  it("shows the draft heading and main button on every step", async () => {
    await render(<SetupPage setup={makeSetup({ step: "start" })} onNavigate={() => undefined} platform="mac" />);
    expect(heading()).toBe("Let AI agents work in your browser and on your projects");
    expect(buttonNamed("Get started")).toBeTruthy();

    await render(<SetupPage setup={makeSetup({ step: "install" })} onNavigate={() => undefined} platform="mac" />);
    expect(heading()).toBe("Install OpenBrowser on this computer");
    expect(buttonNamed("Copy")).toBeTruthy();

    await render(<SetupPage setup={makeSetup({ step: "install" })} onNavigate={() => undefined} platform="linux" />);
    expect(heading()).toBe("Install OpenBrowser on this computer");
    expect(buttonNamed("Copy")).toBeTruthy();

    await render(<SetupPage setup={makeSetup({ step: "install" })} onNavigate={() => undefined} platform="windows" />);
    expect(heading()).toBe("Install OpenBrowser on this computer");
    expect(buttonNamed("Download OpenBrowser")).toBeTruthy();

    const agents = [
      makeAgent({ id: "codex", name: "Codex", installed: true }),
      makeAgent({ id: "claude-code", name: "Claude Code", installed: false }),
    ];
    await render(<SetupPage setup={makeSetup({ step: "agents", agents })} onNavigate={() => undefined} platform="mac" />);
    expect(heading()).toBe("Which agents do you want to use?");
    expect(buttonNamed("Install Claude Code")).toBeTruthy();

    await render(
      <SetupPage setup={makeSetup({ step: "sign_in", agents })} onNavigate={() => undefined} platform="mac" />,
    );
    expect(heading()).toBe("Sign in to your agents");
    expect(buttonNamed("Continue")).toBeTruthy();

    await render(<SetupPage setup={makeSetup({ step: "project" })} onNavigate={() => undefined} platform="mac" />);
    expect(heading()).toBe("Where should your agents work?");
    expect(buttonNamed("Create a new project")).toBeTruthy();

    await render(<SetupPage setup={makeSetup({ step: "example", agents })} onNavigate={() => undefined} platform="mac" />);
    expect(heading()).toBe("One message, several agents");
    expect(buttonNamed("Start my first chat")).toBeTruthy();
  });

  it("no_step_shows_an_address_or_a_code_and_only_mac_and_linux_show_one_line", async () => {
    const agents = [makeAgent({ id: "codex", name: "Codex" })];
    for (const step of STEPS) {
      for (const platform of ["mac", "windows", "linux"] as const) {
        await render(
          <SetupPage setup={makeSetup({ step, agents })} onNavigate={() => undefined} platform={platform} />,
        );
        const text = container.textContent ?? "";
        expect(text).not.toMatch(/ws:\/\//i);
        expect(text).not.toMatch(/127\.0\.0\.1/);
        expect(text).not.toMatch(/pairing/i);
        expect(text).not.toMatch(/runtime url/i);
        const codes = [...container.querySelectorAll("code")];
        if (step === "install" && platform !== "windows") {
          expect(codes).toHaveLength(1);
          expect(codes[0].textContent).toBe(INSTALL_SH_COMMAND);
        } else {
          expect(codes).toHaveLength(0);
        }
      }
    }
  });

  it("the_mac_and_linux_steps_copy_the_line", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    for (const platform of ["mac", "linux"] as const) {
      await render(
        <SetupPage
          key={platform}
          setup={makeSetup({ step: "install" })}
          onNavigate={() => undefined}
          platform={platform}
        />,
      );
      await act(async () => {
        (container.querySelector("[data-testid=setup-copy-line]") as HTMLButtonElement).click();
      });
      expect(writeText).toHaveBeenCalledWith(INSTALL_SH_COMMAND);
      expect(container.querySelector("[data-testid=setup-copy-line]")?.textContent?.trim()).toBe("Copied");
      expect(container.textContent).toContain("Waiting for OpenBrowser");
    }
  });

  it("the_install_step_outlines_its_steps", async () => {
    const expected: Record<string, string[]> = {
      mac: [
        "Click Copy.",
        "Open Terminal: press Command and Space, type Terminal and press Return.",
        "Paste the line and press Return.",
      ],
      linux: ["Click Copy.", "Open Terminal.", "Paste the line and press Return."],
      windows: [
        "Click Download OpenBrowser.",
        "When the download finishes, click Open.",
        "If Windows shows a warning, click More info, then Run anyway.",
      ],
    };
    for (const platform of ["mac", "linux", "windows"] as const) {
      await render(
        <SetupPage
          key={platform}
          setup={makeSetup({ step: "install" })}
          onNavigate={() => undefined}
          platform={platform}
        />,
      );
      const items = [...container.querySelectorAll("[data-testid=setup-install-steps] li")].map((li) =>
        li.textContent?.trim(),
      );
      expect(items).toEqual(expected[platform]);
    }
  });

  it("windows_downloads_then_opens_after_a_second_click", async () => {
    const onChanged = { addListener: vi.fn(), removeListener: vi.fn() };
    (globalThis as unknown as { chrome: unknown }).chrome = {
      permissions: { request: vi.fn(async () => true) },
      downloads: {
        download: vi.fn(async () => 42),
        search: vi.fn(async () => [{ id: 42, state: "complete" }]),
        open: vi.fn(async () => undefined),
        onChanged,
      },
    };
    await render(
      <SetupPage setup={makeSetup({ step: "install" })} onNavigate={() => undefined} platform="windows" />,
    );
    expect(container.textContent).not.toContain("curl ");

    await act(async () => {
      (container.querySelector("[data-testid=setup-download]") as HTMLButtonElement).click();
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });

    const chrome = (globalThis as unknown as { chrome: any }).chrome;
    expect(chrome.permissions.request).toHaveBeenCalledWith({ permissions: ["downloads", "downloads.open"] });
    expect(chrome.downloads.download).toHaveBeenCalledWith(
      expect.objectContaining({ url: WINDOWS_DOWNLOAD_URL }),
    );
    expect(heading()).toBe("Open OpenBrowser");

    await act(async () => {
      (container.querySelector("[data-testid=setup-open-download]") as HTMLButtonElement).click();
      await Promise.resolve();
    });
    expect(chrome.downloads.open).toHaveBeenCalledWith(42);
    expect(heading()).toBe("Confirm the installation");
    expect(container.textContent).toContain("This page continues when OpenBrowser is ready.");
  });

  it("windows_permission_refusal_shows_the_normal_download_link", async () => {
    (globalThis as unknown as { chrome: unknown }).chrome = {
      permissions: { request: vi.fn(async () => false) },
    };
    await render(<SetupPage setup={makeSetup({ step: "install" })} onNavigate={() => undefined} platform="windows" />);
    await act(async () => {
      (container.querySelector("[data-testid=setup-download]") as HTMLButtonElement).click();
      await Promise.resolve();
      await Promise.resolve();
    });
    const link = container.querySelector("[data-testid=setup-download-link]") as HTMLAnchorElement | null;
    expect(link).not.toBeNull();
    expect(link?.getAttribute("href")).toBe(WINDOWS_DOWNLOAD_URL);
    expect(link?.hasAttribute("download")).toBe(true);
    expect(link?.textContent?.trim()).toBe("Download OpenBrowser");
  });

  it("the_form_is_reused_for_other_agents_by_default", async () => {
    const saveAccount = vi.fn(async () => [
      { agent_id: "codex", ok: true },
      { agent_id: "claude-code", ok: true },
    ]);
    const setup = makeSetup({
      step: "sign_in",
      agents: [
        makeAgent({ id: "codex", name: "Codex" }),
        makeAgent({ id: "claude-code", name: "Claude Code" }),
      ],
      saveAccount,
    });
    await render(<SetupPage setup={setup} onNavigate={() => undefined} platform="mac" />);
    await act(async () => {
      (container.querySelector("[data-testid=setup-use-account-codex]") as HTMLButtonElement).click();
    });
    const kind = container.querySelector("[data-testid=setup-account-kind]") as HTMLSelectElement;
    await act(async () => {
      setInputValue(kind, "bedrock");
    });
    const also = container.querySelector("[data-testid=setup-account-also-claude-code]") as HTMLInputElement | null;
    expect(also).not.toBeNull();
    expect(also?.checked).toBe(true);
    const key = container.querySelector("[data-testid=setup-account-key]") as HTMLInputElement;
    await act(async () => {
      setInputValue(key, "bedrock-key");
    });
    await act(async () => {
      (container.querySelector("[data-testid=setup-account-form-codex]") as HTMLFormElement).dispatchEvent(
        new Event("submit", { bubbles: true, cancelable: true }),
      );
      await Promise.resolve();
    });
    expect(saveAccount).toHaveBeenCalledWith({
      agent_ids: ["codex", "claude-code"],
      kind: "bedrock",
      fields: { region: "us-east-1", key: "bedrock-key" },
    });
  });

  it("the_star_banner_waits_for_the_first_answer", () => {
    expect(showsStarBanner({ dismissed: false, step: "start", later: false, firstAnswer: true })).toBe(false);
    expect(showsStarBanner({ dismissed: false, step: "done", later: false, firstAnswer: false })).toBe(false);
    expect(showsStarBanner({ dismissed: false, step: "done", later: false, firstAnswer: true })).toBe(true);
    expect(showsStarBanner({ dismissed: false, step: "agents", later: true, firstAnswer: true })).toBe(true);
    expect(showsStarBanner({ dismissed: true, step: "done", later: false, firstAnswer: true })).toBe(false);
  });

  it("has a clear keyboard order and screen reader names", async () => {
    await render(<SetupPage setup={makeSetup({ step: "start" })} onNavigate={() => undefined} platform="mac" />);
    const focusables = [...container.querySelectorAll("button:not([disabled]), a[href], input, select, textarea")];
    expect(focusables.slice(0, 2).every((el) => el.closest(".activity-rail") !== null)).toBe(true);
    expect(focusables[2]?.textContent?.trim()).toBe("Get started");
    expect(container.querySelector('[role="img"]')?.getAttribute("aria-label")).toBe("Step 1 of 5");

    await render(
      <SetupPage
        setup={makeSetup({
          step: "agents",
          agents: [makeAgent({ id: "codex", name: "Codex" })],
          progress: { codex: { state: "downloading", error: null } },
        })}
        onNavigate={() => undefined}
        platform="mac"
      />,
    );
    expect(container.querySelector('[role="progressbar"]')?.getAttribute("aria-valuenow")).toBe("0");
    expect(heading()).toBe("Installing Codex");
  });

  it("finish_later_shows_one_card_with_one_button", async () => {
    const onResume = vi.fn();
    await render(<SetupReminder onResume={onResume} />);
    const card = container.querySelector("[data-testid=setup-todo]") as HTMLElement;
    expect(card.textContent).toContain("Setup is not finished");
    expect(card.textContent).toContain("Agents can work after the last steps.");
    const cardButtons = card.querySelectorAll("button");
    expect(cardButtons).toHaveLength(1);
    expect(cardButtons[0].textContent?.trim()).toBe("Finish setup");
    await act(async () => {
      (cardButtons[0] as HTMLButtonElement).click();
    });
    expect(onResume).toHaveBeenCalledTimes(1);
  });

  it("finish_later_button_sets_later_on_steps_2_to_4", async () => {
    const setup = makeSetup({ step: "agents", agents: [makeAgent({ id: "codex", name: "Codex" })] });
    await render(<SetupPage setup={setup} onNavigate={() => undefined} platform="mac" />);
    const later = container.querySelector("[data-testid=setup-finish-later]") as HTMLButtonElement;
    expect(later).not.toBeNull();
    await act(async () => {
      later.click();
    });
    expect(setup.finishLater).toHaveBeenCalledTimes(1);

    await render(<SetupPage setup={makeSetup({ step: "start" })} onNavigate={() => undefined} platform="mac" />);
    expect(container.querySelector("[data-testid=setup-finish-later]")).toBeNull();
  });

  it("finish_later shows a spinner until the step is stored", async () => {
    let release!: () => void;
    const pending = new Promise<void>((resolve) => { release = resolve; });
    const setup = makeSetup({
      step: "agents",
      agents: [makeAgent({ id: "codex", name: "Codex" })],
      finishLater: vi.fn(() => pending),
    });
    await render(<SetupPage setup={setup} onNavigate={() => undefined} platform="mac" />);
    const later = container.querySelector("[data-testid=setup-finish-later]") as HTMLButtonElement;
    await act(async () => {
      later.click();
    });
    expect(later.disabled).toBe(true);
    expect(later.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
      await pending;
    });
    expect(later.disabled).toBe(false);
    expect(later.querySelector(".spinner")).toBeNull();
  });

  it("copy shows a spinner while the clipboard write is pending", async () => {
    let release!: () => void;
    const writeText = vi.fn(() => new Promise<void>((resolve) => { release = resolve; }));
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    await render(<SetupPage setup={makeSetup({ step: "install" })} onNavigate={() => undefined} platform="mac" />);
    const button = container.querySelector("[data-testid=setup-copy-line]") as HTMLButtonElement;
    await act(async () => {
      button.click();
    });
    expect(button.disabled).toBe(true);
    expect(button.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    expect(button.disabled).toBe(false);
    expect(button.querySelector(".spinner")).toBeNull();
    expect(button.textContent?.trim()).toBe("Copied");
  });

  it("agent retry shows a spinner until the reinstall request settles", async () => {
    let release!: () => void;
    const pending = new Promise<void>((resolve) => { release = resolve; });
    const install = vi.fn(() => pending);
    const setup = makeSetup({
      step: "agents",
      agents: [makeAgent({ id: "codex", name: "Codex" })],
      progress: { codex: { state: "failed", error: "network" } },
      install,
    });
    await render(<SetupPage setup={setup} onNavigate={() => undefined} platform="mac" />);
    const retry = buttonNamed("Try again") as HTMLButtonElement;
    expect(retry).toBeTruthy();
    await act(async () => {
      retry.click();
    });
    expect(retry.disabled).toBe(true);
    expect(retry.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
      await pending;
    });
    expect(retry.disabled).toBe(false);
    expect(retry.querySelector(".spinner")).toBeNull();
  });

  it("more_views_is_locked_while_openbrowser_could_not_start", async () => {
    await render(
      <SetupPage
        setup={makeSetup({ step: "install", error: "OpenBrowser could not start." })}
        onNavigate={() => undefined}
        platform="mac"
      />,
    );
    const more = container.querySelector("[data-testid=activity-rail-more]") as HTMLButtonElement;
    expect(more.disabled).toBe(true);
    expect(more.getAttribute("aria-disabled")).toBe("true");
    expect(container.querySelectorAll(".activity-rail [data-view]")).toHaveLength(1);
    await act(async () => {
      more.click();
    });
    expect(container.querySelectorAll(".activity-rail [data-view]")).toHaveLength(1);
    expect(container.querySelector("[data-testid=setup-unavailable]")?.textContent).toContain(
      "OpenBrowser could not start.",
    );
  });

  it("more_views_unlocks_when_there_is_no_startup_error", async () => {
    await render(
      <SetupPage setup={makeSetup({ step: "install", error: null })} onNavigate={() => undefined} platform="mac" />,
    );
    const more = container.querySelector("[data-testid=activity-rail-more]") as HTMLButtonElement;
    expect(more.disabled).toBe(false);
    await act(async () => {
      more.click();
    });
    expect(container.querySelectorAll(".activity-rail [data-view]")).toHaveLength(13);
  });

  it("forbidden_native_host_shows_the_install_line_message_and_locks_more_views", async () => {
    await render(
      <SetupPage
        setup={makeSetup({ step: "install", error: FORBIDDEN_MESSAGE })}
        onNavigate={() => undefined}
        platform="mac"
      />,
    );
    expect(container.querySelector("[data-testid=setup-unavailable]")?.textContent).toContain(FORBIDDEN_MESSAGE);
    expect((container.querySelector("[data-testid=activity-rail-more]") as HTMLButtonElement).disabled).toBe(true);
  });
});
