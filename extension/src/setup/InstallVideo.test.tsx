// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { InstallVideo } from "./InstallVideo";
import { SetupPage } from "./SetupPage";
import { makeSetup } from "./test-support";

let container: HTMLDivElement;
let root: Root;
let play: ReturnType<typeof vi.fn>;
let pause: ReturnType<typeof vi.fn>;

function video() {
  return container.querySelector("[data-testid=setup-video]") as HTMLVideoElement | null;
}

function toggle() {
  return container.querySelector("[data-testid=setup-video-toggle]") as HTMLButtonElement;
}

let wide = true;

function mockMotion(reduce: boolean) {
  window.matchMedia = ((query: string) => ({
    matches: query.includes("prefers-reduced-motion") ? reduce : query.includes("min-width") ? wide : false,
    media: query,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    onchange: null,
    dispatchEvent: () => false,
  })) as typeof window.matchMedia;
}

beforeEach(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  document.documentElement.dataset.theme = "light";
  wide = true;
  mockMotion(false);
  play = vi.fn(async () => undefined);
  pause = vi.fn();
  // jsdom does not play media. The page only needs to call these.
  Object.defineProperty(HTMLMediaElement.prototype, "play", { configurable: true, value: play });
  Object.defineProperty(HTMLMediaElement.prototype, "pause", { configurable: true, value: pause });
  Object.defineProperty(HTMLMediaElement.prototype, "paused", { configurable: true, writable: true, value: false });
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => {
    root.unmount();
  });
  container.remove();
  delete document.documentElement.dataset.theme;
});

describe("InstallVideo", () => {
  it("shows a muted looping video that plays by itself, and says what it shows", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    const element = video()!;
    expect(element).not.toBeNull();
    expect(element.muted).toBe(true);
    expect(element.loop).toBe(true);
    expect(element.autoplay).toBe(true);
    expect(element.getAttribute("playsinline")).not.toBeNull();
    expect(container.textContent).toContain("How to install");
    expect(container.querySelector("[data-testid=setup-video-panel]")?.getAttribute("aria-label")).toBe("How to install OpenBrowser");
  });

  it("uses a file from the package and never an address on the internet", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    const source = video()!.getAttribute("src") ?? "";
    const poster = video()!.getAttribute("poster") ?? "";
    for (const address of [source, poster]) {
      expect(address).not.toMatch(/^https?:/);
      expect(address).not.toMatch(/^\/\//);
    }
    expect(source).toMatch(/openbrowser-install-light.*\.webm$/);
    expect(poster).toMatch(/openbrowser-install-light-poster.*\.webp$/);
  });

  it("shows the spinner while the video loads and takes it away when it can play", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    expect(container.querySelector(".setup-stage-loading")).not.toBeNull();
    await act(async () => {
      video()!.dispatchEvent(new Event("canplay"));
    });
    expect(container.querySelector(".setup-stage-loading")).toBeNull();
  });

  it("pauses and plays from the button, and the button names what it will do", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    const element = video()!;
    Object.defineProperty(element, "paused", { configurable: true, writable: true, value: false });
    expect(toggle().getAttribute("aria-label")).toBe("Pause the video");
    await act(async () => {
      toggle().click();
    });
    expect(pause).toHaveBeenCalledTimes(1);
    // The button names what the video does, so it waits for the video to say it paused.
    expect(toggle().getAttribute("aria-label")).toBe("Pause the video");
    await act(async () => {
      element.dispatchEvent(new Event("pause"));
    });
    expect(toggle().getAttribute("aria-label")).toBe("Play the video");
    expect(toggle().hasAttribute("aria-pressed")).toBe(false);
    Object.defineProperty(element, "paused", { configurable: true, writable: true, value: true });
    await act(async () => {
      toggle().click();
    });
    expect(play).toHaveBeenCalledTimes(1);
    await act(async () => {
      element.dispatchEvent(new Event("play"));
    });
    expect(toggle().getAttribute("aria-label")).toBe("Pause the video");
  });

  it("starts paused for a person who asked their computer for less movement", async () => {
    mockMotion(true);
    await act(async () => {
      root.render(<InstallVideo />);
    });
    expect(video()!.autoplay).toBe(false);
    expect(toggle().getAttribute("aria-label")).toBe("Play the video");
  });

  it("shows the still picture with a description when the video cannot load, and drops the pause button", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    await act(async () => {
      video()!.dispatchEvent(new Event("error"));
    });
    expect(video()).toBeNull();
    const picture = container.querySelector("img.setup-stage-media") as HTMLImageElement;
    expect(picture.alt).toBe("Open Terminal, paste the install line, and wait. OpenBrowser continues by itself.");
    expect(container.querySelector("[data-testid=setup-video-toggle]")).toBeNull();
    expect(container.querySelector(".setup-stage-loading")).toBeNull();
  });

  it("switches to the dark video when the theme changes", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    expect(video()!.getAttribute("src")).toMatch(/install-light/);
    await act(async () => {
      document.documentElement.dataset.theme = "dark";
      await Promise.resolve();
    });
    expect(video()!.getAttribute("src")).toMatch(/install-dark/);
    expect(video()!.getAttribute("poster")).toMatch(/install-dark-poster/);
  });

  it("shows the spinner again while the file for the new theme loads", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    await act(async () => {
      video()!.dispatchEvent(new Event("canplay"));
    });
    expect(container.querySelector(".setup-stage-loading")).toBeNull();
    await act(async () => {
      document.documentElement.dataset.theme = "dark";
      await Promise.resolve();
    });
    expect(container.querySelector(".setup-stage-loading")).not.toBeNull();
    await act(async () => {
      video()!.dispatchEvent(new Event("canplay"));
    });
    expect(container.querySelector(".setup-stage-loading")).toBeNull();
  });
});

describe("InstallVideo follows the real video", () => {
  it("does not load a video at all when the window is too narrow to show the panel", async () => {
    wide = false;
    mockMotion(false);
    await act(async () => {
      root.render(<InstallVideo />);
    });
    expect(video()).toBeNull();
    expect(container.querySelector(".setup-stage-loading")).toBeNull();
  });

  it("says Play when the computer blocked the automatic start", async () => {
    await act(async () => {
      root.render(<InstallVideo />);
    });
    expect(toggle().getAttribute("aria-label")).toBe("Pause the video");
    await act(async () => {
      video()!.dispatchEvent(new Event("pause"));
    });
    expect(toggle().getAttribute("aria-label")).toBe("Play the video");
    await act(async () => {
      video()!.dispatchEvent(new Event("play"));
    });
    expect(toggle().getAttribute("aria-label")).toBe("Pause the video");
  });
});

describe("SetupPage frame", () => {
  it("shows the video only for the two steps it explains, and only on a Mac", async () => {
    for (const [step, platform, shown] of [
      ["start", "mac", true],
      ["install", "mac", true],
      ["install", "windows", false],
      ["install", "linux", false],
      ["start", "windows", false],
      ["agents", "mac", false],
      ["sign_in", "mac", false],
      ["project", "mac", false],
      ["example", "mac", false],
    ] as const) {
      await act(async () => {
        root.render(<SetupPage setup={makeSetup({ step })} platform={platform} />);
      });
      const frame = container.querySelector("[data-testid=setup-page]") as HTMLElement;
      expect(container.querySelector("[data-testid=setup-video-panel]") !== null, `${step} on ${platform}`).toBe(shown);
      expect(frame.dataset.video, `${step} on ${platform}`).toBe(shown ? "on" : "off");
    }
  });

  it("has the logo and the name at the top left and the video on the right", async () => {
    await act(async () => {
      root.render(<SetupPage setup={makeSetup({ step: "start" })} platform="mac" />);
    });
    const brand = container.querySelector(".setup-top .setup-brand") as HTMLElement;
    expect(brand.textContent?.trim()).toBe("OpenBrowser");
    expect(brand.querySelector(".setup-logo svg")).not.toBeNull();
    const frame = container.querySelector("[data-testid=setup-page]") as HTMLElement;
    expect(frame.lastElementChild?.getAttribute("data-testid")).toBe("setup-video-panel");
  });

  it("says in the first card what the five steps are, in the words of the steps themselves", async () => {
    await act(async () => {
      root.render(<SetupPage setup={makeSetup({ step: "start" })} platform="mac" />);
    });
    const lines = [...container.querySelectorAll("[data-testid=setup-card-steps] li")].map((item) => item.textContent);
    expect(lines).toEqual([
      "Install OpenBrowser on this computer",
      "Choose your agents",
      "Sign in to them",
      "Pick a project folder",
      "Start your first chat",
    ]);
  });

  it("keeps the step dots and their label on every step", async () => {
    for (const [step, number] of [["start", 1], ["install", 1], ["agents", 2], ["sign_in", 3], ["project", 4], ["example", 5]] as const) {
      await act(async () => {
        root.render(<SetupPage setup={makeSetup({ step })} platform="mac" />);
      });
      expect(container.querySelector(".setup-dots")?.getAttribute("aria-label")).toBe(`Step ${number} of 5`);
    }
  });
});
