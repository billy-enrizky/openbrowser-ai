import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { startSelection, type BrokerClient, type Capabilities } from "../lib/protocol";
import { makeAgent, makeSetup } from "../setup/test-support";
import { AgentsPane } from "./AgentsPane";
import { ConnectionCard } from "./ConnectionCard";
import { SearchEngineRow } from "./SearchEngineRow";
import { UsagePane } from "./UsagePane";

let container: HTMLDivElement;
let root: Root;

const q = <T extends HTMLElement>(id: string) => container.querySelector(`[data-testid="${id}"]`) as T;

async function render(node: ReactNode) {
  await act(async () => {
    root.render(node);
  });
}

async function click(id: string) {
  await act(async () => {
    q<HTMLButtonElement>(id).click();
  });
}

async function choose(el: HTMLInputElement | HTMLSelectElement, value: string) {
  await act(async () => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), "value")?.set?.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  });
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

describe("AgentsPane", () => {
  const agents = [
    makeAgent({ id: "codex", name: "Codex", ready: true, method: "sign_in", sign_in: "login" }),
    makeAgent({ id: "claude-code", name: "Claude Code", ready: true, method: "account", sign_in: "auth login" }),
    makeAgent({ id: "cursor", name: "Cursor", sign_in: "login" }),
    makeAgent({ id: "opencode", name: "OpenCode", installed: false }),
  ];

  it("loads the agents and offers what each of them needs", async () => {
    const setup = makeSetup({ step: "done", agents });
    await render(<AgentsPane setup={setup} connected />);
    expect(setup.showAgents).toHaveBeenCalledTimes(1);
    const buttons = (id: string) => [...q(`agent-${id}`).querySelectorAll("button")].map((button) => button.textContent);
    expect(buttons("codex")).toEqual(["Sign in again", "Use a key"]);
    expect(buttons("claude-code")).toEqual(["Change account", "Remove account"]);
    expect(buttons("cursor")).toEqual(["Sign in", "Use a key"]);
    expect(buttons("opencode")).toEqual(["Install"]);
    await click("agent-install-opencode");
    expect(setup.install).toHaveBeenCalledWith("opencode");
    await click("agent-sign-in-cursor");
    expect(setup.signIn).toHaveBeenCalledWith("cursor");
  });

  it("saves a key through the same form as the first setup", async () => {
    const saveAccount = vi.fn(async () => [{ agent_id: "cursor", ok: true }]);
    await render(<AgentsPane setup={makeSetup({ agents, saveAccount })} connected />);
    await click("agent-account-cursor");
    await choose(q<HTMLInputElement>("setup-account-key"), "a-key");
    await act(async () => {
      q("setup-account-form-cursor").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    expect(saveAccount).toHaveBeenCalledWith({ agent_ids: ["cursor"], kind: "api_key", fields: { key: "a-key" } });
    expect(q("setup-account-form-cursor")).toBeNull();
  });

  it("asks before it deletes a saved account", async () => {
    const setup = makeSetup({ agents });
    await render(<AgentsPane setup={setup} connected />);
    await click("agent-account-remove-claude-code");
    expect(setup.clearAccount).not.toHaveBeenCalled();
    await click("agent-account-remove-confirm-claude-code");
    expect(setup.clearAccount).toHaveBeenCalledWith("claude-code");
  });
});

describe("SearchEngineRow", () => {
  it("saves a known page at once and another page only with a place for the words", async () => {
    const onChange = vi.fn();
    await render(<SearchEngineRow saved="ddg" onChange={onChange} />);
    const select = q<HTMLSelectElement>("browser-search-engine-select");
    expect(select.value).toBe("DuckDuckGo");
    await choose(select, "Kagi");
    expect(onChange.mock.calls).toEqual([["Kagi"]]);
    await choose(select, "other");
    const address = q<HTMLInputElement>("browser-search-address");
    const leave = () => act(async () => {
      address.dispatchEvent(new FocusEvent("focusout", { bubbles: true }));
    });
    await choose(address, "https://example.com/");
    await leave();
    expect(container.querySelector("[role=alert]")?.textContent).toBe("Enter an address with %s where the words go");
    await choose(address, "https://example.com/?q=%s");
    await leave();
    expect(onChange.mock.calls).toEqual([["Kagi"], ["https://example.com/?q=%s"]]);
  });
});

describe("UsagePane", () => {
  it("shows reported numbers and says when an agent reported none", async () => {
    await render(<UsagePane usage={{ measured_runs: 4, input_tokens: 1234, output_tokens: null, total_tokens: null, cost_usd: 0.1234 }} onRefresh={async () => undefined} />);
    expect(q("usage-measured-runs").textContent).toBe("4");
    expect(q("usage-input-tokens").textContent).toBe("1,234");
    expect(q("usage-output-tokens").textContent).toBe("Not reported");
    expect(q("usage-cost-usd").textContent).toBe("$0.1234");
  });
});

describe("ConnectionCard", () => {
  it("connects with a code and says why it could not", async () => {
    const connect = vi.fn().mockRejectedValueOnce(new Error("The code is wrong")).mockResolvedValue(undefined);
    const broker = { status: "disconnected", connectedUrl: null, connect, autoConnect: vi.fn(), disconnect: vi.fn() } as unknown as BrokerClient;
    await render(<ConnectionCard broker={broker} />);
    await click("connect-with-code");
    await choose(q<HTMLInputElement>("pairing-code"), "one");
    const submit = () => act(async () => {
      container.querySelector("form")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await submit();
    expect(q("connection-error").textContent).toContain("The code is wrong");
    await submit();
    expect(connect).toHaveBeenLastCalledWith("ws://127.0.0.1:8765", "one");
    expect(q("connection-error")).toBeNull();
  });
});

describe("startSelection", () => {
  const model = (id: string, efforts: string[]) => ({ id, name: id, provider: "p", efforts: efforts.map((effort) => ({ id: effort, name: effort })), image_support: false });
  const harness = (id: string, run: boolean, models: ReturnType<typeof model>[]) => ({
    id, name: id, models, supports: { agent_run: run }, permission_modes: ["supervised", "auto"].map((mode) => ({ id: mode, name: mode })), profiles: [],
  });
  const capabilities = {
    harnesses: [harness("codex", true, [model("big", ["low", "high"]), model("small", ["low"])]), harness("claude-code", true, [model("opus", ["high"])]), harness("cursor", false, [model("auto", ["low"])])],
  } as unknown as Capabilities;

  it("uses the saved agent, model, effort and permission", () => {
    expect(startSelection(capabilities, { default_harness: "codex", default_model: "big", default_effort: "high", default_permission_mode: "auto" }))
      .toMatchObject({ harness_id: "codex", model_id: "big", effort_id: "high", permission_mode: "auto" });
    expect(startSelection(capabilities, { default_harness: "claude-code" })).toMatchObject({ harness_id: "claude-code", model_id: "opus" });
  });

  it("takes the second model when the first one is gone, and a working agent when the saved one cannot work", () => {
    expect(startSelection(capabilities, { default_harness: "codex", default_model: "gone", fallback_model: "small" })).toMatchObject({ model_id: "small" });
    expect(startSelection(capabilities, { default_harness: "cursor", default_model: "auto" })).toMatchObject({ harness_id: "codex", model_id: "big" });
  });
});
