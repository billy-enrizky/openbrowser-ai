import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { ProviderAccountsPane, UsageSettingsPane } from "./SettingsPanes";

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>) {
  return {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => handler(method, params)),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

function setNativeValue(el: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

describe("Settings panes", () => {
  let container: HTMLDivElement;
  let root: Root;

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
    vi.restoreAllMocks();
  });

  it("renders unavailable usage honestly when no provider usage exists", async () => {
    const onRefresh = vi.fn(async () => undefined);
    const usage = {
      measured_runs: 2,
      runs_with_reported_usage: 0,
      token_usage_status: "unavailable_no_provider_usage_reported",
      input_tokens: null,
      output_tokens: null,
      total_tokens: null,
      cost_usd: null,
      prompt_chars: 12,
      assistant_chars: 34,
      billing_api_status: "unavailable_no_provider_billing_api",
    };
    await act(async () => {
      root.render(<UsageSettingsPane usage={usage} onRefresh={onRefresh} />);
    });
    expect(container.querySelector("[data-testid=usage-measured-runs]")?.textContent).toBe("2");
    expect(container.querySelector("[data-testid=usage-runs-with-usage]")?.textContent).toBe("0");
    expect(container.querySelector("[data-testid=usage-total-tokens]")?.textContent).toBe("unavailable");
    expect(container.querySelector("[data-testid=usage-cost-usd]")?.textContent).toBe("unavailable");
    expect(container.querySelector("[data-testid=usage-token-unavailable]")?.textContent).toContain("No token counts or spend are invented");
    expect(container.querySelector("[data-testid=usage-billing-unavailable]")?.textContent).toContain("Provider billing and credit balances are unavailable");

    await act(async () => {
      (container.querySelector("[data-testid=usage-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(onRefresh).toHaveBeenCalledTimes(1);
  });

  it("formats measured token and cost values only when the broker reports them", async () => {
    const usage = {
      measured_runs: 4,
      runs_with_reported_usage: 2,
      token_usage_status: "measured_from_run_records",
      input_tokens: 1234,
      output_tokens: 567,
      total_tokens: 1801,
      cost_usd: 0.1234,
      prompt_chars: 900,
      assistant_chars: 2100,
    };
    await act(async () => {
      root.render(<UsageSettingsPane usage={usage} onRefresh={vi.fn(async () => undefined)} />);
    });
    expect(container.querySelector("[data-testid=usage-input-tokens]")?.textContent).toBe("1,234");
    expect(container.querySelector("[data-testid=usage-output-tokens]")?.textContent).toBe("567");
    expect(container.querySelector("[data-testid=usage-total-tokens]")?.textContent).toBe("1,801");
    expect(container.querySelector("[data-testid=usage-cost-usd]")?.textContent).toBe("$0.1234");
    expect(container.querySelector("[data-testid=usage-token-unavailable]")).toBeNull();
  });

  it("renders provider capability status and confirms token or key removal without exposing secrets", async () => {
    let oauthAuthenticated = true;
    let apiKeyStored = true;
    const broker = makeMockBroker(async (method) => {
      if (method === "capabilities.get") {
        return {
          providers: {
            codex: {
              id: "codex",
              name: "Codex",
              auth: {
                oauth: { supported: true, configured: true },
                api_key: { supported: true },
                native: { supported: true, description: "Use the Codex CLI sign-in." },
              },
            },
          },
        };
      }
      if (method === "auth.status") {
        return {
          oauth: {
            authenticated: oauthAuthenticated,
            expired: false,
            has_refresh_token: oauthAuthenticated,
            expires_at: 1893456000,
          },
          api_key: { authenticated: apiKeyStored, stored: apiKeyStored, env_var: "OPENAI_API_KEY" },
        };
      }
      if (method === "auth.oauth.refresh") return { refreshed: true };
      if (method === "auth.oauth.revoke") {
        oauthAuthenticated = false;
        return { revoked: true };
      }
      if (method === "auth.api_key.clear") {
        apiKeyStored = false;
        return { cleared: true };
      }
      return {};
    });

    await act(async () => {
      root.render(<ProviderAccountsPane broker={broker} onOpenView={vi.fn()} />);
    });
    await settle();

    expect(container.querySelector("[data-testid=provider-oauth-status-codex]")?.textContent).toContain("Signed in");
    expect(container.querySelector("[data-testid=provider-apikey-status-codex]")?.textContent).toContain("Stored in the broker secret store");
    expect(container.querySelector("[data-testid=provider-native-status-codex]")?.textContent).toContain("Codex CLI sign-in");
    expect(container.textContent).not.toContain("sk-");

    await act(async () => {
      (container.querySelector("[data-testid=provider-oauth-refresh-codex]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("auth.oauth.refresh", { provider: "codex" });

    await act(async () => {
      (container.querySelector("[data-testid=provider-oauth-revoke-codex]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).not.toHaveBeenCalledWith("auth.oauth.revoke", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=provider-oauth-revoke-confirm-codex]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("auth.oauth.revoke", { provider: "codex" });
    expect(container.querySelector("[data-testid=provider-oauth-status-codex]")?.textContent).toContain("Not signed in");

    await act(async () => {
      (container.querySelector("[data-testid=provider-apikey-clear-codex]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=provider-apikey-clear-confirm-codex]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("auth.api_key.clear", { provider: "codex" });
    expect(container.querySelector("[data-testid=provider-apikey-status-codex]")?.textContent).toContain("Not configured");
  });

  it("runs OAuth PKCE sign-in through chrome.identity and clears the API key input after validation", async () => {
    let oauthAuthenticated = false;
    const broker = makeMockBroker(async (method) => {
      if (method === "capabilities.get") {
        return {
          providers: {
            codex: {
              id: "codex",
              name: "Codex",
              auth: {
                oauth: { supported: true, configured: true },
                api_key: { supported: true },
              },
            },
          },
        };
      }
      if (method === "auth.status") {
        return {
          oauth: { authenticated: oauthAuthenticated, expired: false, has_refresh_token: oauthAuthenticated },
          api_key: { authenticated: false, stored: false },
        };
      }
      if (method === "auth.oauth.start") {
        return { authorization_url: "https://auth.example.invalid/authorize?state=state-1&code_challenge=challenge-1" };
      }
      if (method === "auth.oauth.complete") {
        oauthAuthenticated = true;
        return { ok: true };
      }
      if (method === "auth.api_key.validate") return { valid: true };
      return {};
    });
    const chromeMock = {
      permissions: { request: vi.fn(async () => true) },
      identity: {
        launchWebAuthFlow: vi.fn(async () => "https://extension-id.chromiumapp.org/?code=code-1&state=state-1"),
      },
    };
    const previousChrome = (globalThis as { chrome?: unknown }).chrome;
    (globalThis as { chrome?: unknown }).chrome = chromeMock;
    try {
      await act(async () => {
        root.render(<ProviderAccountsPane broker={broker} onOpenView={vi.fn()} />);
      });
      await settle();

      await act(async () => {
        (container.querySelector("[data-testid=provider-oauth-signin-codex]") as HTMLButtonElement).click();
      });
      await settle();
      expect(chromeMock.permissions.request).toHaveBeenCalledWith({ permissions: ["identity"] });
      expect(broker.request).toHaveBeenCalledWith("auth.oauth.start", { provider: "codex" });
      expect(chromeMock.identity.launchWebAuthFlow).toHaveBeenCalledWith({
        url: "https://auth.example.invalid/authorize?state=state-1&code_challenge=challenge-1",
        interactive: true,
      });
      expect(broker.request).toHaveBeenCalledWith("auth.oauth.complete", {
        provider: "codex",
        callback_url: "https://extension-id.chromiumapp.org/?code=code-1&state=state-1",
      });
      expect(container.querySelector("[data-testid=provider-oauth-status-codex]")?.textContent).toContain("Signed in");

      const keyInput = container.querySelector("[data-testid=provider-apikey-input-codex]") as HTMLInputElement;
      await act(async () => {
        setNativeValue(keyInput, "test-key-not-a-real-secret");
      });
      await act(async () => {
        (container.querySelector("[data-testid=provider-apikey-save-codex]") as HTMLButtonElement).click();
      });
      await settle();
      expect(broker.request).toHaveBeenCalledWith("auth.api_key.validate", {
        provider: "codex",
        api_key: "test-key-not-a-real-secret",
      });
      expect((container.querySelector("[data-testid=provider-apikey-input-codex]") as HTMLInputElement).value).toBe("");
      expect(container.innerHTML).not.toContain("test-key-not-a-real-secret");
    } finally {
      (globalThis as { chrome?: unknown }).chrome = previousChrome;
    }
  });
});
