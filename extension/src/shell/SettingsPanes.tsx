import { useEffect, useState } from "react";
import { toast } from "sonner";
import type { BrokerClient, ProviderCapability } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";
import { Badge, Button, Input } from "../components/ui";
import type { ViewId } from "./ActivityRail";

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function formatMetric(value: unknown): string {
  if (isFiniteNumber(value)) return value.toLocaleString();
  return "unavailable";
}

export function UsageSettingsPane({
  usage,
  loading,
  onRefresh,
}: {
  usage: Record<string, any> | null | undefined;
  loading?: boolean;
  onRefresh: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const measuredRuns = usage ? usage.measured_runs : null;
  const runsWithUsage = usage ? usage.runs_with_reported_usage : null;
  const tokenStatus = usage?.token_usage_status;
  const tokensMeasured =
    tokenStatus === "measured_from_run_records" &&
    (isFiniteNumber(usage?.input_tokens) ||
      isFiniteNumber(usage?.output_tokens) ||
      isFiniteNumber(usage?.total_tokens));
  const refresh = async () => {
    setBusy(true);
    try {
      await onRefresh();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="settings-pane-stack" data-testid="settings-usage-pane">
      <div className="settings-usage-grid">
        <div>
          <span className="settings-metric-label">Measured runs recorded by broker</span>
          <strong data-testid="usage-measured-runs">{formatMetric(measuredRuns)}</strong>
        </div>
        <div>
          <span className="settings-metric-label">Runs with provider-reported usage</span>
          <strong data-testid="usage-runs-with-usage">{formatMetric(runsWithUsage)}</strong>
        </div>
        <div>
          <span className="settings-metric-label">Input tokens</span>
          <strong data-testid="usage-input-tokens">{tokensMeasured ? formatMetric(usage?.input_tokens) : "unavailable"}</strong>
        </div>
        <div>
          <span className="settings-metric-label">Output tokens</span>
          <strong data-testid="usage-output-tokens">{tokensMeasured ? formatMetric(usage?.output_tokens) : "unavailable"}</strong>
        </div>
        <div>
          <span className="settings-metric-label">Total tokens</span>
          <strong data-testid="usage-total-tokens">{tokensMeasured ? formatMetric(usage?.total_tokens) : "unavailable"}</strong>
        </div>
        <div>
          <span className="settings-metric-label">Reported cost (USD)</span>
          <strong data-testid="usage-cost-usd">
            {isFiniteNumber(usage?.cost_usd) ? `$${usage.cost_usd.toFixed(4)}` : "unavailable"}
          </strong>
        </div>
        <div>
          <span className="settings-metric-label">Prompt characters</span>
          <strong data-testid="usage-prompt-chars">{formatMetric(usage?.prompt_chars)}</strong>
        </div>
        <div>
          <span className="settings-metric-label">Assistant characters</span>
          <strong data-testid="usage-assistant-chars">{formatMetric(usage?.assistant_chars)}</strong>
        </div>
      </div>
      {!usage ? (
        <div className="settings-note" role="status">
          Usage data is unavailable because the broker has not returned a usage summary yet. Accept a
          live connection to read measured values.
        </div>
      ) : null}
      {usage && !tokensMeasured ? (
        <div className="settings-note" role="status" data-testid="usage-token-unavailable">
          Token usage unavailable: the broker has no provider usage records for its runs yet. No token
          counts or spend are invented.
        </div>
      ) : null}
      <div className="settings-note" data-testid="usage-billing-unavailable">
        Provider billing and credit balances are unavailable because no provider billing API is
        connected. No synthetic token counts or spend numbers are invented.
      </div>
      <div className="settings-pane-actions">
        <Button
          variant="secondary"
          size="sm"
          loading={busy || loading}
          disabled={busy || loading}
          data-testid="usage-refresh"
          onClick={() => void refresh()}
        >
          Refresh usage
        </Button>
      </div>
    </div>
  );
}

export function ProviderAccountsPane({
  broker,
  onOpenView,
}: {
  broker: BrokerClient;
  onOpenView?: (view: ViewId) => void;
}) {
  const [providers, setProviders] = useState<Record<string, ProviderCapability> | null>(null);
  const [statuses, setStatuses] = useState<Record<string, any>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);
  const [apiKeyDrafts, setApiKeyDrafts] = useState<Record<string, string>>({});

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const caps = await broker.request("capabilities.get");
      const nextProviders: Record<string, ProviderCapability> = caps?.providers ?? {};
      setProviders(nextProviders);
      const ids = Object.keys(nextProviders).sort();
      const entries = await Promise.all(
        ids.map(async (id) => {
          try {
            const status = await broker.request("auth.status", { provider: id });
            return [id, status ?? {}] as const;
          } catch (err) {
            return [id, { error: userErrorMessage(err, "Status unavailable") }] as const;
          }
        }),
      );
      setStatuses(Object.fromEntries(entries));
    } catch (err) {
      setError(userErrorMessage(err, "Could not load provider accounts"));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (broker.status === "connected") void load();
    else {
      setLoading(false);
      setProviders(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [broker.status]);

  const act = async (key: string, method: string, params: Record<string, unknown>, success: string) => {
    setBusy(key);
    try {
      await broker.request(method, params);
      toast.success(success);
      setConfirm(null);
      await load();
    } catch (err) {
      toast.error(userErrorMessage(err, "Provider account action failed"));
    } finally {
      setBusy(null);
    }
  };

  // OAuth 2.0 Authorization Code with PKCE: the broker builds the authorization URL,
  // Chrome's identity API runs the interactive browser flow, and the broker exchanges
  // the callback code without a client secret. Tokens stay in the broker secret store.
  const oauthSignIn = async (id: string) => {
    setBusy(`oauth-signin:${id}`);
    try {
      const chromeApi = (globalThis as { chrome?: any }).chrome;
      if (!chromeApi?.permissions?.request) {
        throw new Error("Chrome permissions API is unavailable in this surface.");
      }
      // chrome.identity is an optional permission API: its namespace only exists after the grant.
      const granted = await chromeApi.permissions.request({ permissions: ["identity"] });
      if (!granted) throw new Error("Identity permission was not granted.");
      const identity = chromeApi.identity;
      if (!identity?.launchWebAuthFlow) {
        throw new Error("Chrome identity API is unavailable after granting permission.");
      }
      const started = await broker.request("auth.oauth.start", { provider: id });
      if (!started?.authorization_url) throw new Error("The runtime did not return an authorization URL.");
      const callback = await identity.launchWebAuthFlow({
        url: String(started.authorization_url),
        interactive: true,
      });
      if (!callback) throw new Error("OAuth flow returned no callback.");
      await broker.request("auth.oauth.complete", { provider: id, callback_url: String(callback) });
      toast.success("OAuth connected through the runtime");
      await load();
    } catch (err) {
      toast.error(userErrorMessage(err, "OAuth sign-in failed"));
    } finally {
      setBusy(null);
    }
  };

  const saveApiKey = async (id: string) => {
    const apiKey = (apiKeyDrafts[id] ?? "").trim();
    if (!apiKey) return;
    setBusy(`apikey-save:${id}`);
    try {
      const result = await broker.request("auth.api_key.validate", { provider: id, api_key: apiKey });
      setApiKeyDrafts((current) => ({ ...current, [id]: "" }));
      if (result?.valid) toast.success("API key validated and stored in the runtime keychain");
      else toast.error(result?.error || "API key was not accepted");
      await load();
    } catch (err) {
      setApiKeyDrafts((current) => ({ ...current, [id]: "" }));
      toast.error(userErrorMessage(err, "API key validation failed"));
    } finally {
      setBusy(null);
    }
  };

  if (loading && !providers) {
    return (
      <div className="settings-pane-stack" data-testid="settings-providers-pane">
        <div className="settings-note" role="status">
          Loading provider accounts...
        </div>
      </div>
    );
  }

  if (error && !providers) {
    return (
      <div className="settings-pane-stack" data-testid="settings-providers-pane">
        <div className="hosts-inline-error" role="alert">
          {error}{" "}
          <Button variant="secondary" size="sm" onClick={() => void load()}>
            Retry
          </Button>
        </div>
      </div>
    );
  }

  const ids = Object.keys(providers ?? {}).sort();

  return (
    <div className="settings-pane-stack" data-testid="settings-providers-pane">
      <div className="settings-note">
        Provider accounts are owned by the broker secret store. This view never renders stored keys or
        tokens. Browser OAuth uses the authorization code flow with PKCE from this Providers panel.
      </div>
      {error ? (
        <div className="hosts-inline-error" role="alert">
          {error}{" "}
          <Button variant="secondary" size="sm" onClick={() => void load()}>
            Retry
          </Button>
        </div>
      ) : null}
      {ids.length === 0 ? (
        <div className="settings-note" data-testid="providers-empty">
          No provider adapters are reported by the connected broker.
        </div>
      ) : null}
      {ids.map((id) => {
        const provider = providers?.[id];
        if (!provider) return null;
        const status = statuses[id] ?? {};
        const oauth = status.oauth ?? {};
        const apiKey = status.api_key ?? {};
        const auth = provider.auth ?? ({} as ProviderCapability["auth"]);
        const refreshKey = `refresh:${id}`;
        const revokeKey = `revoke:${id}`;
        const clearKey = `clear:${id}`;
        const confirming = confirm === `oauth:${id}` || confirm === `apikey:${id}`;
        return (
          <div key={id} className="hosts-card provider-card" data-testid={`provider-row-${id}`}>
            <div className="hosts-card-header">
              <strong>{provider.name}</strong>
              <span className="hosts-badges">
                <Badge tone="warning">{id}</Badge>
                {auth.oauth?.supported ? <Badge tone="success">OAuth PKCE</Badge> : null}
                {auth.api_key?.supported ? <Badge tone="success">API key</Badge> : null}
                {auth.native?.supported ? <Badge tone="success">Harness CLI sign-in</Badge> : null}
              </span>
            </div>
            {status.error ? (
              <div className="hosts-inline-error" role="alert">
                Account status unavailable: {status.error}
              </div>
            ) : null}
            <div className="provider-status-grid">
              <div>
                <span className="settings-metric-label">OAuth subscription</span>
                <span data-testid={`provider-oauth-status-${id}`}>
                  {!auth.oauth?.supported
                    ? "Not supported by this adapter."
                    : oauth.authenticated
                      ? oauth.expired
                        ? "Expired. Refresh or sign in again."
                        : "Signed in."
                      : "Not signed in."}
                </span>
                {oauth.expires_at ? (
                  <span className="settings-note">
                    Token expires around {new Date(Number(oauth.expires_at) * 1000).toLocaleString()}.
                  </span>
                ) : null}
                {auth.oauth?.supported && (!oauth.authenticated || oauth.expired) ? (
                  <div className="provider-signin-row">
                    <Button
                      variant="primary"
                      size="sm"
                      loading={busy === `oauth-signin:${id}`}
                      disabled={Boolean(busy) || auth.oauth?.configured === false}
                      data-testid={`provider-oauth-signin-${id}`}
                      title="Authorization Code with PKCE. The broker exchanges the code without a client secret."
                      onClick={() => void oauthSignIn(id)}
                    >
                      Sign in with OAuth
                    </Button>
                    {auth.oauth?.configured === false ? (
                      <span className="settings-note">OAuth client is not configured in the broker.</span>
                    ) : null}
                  </div>
                ) : null}
              </div>
              <div>
                <span className="settings-metric-label">API key</span>
                <span data-testid={`provider-apikey-status-${id}`}>
                  {!auth.api_key?.supported
                    ? "Not supported by this adapter."
                    : apiKey.authenticated
                      ? apiKey.stored
                        ? "Stored in the broker secret store."
                        : `Detected in the environment (${apiKey.env_var ?? "provider env var"}).`
                      : "Not configured."}
                </span>
                {auth.api_key?.supported ? (
                  <div className="provider-apikey-row">
                    <Input
                      aria-label={`API key for ${provider.name}`}
                      data-testid={`provider-apikey-input-${id}`}
                      type="password"
                      autoComplete="off"
                      spellCheck={false}
                      placeholder="Paste an API key, stored by the broker"
                      value={apiKeyDrafts[id] ?? ""}
                      onChange={(event) => setApiKeyDrafts((current) => ({ ...current, [id]: event.target.value }))}
                      onKeyDown={(event) => {
                        if (event.key === "Enter") {
                          event.preventDefault();
                          void saveApiKey(id);
                        }
                      }}
                    />
                    <Button
                      variant="secondary"
                      size="sm"
                      loading={busy === `apikey-save:${id}`}
                      disabled={Boolean(busy) || !(apiKeyDrafts[id] ?? "").trim()}
                      data-testid={`provider-apikey-save-${id}`}
                      onClick={() => void saveApiKey(id)}
                    >
                      Validate and store key
                    </Button>
                  </div>
                ) : null}
              </div>
              {auth.native?.supported ? (
                <div>
                  <span className="settings-metric-label">Harness sign-in</span>
                  <span data-testid={`provider-native-status-${id}`}>
                    {auth.native.description ?? "Uses the harness CLI's existing local sign-in."}
                  </span>
                </div>
              ) : null}
            </div>
            <div className="hosts-actions">
              {auth.oauth?.supported && oauth.authenticated && oauth.has_refresh_token ? (
                <Button
                  variant="secondary"
                  size="sm"
                  loading={busy === refreshKey}
                  disabled={Boolean(busy)}
                  data-testid={`provider-oauth-refresh-${id}`}
                  onClick={() => void act(refreshKey, "auth.oauth.refresh", { provider: id }, "OAuth token refreshed")}
                >
                  Refresh token
                </Button>
              ) : null}
              {auth.oauth?.supported && oauth.authenticated ? (
                confirm === `oauth:${id}` ? (
                  <>
                    <Button
                      variant="danger"
                      size="sm"
                      loading={busy === revokeKey}
                      disabled={Boolean(busy)}
                      data-testid={`provider-oauth-revoke-confirm-${id}`}
                      onClick={() => void act(revokeKey, "auth.oauth.revoke", { provider: id }, "OAuth session revoked")}
                    >
                      Confirm revoke OAuth
                    </Button>
                    <Button variant="secondary" size="sm" onClick={() => setConfirm(null)}>
                      Cancel
                    </Button>
                  </>
                ) : (
                  <Button
                    variant="danger"
                    size="sm"
                    disabled={Boolean(busy)}
                    data-testid={`provider-oauth-revoke-${id}`}
                    onClick={() => setConfirm(`oauth:${id}`)}
                  >
                    Revoke OAuth
                  </Button>
                )
              ) : null}
              {auth.api_key?.supported && apiKey.stored ? (
                confirm === `apikey:${id}` ? (
                  <>
                    <Button
                      variant="danger"
                      size="sm"
                      loading={busy === clearKey}
                      disabled={Boolean(busy)}
                      data-testid={`provider-apikey-clear-confirm-${id}`}
                      onClick={() => void act(clearKey, "auth.api_key.clear", { provider: id }, "Stored API key removed")}
                    >
                      Confirm clear API key
                    </Button>
                    <Button variant="secondary" size="sm" onClick={() => setConfirm(null)}>
                      Cancel
                    </Button>
                  </>
                ) : (
                  <Button
                    variant="danger"
                    size="sm"
                    disabled={Boolean(busy)}
                    data-testid={`provider-apikey-clear-${id}`}
                    onClick={() => setConfirm(`apikey:${id}`)}
                  >
                    Clear stored API key
                  </Button>
                )
              ) : null}
              {!confirming && onOpenView ? (
                <Button variant="secondary" size="sm" data-testid="providers-open-signin" onClick={() => onOpenView("settings")}>
                  Runtime settings
                </Button>
              ) : null}
            </div>
          </div>
        );
      })}
      <div className="settings-pane-actions">
        <Button
          variant="secondary"
          size="sm"
          loading={loading}
          disabled={loading}
          data-testid="providers-refresh"
          onClick={() => void load()}
        >
          Refresh provider accounts
        </Button>
      </div>
    </div>
  );
}
