import { useState } from "react";
import { Button } from "../../components/ui";
import type { SetupAgent } from "../../lib/workspace-types";
import { ACCOUNT_KINDS, AccountForm } from "../AccountForm";
import { AGENT_DESCRIPTIONS } from "../agent-copy";
import type { UseSetupResult } from "../useSetup";

function statusLabel(agent: SetupAgent, saved: Record<string, string>): string | null {
  if (!agent.ready) return null;
  if (saved[agent.id]) return saved[agent.id];
  if (agent.method === "account") return "Key works";
  return "Signed in";
}

export function SignInStep({ setup }: { setup: UseSetupResult }) {
  const installed = setup.agents.filter((agent) => agent.installed);
  const [accountFor, setAccountFor] = useState<string | null>(null);
  const [continuing, setContinuing] = useState(false);
  const [saved, setSaved] = useState<Record<string, string>>({});

  const anyReady = installed.some((agent) => agent.ready);

  return (
    <>
      <h1>Sign in to your agents</h1>
      <p>A sign-in page opens in your browser. OpenBrowser never sees your password.</p>
      <ul className="setup-list">
        {installed.map((agent) => {
          const status = statusLabel(agent, saved);
          const signing =
            setup.signInState?.agent_id === agent.id &&
            (setup.signInState.state === "starting" || setup.signInState.state === "waiting");
          return (
            <li className="setup-item setup-item-stack" key={agent.id} data-agent={agent.id}>
              <div className="setup-item-head">
                <div>
                  <b>{agent.name}</b>
                  <span>{AGENT_DESCRIPTIONS[agent.id] ?? ""}</span>
                </div>
                {status ? (
                  <span className="setup-ok">{status}</span>
                ) : !agent.sign_in ? null : (
                  <Button
                    variant="secondary"
                    className="setup-button"
                    data-testid={`setup-sign-in-${agent.id}`}
                    loading={signing}
                    disabled={signing}
                    onClick={() => void setup.signIn(agent.id)}
                  >
                    {signing ? "Finish in your browser" : "Sign in"}
                  </Button>
                )}
              </div>
              {signing && setup.signInState?.url ? (
                <a className="setup-link setup-other" href={setup.signInState.url} target="_blank" rel="noreferrer">
                  Open the sign-in page
                </a>
              ) : null}
              {!status && accountFor !== agent.id ? (
                <button
                  type="button"
                  className="setup-link setup-other"
                  data-testid={`setup-use-account-${agent.id}`}
                  onClick={() => setAccountFor(agent.id)}
                >
                  Use an API key or a company account
                </button>
              ) : null}
              {accountFor === agent.id && !status ? (
                <AccountForm
                  agent={agent}
                  installed={installed}
                  saveAccount={setup.saveAccount}
                  onSaved={(agentIds, kind) => {
                    const label = kind === "api_key" ? "Key works" : `${ACCOUNT_KINDS[kind]} works`;
                    setSaved((current) => ({ ...current, ...Object.fromEntries(agentIds.map((id) => [id, label])) }));
                    setAccountFor(null);
                  }}
                />
              ) : null}
            </li>
          );
        })}
      </ul>
      {setup.error ? (
        <p className="setup-error" role="alert">
          {setup.error}
        </p>
      ) : null}
      <div className="setup-row">
        <Button
          variant="primary"
          className="setup-button"
          data-testid="setup-sign-in-continue"
          loading={continuing}
          disabled={!anyReady}
          onClick={() => {
            setContinuing(true);
            void setup.refresh().finally(() => setContinuing(false));
          }}
        >
          Continue
        </Button>
      </div>
    </>
  );
}
