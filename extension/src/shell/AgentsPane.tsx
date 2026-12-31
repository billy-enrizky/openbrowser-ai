import { useEffect, useState, type ReactNode } from "react";
import { Button, EmptyState, Skeleton } from "../components/ui";
import type { SetupAgent } from "../lib/workspace-types";
import { AccountForm } from "../setup/AccountForm";
import { AGENT_DESCRIPTIONS } from "../setup/agent-copy";
import type { UseSetupResult } from "../setup/useSetup";

function stateText(agent: SetupAgent): string {
  if (!agent.installed) return AGENT_DESCRIPTIONS[agent.id] ?? "Not installed";
  if (!agent.ready) return "Not signed in";
  if (agent.method === "account") return "Uses the account you added";
  if (agent.method === "settings") return "Uses its own settings";
  return "Signed in";
}

/** Install an agent, sign in to it, or change its account. The same steps as in the first setup. */
export function AgentsPane({ setup, connected, children }: { setup: UseSetupResult; connected: boolean; children?: ReactNode }) {
  const [open, setOpen] = useState<{ id: string; what: "add" | "remove" } | null>(null);
  const [removing, setRemoving] = useState(false);
  const [checking, setChecking] = useState(false);
  const { showAgents } = setup;
  const check = () => {
    setChecking(true);
    void showAgents().finally(() => setChecking(false));
  };
  useEffect(() => {
    if (connected) check();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connected, showAgents]);

  if (!connected) return <EmptyState title="OpenBrowser is not connected" />;
  const installed = setup.agents.filter((agent) => agent.installed);
  return (
    <div data-testid="settings-agents-pane">
      {setup.agents.length === 0 && !setup.error ? <Skeleton rows={4} label="Looking for your agents" /> : null}
      {setup.agents.map((agent) => {
        const progress = setup.progress[agent.id]?.state;
        const installing = progress === "downloading" || progress === "installing";
        const signIn = setup.signInState?.agent_id === agent.id ? setup.signInState : null;
        const signing = signIn?.state === "starting" || signIn?.state === "waiting";
        const mine = open?.id === agent.id ? open.what : null;
        return (
          <div key={agent.id} className="agent-item" data-testid={`agent-${agent.id}`} data-ready={agent.ready}>
            <div className="settings-row">
              <span>
                {agent.name}
                <span className="muted" title={agent.version ?? undefined}>{stateText(agent)}</span>
              </span>
              <span className="row-actions">
                {!agent.installed ? (
                  <Button size="sm" variant="secondary" loading={installing} data-testid={`agent-install-${agent.id}`} onClick={() => void setup.install(agent.id)}>
                    {progress === "downloading" ? "Downloading" : installing ? "Installing" : "Install"}
                  </Button>
                ) : null}
                {agent.installed && agent.sign_in && agent.method !== "account" ? (
                  <Button size="sm" variant={agent.ready ? "secondary" : "primary"} loading={signing} data-testid={`agent-sign-in-${agent.id}`} onClick={() => void setup.signIn(agent.id)}>
                    {signing ? "Finish in your browser" : agent.ready ? "Sign in again" : "Sign in"}
                  </Button>
                ) : null}
                {signing ? <Button size="sm" variant="secondary" onClick={() => void setup.cancelSignIn(agent.id)}>Cancel</Button> : null}
                {agent.installed && !signing && agent.accounts.length > 0 ? (
                  <Button size="sm" variant="secondary" aria-expanded={mine === "add"} data-testid={`agent-account-${agent.id}`} onClick={() => setOpen(mine === "add" ? null : { id: agent.id, what: "add" })}>
                    {agent.method === "account" ? "Change account" : "Use a key"}
                  </Button>
                ) : null}
                {agent.method === "account" && mine !== "remove" ? (
                  <Button size="sm" variant="secondary" data-testid={`agent-account-remove-${agent.id}`} onClick={() => setOpen({ id: agent.id, what: "remove" })}>Remove account</Button>
                ) : null}
              </span>
            </div>
            {signing && signIn?.url ? <a className="setup-link" href={signIn.url} target="_blank" rel="noreferrer">Open the sign-in page</a> : null}
            {mine === "remove" ? (
              <div className="settings-ask" role="group" aria-label={`Remove the account of ${agent.name}`}>
                <span>{agent.name} cannot use this account after that. The key is deleted from this computer.</span>
                <Button
                  size="sm"
                  variant="danger"
                  loading={removing}
                  data-testid={`agent-account-remove-confirm-${agent.id}`}
                  onClick={() => {
                    setRemoving(true);
                    void setup.clearAccount(agent.id).finally(() => {
                      setRemoving(false);
                      setOpen(null);
                    });
                  }}
                >
                  Remove account
                </Button>
                <Button size="sm" variant="secondary" disabled={removing} onClick={() => setOpen(null)}>Keep it</Button>
              </div>
            ) : null}
            {mine === "add" ? <AccountForm agent={agent} installed={installed} saveAccount={setup.saveAccount} onSaved={() => setOpen(null)} /> : null}
          </div>
        );
      })}
      {children}
      {setup.error ? <p className="settings-error" role="alert">{setup.error}</p> : null}
      <div className="row-actions">
        <Button size="sm" variant="secondary" loading={checking} data-testid="agents-check" onClick={check}>Check again</Button>
      </div>
    </div>
  );
}
