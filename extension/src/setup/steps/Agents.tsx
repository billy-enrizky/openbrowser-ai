import { useMemo, useState } from "react";
import { Button } from "../../components/ui";
import { AGENT_DESCRIPTIONS } from "../agent-copy";
import type { UseSetupResult } from "../useSetup";

const DEFAULT_SELECTED = ["codex", "claude-code"];

export function AgentsStep({ setup }: { setup: UseSetupResult }) {
  const selectable = useMemo(() => setup.agents.filter((agent) => !agent.installed), [setup.agents]);
  const [selected, setSelected] = useState<Set<string>>(
    () => new Set(DEFAULT_SELECTED.filter((id) => setup.agents.some((agent) => agent.id === id && !agent.installed))),
  );
  const [advancing, setAdvancing] = useState(false);
  const [retrying, setRetrying] = useState(false);

  const inFlight = Object.entries(setup.progress).filter(
    ([, item]) => item.state === "downloading" || item.state === "installing",
  );
  const failed = Object.entries(setup.progress).filter(([, item]) => item.state === "failed");

  const toggle = (id: string) => {
    setSelected((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const names = selectable.filter((agent) => selected.has(agent.id)).map((agent) => agent.name);
  const label = names.length === 0
    ? "Continue"
    : names.length > 2
      ? `Install ${names.length} agents`
      : `Install ${names.join(" and ")}`;

  const go = async () => {
    setAdvancing(true);
    try {
      if (names.length === 0) {
        await setup.refresh();
        return;
      }
      await setup.install(selectable.filter((agent) => selected.has(agent.id)).map((agent) => agent.id));
    } finally {
      setAdvancing(false);
    }
  };

  if (inFlight.length > 0) {
    const currentId = inFlight[0][0];
    const current = setup.agents.find((agent) => agent.id === currentId);
    const total = Object.keys(setup.progress).length;
    const done = Object.values(setup.progress).filter((item) => item.state === "done").length;
    const percent = total > 0 ? Math.round((done / total) * 100) : 0;
    return (
      <>
        <h1 className="setup-progress-heading"><span className="spinner" aria-hidden="true" />Installing {current?.name ?? currentId}</h1>
        <div className="setup-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
          <i style={{ width: `${percent}%` }} />
        </div>
        <p>You can keep using your browser.</p>
      </>
    );
  }

  return (
    <>
      <h1>Which agents do you want to use?</h1>
      <p>OpenBrowser installs the ones that are missing. You can add more later.</p>
      <ul className="setup-list">
        {setup.agents.map((agent) => {
          const on = selected.has(agent.id);
          return (
            <li className="setup-item" key={agent.id} data-agent={agent.id}>
              <div>
                <b>{agent.name}</b>
                <span>{AGENT_DESCRIPTIONS[agent.id] ?? ""}</span>
              </div>
              {agent.installed ? (
                <span className="setup-ok">Installed</span>
              ) : (
                <button
                  type="button"
                  className="setup-toggle"
                  aria-pressed={on}
                  data-testid={`setup-agent-${agent.id}`}
                  onClick={() => toggle(agent.id)}
                >
                  {on ? "Selected" : "Select"}
                </button>
              )}
            </li>
          );
        })}
      </ul>
      {failed.length > 0 ? (
        <div className="setup-error" role="alert">
          <p>{failed[0][1].error ?? setup.error ?? "The agent did not install."}</p>
          <Button
            variant="secondary"
            className="setup-button"
            loading={retrying}
            disabled={retrying}
            onClick={() => {
              if (retrying) return;
              setRetrying(true);
              void setup.install(failed.map(([id]) => id)).finally(() => setRetrying(false));
            }}
          >
            Try again
          </Button>
        </div>
      ) : null}
      <div className="setup-row">
        <Button
          variant="primary"
          className="setup-button"
          data-testid="setup-agents-continue"
          loading={advancing}
          onClick={() => void go()}
        >
          {label}
        </Button>
      </div>
    </>
  );
}
