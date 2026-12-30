import { useState } from "react";
import { Button } from "../../components/ui";
import type { SetupAccountKind, SetupAgent } from "../../lib/workspace-types";
import { AGENT_DESCRIPTIONS } from "../agent-copy";
import type { UseSetupResult } from "../useSetup";

export const ACCOUNT_KINDS: Record<SetupAccountKind, string> = {
  api_key: "API key",
  bedrock: "Amazon Bedrock",
  vertex: "Google Vertex AI",
  azure: "Microsoft Azure",
  litellm: "LiteLLM",
};

interface AccountField {
  key: string;
  label: string;
  type: "text" | "secret" | "file";
  initial?: string;
  placeholder?: string;
}

const ACCOUNT_FIELDS: Record<SetupAccountKind, AccountField[]> = {
  api_key: [{ key: "key", label: "API key", type: "secret" }],
  bedrock: [
    { key: "region", label: "AWS region", type: "text", initial: "us-east-1" },
    { key: "key", label: "Bedrock API key", type: "secret" },
  ],
  vertex: [
    { key: "project", label: "Google Cloud project", type: "text" },
    { key: "region", label: "Region", type: "text", initial: "global" },
    { key: "key_file", label: "Key file", type: "file" },
  ],
  azure: [
    { key: "resource", label: "Resource name", type: "text" },
    { key: "model", label: "Model name", type: "text" },
    { key: "key", label: "API key", type: "secret" },
  ],
  litellm: [
    { key: "address", label: "Server address", type: "text", placeholder: "https://" },
    { key: "key", label: "API key", type: "secret" },
  ],
};

function statusLabel(agent: SetupAgent, saved: Record<string, string>): string | null {
  if (!agent.ready) return null;
  if (saved[agent.id]) return saved[agent.id];
  if (agent.method === "account") return "Key works";
  return "Signed in";
}

export function SignInStep({ setup }: { setup: UseSetupResult }) {
  const installed = setup.agents.filter((agent) => agent.installed);
  const [accountFor, setAccountFor] = useState<string | null>(null);
  const [kinds, setKinds] = useState<Record<string, SetupAccountKind>>({});
  const [fields, setFields] = useState<Record<string, string>>({});
  const [also, setAlso] = useState<Record<string, boolean>>({});
  const [testing, setTesting] = useState(false);
  const [continuing, setContinuing] = useState(false);
  const [saved, setSaved] = useState<Record<string, string>>({});

  const kindFor = (agent: SetupAgent): SetupAccountKind =>
    kinds[agent.id] ?? agent.accounts[0] ?? "api_key";

  const othersFor = (agent: SetupAgent, kind: SetupAccountKind): SetupAgent[] =>
    kind === "api_key"
      ? []
      : installed.filter((other) => other.id !== agent.id && !other.ready && other.accounts.includes(kind));

  const openAccount = (agent: SetupAgent) => {
    if (accountFor === agent.id) {
      setAccountFor(null);
      return;
    }
    setAccountFor(agent.id);
    setKinds((current) => ({ ...current, [agent.id]: current[agent.id] ?? agent.accounts[0] ?? "api_key" }));
    setFields({});
    setAlso({});
  };

  const changeKind = (agent: SetupAgent, kind: SetupAccountKind) => {
    setKinds((current) => ({ ...current, [agent.id]: kind }));
    setFields({});
    setAlso({});
  };

  const readKeyFile = async (event: React.ChangeEvent<HTMLInputElement>, key: string) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      setFields((current) => ({ ...current, [key]: text }));
    } catch {
      setFields((current) => ({ ...current, [key]: "" }));
    }
  };

  const submitAccount = async (agent: SetupAgent) => {
    const kind = kindFor(agent);
    const others = othersFor(agent, kind).filter((other) => also[other.id] ?? true);
    const payload: Record<string, string> = {};
    for (const field of ACCOUNT_FIELDS[kind]) {
      const value = fields[field.key] ?? field.initial ?? "";
      if (value) payload[field.key] = value;
    }
    setTesting(true);
    try {
      const results = await setup.saveAccount({
        agent_ids: [agent.id, ...others.map((other) => other.id)],
        kind,
        fields: payload,
      });
      const ok = results.filter((result) => result.ok);
      if (ok.length > 0) {
        setSaved((current) => {
          const next = { ...current };
          for (const result of ok) {
            next[result.agent_id] = kind === "api_key" ? "Key works" : `${ACCOUNT_KINDS[kind]} works`;
          }
          return next;
        });
        setAccountFor(null);
      }
    } finally {
      setTesting(false);
    }
  };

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
          const kind = kindFor(agent);
          const others = othersFor(agent, kind);
          return (
            <li className="setup-item setup-item-stack" key={agent.id} data-agent={agent.id}>
              <div className="setup-item-head">
                <div>
                  <b>{agent.name}</b>
                  <span>{AGENT_DESCRIPTIONS[agent.id] ?? ""}</span>
                </div>
                {status ? (
                  <span className="setup-ok">{status}</span>
                ) : (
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
                  onClick={() => openAccount(agent)}
                >
                  Use an API key or a company account
                </button>
              ) : null}
              {accountFor === agent.id && !status ? (
                <form
                  className="setup-form"
                  data-testid={`setup-account-form-${agent.id}`}
                  onSubmit={(event) => {
                    event.preventDefault();
                    void submitAccount(agent);
                  }}
                >
                  {agent.accounts.length > 1 ? (
                    <label className="setup-field">
                      <span>Account</span>
                      <select
                        className="setup-input setup-select"
                        data-testid="setup-account-kind"
                        value={kind}
                        onChange={(event) => changeKind(agent, event.target.value as SetupAccountKind)}
                      >
                        {agent.accounts.map((option) => (
                          <option key={option} value={option}>
                            {ACCOUNT_KINDS[option]}
                          </option>
                        ))}
                      </select>
                    </label>
                  ) : null}
                  {ACCOUNT_FIELDS[kind].map((field) => (
                    <label className="setup-field" key={field.key}>
                      <span>{field.label}</span>
                      {field.type === "file" ? (
                        <>
                          <small>Your company gives you this file.</small>
                          <input
                            type="file"
                            className="setup-file"
                            data-testid={`setup-account-${field.key}`}
                            onChange={(event) => void readKeyFile(event, field.key)}
                          />
                        </>
                      ) : (
                        <input
                          className="setup-input"
                          type={field.type === "secret" ? "password" : "text"}
                          data-testid={`setup-account-${field.key}`}
                          value={fields[field.key] ?? field.initial ?? ""}
                          placeholder={field.placeholder}
                          autoComplete="off"
                          onChange={(event) =>
                            setFields((current) => ({ ...current, [field.key]: event.target.value }))
                          }
                        />
                      )}
                    </label>
                  ))}
                  {others.map((other) => (
                    <label className="setup-check" key={other.id}>
                      <input
                        type="checkbox"
                        data-testid={`setup-account-also-${other.id}`}
                        checked={also[other.id] ?? true}
                        onChange={(event) =>
                          setAlso((current) => ({ ...current, [other.id]: event.target.checked }))
                        }
                      />
                      Also use it for {other.name}
                    </label>
                  ))}
                  <Button
                    variant="primary"
                    className="setup-button"
                    type="submit"
                    data-testid="setup-account-save"
                    loading={testing}
                    disabled={testing}
                  >
                    {testing ? "Testing" : "Save and test"}
                  </Button>
                </form>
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
