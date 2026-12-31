import { useState, type ChangeEvent } from "react";
import { Button } from "../components/ui";
import type { AgentAccountSaveInput, AgentAccountSaveResult, SetupAccountKind, SetupAgent } from "../lib/workspace-types";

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

/** Asks for a key or a company account of one agent, tests it and saves it. */
export function AccountForm({
  agent,
  installed,
  saveAccount,
  onSaved,
}: {
  agent: SetupAgent;
  /** Agents that can take the same company account when they have none yet. */
  installed: SetupAgent[];
  saveAccount: (input: AgentAccountSaveInput) => Promise<AgentAccountSaveResult[]>;
  onSaved: (agentIds: string[], kind: SetupAccountKind) => void;
}) {
  const [kind, setKind] = useState<SetupAccountKind>(agent.accounts[0] ?? "api_key");
  const [fields, setFields] = useState<Record<string, string>>({});
  const [also, setAlso] = useState<Record<string, boolean>>({});
  const [testing, setTesting] = useState(false);
  const others = kind === "api_key"
    ? []
    : installed.filter((other) => other.id !== agent.id && !other.ready && other.accounts.includes(kind));

  const readKeyFile = async (event: ChangeEvent<HTMLInputElement>, key: string) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const text = await file.text().catch(() => "");
    setFields((current) => ({ ...current, [key]: text }));
  };

  const submit = async () => {
    const payload: Record<string, string> = {};
    for (const field of ACCOUNT_FIELDS[kind]) {
      const value = fields[field.key] ?? field.initial ?? "";
      if (value) payload[field.key] = value;
    }
    setTesting(true);
    try {
      const results = await saveAccount({
        agent_ids: [agent.id, ...others.filter((other) => also[other.id] ?? true).map((other) => other.id)],
        kind,
        fields: payload,
      });
      const ok = results.filter((result) => result.ok).map((result) => result.agent_id);
      if (ok.length > 0) onSaved(ok, kind);
    } finally {
      setTesting(false);
    }
  };

  return (
    <form
      className="setup-form"
      data-testid={`setup-account-form-${agent.id}`}
      onSubmit={(event) => {
        event.preventDefault();
        void submit();
      }}
    >
      {agent.accounts.length > 1 ? (
        <label className="setup-field">
          <span>Account</span>
          <select
            className="setup-input setup-select"
            data-testid="setup-account-kind"
            value={kind}
            onChange={(event) => {
                setKind(event.target.value as SetupAccountKind);
                setFields({});
                setAlso({});
              }}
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
  );
}
