import { useEffect, useRef, useState } from "react";
import { Button, Input } from "../components/ui";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";

const STATUS: Record<string, string> = {
  connected: "Connected",
  connecting: "Connecting",
  reconnecting: "Connecting",
  error: "Not connected",
  disconnected: "Not connected",
};

/** The link between this page and the OpenBrowser program on the computer. It connects by itself;
 * the code is for a program that was started by hand. */
export function ConnectionCard({ broker }: { broker: BrokerClient }) {
  const [address, setAddress] = useState(broker.connectedUrl ?? "ws://127.0.0.1:8765");
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState<null | "auto" | "code" | "disconnect">(null);
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const typedRef = useRef(false);
  const connected = broker.status === "connected";
  useEffect(() => {
    if (!typedRef.current && connected && broker.connectedUrl) setAddress(broker.connectedUrl);
  }, [connected, broker.connectedUrl]);

  const run = async (what: "auto" | "code" | "disconnect", work: () => Promise<string | null>) => {
    setBusy(what);
    setError(null);
    try {
      setError(await work());
    } catch (caught) {
      setError(userErrorMessage(caught, what === "disconnect" ? "Could not disconnect." : "Could not connect."));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <div className="settings-row">
        <span>
          OpenBrowser on this computer
          <span className="muted" role="status" data-testid="runtime-connection-state" data-status={broker.status}>
            {STATUS[broker.status] ?? "Not connected"}
          </span>
        </span>
        {connected ? (
          <Button size="sm" variant="secondary" loading={busy === "disconnect"} data-testid="disconnect-button" onClick={() => void run("disconnect", async () => { await broker.disconnect(); return null; })}>
            Disconnect
          </Button>
        ) : (
          <Button
            size="sm"
            variant="primary"
            loading={busy === "auto"}
            data-testid="auto-connect-button"
            onClick={() => void run("auto", async () => {
              const result = await broker.autoConnect(address);
              return result.connected ? null : result.reason || "Could not connect.";
            })}
          >
            Connect
          </Button>
        )}
      </div>
      <div className="settings-row">
        <span>
          Connect with a code
          <span className="muted">Only for a program you started yourself</span>
        </span>
        <Button size="sm" variant="secondary" aria-expanded={asking} data-testid="connect-with-code" onClick={() => setAsking(!asking)}>
          {asking ? "Close" : "Enter a code"}
        </Button>
      </div>
      {asking ? (
        <form
          className="mcp-form"
          onSubmit={(event) => {
            event.preventDefault();
            void run("code", async () => {
              await broker.connect(address, code);
              setCode("");
              setAsking(false);
              return null;
            });
          }}
        >
          <label className="mcp-field">
            <span>Address</span>
            <Input
              data-testid="broker-url"
              value={address}
              autoComplete="off"
              spellCheck={false}
              onChange={(event) => {
                typedRef.current = true;
                setAddress(event.target.value);
              }}
            />
          </label>
          <label className="mcp-field">
            <span>Code</span>
            <Input data-testid="pairing-code" type="password" value={code} autoComplete="off" onChange={(event) => setCode(event.target.value)} />
          </label>
          <div className="row-actions">
            <Button type="submit" size="sm" variant="primary" data-testid="connect-button" loading={busy === "code"} disabled={!code.trim()}>
              Connect
            </Button>
          </div>
        </form>
      ) : null}
      {error ? <p className="settings-error" role="alert" data-testid="connection-error">{error}</p> : null}
    </div>
  );
}
