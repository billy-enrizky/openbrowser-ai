import { useState } from "react";
import { Button } from "../../components/ui";
import type { UseSetupResult } from "../useSetup";

export function StartStep({ setup }: { setup: UseSetupResult }) {
  const [starting, setStarting] = useState(false);
  return (
    <>
      <h1>Let AI agents work for you</h1>
      <p>Use your favorite agents side by side in one window.</p>
      <div className="setup-card">
        <p className="setup-card-lead">Five short steps</p>
        <ol className="setup-card-steps" data-testid="setup-card-steps">
          <li>Install OpenBrowser on this computer</li>
          <li>Choose your agents</li>
          <li>Sign in to them</li>
          <li>Pick a project folder</li>
          <li>Start your first chat</li>
        </ol>
        <div className="setup-row">
          <Button
            variant="primary"
            className="setup-button setup-button-wide"
            data-testid="setup-get-started"
            loading={starting}
            onClick={() => {
              setStarting(true);
              void setup.start().finally(() => setStarting(false));
            }}
          >
            Get started
          </Button>
        </div>
      </div>
    </>
  );
}
