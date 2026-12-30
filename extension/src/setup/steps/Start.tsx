import { useState } from "react";
import { Button } from "../../components/ui";
import type { UseSetupResult } from "../useSetup";

export function StartStep({ setup }: { setup: UseSetupResult }) {
  const [starting, setStarting] = useState(false);
  return (
    <>
      <h1>Let AI agents work in your browser and on your projects</h1>
      <p>Setup takes a few clicks.</p>
      <div className="setup-row">
        <Button
          variant="primary"
          className="setup-button"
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
    </>
  );
}
