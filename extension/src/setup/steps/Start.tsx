import { Button } from "../../components/ui";
import type { UseSetupResult } from "../useSetup";

export function StartStep({ setup }: { setup: UseSetupResult }) {
  return (
    <>
      <h1>Let AI agents work in your browser and on your projects</h1>
      <p>Setup takes a few clicks.</p>
      <div className="setup-row">
        <Button
          variant="primary"
          className="setup-button"
          data-testid="setup-get-started"
          onClick={() => void setup.start()}
        >
          Get started
        </Button>
      </div>
    </>
  );
}
