import { useCallback, useEffect, useState } from "react";
import { Button, LoadingState } from "../components/ui";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import type { SkillInventory } from "../lib/workspace-types";

/** The skills that teach agents to use OpenBrowser. They install by themselves, so one line is enough. */
export function SkillsRow({ broker }: { broker: BrokerClient }) {
  const [current, setCurrent] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [repairing, setRepairing] = useState(false);
  const connected = broker.status === "connected";
  const load = useCallback(async () => {
    try {
      const inventory = (await broker.request("skills.inventory")) as Partial<SkillInventory> | null;
      const targets = (inventory?.targets ?? []).filter((target) => target.root_exists);
      setCurrent(targets.every((target) => target.current && !target.conflict));
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not check the skills."));
    }
  }, [broker]);
  useEffect(() => {
    if (connected) void load();
  }, [connected, load]);
  const repair = async () => {
    setRepairing(true);
    try {
      await broker.request("skills.install");
      await load();
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not repair the skills."));
    } finally {
      setRepairing(false);
    }
  };
  if (!connected) return null;
  return (
    <div className="settings-row" data-testid="settings-skills">
      <span>
        OpenBrowser skills
        <span className="muted" role="status">
          {error ?? (current === null ? <LoadingState>Checking</LoadingState> : current ? "Up to date" : "Some agents have an old version")}
        </span>
      </span>
      {current === false || error ? <Button size="sm" variant="secondary" loading={repairing} onClick={() => void repair()}>Repair</Button> : null}
    </div>
  );
}
