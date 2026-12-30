import { useEffect, useState } from "react";
import { Button } from "../../components/ui";
import type { UseSetupResult } from "../useSetup";

const JOBS = [
  { label: "Write the text", delay: 2000 },
  { label: "Choose the pictures", delay: 2900 },
  { label: "Build the page", delay: 3800 },
];

export function ExampleStep({
  setup,
  onStart,
}: {
  setup: UseSetupResult;
  onStart?: () => void | Promise<void>;
}) {
  const lead =
    setup.agents.find((agent) => agent.ready)?.name ??
    setup.agents.find((agent) => agent.installed)?.name ??
    "Your agent";
  const [round, setRound] = useState(0);
  const [done, setDone] = useState<boolean[]>(() => JOBS.map(() => false));
  const [finished, setFinished] = useState(false);
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    const timers = JOBS.map((job, index) =>
      window.setTimeout(() => {
        setDone((current) => current.map((value, position) => (position === index ? true : value)));
      }, job.delay),
    );
    const finalTimer = window.setTimeout(() => setFinished(true), JOBS[JOBS.length - 1].delay + 100);
    return () => {
      for (const timer of timers) window.clearTimeout(timer);
      window.clearTimeout(finalTimer);
    };
  }, [round]);

  const again = () => {
    setDone(JOBS.map(() => false));
    setFinished(false);
    setRound((current) => current + 1);
  };

  return (
    <>
      <h1>One message, several agents</h1>
      <p>
        {lead} can split a big task and let several agents work on it at the same time. This is an example. It
        uses none of your plan.
      </p>
      <div className="setup-team">
        <div className="setup-me">Make a page for my bakery</div>
        {JOBS.map((job, index) => (
          <div className={`setup-worker ${done[index] ? "setup-worker-done" : ""}`} key={job.label}>
            <i className="setup-spin" aria-hidden="true" />
            <b>{job.label}</b>
            <span className={done[index] ? "setup-ok" : ""}>{done[index] ? "Finished" : "Working"}</span>
          </div>
        ))}
        {finished ? <p className="setup-final">{lead}: The page for your bakery is ready.</p> : null}
      </div>
      <div className="setup-row setup-end">
        <Button
          variant="primary"
          className="setup-button"
          data-testid="setup-first-chat"
          loading={starting}
          onClick={() => {
            setStarting(true);
            void Promise.resolve(onStart ? onStart() : setup.finish()).finally(() => setStarting(false));
          }}
        >
          Start my first chat
        </Button>
        {finished ? (
          <Button variant="secondary" className="setup-button" data-testid="setup-show-again" onClick={again}>
            Show it again
          </Button>
        ) : null}
      </div>
    </>
  );
}
