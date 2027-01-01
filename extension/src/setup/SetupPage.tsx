import { Activity } from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { InstallVideo } from "./InstallVideo";
import { detectPlatform, type SetupPlatform } from "./platform";
import type { SetupStep } from "./steps";
import { AgentsStep } from "./steps/Agents";
import { ExampleStep } from "./steps/Example";
import { InstallStep } from "./steps/Install";
import { ProjectStep } from "./steps/Project";
import { SignInStep } from "./steps/SignIn";
import { StartStep } from "./steps/Start";
import type { UseSetupResult } from "./useSetup";
import "./setup.css";

const STEP_NUMBER: Record<SetupStep, number> = {
  start: 1,
  install: 1,
  agents: 2,
  sign_in: 3,
  project: 4,
  example: 5,
  done: 5,
};

const BACK: Partial<Record<SetupStep, SetupStep>> = {
  install: "start",
  sign_in: "agents",
  project: "sign_in",
  example: "project",
};

const FINISH_LATER = new Set<SetupStep>(["agents", "sign_in", "project"]);

export interface SetupPageProps {
  setup: UseSetupResult;
  onStartChat?: () => void | Promise<void>;
  platform?: SetupPlatform;
}

export function SetupPage({ setup, onStartChat, platform }: SetupPageProps) {
  const resolvedPlatform = platform ?? detectPlatform();
  const [override, setOverride] = useState<SetupStep | null>(null);
  const [finishing, setFinishing] = useState(false);
  useEffect(() => {
    setOverride(null);
  }, [setup.step]);
  const shown: SetupStep = override ?? setup.step;

  const actionable = useMemo<UseSetupResult>(
    () => ({
      ...setup,
      start: async () => {
        setOverride(null);
        await setup.start();
      },
      install: async (agentIds) => {
        setOverride(null);
        await setup.install(agentIds);
      },
      signIn: async (agentId) => {
        setOverride(null);
        await setup.signIn(agentId);
      },
      createProject: async (name) => {
        setOverride(null);
        return setup.createProject(name);
      },
      chooseFolder: async () => {
        setOverride(null);
        return setup.chooseFolder();
      },
    }),
    [setup],
  );

  let content: ReactNode = null;
  switch (shown) {
    case "install":
      content = <InstallStep setup={actionable} platform={resolvedPlatform} />;
      break;
    case "agents":
      content = <AgentsStep setup={actionable} />;
      break;
    case "sign_in":
      content = <SignInStep setup={actionable} />;
      break;
    case "project":
      content = <ProjectStep setup={actionable} />;
      break;
    case "example":
      content = <ExampleStep setup={actionable} onStart={onStartChat} />;
      break;
    case "done":
      content = null;
      break;
    default:
      content = <StartStep setup={actionable} />;
  }

  const stepNumber = STEP_NUMBER[shown];
  const back = BACK[shown];
  // The video shows the Mac install. It helps on the two steps it explains and nowhere else.
  const showVideo = resolvedPlatform === "mac" && (shown === "start" || shown === "install");

  return (
    <div className="setup-frame" data-testid="setup-page" data-step={shown} data-video={showVideo ? "on" : "off"}>
      <main className="setup">
        <div className="setup-top">
          <span className="setup-brand">
            <span className="setup-logo" aria-hidden="true">
              <Activity size={16} strokeWidth={1.75} />
            </span>
            OpenBrowser
          </span>
        </div>
        <section className="setup-step" key={shown} data-testid={`setup-step-${shown}`}>
          {content}
        </section>
        <div className="setup-foot">
          <div className="setup-dots" role="img" aria-label={`Step ${stepNumber} of 5`}>
            {[1, 2, 3, 4, 5].map((index) => (
              <i key={index} className={index <= stepNumber ? "on" : ""} />
            ))}
          </div>
          <div className="setup-foot-links">
            {back ? (
              <button type="button" className="setup-link" data-testid="setup-back" onClick={() => setOverride(back)}>
                Back
              </button>
            ) : null}
            {FINISH_LATER.has(shown) ? (
              <button
                type="button"
                className="setup-link setup-skip"
                data-testid="setup-finish-later"
                disabled={finishing}
                onClick={() => {
                  if (finishing) return;
                  setFinishing(true);
                  void setup.finishLater().finally(() => setFinishing(false));
                }}
              >
                {finishing ? <span className="spinner" aria-hidden="true" /> : null}
                Finish later
              </button>
            ) : null}
          </div>
        </div>
      </main>
      {showVideo ? <InstallVideo /> : null}
    </div>
  );
}

export function SetupReminder({ onResume }: { onResume: () => void }) {
  return (
    <div className="setup-later" data-testid="setup-later">
      <div className="setup-later-body">
        <div className="setup-todo" data-testid="setup-todo">
          <strong>Setup is not finished</strong>
          <small>Agents can work after the last steps.</small>
          <button
            type="button"
            className="setup-button setup-button-main"
            data-testid="finish-setup"
            onClick={onResume}
          >
            Finish setup
          </button>
        </div>
      </div>
      <div className="setup-composer">
        <textarea
          className="setup-composer-input"
          aria-label="Message"
          placeholder="Ask anything. Type @ to mention a tab."
          readOnly
        />
        <button
          type="button"
          className="setup-button setup-button-main setup-send"
          data-testid="setup-send"
          onClick={onResume}
        >
          Send
        </button>
      </div>
    </div>
  );
}
