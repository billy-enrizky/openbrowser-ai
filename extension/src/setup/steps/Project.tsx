import { useEffect, useRef, useState } from "react";
import { Button } from "../../components/ui";
import type { UseSetupResult } from "../useSetup";

export function ProjectStep({ setup }: { setup: UseSetupResult }) {
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("My first project");
  const [busy, setBusy] = useState<"create" | "choose" | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (naming) inputRef.current?.select();
  }, [naming]);

  const create = async () => {
    if (busy) return;
    setBusy("create");
    try {
      await setup.createProject(name);
    } finally {
      setBusy(null);
    }
  };

  const choose = async () => {
    if (busy) return;
    setBusy("choose");
    try {
      await setup.chooseFolder();
    } finally {
      setBusy(null);
    }
  };

  if (naming) {
    return (
      <>
        <h1>Name your project</h1>
        <p>OpenBrowser creates the folder in Projects, inside your home folder.</p>
        <form
          className="setup-form"
          onSubmit={(event) => {
            event.preventDefault();
            void create();
          }}
        >
          <label className="setup-field">
            <span>Project name</span>
            <input
              ref={inputRef}
              className="setup-input"
              data-testid="setup-project-name"
              value={name}
              autoComplete="off"
              onChange={(event) => setName(event.target.value)}
            />
          </label>
          <Button
            variant="primary"
            className="setup-button"
            type="submit"
            data-testid="setup-project-create"
            loading={busy === "create"}
            disabled={busy !== null || !name.trim()}
          >
            Create project
          </Button>
        </form>
        {setup.error ? (
          <p className="setup-error" role="alert">
            {setup.error}
          </p>
        ) : null}
      </>
    );
  }

  return (
    <>
      <h1>Where should your agents work?</h1>
      <p>A project is a folder on this computer. Agents work in the folder you choose.</p>
      <div className="setup-list">
        <Button
          variant="primary"
          className="setup-button"
          data-testid="setup-project-new"
          onClick={() => setNaming(true)}
        >
          Create a new project
        </Button>
        <Button
          variant="secondary"
          className="setup-button"
          data-testid="setup-project-choose"
          loading={busy === "choose"}
          disabled={busy !== null}
          onClick={() => void choose()}
        >
          Choose a folder I already have
        </Button>
      </div>
      {setup.error ? (
        <p className="setup-error" role="alert">
          {setup.error}
        </p>
      ) : null}
    </>
  );
}
