import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "../../components/ui";
import { installShCommand, WINDOWS_DOWNLOAD_FILE_NAME, WINDOWS_DOWNLOAD_URL } from "../install-command";
import type { SetupPlatform } from "../platform";
import { SETUP_UNAVAILABLE, type UseSetupResult } from "../useSetup";

function Waiting() {
  return (
    <div className="setup-row setup-waiting" role="status" data-testid="setup-waiting">
      <span className="setup-spin" aria-hidden="true" />
      <span>Waiting for OpenBrowser</span>
    </div>
  );
}

function Unavailable({ setup, onDownloadAgain }: { setup: UseSetupResult; onDownloadAgain: () => void }) {
  const [retrying, setRetrying] = useState(false);
  return (
    <div className="setup-error" role="alert" data-testid="setup-unavailable">
      <p>{setup.error || SETUP_UNAVAILABLE}</p>
      <div className="setup-row">
        <Button
          variant="secondary"
          className="setup-button"
          data-testid="setup-try-again"
          loading={retrying}
          onClick={() => {
            setRetrying(true);
            void setup.probe().finally(() => setRetrying(false));
          }}
        >
          Try again
        </Button>
        <Button variant="ghost" className="setup-button" data-testid="setup-download-again" onClick={onDownloadAgain}>
          Download again
        </Button>
      </div>
    </div>
  );
}

const INSTALL_STEPS: Record<SetupPlatform, string[]> = {
  mac: [
    "Click Copy.",
    "Open Terminal: press Command and Space, type Terminal and press Return.",
    "Paste with Command and V, then press Return.",
  ],
  linux: ["Click Copy.", "Open Terminal.", "Paste the line and press Return."],
  windows: [
    "Click Download OpenBrowser.",
    "When the download finishes, click Open.",
    "If Windows shows a warning, click More info, then Run anyway.",
  ],
};

function InstallOutline({ platform }: { platform: SetupPlatform }) {
  return (
    <ol className="setup-outline" data-testid="setup-install-steps">
      {INSTALL_STEPS[platform].map((step) => (
        <li key={step}>{step}</li>
      ))}
    </ol>
  );
}

function InstallCommand({ setup, platform }: { setup: UseSetupResult; platform: "mac" | "linux" }) {
  const [copied, setCopied] = useState(false);
  const [copying, setCopying] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);
  const unavailable = setup.error !== null;
  const command = installShCommand();
  const copy = async () => {
    if (copying) return;
    setCopying(true);
    try {
      await navigator.clipboard.writeText(command);
      setCopyFailed(false);
    } catch {
      setCopyFailed(true);
    } finally {
      setCopying(false);
    }
    setCopied(true);
  };
  return (
    <>
      <h1>Install OpenBrowser on this computer</h1>
      <p>Copy this line, paste it into Terminal and press Return. This page continues by itself.</p>
      <div className="setup-line">
        <code>{command}</code>
        <Button
          variant="primary"
          className="setup-button"
          data-testid="setup-copy-line"
          loading={copying}
          disabled={copying}
          onClick={() => void copy()}
        >
          {copied ? "Copied" : "Copy"}
        </Button>
      </div>
      <InstallOutline platform={platform} />
      {unavailable ? (
        <Unavailable setup={setup} onDownloadAgain={() => setCopied(false)} />
      ) : copied ? (
        <Waiting />
      ) : null}
      {copyFailed ? <p className="setup-hint" role="status">Select the line and copy it.</p> : null}
    </>
  );
}

type DownloadPhase = "download" | "downloading" | "open" | "confirm" | "denied";

function waitForDownload(id: number): Promise<void> {
  return new Promise((resolve, reject) => {
    let settled = false;
    const listener = (delta: chrome.downloads.DownloadDelta) => {
      if (delta.id !== id || !delta.state) return;
      if (delta.state.current === "complete") finish();
      else if (delta.state.current === "interrupted") finish(new Error("The download stopped before it finished."));
    };
    const finish = (error?: Error) => {
      if (settled) return;
      settled = true;
      chrome.downloads.onChanged.removeListener(listener);
      if (error) reject(error);
      else resolve();
    };
    chrome.downloads.onChanged.addListener(listener);
    void chrome.downloads
      .search({ id })
      .then((items) => {
        const item = items[0];
        if (!item) return;
        if (item.state === "complete") finish();
        else if (item.state === "interrupted") finish(new Error("The download stopped before it finished."));
      })
      .catch(() => undefined);
  });
}

function InstallDownload({ setup }: { setup: UseSetupResult }) {
  const [phase, setPhase] = useState<DownloadPhase>("download");
  const [downloadId, setDownloadId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  const mountedRef = useRef(true);
  const unavailable = setup.error !== null;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const startDownload = useCallback(async () => {
    setError(null);
    try {
      const granted = await chrome.permissions.request({ permissions: ["downloads", "downloads.open"] });
      if (!granted) {
        if (mountedRef.current) setPhase("denied");
        return;
      }
      if (mountedRef.current) setPhase("downloading");
      const id = await chrome.downloads.download({
        url: WINDOWS_DOWNLOAD_URL,
        filename: WINDOWS_DOWNLOAD_FILE_NAME,
        saveAs: false,
      });
      if (id === undefined) throw new Error("The download did not start.");
      await waitForDownload(id);
      if (!mountedRef.current) return;
      setDownloadId(id);
      setPhase("open");
    } catch (caught) {
      if (!mountedRef.current) return;
      setError(caught instanceof Error ? caught.message : "The download did not start.");
      setPhase("download");
    }
  }, []);

  const openInstaller = async () => {
    if (downloadId === null || opening) return;
    setOpening(true);
    try {
      await chrome.downloads.open(downloadId);
      if (mountedRef.current) setPhase("confirm");
    } catch (caught) {
      if (mountedRef.current) setError(caught instanceof Error ? caught.message : "The installer did not open.");
    } finally {
      if (mountedRef.current) setOpening(false);
    }
  };

  if (phase === "open") {
    return (
      <>
        <h1>Open OpenBrowser</h1>
        <p>Click Open. If Windows shows a warning, click More info, then Run anyway.</p>
        <div className="setup-row">
          <Button
            variant="primary"
            className="setup-button"
            data-testid="setup-open-download"
            loading={opening}
            disabled={opening}
            onClick={() => void openInstaller()}
          >
            Open
          </Button>
        </div>
        {error ? <p className="setup-error" role="alert">{error}</p> : null}
      </>
    );
  }

  if (phase === "confirm") {
    return (
      <>
        <h1>Confirm the installation</h1>
        <p>This page continues when OpenBrowser is ready.</p>
        {unavailable ? <Unavailable setup={setup} onDownloadAgain={() => setPhase("download")} /> : <Waiting />}
      </>
    );
  }

  return (
    <>
      <h1>Install OpenBrowser on this computer</h1>
      <p>Two clicks, then this page continues by itself.</p>
      <div className="setup-row">
        {phase === "denied" ? (
          <a className="setup-button setup-button-main" data-testid="setup-download-link" href={WINDOWS_DOWNLOAD_URL} download>
            Download OpenBrowser
          </a>
        ) : (
          <Button
            variant="primary"
            className="setup-button"
            data-testid="setup-download"
            loading={phase === "downloading"}
            disabled={phase === "downloading"}
            onClick={() => void startDownload()}
          >
            {phase === "downloading" ? "Downloading" : "Download OpenBrowser"}
          </Button>
        )}
      </div>
      <InstallOutline platform="windows" />
      {error ? <p className="setup-error" role="alert">{error}</p> : null}
      {unavailable ? <Unavailable setup={setup} onDownloadAgain={() => setPhase("download")} /> : null}
    </>
  );
}

export function InstallStep({ setup, platform }: { setup: UseSetupResult; platform: SetupPlatform }) {
  return platform === "windows" ? <InstallDownload setup={setup} /> : <InstallCommand setup={setup} platform={platform} />;
}
