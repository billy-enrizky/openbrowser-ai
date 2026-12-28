import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "../../components/ui";
import { DOWNLOAD_FILE_NAMES, DOWNLOAD_URLS, INSTALL_SH_COMMAND } from "../install-command";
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
  return (
    <div className="setup-error" role="alert" data-testid="setup-unavailable">
      <p>{SETUP_UNAVAILABLE}</p>
      <div className="setup-row">
        <Button variant="secondary" className="setup-button" data-testid="setup-try-again" onClick={() => void setup.probe()}>
          Try again
        </Button>
        <Button variant="ghost" className="setup-button" data-testid="setup-download-again" onClick={onDownloadAgain}>
          Download again
        </Button>
      </div>
    </div>
  );
}

function InstallMac({ setup }: { setup: UseSetupResult }) {
  const [copied, setCopied] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);
  const unavailable = setup.error === SETUP_UNAVAILABLE;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(INSTALL_SH_COMMAND);
      setCopyFailed(false);
    } catch {
      setCopyFailed(true);
    }
    setCopied(true);
  };
  return (
    <>
      <h1>Install OpenBrowser on this computer</h1>
      <p>Copy this line, paste it into Terminal and press Return. This page continues by itself.</p>
      <div className="setup-line">
        <code>{INSTALL_SH_COMMAND}</code>
        <Button variant="primary" className="setup-button" data-testid="setup-copy-line" onClick={() => void copy()}>
          {copied ? "Copied" : "Copy"}
        </Button>
      </div>
      <p className="setup-hint">To open Terminal, press Command and Space, type Terminal and press Return.</p>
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

function InstallDownload({ setup, platform }: { setup: UseSetupResult; platform: "windows" | "linux" }) {
  const [phase, setPhase] = useState<DownloadPhase>("download");
  const [downloadId, setDownloadId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const unavailable = setup.error === SETUP_UNAVAILABLE;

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
        url: DOWNLOAD_URLS[platform],
        filename: DOWNLOAD_FILE_NAMES[platform],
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
  }, [platform]);

  const openInstaller = async () => {
    if (downloadId === null) return;
    try {
      await chrome.downloads.open(downloadId);
      if (mountedRef.current) setPhase("confirm");
    } catch (caught) {
      if (mountedRef.current) setError(caught instanceof Error ? caught.message : "The installer did not open.");
    }
  };

  if (phase === "open") {
    return (
      <>
        <h1>Open OpenBrowser</h1>
        <p>
          {platform === "windows"
            ? "If Windows shows a warning, click More info, then Run anyway."
            : "Your computer asks you to confirm."}
        </p>
        <div className="setup-row">
          <Button variant="primary" className="setup-button" data-testid="setup-open-download" onClick={() => void openInstaller()}>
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
          <a className="setup-button setup-button-main" data-testid="setup-download-link" href={DOWNLOAD_URLS[platform]} download>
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
      {error ? <p className="setup-error" role="alert">{error}</p> : null}
      {unavailable ? <Unavailable setup={setup} onDownloadAgain={() => setPhase("download")} /> : null}
    </>
  );
}

export function InstallStep({ setup, platform }: { setup: UseSetupResult; platform: SetupPlatform }) {
  return platform === "mac" ? <InstallMac setup={setup} /> : <InstallDownload setup={setup} platform={platform} />;
}
