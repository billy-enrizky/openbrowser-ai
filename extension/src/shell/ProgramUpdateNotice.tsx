import { X } from "lucide-react";
import { useState } from "react";
import { Button } from "../components/ui";
import { checkProgramFeatures, TOO_OLD_TITLE } from "../lib/program-features";
import { installShCommand, WINDOWS_DOWNLOAD_URL } from "../setup/install-command";
import type { SetupPlatform } from "../setup/platform";

/**
 * Tells the person when the OpenBrowser program on this computer is older than this page. The page
 * and the program are installed apart, so a page that updates by itself can meet a program that does
 * not, and the parts that need a new program fail with a message that names no cause. Shows only
 * while connected, because an unconnected page has no program to judge.
 */
export function ProgramUpdateNotice({
  connected,
  features,
  platform,
  onDismiss,
}: {
  connected: boolean;
  features: unknown;
  platform: SetupPlatform;
  onDismiss: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const [copying, setCopying] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);
  if (!connected) return null;
  const report = checkProgramFeatures(features);
  if (report.current) return null;

  const copy = async () => {
    if (copying) return;
    setCopying(true);
    try {
      await navigator.clipboard.writeText(installShCommand());
      setCopyFailed(false);
    } catch {
      setCopyFailed(true);
    } finally {
      setCopying(false);
    }
    setCopied(true);
  };

  return (
    <aside data-testid="program-update-notice" className="program-update" role="status" aria-label="OpenBrowser update">
      <div>
        <p className="program-update-title">{TOO_OLD_TITLE}</p>
        <ul className="program-update-lost">
          {report.lost.slice(0, 3).map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
        {platform === "windows" ? (
          <p className="program-update-steps">Download the new one, open it, then reload this page.</p>
        ) : (
          <p className="program-update-steps">Copy the line. Paste it into Terminal and press Return. Then reload this page.</p>
        )}
        {copyFailed ? <p className="program-update-steps">Select the line and copy it.</p> : null}
      </div>
      {platform === "windows" ? (
        <a className="button button-primary button-sm" data-testid="program-update-download" href={WINDOWS_DOWNLOAD_URL} download>
          Download OpenBrowser
        </a>
      ) : (
        <Button size="sm" variant="primary" loading={copying} data-testid="program-update-copy" onClick={() => void copy()}>
          {copied ? "Copied" : "Copy"}
        </Button>
      )}
      <Button data-testid="program-update-dismiss" variant="ghost" size="icon" aria-label="Hide this notice" onClick={onDismiss}>
        <X size={16} aria-hidden="true" />
      </Button>
    </aside>
  );
}
