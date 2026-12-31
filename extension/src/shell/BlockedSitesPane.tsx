import { useState } from "react";
import { Button, Input } from "../components/ui";
import { DEFAULT_BLOCKED_SITES, savedBlockedSites, sitesAfterAdding } from "../lib/blocked-sites";

/** Sites that agents may never use. The person changes every entry, also the ones that came with OpenBrowser. */
export function BlockedSitesPane({ saved, onChange }: { saved: unknown; onChange: (next: string[] | null) => void }) {
  const sites = savedBlockedSites(saved);
  const [draft, setDraft] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const same = sites.length === DEFAULT_BLOCKED_SITES.length && sites.every((site, index) => site === DEFAULT_BLOCKED_SITES[index]);

  const add = () => {
    if (!draft.trim()) return;
    const change = sitesAfterAdding(sites, draft);
    if (change.note) {
      setNote(change.note);
      return;
    }
    setDraft("");
    setNote(null);
    onChange(change.sites);
  };

  return (
    <div className="blocked-sites" data-testid="blocked-sites-pane">
      <div className="settings-row">
        <span>
          Sites agents can never use
          <span className="muted">An agent cannot list, read, change or close a tab on these sites, or open one. Each entry also covers the pages below it.</span>
        </span>
      </div>
      <div className="blocked-sites-add">
        <Input
          data-testid="blocked-sites-input"
          aria-label="Site to block"
          placeholder="example.com"
          value={draft}
          onChange={(event) => {
            setDraft(event.target.value);
            setNote(null);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") add();
          }}
        />
        <Button data-testid="blocked-sites-add" onClick={add} disabled={!draft.trim()}>Block site</Button>
      </div>
      {note ? <p className="blocked-sites-note" data-testid="blocked-sites-note" role="alert">{note}</p> : null}
      {sites.length === 0 ? <p className="muted">No site is blocked.</p> : (
        <ul className="blocked-sites-list">
          {sites.map((site) => (
            <li key={site} data-testid={`blocked-site-${site}`} data-site={site}>
              <span>{site}</span>
              <Button size="sm" variant="ghost" data-testid={`blocked-site-remove-${site}`} aria-label={`Allow ${site}`} onClick={() => onChange(sites.filter((item) => item !== site))}>
                Allow
              </Button>
            </li>
          ))}
        </ul>
      )}
      {same ? null : (
        <Button data-testid="blocked-sites-restore" onClick={() => onChange(null)}>Restore defaults</Button>
      )}
    </div>
  );
}
