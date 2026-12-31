import { useState } from "react";
import { Input, Select } from "../components/ui";
import { isValidSearchTemplate, SEARCH_ENGINES, searchEngineName } from "../lib/browser-address";

const OTHER = "other";

/** Which page opens when a person types words, no address, in the Browser tab. */
export function SearchEngineRow({ saved, onChange }: { saved: unknown; onChange: (next: string) => void }) {
  const name = searchEngineName(saved);
  const [other, setOther] = useState(false);
  const [draft, setDraft] = useState<string | null>(null);
  const [wrong, setWrong] = useState(false);
  const custom = other || name === null;
  const value = draft ?? (name === null ? String(saved) : "");
  const save = () => {
    const next = value.trim();
    setWrong(!isValidSearchTemplate(next));
    if (!isValidSearchTemplate(next) || next === saved) return;
    setDraft(null);
    onChange(next);
  };
  return (
    <>
      <label className="settings-row" htmlFor="settings-search-engine">
        <span>Search with</span>
        <Select
          id="settings-search-engine"
          data-testid="browser-search-engine-select"
          value={custom ? OTHER : name ?? OTHER}
          onChange={(event) => {
            setWrong(false);
            setOther(event.target.value === OTHER);
            if (event.target.value !== OTHER) {
              setDraft(null);
              onChange(event.target.value);
            }
          }}
        >
          {SEARCH_ENGINES.map((engine) => <option key={engine} value={engine}>{engine}</option>)}
          <option value={OTHER}>Another page</option>
        </Select>
      </label>
      {custom ? (
        <label className="settings-row" htmlFor="settings-search-address">
          <span>
            Address of that page
            <span className="muted" role={wrong ? "alert" : undefined}>
              {wrong ? "Enter an address with %s where the words go" : "Write %s where the words go"}
            </span>
          </span>
          <Input
            id="settings-search-address"
            data-testid="browser-search-address"
            value={value}
            placeholder="https://example.com/?q=%s"
            aria-invalid={wrong}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={() => (value ? save() : undefined)}
            onKeyDown={(event) => {
              if (event.key === "Enter") save();
            }}
          />
        </label>
      ) : null}
    </>
  );
}
