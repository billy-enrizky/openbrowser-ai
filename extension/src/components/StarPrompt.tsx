import { Star, X } from "lucide-react";
import { Button } from "./ui";

export function StarPrompt({ onDismiss }: { onDismiss: () => void }) {
  return (
    <aside data-testid="star-prompt" className="star-prompt" aria-label="OpenBrowser on GitHub">
      <Star size={18} aria-hidden="true" />
      <div>
        <p className="star-title">Star OpenBrowser on GitHub</p>
      </div>
      <a className="button button-secondary button-sm" href="https://github.com/billy-enrizky/openbrowser-ai" target="_blank" rel="noreferrer">
        Open repository
      </a>
      <Button data-testid="dismiss-star" variant="ghost" size="icon" aria-label="Dismiss GitHub star prompt" onClick={onDismiss}>
        <X size={16} aria-hidden="true" />
      </Button>
    </aside>
  );
}
