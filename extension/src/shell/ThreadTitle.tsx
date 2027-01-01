import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Pencil } from "lucide-react";
import { cleanRename, THREAD_TITLE_LIMIT } from "../lib/thread-title";
import { userErrorMessage } from "../lib/protocol";

type Phase = "idle" | "editing" | "saving";

/**
 * The thread name in the header. Click it to rename: Enter or leaving the field
 * saves, Escape puts the old name back. While the name saves a spinner shows and
 * the field stays put, so a second save cannot start.
 */
export function ThreadTitle({
  title,
  onSave,
  onEditing,
}: {
  title: string;
  onSave: (title: string) => Promise<void>;
  /** True from the moment the field opens until the name is saved or given up. */
  onEditing?: (editing: boolean) => void;
}) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [text, setText] = useState(title);
  const input = useRef<HTMLInputElement | null>(null);
  const skipBlur = useRef(false);

  useEffect(() => {
    if (phase === "idle") setText(title);
  }, [title, phase]);

  // A first message that names the thread steps aside while the person is renaming it.
  useEffect(() => {
    onEditing?.(phase !== "idle");
  }, [phase, onEditing]);

  useEffect(() => () => onEditing?.(false), [onEditing]);

  useEffect(() => {
    if (phase !== "editing") return;
    skipBlur.current = false;
    input.current?.focus();
    input.current?.select();
  }, [phase]);

  const finish = async (save: boolean) => {
    if (phase !== "editing") return;
    const next = save ? cleanRename(text, title) : null;
    if (!next) {
      setText(title);
      setPhase("idle");
      return;
    }
    setPhase("saving");
    try {
      await onSave(next);
      setPhase("idle");
    } catch (error) {
      toast.error(userErrorMessage(error, "Could not rename the thread"));
      setText(next);
      setPhase("editing");
    }
  };

  if (phase === "idle") {
    return (
      <button
        type="button"
        className="thread-title-button"
        data-testid="thread-title"
        title="Rename thread"
        aria-label={`Rename thread ${title}`}
        onClick={() => setPhase("editing")}
      >
        <strong>{title}</strong>
        <Pencil size={12} aria-hidden="true" />
      </button>
    );
  }

  return (
    <span className="thread-title-edit" data-phase={phase}>
      <input
        ref={input}
        className="thread-title-input"
        data-testid="thread-title-input"
        aria-label="Thread name"
        value={text}
        maxLength={THREAD_TITLE_LIMIT}
        readOnly={phase === "saving"}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            skipBlur.current = true;
            void finish(true);
          } else if (event.key === "Escape") {
            event.preventDefault();
            skipBlur.current = true;
            void finish(false);
          }
        }}
        onBlur={() => {
          if (skipBlur.current) {
            skipBlur.current = false;
            return;
          }
          void finish(true);
        }}
      />
      {phase === "saving" ? <span className="spinner" role="status" aria-label="Saving the name" /> : null}
    </span>
  );
}
