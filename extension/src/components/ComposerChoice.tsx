import { Select } from "@base-ui/react/select";
import { Check, ChevronDown } from "lucide-react";
import { useId, type ReactNode } from "react";

export interface ChoiceOption {
  value: string;
  label: string;
  /** One plain sentence that says what picking this changes. */
  hint?: string;
  icon?: ReactNode;
}

interface ComposerChoiceProps {
  /** Short word that names the choice, shown in front of the value. */
  label: string;
  /** Sentence shown at the top of the list, saying what this choice controls. */
  help: string;
  value: string;
  options: ChoiceOption[];
  onChange: (value: string) => void;
  testId: string;
  icon?: ReactNode;
  /** Shown in the tooltip of the chip, for example which key a profile uses. */
  title?: string;
  /** Marks the chosen value as risky so it reads in the warning colour. */
  risky?: boolean;
  /** Extra class for the chip, for example to cap a long value on phones. */
  className?: string;
  disabled?: boolean;
}

/**
 * One labelled choice in the message box: a chip reading "Model  GPT-5" that
 * opens a list. The label stays visible so nobody has to guess which chip is
 * which, and the list repeats it with a one-line explanation.
 */
export function ComposerChoice({ label, help, value, options, onChange, testId, icon, title, risky, className, disabled }: ComposerChoiceProps) {
  const helpId = useId();
  const current = options.find((option) => option.value === value);
  // Nothing to pick (for example a model with no effort levels): a chip that opens an empty
  // list only confuses, so it does not show.
  if (options.length === 0) return null;
  const hasIcons = options.some((option) => option.icon);
  return (
    <Select.Root
      value={value}
      items={options.map((option) => ({ value: option.value, label: option.label }))}
      onValueChange={(next) => {
        if (typeof next === "string" && next !== value) onChange(next);
      }}
      disabled={disabled}
    >
      <Select.Trigger
        className={className ? `choice-chip ${className}` : "choice-chip"}
        data-testid={testId}
        data-value={value}
        data-risk={risky ? "true" : undefined}
        data-options={JSON.stringify(options.map((option) => option.value))}
        aria-label={`${label}: ${current?.label ?? "none"}`}
        aria-describedby={helpId}
        title={title}
      >
        <span id={helpId} className="sr-only">{help}</span>
        {icon ? <span className="choice-chip__icon">{icon}</span> : null}
        <span className="choice-chip__label">{label}</span>
        <Select.Value className="choice-chip__value">{current?.label ?? "None"}</Select.Value>
        <Select.Icon className="choice-chip__caret">
          <ChevronDown size={12} aria-hidden="true" />
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Positioner className="choice-positioner" side="top" align="start" sideOffset={6} alignItemWithTrigger={false}>
          <Select.Popup className="choice-popup" data-testid={`${testId}-popup`} data-icons={hasIcons ? "true" : "false"}>
            <p className="choice-popup__help" id={`${helpId}-list`}>{help}</p>
            <Select.List className="choice-popup__list" aria-labelledby={`${helpId}-list`}>
              {options.map((option) => (
                <Select.Item key={option.value} value={option.value} label={option.label} className="choice-item" data-testid={`${testId}-option-${option.value}`}>
                  {hasIcons ? <span className="choice-item__icon">{option.icon}</span> : null}
                  <span className="choice-item__text">
                    <Select.ItemText className="choice-item__label">{option.label}</Select.ItemText>
                    {option.hint ? <span className="choice-item__hint">{option.hint}</span> : null}
                  </span>
                  <Select.ItemIndicator className="choice-item__check">
                    <Check size={14} aria-hidden="true" />
                  </Select.ItemIndicator>
                </Select.Item>
              ))}
            </Select.List>
          </Select.Popup>
        </Select.Positioner>
      </Select.Portal>
    </Select.Root>
  );
}
