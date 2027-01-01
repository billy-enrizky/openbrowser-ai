/*
 * Plain words for the choices under the message box. Each hint says what the
 * choice does and only states what the run command proves:
 *   Codex   read-only / workspace-write sandbox, --approve-for-me, bypass flag
 *   Claude  --permission-mode manual | acceptEdits | auto, --dangerously-skip-permissions
 *   Cursor  --sandbox enabled, --auto-review, --yolo
 *   OpenCode and the others run the command-line default, Full access adds --auto
 */

export const CHOICE_LABEL = {
  agent: "Agent",
  profile: "Profile",
  model: "Model",
  effort: "Effort",
  permission: "Access",
} as const;

export const CHOICE_HELP = {
  agent: "Which coding agent answers in this thread.",
  profile: "Which saved sign-in or key the agent uses.",
  model: "Which AI model the agent thinks with.",
  effort: "How much the agent thinks before it answers. More effort is slower.",
  permission: "What the agent may do on your computer without asking.",
} as const;

const AGENT_HINTS: Record<string, string> = {
  codex: "Works with your ChatGPT account or an API key",
  "claude-code": "Needs a paid Claude plan or an API key",
  cursor: "Works with your Cursor account",
  opencode: "Works with a key or a company account",
  "openbrowser-code": "Uses the models built into OpenBrowser",
  "local-terminal": "Runs commands you type, with no model",
};

export function agentHint(harnessId: string): string | undefined {
  return AGENT_HINTS[harnessId];
}

const EFFORT_HINTS: Record<string, string> = {
  none: "Answers straight away",
  minimal: "Answers almost straight away",
  low: "Quick answers",
  medium: "A balance of speed and care",
  high: "Slower and more careful",
  xhigh: "Even slower and more careful",
  max: "Thinks as long as the model allows",
};

export function effortHint(effortId: string): string | undefined {
  return EFFORT_HINTS[effortId];
}

const FULL_ACCESS_HINT = "Runs everything without asking, and can change any file. Use it in a folder you can lose.";

const PERMISSION_HINTS: Record<string, Record<string, string>> = {
  codex: {
    supervised: "Reads your files and answers. Changes nothing.",
    "auto-accept-edits": "Edits files in the project folder.",
    auto: "Edits files in the project folder. An automatic check approves bigger steps.",
  },
  "claude-code": {
    supervised: "Reads your files. Anything that needs your approval is refused.",
    "auto-accept-edits": "Edits files in the project folder without asking.",
    auto: "Decides by itself which steps are safe to run.",
  },
  cursor: {
    supervised: "Runs commands inside a sandbox.",
    auto: "Runs safe steps by itself.",
  },
};

const DEFAULT_PERMISSION_HINTS: Record<string, string> = {
  supervised: "Follows the rules the agent already has.",
};

export function permissionHint(harnessId: string, modeId: string): string | undefined {
  if (modeId === "full-access") return FULL_ACCESS_HINT;
  return PERMISSION_HINTS[harnessId]?.[modeId] ?? DEFAULT_PERMISSION_HINTS[modeId];
}

/*
 * The broker names some access levels with words a newcomer does not know ("CLI policy",
 * "Workspace write", "Auto review"). These labels replace them on screen. An unknown level
 * keeps the name the broker sent.
 */
const PERMISSION_LABELS: Record<string, Record<string, string>> = {
  codex: { supervised: "Read only", "auto-accept-edits": "Edit files", auto: "Auto review" },
  "claude-code": { supervised: "Read only", "auto-accept-edits": "Edit files", auto: "Auto" },
  cursor: { supervised: "Sandboxed", auto: "Auto review" },
};

const DEFAULT_PERMISSION_LABELS: Record<string, string> = {
  supervised: "Agent default",
};

export function permissionLabel(harnessId: string, modeId: string, brokerName: string): string {
  if (modeId === "full-access") return "Full access";
  return PERMISSION_LABELS[harnessId]?.[modeId] ?? DEFAULT_PERMISSION_LABELS[modeId] ?? brokerName;
}

/** What a profile hint says about the key a profile relies on. */
export function profileKeyHint(envKey: string | null | undefined, detected: boolean | undefined): string | undefined {
  if (!envKey) return undefined;
  return detected ? "Its key is set on this computer" : "Its key is not set on this computer. Add it in Settings, Agents.";
}
