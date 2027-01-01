/*
 * A message that starts with "!" is a command for the computer, not a question for an agent.
 * The command still waits for approval in the Terminal tab, whatever access the agent has.
 */

/** The command after the "!", or null when the message is not a command or the command is empty. */
export function typedCommand(message: string): string | null {
  const trimmed = message.trimStart();
  if (!trimmed.startsWith("!")) return null;
  const command = trimmed.slice(1).trim();
  return command ? command : null;
}

/** True while the message box holds a "!" command, including the moment when only "!" is typed. */
export function isTypingCommand(message: string): boolean {
  return message.trimStart().startsWith("!");
}

/** What the Terminal tab is busy with. One command at a time: it is either waiting or running. */
export type TerminalBusy = "free" | "waiting" | "running";

export function terminalBusy(state: { terminal: unknown; terminalRequest: unknown; stop: unknown }): TerminalBusy {
  if (state.terminal && !state.stop) return "running";
  if (state.terminalRequest && !state.stop) return "waiting";
  return "free";
}

/** The line under the message box while a "!" command is typed. */
export function commandNote(busy: TerminalBusy): string {
  if (busy === "running") return "A command is running in the Terminal tab. Stop it first.";
  if (busy === "waiting") return "A command is waiting for approval in the Terminal tab.";
  return "Runs in the Terminal tab after you approve it.";
}

/**
 * A command that ended by itself frees the Terminal tab for the next one. A command that the person
 * stopped keeps its receipt on screen until the next request, so it is left alone here.
 */
export function endedByItself(
  state: { terminal: { terminal_id: string } | null; stop: unknown },
  exitedTerminalId: string,
): boolean {
  return Boolean(state.terminal) && state.terminal!.terminal_id === exitedTerminalId && !state.stop;
}
