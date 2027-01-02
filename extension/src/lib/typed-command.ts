/*
 * A message that starts with "!" is a command for the computer, not a question for an agent.
 * The command runs at once, and the thread keeps the command and what it printed. The next
 * message to an agent carries both.
 */
import type { ThreadMessage } from "./workspace-types";

export const COMMAND_KIND = "command";
export const COMMAND_RESULT_KIND = "command_output";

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

export function isCommandMessage(message: ThreadMessage): boolean {
  return message.kind === COMMAND_KIND || message.kind === COMMAND_RESULT_KIND;
}

function commandIdOf(message: ThreadMessage): string {
  const id = message.metadata?.command_id;
  return typeof id === "string" ? id : "";
}

/** The command of this thread that has no result yet, or null. The broker allows one at a time. */
export function runningCommand(messages: readonly ThreadMessage[]): ThreadMessage | null {
  const finished = new Set(messages.filter((item) => item.kind === COMMAND_RESULT_KIND).map(commandIdOf));
  const open = messages.filter((item) => item.kind === COMMAND_KIND && !finished.has(commandIdOf(item)));
  return open.length > 0 ? open[open.length - 1] : null;
}

/** The result that belongs to a command message, or null while the command runs. */
export function resultOf(command: ThreadMessage, messages: readonly ThreadMessage[]): ThreadMessage | null {
  const id = commandIdOf(command);
  if (!id) return null;
  return messages.find((item) => item.kind === COMMAND_RESULT_KIND && commandIdOf(item) === id) ?? null;
}

/** How a command ended, in plain words. */
export function endWords(result: ThreadMessage): string {
  const meta = result.metadata ?? {};
  if (typeof meta.error === "string" && meta.error) return meta.error;
  if (meta.stopped === true) return "You stopped it";
  if (meta.timed_out === true) return "It ran too long and was ended";
  const code = meta.exit_code;
  if (code === 0) return "Done";
  if (typeof code === "number") return `Failed with code ${code}`;
  return "Ended";
}

/** True when the command finished without an error. */
export function succeeded(result: ThreadMessage): boolean {
  const meta = result.metadata ?? {};
  return meta.exit_code === 0 && meta.stopped !== true && meta.timed_out !== true && !meta.error;
}

/** The line under the message box while a "!" command is typed. */
export function commandNote(running: boolean): string {
  return running ? "A command is running. Stop it first." : "Runs now on your computer. It cannot ask for input. The agent reads what it prints.";
}
